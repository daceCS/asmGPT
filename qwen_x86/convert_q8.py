# Writes q8.bin (all big matrices as int8 with one fp16 scale per 32 weights) and small_q8.bin
# (small.bin with its matrix slots pointing into q8.bin). Per matrix: int8 data [rows][in], then the
# fp16 scales laid out [rows/4][in/32][4] so a group of rows' scales of a block sit together.
# Slot 4 holds a 4-bit copy of the lm head (see quant4) that the engine scans for candidate tokens;
# the candidates are then scored exactly with the int8 copy (slot 3).
import os, struct, sys, numpy as np, torch
from safetensors import safe_open
ST = open('weights.path').read().strip()
P = 'model.language_model.'
NSLOT = 8 + 24 * 16
ST_FLAG, Q8_FLAG = 1 << 62, 1 << 60
small = bytearray(open('small.bin', 'rb').read())
slots = list(struct.unpack(f'<{NSLOT}Q', small[:NSLOT * 8]))
OUT = sys.argv[1] if len(sys.argv) > 1 else 'q8.bin'   # e.g. a tmpfs path when the disk is nearly full
out = open(OUT, 'wb'); pos = 0; err = []

def quant(w):  # w float32 [rows, in] -> bytes
    r, n = w.shape
    b = w.view(r, n // 32, 32)
    s = (b.abs().amax(-1) / 127).half().float(); s[s == 0] = 1
    q = torch.round(b / s[..., None]).clamp(-127, 127).to(torch.int8)
    err.append(((q.float() * s[..., None] - b).pow(2).mean() / b.pow(2).mean()).sqrt().item())
    return q.numpy().tobytes() + group4(s)

def group4(s):  # [rows, in/32] -> fp16 bytes laid out [rows/4][in/32][4]
    r, nb = s.shape
    return s.view(r // 4, 4, nb).transpose(1, 2).contiguous().numpy().astype('<f2').tobytes()

def quant4(w):  # w float32 [rows, in] -> 4-bit codes q (w ~ q*scale + min, q in 0..15), fp16 scale and min per 32
    r, n = w.shape
    b = w.view(r, n // 32, 32)
    mn = b.amin(-1).half().float(); s = ((b.amax(-1) - mn) / 15).half().float(); s[s == 0] = 1
    q = torch.round((b - mn[..., None]) / s[..., None]).clamp(0, 15).to(torch.uint8)
    # per block, byte k (k < 8) = q[k] | q[k+8] << 4, byte 8+k = q[16+k] | q[24+k] << 4
    q = q.view(r, n // 32, 2, 2, 8)
    packed = q[:, :, :, 0, :] | (q[:, :, :, 1, :] << 4)
    return packed.contiguous().numpy().tobytes() + group4(s) + group4(mn)

def put(name, fn=None):
    global pos
    data = (fn or quant)(f.get_tensor(P + name).float())
    off = pos; out.write(data); pos += len(data)
    while pos % 64: out.write(b'\0'); pos += 1
    return Q8_FLAG | off

with safe_open(ST, 'pt') as f:
    slots[3] = put('embed_tokens.weight')          # lm head (tied); slot 0 stays bf16 for the lookup
    slots[4] = put('embed_tokens.weight', quant4)  # 4-bit lm head for the candidate scan
    for l in range(24):
        s = 8 + l * 16; a = f'layers.{l}.'
        for i, n in [(2, 'mlp.gate_proj'), (3, 'mlp.up_proj'), (4, 'mlp.down_proj')]: slots[s + i] = put(a + n + '.weight')
        if l % 4 == 3:
            for i, n in enumerate(['q_proj', 'k_proj', 'v_proj', 'o_proj']): slots[s + 5 + i] = put(a + 'self_attn.' + n + '.weight')
        else:
            for i, n in enumerate(['in_proj_qkv', 'in_proj_z', 'in_proj_b', 'in_proj_a']): slots[s + 5 + i] = put(a + 'linear_attn.' + n + '.weight')
            slots[s + 13] = put(a + 'linear_attn.out_proj.weight')
        print('layer', l, flush=True) if l % 6 == 5 else None
small[:NSLOT * 8] = struct.pack(f'<{NSLOT}Q', *slots)
open('small_q8.bin', 'wb').write(small)
print(f'{OUT} {pos/1e6:.0f} MB, relative rms quantisation error: mean {np.mean(err):.4f} max {np.max(err):.4f}')
