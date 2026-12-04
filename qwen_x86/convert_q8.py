# Writes q8.bin (all big matrices as int8 with one fp32 scale per 32 weights) and small_q8.bin
# (small.bin with its matrix slots pointing into q8.bin). Per matrix: int8 data [rows][in], then the
# scales laid out [rows/4][in/32][4] so the kernel reads the 4 rows' scales of a block with one access.
import struct, numpy as np, torch
from safetensors import safe_open
ST = open('weights.path').read().strip()
P = 'model.language_model.'
NSLOT = 8 + 24 * 16
ST_FLAG, Q8_FLAG = 1 << 62, 1 << 60
small = bytearray(open('small.bin', 'rb').read())
slots = list(struct.unpack(f'<{NSLOT}Q', small[:NSLOT * 8]))
out = open('q8.bin', 'wb'); pos = 0; err = []

def quant(w):  # w float32 [rows, in] -> bytes
    r, n = w.shape
    b = w.view(r, n // 32, 32)
    s = b.abs().amax(-1) / 127; s[s == 0] = 1
    q = torch.round(b / s[..., None]).clamp(-127, 127).to(torch.int8)
    err.append(((q.float() * s[..., None] - b).pow(2).mean() / b.pow(2).mean()).sqrt().item())
    sc = s.view(r // 4, 4, n // 32).transpose(1, 2).contiguous()
    return q.numpy().tobytes() + sc.numpy().astype('<f4').tobytes()

def put(name):
    global pos
    data = quant(f.get_tensor(P + name).float())
    off = pos; out.write(data); pos += len(data)
    while pos % 64: out.write(b'\0'); pos += 1
    return Q8_FLAG | off

with safe_open(ST, 'pt') as f:
    slots[3] = put('embed_tokens.weight')          # lm head (tied); slot 0 stays bf16 for the lookup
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
print(f'q8.bin {pos/1e6:.0f} MB, relative rms quantisation error: mean {np.mean(err):.4f} max {np.max(err):.4f}')
