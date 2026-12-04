# Writes small.bin: a pointer table into the Qwen3.5-0.8B safetensors file (bf16 matrices, used in place)
# plus the small fp32 tensors the engine needs. Table layout must match qwen.s (SLOT macro).
import glob, json, struct, os, numpy as np, torch
from safetensors import safe_open
ST = os.path.realpath(glob.glob('/root/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*/model.safetensors-00001-of-00001.safetensors')[0])
P = 'model.language_model.'
NSLOT = 8 + 24 * 16
ST_FLAG, SM_FLAG = 1 << 62, 1 << 61

hdr_len = struct.unpack('<Q', open(ST, 'rb').read(8))[0]
meta = json.loads(open(ST, 'rb').read(8 + hdr_len)[8:])
def big(name):  # absolute file offset of a bf16 tensor inside the safetensors file
    m = meta[P + name]; assert m['dtype'] == 'BF16', name
    return ST_FLAG | (8 + hdr_len + m['data_offsets'][0])

slots = [0] * NSLOT
blob = bytearray(4096 + 0)  # header page = slot table (NSLOT*8 = 3136 bytes)
def small(arr):
    global blob
    while len(blob) % 64: blob.append(0)
    off = len(blob); blob += np.ascontiguousarray(arr, dtype='<f4').tobytes()
    return SM_FLAG | off

with safe_open(ST, 'pt') as f:
    g = lambda n: f.get_tensor(P + n).float()
    slots[0] = big('embed_tokens.weight')
    slots[1] = small(1 + g('norm.weight'))
    inv = 1.0 / (10000000 ** (torch.arange(0, 64, 2, dtype=torch.float) / 64))  # same expression as HF
    slots[2] = small(inv)
    for l in range(24):
        s = 8 + l * 16; a = f'layers.{l}.'
        slots[s + 0] = small(1 + g(a + 'input_layernorm.weight'))
        slots[s + 1] = small(1 + g(a + 'post_attention_layernorm.weight'))
        slots[s + 2] = big(a + 'mlp.gate_proj.weight')
        slots[s + 3] = big(a + 'mlp.up_proj.weight')
        slots[s + 4] = big(a + 'mlp.down_proj.weight')
        if l % 4 == 3:
            b = a + 'self_attn.'
            for i, n in enumerate(['q_proj', 'k_proj', 'v_proj', 'o_proj']): slots[s + 5 + i] = big(b + n + '.weight')
            slots[s + 9] = small(1 + g(b + 'q_norm.weight'))
            slots[s + 10] = small(1 + g(b + 'k_norm.weight'))
        else:
            b = a + 'linear_attn.'
            for i, n in enumerate(['in_proj_qkv', 'in_proj_z', 'in_proj_b', 'in_proj_a']): slots[s + 5 + i] = big(b + n + '.weight')
            slots[s + 9] = small(g(b + 'conv1d.weight')[:, 0, :].T.contiguous())  # [4][6144]
            slots[s + 10] = small(-g(b + 'A_log').exp())
            slots[s + 11] = small(g(b + 'dt_bias'))
            slots[s + 12] = small(g(b + 'norm.weight'))
            slots[s + 13] = big(b + 'out_proj.weight')
blob[0:NSLOT * 8] = struct.pack(f'<{NSLOT}Q', *slots)
open('small.bin', 'wb').write(blob)
open('weights.path', 'w').write(ST + '\n')
print('small.bin', len(blob), 'bytes;', ST)
