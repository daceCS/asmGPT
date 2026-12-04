# Compares the assembly engine with the Hugging Face model (fp32) layer by layer, then greedy generation.
import sys, time, numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from engine import Engine
M = 'Qwen/Qwen3.5-0.8B'
tok = AutoTokenizer.from_pretrained(M)
msgs = [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, return_dict=True)['input_ids']
model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float32).eval()
with torch.inference_mode():
    out = model(torch.tensor([ids]), output_hidden_states=True)
hs = [h[0, -1].numpy() for h in out.hidden_states]; ref_logits = out.logits[0, -1].numpy()
Q8 = '--bf16' not in sys.argv
layers = [int(a) for a in sys.argv[1:] if a.isdigit()] or [1, 2, 3, 4, 8, 24]
print('weights:', 'int8' if Q8 else 'bf16')
for n in layers:
    e = Engine(layers=n, q8=Q8); x, lg = e.dump(ids); e.close()
    if n < 24:
        r = hs[n]; print(f'after {n:2d} layers: max|diff| {np.abs(x-r).max():.2e}  rel {np.abs(x-r).max()/np.abs(r).max():.2e}', flush=True)
    else:
        print(f'logits: max|diff| {np.abs(lg-ref_logits).max():.2e}  argmax asm {lg.argmax()} ref {ref_logits.argmax()}', flush=True)
if 24 in layers:
    e = Engine(q8=Q8); t = time.time(); g = list(e.generate(ids, max_new=40, temp=0)); dt = time.time() - t; e.close()
    with torch.inference_mode():
        r = model.generate(torch.tensor([ids]), max_new_tokens=40, do_sample=False)[0, len(ids):].tolist()
    print('asm:', repr(tok.decode(g)), f'({len(g)} tok, {dt:.2f}s incl. prefill)')
    print('ref:', repr(tok.decode(r)))
    n = min(len(g), len(r)); print('same tokens:', g[:n] == r[:n])
