# Prefill and decode speed of the engine. usage: python bench.py [threads...]
import sys, time
from transformers import AutoTokenizer
from engine import Engine
tok = AutoTokenizer.from_pretrained('Qwen/Qwen3.5-0.8B')
ids = tok.apply_chat_template([{"role": "user", "content": "Write a long story about a robot who learns to paint."}],
                              add_generation_prompt=True, enable_thinking=False, return_dict=True)['input_ids']
for th in [int(a) for a in sys.argv[1:]] or [8]:
    e = Engine(threads=th); list(e.generate([1], max_new=1, temp=0)); e.reset()   # warm-up (page cache)
    t0 = time.time(); g = e.generate(ids, max_new=128, temp=0); first = next(g); t1 = time.time()
    rest = list(g); t2 = time.time(); e.close()
    print(f'threads {th}: prefill {len(ids)} tok in {t1-t0:.2f}s ({len(ids)/(t1-t0):.1f} tok/s), '
          f'decode {len(rest)} tok in {t2-t1:.2f}s ({len(rest)/(t2-t1):.1f} tok/s)', flush=True)
