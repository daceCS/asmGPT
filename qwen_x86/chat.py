# Terminal chat with Qwen3.5-0.8B running on the x86-64 assembly engine (qwen_x86).
# Python only tokenizes text; every model computation happens in the assembly program.
# Commands: /reset starts a new conversation, /exit (or Ctrl-D) quits.
# Options: --bf16 uses the exact bf16 weights (slower) instead of int8; --threads N.
import sys, time
from transformers import AutoTokenizer
from engine import Engine

THREADS = int(sys.argv[sys.argv.index('--threads') + 1]) if '--threads' in sys.argv else 4  # 4 measured fastest here
Q8 = '--bf16' not in sys.argv
CTX = 4096       # must match CTX in qwen.s
BOLD_CYAN, BOLD_GREEN, DIM, RESET = '\033[1;36m', '\033[1;32m', '\033[2m', '\033[0m'

tok = AutoTokenizer.from_pretrained('Qwen/Qwen3.5-0.8B')
TURN = '<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
STOP = {tok.convert_tokens_to_ids('<|im_end|>'), tok.convert_tokens_to_ids('<|endoftext|>')}

def main():
    eng = Engine(threads=THREADS, q8=Q8)
    print(f'{BOLD_GREEN}qwen3.5-0.8b{RESET} on hand-written x86-64 assembly '
          f'({"int8" if Q8 else "bf16"} weights, AVX2, {THREADS} threads). /reset, /exit')
    used, first = 0, True
    while True:
        try:
            msg = input(f'\n{BOLD_CYAN}you>{RESET} ').strip()
        except (EOFError, KeyboardInterrupt):
            print(); break
        if not msg: continue
        if msg == '/exit': break
        if msg == '/reset':
            eng.reset(); used, first = 0, True; print(f'{DIM}(new conversation){RESET}'); continue
        text = ('' if first else '<|im_end|>\n') + TURN.format(msg)
        ids = tok(text, add_special_tokens=False)['input_ids']
        if used + len(ids) + 512 > CTX:   # shortcut: no history trimming, the conversation simply restarts
            eng.reset(); used = 0; print(f'{DIM}(context full, starting a new conversation){RESET}')
            ids = tok(TURN.format(msg), add_special_tokens=False)['input_ids']
        first = False
        print(f'{BOLD_GREEN}qwen>{RESET} ', end='', flush=True)
        out, shown, t0, t1 = [], '', time.time(), None
        for t in eng.generate(ids, max_new=min(1024, CTX - used - len(ids) - 1)):
            if t1 is None: t1 = time.time()
            if t in STOP: continue        # keep reading until the engine's end marker
            out.append(t)
            s = tok.decode(out)
            if not s.endswith('�'):          # wait for complete multi-byte characters
                print(s[len(shown):], end='', flush=True); shown = s
        t2 = time.time(); t1 = t1 or t2
        used += len(ids) + len(out)
        rate = (len(out) - 1) / (t2 - t1) if len(out) > 1 else 0
        print(f'\n{DIM}  {len(out)} tokens | first token {t1 - t0:.2f}s | {rate:.1f} tok/s{RESET}')
    eng.close()

if __name__ == '__main__':
    main()
