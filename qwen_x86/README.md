# Qwen3.5-0.8B in x86-64 assembly

A chatbot running Qwen3.5-0.8B (the same model as `../server.py`). Every model computation runs in
hand-written x86-64 assembly (`qwen.s`: AVX2 + FMA + F16C, raw Linux syscalls, no libc, multithreaded).
Python only turns text into token ids and back (`chat.py`, using the Hugging Face tokenizer).

## Chat

```
./chat.sh              # int8 weights, 4 threads (fastest)
./chat.sh --bf16       # exact bf16 weights, slower
./chat.sh --threads 6
```
`--threads` is for generating (one token at a time, bound by memory bandwidth: more than 4 only
contend here). Prompts run on all CPUs (`Engine(batch_threads=...)`, default `os.cpu_count()`).

## Speed

Same machine (i7-7700 VM, 4 threads), same model, int8 weights with one scale per 32, against llama.cpp
(`1579b02`, Q8_0, `llama-bench -t 4`):

| | this engine | llama.cpp |
|---|---|---|
| prompt, 24 / 128 / 512 tokens | ~260 / ~235 / ~220 tok/s | 177 / 192 / 168 tok/s |
| generation | ~31 tok/s | ~28 tok/s |

The VM is noisy (±10% between runs). How:
- Prompts go through the model 32 tokens at a time: each weight matrix is read once per batch and each
  row pair is decoded to floats once, then used for all tokens (`mv_q8n`); attention runs over every
  (token, head) pair on the thread pool.
- Generation is bound by memory bandwidth (the matrices stream at ~25 GB/s; this machine reads at most
  ~28 GB/s), so it is about reading fewer bytes and wasting no cycles per byte:
  - fp16 block scales (6% fewer bytes than fp32, same weights);
  - integer dot products: the input vector is quantised to int16 per call (relative error ~1.5e-5, far
    below the int8 weight error) and multiplied with `vpmaddwd`, instead of converting every weight to float;
  - the output layer (248,320 x 1024, a third of all bytes) is scanned with a 4-bit copy; the best 128
    are rescored exactly with int8, so sampling sees exact int8 logits. On 2,509 test positions the 4-bit
    top 64 always held the int8 top 20;
  - the gated delta rule reads and writes its 18 MB of state once per token instead of twice (the previous
    token's update is applied while the state streams through), and its 16 heads run on the thread pool.
- The thread pool hands out work with a cmpxchg on (job, next item), and a job ends when its items are
  done, not when every thread has checked in, so a vCPU the host has paused does not stall everyone.

Quality: perplexity on GPL-3 text (1,022 predictions) is 3.709 with this engine's int8 weights, against
3.686 for bf16 in Hugging Face. 4-bit weights for the whole model were measured at +59% perplexity on
this 0.8B model, so they are only used to pick output-layer candidates.
In the chat: `/reset` starts a new conversation, `/exit` or Ctrl-D quits.

## Live web view

```
../.venv/bin/python viz_server.py            # http://100.114.238.117:8002  (args: [host] [port])
```
Chat in the browser while watching every token: the top-20 candidates with their true probabilities and
the top-p cut, a cycle-counter (rdtsc) timing of 12 sections measured inside the assembly, and the
hidden-state size after each layer. The Model tab breaks down parameters per layer and tensor; the
Assembly tab shows `qwen.s` with notes, and timing rows / layers jump to the code that ran them.
One shared conversation, one reply at a time.

## Files

| File | What it is |
|---|---|
| `qwen.s` | The inference engine (all of the model math). `./build.sh` assembles `qwen_x86`. |
| `convert.py` | Writes `small.bin`: pointer table into the Hugging Face safetensors file plus small fp32 tensors. The bf16 matrices are used in place, not copied. |
| `convert_q8.py` | Writes `q8.bin` (958 MB: int8 + one fp16 scale per 32 weights, plus a 4-bit copy of the output layer) and `small_q8.bin`. `convert_q8.py /dev/shm/q8.bin` writes to RAM when the disk is short. |
| `engine.py` | Python client for the engine's stdin/stdout token protocol. |
| `chat.py`, `chat.sh` | The terminal chat. |
| `check.py` | Compares the engine with the Hugging Face model in fp32: hidden states per layer, logits, greedy text. `--bf16` checks the exact path. |
| `viz_server.py`, `viz.html` | The live web view (stdlib HTTP server + one page, no build step). |
| `bench.py` | Prefill / decode speed for given thread counts. |

## Rebuilding from scratch

```
../.venv/bin/python convert.py
../.venv/bin/python convert_q8.py
./build.sh
../.venv/bin/python check.py 1 4 24        # optional correctness check
```

## Limits

- x86-64 Linux with AVX2 and FMA only.
- Context is 4096 tokens (`CTX` in `qwen.s` and `chat.py`); when full, the chat restarts the conversation.
- Thinking mode is off (`<think></think>` is pre-filled, as with `enable_thinking=False`).
