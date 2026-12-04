# Qwen3.5-0.8B in x86-64 assembly

A chatbot running Qwen3.5-0.8B (the same model as `../server.py`). Every model computation runs in
hand-written x86-64 assembly (`qwen.s`: AVX2 + FMA, raw Linux syscalls, no libc, multithreaded).
Python only turns text into token ids and back (`chat.py`, using the Hugging Face tokenizer).

## Chat

```
./chat.sh              # int8 weights, 4 threads (fastest)
./chat.sh --bf16       # exact bf16 weights, slower
./chat.sh --threads 6
```
In the chat: `/reset` starts a new conversation, `/exit` or Ctrl-D quits.

## Files

| File | What it is |
|---|---|
| `qwen.s` | The inference engine (all of the model math). `./build.sh` assembles `qwen_x86`. |
| `convert.py` | Writes `small.bin`: pointer table into the Hugging Face safetensors file plus small fp32 tensors. The bf16 matrices are used in place, not copied. |
| `convert_q8.py` | Writes `q8.bin` (846 MB, int8 + one scale per 32 weights) and `small_q8.bin`. |
| `engine.py` | Python client for the engine's stdin/stdout token protocol. |
| `chat.py`, `chat.sh` | The terminal chat. |
| `check.py` | Compares the engine with the Hugging Face model in fp32: hidden states per layer, logits, greedy text. `--bf16` checks the exact path. |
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
- Prompt tokens are processed one at a time (no batched prefill), so very long prompts are slow to start.
- Thinking mode is off (`<think></think>` is pre-filled, as with `enable_thinking=False`).
