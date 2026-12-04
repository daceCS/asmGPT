# Qwen3.5-0.8B in x86-64 assembly

A chatbot running [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) where all of the model math is
hand-written x86-64 assembly (AVX2 + FMA, multithreaded, raw Linux syscalls, no libc).
Python only handles the tokenizer. Verified against the Hugging Face implementation.

On an Intel i7-7700 (8 threads, shared VM): ~25 tokens/s with int8 weights, ~15 tokens/s with bf16,
vs 3.4 tokens/s for PyTorch fp32 and 0.4 tokens/s for PyTorch bf16 on the same CPU.

## Setup

Needs x86-64 Linux with AVX2 and FMA, GNU `as`/`ld`, and Python 3.12.

```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cd qwen_x86
../.venv/bin/python convert.py        # downloads the model on first run, writes small.bin
../.venv/bin/python convert_q8.py     # writes q8.bin (846 MB int8 weights)
./build.sh                            # assembles qwen_x86
./chat.sh
```

Details, file overview and limits: [`qwen_x86/README.md`](qwen_x86/README.md).
