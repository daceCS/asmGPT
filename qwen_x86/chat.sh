#!/bin/sh
# Start the Qwen3.5-0.8B chat on the x86-64 assembly engine. Extra args go to chat.py (--bf16, --threads N).
cd "$(dirname "$0")" && exec ../.venv/bin/python chat.py "$@"
