#!/bin/sh
set -e
cd "$(dirname "$0")"
as -o qwen.o qwen.s && ld -o qwen_x86 qwen.o && echo built qwen_x86
