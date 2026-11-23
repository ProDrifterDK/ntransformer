#!/bin/bash
# T2.3 llama.cpp Vulkan baseline run (through gpu-test.sh).
# usage: llama-run.sh <ncmoe> <n_predict> [extra llama-cli args...]
M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
L=/home/prodrifterdk/.hermes/vendor/llama-inkling2-opt-vulkan
B=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/bench-t23
ncmoe=$1; n=$2; shift 2
exec $L/llama-cli -m $M -dev Vulkan0 -ngl 99 -ncmoe $ncmoe -fa 1 -st -f $B/p1.txt -n $n --temp 0 --ignore-eos \
    -c 4096 --simple-io -t 6 -s 1 -lv 3 "$@"
