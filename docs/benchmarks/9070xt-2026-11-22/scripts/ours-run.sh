#!/bin/bash
# T2.3 ntransformer qwen4exp decode run (through gpu-test.sh).
# usage: ours-run.sh <tag> <n_gen> [ENV=VAL ...]
# Normal I/O priority (bandwidth measurement). Writes $B/runs/<tag>.steps.tsv (Q4X_STEP_LOG).
B=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/bench-t23
WT=/home/prodrifterdk/Documentos/projects/ntransformer-q4x
M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
tag=$1; n=$2; shift 2
mkdir -p $B/runs
ids=$(tr -d '[] \n' < $B/p1.ids)
exec /usr/bin/env Q4X_IGNORE_EOS=1 Q4X_STEP_LOG=$B/runs/$tag.steps.tsv "$@" \
    $WT/build-hip/ntransformer -m $M --token-ids "$ids" -n $n -t 0 -v -c 4096
