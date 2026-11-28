#!/bin/bash
# y7 profile queue 11 (untimed): v8 with the adaptive chunk floor 64 KiB (scratch build, not committed) vs v8 (128 KiB).
P=/home/prodrifterdk/Documentos/projects/ntransformer-q4x-p3w7-y/docs/benchmarks/9070xt-2026-11-28-y7/prof.sh
D=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y7
for r in a b c; do
  bash $P q11$r-c64 $D/ntransformer-v8c64
  bash $P q11$r-v8 $D/ntransformer-v8
done
echo Q11_DONE
