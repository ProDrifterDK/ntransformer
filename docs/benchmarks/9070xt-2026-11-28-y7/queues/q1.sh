#!/bin/bash
# y7 profile queue 1 (untimed): base binary, default / prefetch / adaptive chunks / both.
P=/home/prodrifterdk/Documentos/projects/ntransformer-q4x-p3w7-y/docs/benchmarks/9070xt-2026-11-28-y7/prof.sh
B=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y7/ntransformer-base
bash $P p-def $B
bash $P p-pf $B Q4X_PREFETCH=1
bash $P p-ch $B Q4X_READ_CHUNK_KB=0
bash $P p-pfch $B Q4X_PREFETCH=1 Q4X_READ_CHUNK_KB=0
echo Q1_DONE
