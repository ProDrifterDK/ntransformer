#!/bin/bash
# y7 profile queue 2 (untimed): v1 binary (reader prefetch cap), prefetch cap arms.
P=/home/prodrifterdk/Documentos/projects/ntransformer-q4x-p3w7-y/docs/benchmarks/9070xt-2026-11-28-y7/prof.sh
B=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y7/ntransformer-v1
for r in a b; do
  bash $P q2$r-c0 $B Q4X_PREFETCH=1 Q4X_PREFETCH_INFLIGHT=0
  bash $P q2$r-c1 $B Q4X_PREFETCH=1 Q4X_PREFETCH_INFLIGHT=1
  bash $P q2$r-c2 $B Q4X_PREFETCH=1 Q4X_PREFETCH_INFLIGHT=2
  bash $P q2$r-c3 $B Q4X_PREFETCH=1 Q4X_PREFETCH_INFLIGHT=3
  bash $P q2$r-c2ch $B Q4X_PREFETCH=1 Q4X_PREFETCH_INFLIGHT=2 Q4X_READ_CHUNK_KB=0
  bash $P q2$r-def $B
done
echo Q2_DONE
