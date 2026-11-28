#!/bin/bash
# y7 profile queue 4 (untimed): v4 binary (v3 + Q4X_PREFETCH_K + precision by rank), rank-cut arms.
while systemctl --user is-active -q y7-q3; do sleep 20; done
P=/home/prodrifterdk/Documentos/projects/ntransformer-q4x-p3w7-y/docs/benchmarks/9070xt-2026-11-28-y7/prof.sh
B=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y7/ntransformer-v4
for r in a b; do
  bash $P q4$r-k10 $B Q4X_PREFETCH=1
  bash $P q4$r-k5 $B Q4X_PREFETCH=1 Q4X_PREFETCH_K=5
  bash $P q4$r-def $B
  bash $P q4$r-k3 $B Q4X_PREFETCH=1 Q4X_PREFETCH_K=3
  bash $P q4$r-k5c0 $B Q4X_PREFETCH=1 Q4X_PREFETCH_K=5 Q4X_PREFETCH_INFLIGHT=0
done
echo Q4_DONE
