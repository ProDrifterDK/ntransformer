#!/bin/bash
# y7 profile queue 5 (untimed): v5 binary (v4 + decode prefetch queued in rank order; x7's 32 readers merged), arms.
while systemctl --user is-active -q y7-q4; do sleep 20; done
P=/home/prodrifterdk/Documentos/projects/ntransformer-q4x-p3w7-y/docs/benchmarks/9070xt-2026-11-28-y7/prof.sh
B=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y7/ntransformer-v5
for r in a b; do
  bash $P q5$r-k10 $B Q4X_PREFETCH=1
  bash $P q5$r-def $B
  bash $P q5$r-k6 $B Q4X_PREFETCH=1 Q4X_PREFETCH_K=6
  bash $P q5$r-k10c3 $B Q4X_PREFETCH=1 Q4X_PREFETCH_INFLIGHT=3
  bash $P q5$r-k10ch $B Q4X_PREFETCH=1 Q4X_READ_CHUNK_KB=0
done
echo Q5_DONE
