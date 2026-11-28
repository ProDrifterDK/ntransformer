#!/bin/bash
# y7 profile queue 3 (untimed): v3 binary (cap + promotion of queued prefetches, merged and single), interleaved arms.
while systemctl --user is-active -q y7-q2; do sleep 20; done
P=/home/prodrifterdk/Documentos/projects/ntransformer-q4x-p3w7-y/docs/benchmarks/9070xt-2026-11-28-y7/prof.sh
B=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y7/ntransformer-v3
for r in a b; do
  bash $P q3$r-c1 $B Q4X_PREFETCH=1 Q4X_PREFETCH_INFLIGHT=1
  bash $P q3$r-def $B
  bash $P q3$r-c2 $B Q4X_PREFETCH=1 Q4X_PREFETCH_INFLIGHT=2
  bash $P q3$r-c0 $B Q4X_PREFETCH=1 Q4X_PREFETCH_INFLIGHT=0
  bash $P q3$r-c1ch $B Q4X_PREFETCH=1 Q4X_PREFETCH_INFLIGHT=1 Q4X_READ_CHUNK_KB=0
done
echo Q3_DONE
