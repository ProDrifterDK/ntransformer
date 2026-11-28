#!/bin/bash
# y7 profile queue 6 (untimed): v6 binary (v5 + prefetch default on for experts <= 3 MB without MTP; temporary
# Q4X_PREFETCH_EARLY A/B: take the prediction right after begin_layer even while the layer's demand reads run).
while systemctl --user is-active -q y7-q5; do sleep 20; done
P=/home/prodrifterdk/Documentos/projects/ntransformer-q4x-p3w7-y/docs/benchmarks/9070xt-2026-11-28-y7/prof.sh
B=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y7/ntransformer-v6
for r in a b c; do
  bash $P q6$r-def $B
  bash $P q6$r-early $B Q4X_PREFETCH_EARLY=1
  bash $P q6$r-off $B Q4X_PREFETCH=0
  bash $P q6$r-earlyc3 $B Q4X_PREFETCH_EARLY=1 Q4X_PREFETCH_INFLIGHT=3
done
echo Q6_DONE
