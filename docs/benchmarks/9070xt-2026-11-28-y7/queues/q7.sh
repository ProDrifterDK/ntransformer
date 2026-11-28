#!/bin/bash
# y7 profile queue 7 (untimed): v7 binary = prefetch default on (experts <= 3 MB, no MTP), cap 2, promotion,
# rank order, transient prediction with drop_predicted at the readback; x7's 32 readers merged.
# Temporary A/B knob Q4X_PREFETCH_EARLY=1: take the prediction right after begin_layer.
while systemctl --user is-active -q y7-q4; do sleep 20; done
P=/home/prodrifterdk/Documentos/projects/ntransformer-q4x-p3w7-y/docs/benchmarks/9070xt-2026-11-28-y7/prof.sh
B=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y7/ntransformer-v7
for r in a b c; do
  bash $P q7$r-def $B
  bash $P q7$r-off $B Q4X_PREFETCH=0
  bash $P q7$r-early $B Q4X_PREFETCH_EARLY=1
  bash $P q7$r-c3 $B Q4X_PREFETCH_INFLIGHT=3
  bash $P q7$r-ch $B Q4X_READ_CHUNK_KB=0
done
echo Q7_DONE
