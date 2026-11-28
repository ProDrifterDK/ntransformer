#!/bin/bash
# y7 profile queue 10 (untimed): v9 (drop_predicted deferred to the router spin) vs v8, interleaved.
while systemctl --user is-active -q y7-q9; do sleep 20; done
P=/home/prodrifterdk/Documentos/projects/ntransformer-q4x-p3w7-y/docs/benchmarks/9070xt-2026-11-28-y7/prof.sh
D=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y7
for r in a b c; do
  bash $P q10$r-v9 $D/ntransformer-v9
  bash $P q10$r-v8 $D/ntransformer-v8
done
echo Q10_DONE
