#!/bin/bash
# y7 profile queue 9 (untimed): v8, tier policy knobs (timing only in the exact gpu-split default) for P512 decode.
while systemctl --user is-active -q y7-q8; do sleep 20; done
P=/home/prodrifterdk/Documentos/projects/ntransformer-q4x-p3w7-y/docs/benchmarks/9070xt-2026-11-28-y7/prof.sh
Y=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y7/ntransformer-v8
for r in a b; do
  bash $P q9$r-y $Y
  bash $P q9$r-sw8 $Y Q4X_SWAP_EVERY=8
  bash $P q9$r-swm192 $Y Q4X_SWAP_MAX=192
  bash $P q9$r-vp50 $Y Q4X_VRAM_PROT=50
  bash $P q9$r-vp90 $Y Q4X_VRAM_PROT=90
  bash $P q9$r-rp25 $Y Q4X_RAM_PROT=25
  bash $P q9$r-rp75 $Y Q4X_RAM_PROT=75
done
echo Q9_DONE
