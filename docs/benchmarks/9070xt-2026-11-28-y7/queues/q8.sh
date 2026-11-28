#!/bin/bash
# y7 profile queue 8 (untimed, ionice idle): v8 (final candidate: prefetch + cap 2 + promotion + transient drop +
# adaptive decode chunks by default for experts <= 3 MB without MTP; x7's 32 readers) against the gated binary g7
# (d46fb77) and v8 with the old read defaults (Q4X_PREFETCH=0 Q4X_READ_CHUNK_KB=-1). Then MTP depth 3 and Q8_0 S1/S2
# pairs (v8 vs g7) for the "not lower" rows.
while systemctl --user is-active -q y7-q7; do sleep 20; done
P=/home/prodrifterdk/Documentos/projects/ntransformer-q4x-p3w7-y/docs/benchmarks/9070xt-2026-11-28-y7/prof.sh
Y=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y7/ntransformer-v8
G=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/g7/ntransformer-g7
HEAD=/home/prodrifterdk/.hermes/workspaces/strata-data/mtp/mtp-q2_0.gguf
Q8=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
for r in a b c; do
  bash $P q8$r-y $Y
  bash $P q8$r-g $G
  bash $P q8$r-yold $Y Q4X_PREFETCH=0 Q4X_READ_CHUNK_KB=-1
done
for r in a b; do
  bash $P q8$r-ymtp $Y Q4X_MTP_HEAD=$HEAD Q4X_MTP_DEPTH=3
  bash $P q8$r-gmtp $G Q4X_MTP_HEAD=$HEAD Q4X_MTP_DEPTH=3
done
for r in a b; do
  MODEL=$Q8 DEVMAX=14.20 RAMGB=8.81 PROMPTS=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y7/s1s2.json bash $P q8$r-yq8 $Y
  MODEL=$Q8 DEVMAX=14.20 RAMGB=8.81 PROMPTS=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y7/s1s2.json bash $P q8$r-gq8 $G
done
echo Q8_DONE
