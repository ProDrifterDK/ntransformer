#!/bin/bash
# z5 KL harness (Q12 kl.sh's run part, Q8_0 only): one variant = one binary + env, through the KL set prompts.
# usage: klrun.sh <tag> <binary> "<prompts>" [ENV=VAL ...]
# Logits -> $E/<tag>-<prompt>.logits.f32; scored later by klscore.sh. Correctness run: ionice idle.
set -u
tag=$1; bin=$2; prompts=$3; shift 3
E=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/z5/kl; mkdir -p $E
R=/home/prodrifterdk/Documentos/projects/ntransformer-q4x-p3w5-z
PROF=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin
M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
[ -n "${KLMODEL:-}" ] && M=$KLMODEL
for p in $prompts; do
  while [ -e /home/prodrifterdk/.hermes/workspaces/rocm-trial/ABORT ]; do sleep 60; done
  n=$tag-$p
  ids=$(python3 -I -c "import json,sys;print(','.join(map(str,[q for q in json.load(open(sys.argv[1]))['prompts'] if q['name']==sys.argv[2]][0]['ids'])))" $R/docs/benchmarks/parity/2026-11-24-q5/kl-set.json $p)
  STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh z5-$n 1500 \
    /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.34 Q4X_RAM_GB=9.87 \
    Q4X_PROFILE=$PROF Q4X_PROFILE_OUT=none "$@" $bin -m $M --token-ids "$ids" -n 0 -c 4096 -t 0 -v \
    --dump-logits $E/$n.logits.f32 > /dev/null 2>&1
  rc=$?
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-z5-$n.err $E/$n.err 2>/dev/null
  echo "$n rc=$rc sha $(sha256sum < $E/$n.logits.f32 | cut -c1-16) $(date +%T)"
  [ $rc = 3 ] && exit 3
done
exit 0
