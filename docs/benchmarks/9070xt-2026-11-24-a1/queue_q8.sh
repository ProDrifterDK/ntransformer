#!/bin/bash
# a1 Q8_0 queue: bench1.sh's budgets and settings on the Unsloth Q8_0 file (no expert profile: Strata's
# is for the ISTA file), q10's q8 prompts (S1, S2), 48 tokens, 2 cycles of EXACT / TAIL / PRIOR with the
# order reversed (HCQ8 is a no-op on this file: its sha equals exact, correct.sh), then the forced-token
# KL of TAIL and PRIOR on S1 (prompt + exact's 48 tokens).
# usage: queue_q8.sh <binary>
set -u
S=$(dirname "$(readlink -f "$0")")
bin=$1
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/a1; mkdir -p $O
H=/media/prodrifterdk/hdd4tb/Resyst/hermes-cold/qwen38-dumps/a1; mkdir -p $H
P=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q10/q8-prompts.json
M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
B="Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.45 Q4X_RAM_GB=10 Q4X_MISS_SPLIT=gpu Q4X_PROFILE=none Q4X_PROFILE_OUT=none"
cfg() { case $1 in EXACT) echo "" ;; TAIL) echo "Q4X_ROUTE_TAIL_SKIP=7" ;; PRIOR) echo "Q4X_ROUTE_PRIOR=1.5" ;; esac; }
c=0
for order in "EXACT TAIL PRIOR" "PRIOR TAIL EXACT"; do
  c=$((c+1))
  for m in $order; do
    [ -f $O/STOP ] && { echo "STOP flag"; exit 0; }
    name=q8-c$c-$m
    echo "$name loadavg $(cut -d' ' -f1-3 /proc/loadavg) start $(date +%T)"
    STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh a1-$name 1800 \
        /usr/bin/env $B $(cfg $m) $bin -m $M --bench $P --bench-reps 1 --bench-json $O/$name.json -n 48 -c 4096 -t 0 -v \
        > /dev/null 2>&1
    rc=$?
    echo "$name rc=$rc end $(date +%T) loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
    cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-a1-$name.err $O/$name.err 2>/dev/null
    [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
  done
done
ids=$(python3 -I -c "
import json, sys
p = json.load(open(sys.argv[1]))[0]
r = next(r for r in json.load(open(sys.argv[2]))['runs'] if not r['warmup'] and r['prompt'] == p['name'])
print(','.join(map(str, p['ids'] + r['gen_ids'])))" $P $O/q8-c1-EXACT.json)
for m in EXACT TAIL PRIOR; do
  n=kl-q8-$m-S1
  STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh a1-$n 900 \
      /usr/bin/ionice -c 3 /usr/bin/env $B $(cfg $m) $bin -m $M --token-ids "$ids" -n 1 -c 4096 -t 0 -v --dump-logits $H/$n.f32
  rc=$?
  echo "rc=$rc $n end $(date +%T)"
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-a1-$n.err $O/$n.err 2>/dev/null
  [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
done
PY=/home/prodrifterdk/.hermes/venvs/gguf-convert/bin/python
for m in TAIL PRIOR; do echo "KL q8 $m S1 $($PY -I $S/kl.py $H/kl-q8-EXACT-S1.f32 $H/kl-q8-$m-S1.f32 248320 8 --json)"; done
echo "queue_q8 done $(date +%T)"
