#!/bin/bash
# q10 GPU queue: correctness, ctest, then the interleaved A/B. Stop: touch $O/STOP (checked before each job).
# Two prefetch builds: v1 issues a prediction as soon as it is read (its reads queue behind the layer's
# demand reads), v2 (the committed code) only once the layer has no demand read in flight.
# Configs: OFF (default), CH (adaptive chunking), P2C (v2 prefetch + chunking), P1C (v1 prefetch + chunking).
# usage: queue.sh <v1 binary dir> <v2 binary dir> [ab-only]
set -u
S=$(dirname "$(readlink -f "$0")")
b1=$1/ntransformer; b2=$2/ntransformer
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q10
WT=/home/prodrifterdk/Documentos/projects/ntransformer-q4x-p3w2-fw
PR=/home/prodrifterdk/.hermes/workspaces/strata-data/prompts
stop() { [ -f $O/STOP ] && { echo "STOP flag"; exit 0; }; }
run() { stop; bash $S/bench1.sh "$@"; [ $? = 3 ] && { echo "ABORT present: stop"; exit 3; }; return 0; }
ab() {   # ab <name> <model> <prompts> <n> <cfg>
  case $5 in
    OFF) run $1 $b2 $2 $3 $4 OFF ;;
    CH)  run $1 $b2 $2 $3 $4 CH ;;
    P2C) run $1 $b2 $2 $3 $4 PFCH ;;
    P1C) run $1 $b1 $2 $3 $4 PFCH ;;
  esac
}
if [ "${3:-}" != ab-only ]; then
  stop; bash $S/correct.sh $b2 v2 || [ $? != 3 ] || exit 3
  stop; echo "ctest start $(date +%T)"
  bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test.sh q10-ctest 900 /usr/bin/ctest --test-dir $WT/build-hip \
      -R "test_q4x|test_moe|test_quant" -V > /dev/null 2>&1; echo "ctest rc=$?"
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-q10-ctest.out $O/ctest-hip.out 2>/dev/null
fi
python3 -c "
import json; a=json.load(open('$PR/prompts.json'))
json.dump([p for p in a if p['name'] in ('S1','S2')], open('$O/q8-prompts.json','w'))"
# IQ2_XS: S1/S2/P512, 128 tokens, 3 cycles, order rotated each cycle
c=0
for order in "OFF P2C CH P1C" "P1C CH P2C OFF" "P2C OFF P1C CH"; do
  c=$((c+1))
  for v in $order; do ab ab-c$c-$v-iq2 iq2 $PR/prompts.json 128 $v; done
done
# Q8_0: S1/S2, 48 tokens, 2 cycles
c=0
for order in "OFF P2C CH" "CH P2C OFF"; do
  c=$((c+1))
  for v in $order; do ab ab-c$c-$v-q8 q8 $O/q8-prompts.json 48 $v; done
done
echo "queue done $(date +%T)"
