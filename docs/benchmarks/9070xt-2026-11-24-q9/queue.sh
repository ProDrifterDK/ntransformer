#!/bin/bash
# q9 GPU queue, in acceptance order. Stop: touch $O/STOP (checked before each job).
# usage: queue.sh <frozen binary dir>
set -u
S=$(dirname "$(readlink -f "$0")")
BD=$1; bin=$BD/ntransformer
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q9
WT=/home/prodrifterdk/Documentos/projects/ntransformer-q4x-p3w2-fw
PR=/home/prodrifterdk/.hermes/workspaces/strata-data/prompts
stop() { [ -f $O/STOP ] && { echo "STOP flag"; exit 0; }; }
stop; bash $S/correct.sh $bin v1 q8-gpu-act iq2-gpu-act || [ $? != 3 ] || exit 3
stop; echo "ctest start $(date +%T)"
bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test.sh q9-ctest 900 /usr/bin/ctest --test-dir $WT/build-hip \
    -R "test_q4x|test_moe|test_quant" -V > /dev/null 2>&1; echo "ctest rc=$?"
cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-q9-ctest.out $O/ctest-hip.out 2>/dev/null
# training session on prompts that are not the gate's: the chat prompt and our 76-token chat, 2 passes
stop; python3 -c "
import json; a=json.load(open('$PR/chat.json')); b=json.load(open('$PR/p1_ours.json'))
json.dump((a if isinstance(a,list) else [a])+(b if isinstance(b,list) else [b]), open('$O/train-prompts.json','w'))"
REPS=2 bash $S/bench1.sh train $bin $O/train-prompts.json T || exit $?
cp $O/train.out.strp $O/learned-train.strp
export PROFILE_L=$O/learned-train.strp
for c in 1 2; do
  if [ $c = 1 ]; then order="S A L"; else order="L A S"; fi
  for v in $order; do
    stop; bash $S/bench1.sh ab-c$c-$v $bin $PR/prompts.json $v
    [ $? = 3 ] && { echo "ABORT present: stop"; exit 3; }
  done
done
echo "queue done $(date +%T)"
