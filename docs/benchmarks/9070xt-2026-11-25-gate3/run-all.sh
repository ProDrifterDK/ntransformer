#!/bin/bash
# g5 runbook, run as its own unit (systemd-run --user --unit g5-runbook --collect -p MemoryMax=4G bash run-all.sh).
# It never touches rocm-trial/ABORT (the wrappers exit 3 on it, and the runbook stops). Steps in order:
#   correctness (any time, through the GPU lock, ionice idle):
#     ctest    ctest -R "test_q4x|test_moe|test_quant" on HIP (the merged tree's build-hip)
#     accept   accept.sh (recorded shas, merge checks A1-A12, parity-gpu MTP exactness)
#     mutant   mutant.sh (A3 must catch the merge mutant)
#     det      det's acc.sh on the merged binary: 6 cycles x {IQ2_XS, Q8_0} x {MTP off, depth 3}, a separate process
#              holding 0/300/150/450/75/600 MB of VRAM during each session; warm-up + 2 passes; det's analyze.py
#     kl       kl.sh run gate par (both files, gate budgets; Q8_0 parity mode), then kl.sh score
#     mtpdiv   post.sh mtpdiv (MTP exactness in the default mode, S1/S2/P512 with margins)
#   timed (every session waits for qwen38-engine/CLEAN_BOX, polled every 60 s):
#     lab      lab.sh 0..6 (the x5 / y5 / z5 timed A/Bs, cycle 0 discarded)
#     gate     gate-cycles.sh 0..6 (cycle 0 = warm-up, discarded), equal-RAM pins per session
#     post     post.sh split best
# usage: run-all.sh [step...]      (default: all)
set -u
H=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$H/../../.." && pwd)
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/g5; mkdir -p $O
BIN=$O/ntransformer-g5
DS=/home/prodrifterdk/.hermes/workspaces/fanout/qwen4exp-p3w4-20261125/det/attempts/attempt-0001/outputs/scripts
steps=${*:-"ctest accept mutant det kl mtpdiv lab gate post"}
while [ -f /home/prodrifterdk/.hermes/workspaces/rocm-trial/ABORT ]; do sleep 30; done
echo "$(date '+%F %T') ABORT absent; binary $(sha256sum < $BIN | cut -c1-16); HEAD $(git -C $R rev-parse --short HEAD)"
stop() { [ "$1" = 3 ] && { echo "$(date +%T) ABORT present: stop"; exit 3; }; }
for st in $steps; do
  echo "=== $(date '+%F %T') $st"
  case $st in
    ctest) bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test.sh g5-ctest 890 /usr/bin/ctest \
             --test-dir $R/build-hip -R "test_q4x|test_moe|test_quant" --output-on-failure > $O/ctest.log 2>&1
           rc=$?; cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-g5-ctest.out $O/ctest.out 2>/dev/null
           echo "ctest rc=$rc"; tail -4 $O/ctest.out; stop $rc ;;
    accept) bash $H/accept.sh $BIN > $O/accept.out 2>&1; rc=$?; grep CHECK $O/accept.out; stop $rc ;;
    mutant) bash $H/mutant.sh > $O/mutant.out 2>&1; rc=$?; cat $O/mutant.out; stop $rc ;;
    det)   for c in 0 1 2 3 4 5; do   # one cycle (4 sessions) at a time, each after the RAM guard
             bash $H/memwait.sh 13.5
             LOG=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/det/g5-sessions.jsonl bash $DS/acc.sh $BIN g5acc $c \
               >> $O/det-acc.out 2>&1; rc=$?; stop $rc
           done; tail -4 $O/det-acc.out
           python3 -I $DS/analyze.py /home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/det/g5-sessions.jsonl \
             $O/det-determinism.json g5acc-iq-off- g5acc-iq-on- g5acc-q8-off- g5acc-q8-on- > $O/det-analyze.out 2>&1
           tail -12 $O/det-analyze.out ;;
    kl)    bash $H/kl.sh $BIN run gate par > $O/kl.out 2>&1; rc=$?; cat $O/kl.out; stop $rc
           systemd-run --user --scope -q -p MemoryHigh=6G -p MemoryMax=8G -p MemorySwapMax=0 -- nice -n 10 \
             bash $H/kl.sh $R score $H > $O/kl-score.out 2>&1; grep -E 'set:|rc=' $O/kl-score.out ;;
    mtpdiv) bash $H/post.sh mtpdiv > $O/mtpdiv.out 2>&1; rc=$?; cat $O/mtpdiv.out; stop $rc ;;
    lab)   bash $H/lab.sh 0 1 2 3 4 5 6 > $O/lab.out 2>&1; rc=$?; tail -3 $O/lab.out; stop $rc ;;
    gate)  BIN=$BIN bash $H/gate-cycles.sh 0 1 2 3 4 5 6 > $O/gate.out 2>&1; rc=$?; tail -3 $O/gate.out; stop $rc ;;
    post)  BIN=$BIN bash $H/post.sh split best > $O/post.out 2>&1; rc=$?; cat $O/post.out; stop $rc ;;
    *) echo "unknown step $st" ;;
  esac
done
echo "$(date '+%F %T') done"
