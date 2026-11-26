#!/bin/bash
# g6 runbook (g5's run-all.sh with the wave-6 lanes' checks), run as its own unit:
#   systemd-run --user --unit g6-runbook --collect -p MemoryMax=4G bash run-all.sh [step...]
# It never touches rocm-trial/ABORT (the wrappers exit 3 on it, and the runbook stops). Steps in order:
#   correctness (any time, through the GPU lock, ionice idle):
#     ctest    ctest -R "test_q4x|test_moe|test_quant" on HIP (the merged tree's build-hip)
#     accept   accept.sh (g5's A1-A12 with its recorded shas, plus A13-A15: the hc_mix merge, x6's diagnostics,
#              rank windows and Q4X_PREFILL_CANCEL)
#     y6       y6's HC_Q8 checks on the merged binary (scripts/hc.sh: bench distinct ids, KL set batched + token
#              path, scored by kl-hc.sh against the CPU oracle and Vulkan; json: strict load of the Q8_0 S1 bench),
#              json_fuzz.sh on the merged source
#     serve    s6's serve E2E on the merged binary (serve-e2e.sh: recover F1-F8, static, chat, cache) and fnvcmp.py
#              against s6's run-v1 bytes
#     det      det's acc.sh on the merged binary: 6 cycles x {IQ2_XS, Q8_0} x {MTP off, depth 3}, a separate process
#              holding 0/300/150/450/75/600 MB of VRAM during each session; warm-up + 2 passes; det's analyze.py
#     kl       kl.sh run gate par (both files, gate budgets; Q8_0 parity mode), then kl.sh score
#     mtpdiv   post.sh mtpdiv (MTP exactness in the default mode, S1/S2/P512 with margins)
#   timed (every session waits for qwen38-engine/CLEAN_BOX, polled every 60 s, and for Bonsai asleep):
#     lab      lab.sh 0..6 (the x6 / y6 timed A/Bs, cycle 0 discarded)
#     gate     gate-cycles.sh 0..6 (cycle 0 = warm-up, discarded), equal-RAM pins per session
#     post     post.sh split best
# The merge mutants (mutant.sh) run separately: they need their own builds.
# usage: run-all.sh [step...]      (default: all)
set -u
H=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$H/../../.." && pwd)
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/g6; mkdir -p $O
BIN=$O/ntransformer-g6
DS=/home/prodrifterdk/.hermes/workspaces/fanout/qwen4exp-p3w4-20261125/det/attempts/attempt-0001/outputs/scripts
Y=$H/../9070xt-2026-11-26-y6
steps=${*:-"ctest accept y6 serve det kl mtpdiv lab gate post"}
while [ -f /home/prodrifterdk/.hermes/workspaces/rocm-trial/ABORT ]; do sleep 30; done
echo "$(date '+%F %T') ABORT absent; binary $(sha256sum < $BIN | cut -c1-16); HEAD $(git -C $R rev-parse --short HEAD)"
stop() { [ "$1" = 3 ] && { echo "$(date +%T) ABORT present: stop"; exit 3; }; }
for st in $steps; do
  echo "=== $(date '+%F %T') $st"
  case $st in
    ctest) bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test.sh g6-ctest 890 /usr/bin/ctest \
             --test-dir $R/build-hip -R "test_q4x|test_moe|test_quant" --output-on-failure > $O/ctest.log 2>&1
           rc=$?; cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-g6-ctest.out $O/ctest.out 2>/dev/null
           echo "ctest rc=$rc"; tail -4 $O/ctest.out; stop $rc ;;
    accept) bash $H/accept.sh $BIN > $O/accept.out 2>&1; rc=$?; grep CHECK $O/accept.out; stop $rc ;;
    y6)    export HC_O=$O/hc
           { bash $Y/scripts/hc.sh bench $BIN g6
             bash $Y/scripts/hc.sh kl $BIN g6b Q4X_HC_Q8=1
             bash $Y/scripts/hc.sh kl $BIN g6t Q4X_HC_Q8=1 Q4X_PREFILL=0
             systemd-run --user --scope -q -p MemoryHigh=6G -p MemoryMax=8G -p MemorySwapMax=0 -- nice -n 10 \
               bash $Y/kl-hc.sh g6b g6t $O/hc/kl
             bash $Y/scripts/hc.sh json $BIN g6
             bash $Y/json_fuzz.sh $R/src/model/qwen4exp/q4x_run_cli.cpp | tail -3; } > $O/y6.out 2>&1
           rc=$?; grep -E 'distinct ids|kl rc|batched|token|vulkan|exact|strict|fail' $O/y6.out | head -40; stop $rc ;;
    serve) bash $H/serve-e2e.sh v1 $BIN > $O/serve.out 2>&1; rc=$?; cat $O/serve-v1/driver.log; tail -1 $O/serve-v1/fnvcmp.out
           stop $rc ;;
    det)   for c in 0 1 2 3 4 5; do   # one cycle (4 sessions) at a time, each after the RAM guard
             bash $H/memwait.sh 13.5
             LOG=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/det/g6-sessions.jsonl bash $DS/acc.sh $BIN g6acc $c \
               >> $O/det-acc.out 2>&1; rc=$?; stop $rc
           done; tail -4 $O/det-acc.out
           python3 -I $DS/analyze.py /home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/det/g6-sessions.jsonl \
             $O/det-determinism.json g6acc-iq-off- g6acc-iq-on- g6acc-q8-off- g6acc-q8-on- > $O/det-analyze.out 2>&1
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
