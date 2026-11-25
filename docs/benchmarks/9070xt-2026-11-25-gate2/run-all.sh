#!/bin/bash
# Q12 runbook. It polls rocm-trial/ABORT and never touches it, then runs these steps in order and stops on exit 3:
#   ctest    ctest -R "test_q4x|test_moe|test_quant" on HIP (merged tree's build-hip)
#   accept   accept.sh (recorded shas, merge checks against the lanes' frozen binaries, determinism probes)
#   gate     gate-cycles.sh 0..6 (cycle 0 = warm-up, discarded), interleaved Strata / ours, Q11's order
#   kl       kl.sh run gate par (both files at the gate budgets; Q8_0 parity mode)
#   post     post.sh split best (secondary table, split modes), then od mtpdiv
# usage: run-all.sh [step...]      (default: all; the frozen binary is dumps/q12/ntransformer-gate2)
set -u
H=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$H/../../.." && pwd)
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q12; mkdir -p $O
BIN=$O/ntransformer-gate2
steps=${*:-"ctest accept gate kl post"}
while [ -f /home/prodrifterdk/.hermes/workspaces/rocm-trial/ABORT ]; do sleep 30; done
echo "$(date +%T) ABORT absent; binary $(sha256sum < $BIN | cut -c1-16)"
stop() { [ "$1" = 3 ] && { echo "$(date +%T) ABORT present: stop"; exit 3; }; }
for st in $steps; do
  echo "=== $(date +%T) $st"
  case $st in
    ctest) bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test.sh q12-ctest 890 /usr/bin/ctest \
             --test-dir $R/build-hip -R "test_q4x|test_moe|test_quant" --output-on-failure > $O/ctest.log 2>&1
           rc=$?; cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-q12-ctest.out $O/ctest.out 2>/dev/null
           echo "ctest rc=$rc"; tail -4 $O/ctest.out; stop $rc ;;
    accept) bash $H/accept.sh $BIN | tee $O/accept.out; stop ${PIPESTATUS[0]} ;;
    gate)  BIN=$BIN bash $H/gate-cycles.sh 0 1 2 3 4 5 6 | tee -a $O/gate.out; stop ${PIPESTATUS[0]} ;;
    kl)    bash $H/kl.sh $BIN run gate par | tee -a $O/kl.out; stop ${PIPESTATUS[0]} ;;
    post)  BIN=$BIN bash $H/post.sh split best | tee -a $O/post.out; stop ${PIPESTATUS[0]}
           BIN=$BIN bash $H/post.sh od mtpdiv | tee -a $O/post.out; stop ${PIPESTATUS[0]} ;;
    *) echo "unknown step $st" ;;
  esac
done
echo "$(date +%T) done"
