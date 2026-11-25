#!/bin/bash
# Q12 runbook, second part (replaces run-all.sh after its accept step, at main's request to cover each wave-4
# lane's own acceptance on the merged binary before the gate):
#   mutant   mutant.sh (merge check A3 must catch the Q8_0 routed-input rounding mutant)
#   det      det's acc.sh on the merged binary: 6 cycles x {IQ2_XS, Q8_0} x {MTP off, depth 3}, a separate
#            process holding 0/300/150/450/75/600 MB of VRAM during each session (released after it), warm-up +
#            2 passes = 3 repeated requests per prompt in one process; det's analyze.py (sessions, repeats, cap)
#   gate     gate-cycles.sh 0..6;  kl  kl.sh run gate par;  post  post.sh split best mtpdiv (od: covered by det's
#            Q8_0 MTP-on sessions)
# usage: run2.sh <pid to wait for> [step...]
set -u
H=$(cd "$(dirname "$0")" && pwd)
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q12
BIN=$O/ntransformer-gate2
DS=/home/prodrifterdk/.hermes/workspaces/fanout/qwen4exp-p3w4-20261125/det/attempts/attempt-0001/outputs/scripts
w=$1; shift
while kill -0 $w 2>/dev/null; do sleep 10; done
steps=${*:-"mutant det gate kl post"}
stop() { [ "$1" = 3 ] && { echo "$(date +%T) ABORT present: stop"; exit 3; }; }
for st in $steps; do
  echo "=== $(date +%T) $st"
  case $st in
    mutant) bash $H/mutant.sh | tee $O/mutant.out; stop ${PIPESTATUS[0]} ;;
    det)    LOG=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/det/q12-sessions.jsonl bash $DS/acc.sh $BIN q12acc \
              | tee $O/det-acc.out; stop ${PIPESTATUS[0]}
            python3 -I $DS/analyze.py /home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/det/q12-sessions.jsonl \
              $O/det-determinism.json q12acc-iq-off- q12acc-iq-on- q12acc-q8-off- q12acc-q8-on- | tee $O/det-analyze.out ;;
    gate)   BIN=$BIN bash $H/gate-cycles.sh 0 1 2 3 4 5 6 | tee -a $O/gate.out; stop ${PIPESTATUS[0]} ;;
    kl)     bash $H/kl.sh $BIN run gate par | tee -a $O/kl.out; stop ${PIPESTATUS[0]} ;;
    post)   BIN=$BIN bash $H/post.sh split best mtpdiv | tee -a $O/post.out; stop ${PIPESTATUS[0]} ;;
    *) echo "unknown step $st" ;;
  esac
done
echo "$(date +%T) done"
