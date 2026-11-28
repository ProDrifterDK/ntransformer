#!/bin/bash
# g8 (gate 6) timed part, its own unit (started right after the correctness unit g8-corr):
#   systemd-run --user --unit g8-timed --collect -p MemoryMax=14G bash timed.sh
# 1. waits for qwen38-engine/CLEAN_BOX (polled every 60 s) for at most 22 h (then NO_CLEAN_BOX, exit 4: blocked),
#    then for the correctness unit g8-corr to finish;
# 2. drive-probe.sh gate6-start (x6's drive.sh under the GPU lock; this script holds no lock while it runs);
# 3. the lanes' timed A/Bs with their own scripts, unchanged: x7's timed.sh (its probes x7-ab-start / -end, ab.sh
#    cycles 0-6, abscore.py -> dumps/x7/ab) and y7's timed.sh (sha checks, probes y7-start / -end, cycles.sh 0-6,
#    score.py -> dumps/y7/ab);
# 4. gate-cycles.sh 0..6 on dumps/g8/ntransformer-g8 (cycle 0 discarded);
# 5. the extra-cycle rule exactly as gate 5 applied it (DESIGN-v2b section 10: "a cycle where either engine's SSD
#    rate while waiting falls below 60 % of the probe is kept and flagged, and one extra cycle is run"):
#    qwen4exp_bench.py --gate flags cycles as in gates 4 and 5; one extra cycle (7, 8, ...) per flagged cycle among
#    1..6; extra cycles are measured and kept; a flagged extra cycle adds none (bounded);
# 6. post.sh split best (the secondary, non-gating table, as gate 4);
# 7. drive-probe.sh gate6-end;  8. finish.sh (scoring).
# gate.sh re-checks the flag before every session, so a window that closes mid-run pauses the sessions.
set -u
H=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$H/../../.." && pwd)
E=/home/prodrifterdk/.hermes/workspaces/qwen38-engine
G=$E/dumps/g8
FLAG=$E/CLEAN_BOX
WANT=9da8305d545dee603bd3b0998d46aecca41ca7f05e9d36db512b2b7e1a3e73c1
[ "$(sha256sum < $G/ntransformer-g8 | cut -d' ' -f1)" = $WANT ] || { echo "binary sha mismatch"; exit 2; }
t0=$(date +%s)
echo "$(date '+%F %T') waiting for $FLAG (deadline $(date -d @$((t0 + 22 * 3600)) '+%F %T'))"
until [ -f $FLAG ]; do
  [ $(( $(date +%s) - t0 )) -ge $((22 * 3600)) ] && { echo "$(date '+%F %T') no CLEAN_BOX after 22 h" | tee $G/NO_CLEAN_BOX; exit 4; }
  sleep 60
done
echo "$(date '+%F %T') CLEAN_BOX present: $(head -c 300 $FLAG | tr '\n' ' ')"
while systemctl --user is-active -q g8-corr; do sleep 60; done
[ -f $G/STOP ] && { echo STOP; exit 0; }
bash $E/drive-probe.sh gate6-start; echo "$(date '+%F %T') probe start: $(ls -t $E/dumps/drive-gate6-start-*.out | head -1)"
[ -f $G/SKIP_LAB ] || {
  bash $R/docs/benchmarks/9070xt-2026-11-28-x7/timed.sh > $G/lab-x7.out 2>&1; rc=$?
  echo "$(date '+%F %T') x7 timed rc=$rc"; tail -3 $G/lab-x7.out; [ $rc = 3 ] && exit 3
  [ -f $G/STOP ] && { echo STOP; exit 0; }
  bash $R/docs/benchmarks/9070xt-2026-11-28-y7/timed.sh > $G/lab-y7.out 2>&1; rc=$?
  echo "$(date '+%F %T') y7 timed rc=$rc"; tail -3 $G/lab-y7.out; [ $rc = 3 ] && exit 3
}
[ -f $G/STOP ] && { echo STOP; exit 0; }
BIN=$G/ntransformer-g8 bash $H/gate-cycles.sh 0 1 2 3 4 5 6 > $G/gate.out 2>&1; rc=$?
echo "$(date '+%F %T') cycles 0-6 rc=$rc"; tail -2 $G/gate.out
[ $rc = 3 ] && exit 3
python3 -I $R/tools/qwen4exp_bench.py --gate $G/sessions.jsonl --dumps $G --strata-prefix g8 --out $G/gate-pre.json \
  > $G/gate-pre.out 2>&1
nx=$(python3 -I -c "import json,sys; f=json.load(open(sys.argv[1]))['flagged_cycles']; print(len([c for c in f if 1 <= int(c) <= 6]))" $G/gate-pre.json)
echo "$(date '+%F %T') flagged measured cycles: ${nx:-?} ($(python3 -I -c "import json,sys; print(sorted(json.load(open(sys.argv[1]))['flagged_cycles']))" $G/gate-pre.json))"
if [ "${nx:-0}" -gt 0 ]; then
  ex=$(seq 7 $((6 + nx)) | tr '\n' ' ')
  echo "$(date '+%F %T') extra cycles: $ex"
  BIN=$G/ntransformer-g8 bash $H/gate-cycles.sh $ex >> $G/gate.out 2>&1; rc=$?
  echo "$(date '+%F %T') extra cycles rc=$rc"; [ $rc = 3 ] && exit 3
fi
[ -f $G/STOP ] && { echo STOP; exit 0; }
BIN=$G/ntransformer-g8 bash $H/post.sh split best > $G/post.out 2>&1; rc=$?
echo "$(date '+%F %T') post rc=$rc"; tail -3 $G/post.out; [ $rc = 3 ] && exit 3
bash $E/drive-probe.sh gate6-end; echo "$(date '+%F %T') probe end: $(ls -t $E/dumps/drive-gate6-end-*.out | head -1)"
bash $H/finish.sh
echo "$(date '+%F %T') timed done"
