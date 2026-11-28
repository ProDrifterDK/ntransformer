#!/bin/bash
# g7 timed part (g6's timed.sh with a 20 h deadline, the drive probes and the extra-cycle rule), its own unit:
#   systemd-run --user --unit g7-timed --collect -p MemoryMax=14G bash timed.sh
# 1. waits for qwen38-engine/CLEAN_BOX (polled every 60 s) for at most 20 h (then NO_CLEAN_BOX, exit 4: blocked),
#    and for the correctness unit g7-corr to finish;
# 2. drive-probe.sh gate5-start (x6's drive.sh under the GPU lock; this script holds no lock while it runs);
# 3. gate-cycles.sh 0..6 (cycle 0 discarded);
# 4. the extra-cycle rule (DESIGN-v2b section 10: "a cycle where either engine's SSD rate while waiting falls
#    below 60 % of the probe is kept and flagged, and one extra cycle is run"): qwen4exp_bench.py --gate flags
#    cycles exactly as in gate 4; for each flagged cycle among 1..6 one extra cycle (7, 8, ...) runs. Extra cycles
#    are measured and kept; a flagged extra cycle does not add another (the rule is applied once, bounded);
# 5. drive-probe.sh gate5-end;  6. finish.sh (scoring).
# gate.sh re-checks the flag before every session, so a window that closes mid-run pauses the sessions.
set -u
H=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$H/../../.." && pwd)
E=/home/prodrifterdk/.hermes/workspaces/qwen38-engine
G=$E/dumps/g7
FLAG=$E/CLEAN_BOX
WANT=2e21ae50c1e9497384a9e715aaf7561662b10e08a1814a2bc7de35847309099f
[ "$(sha256sum < $G/ntransformer-g7 | cut -d' ' -f1)" = $WANT ] || { echo "binary sha mismatch"; exit 2; }
t0=$(date +%s)
echo "$(date '+%F %T') waiting for $FLAG (deadline $(date -d @$((t0 + 20 * 3600)) '+%F %T'))"
until [ -f $FLAG ]; do
  [ $(( $(date +%s) - t0 )) -ge $((20 * 3600)) ] && { echo "$(date '+%F %T') no CLEAN_BOX after 20 h" | tee $G/NO_CLEAN_BOX; exit 4; }
  sleep 60
done
echo "$(date '+%F %T') CLEAN_BOX present: $(head -c 300 $FLAG | tr '\n' ' ')"
while systemctl --user is-active -q g7-corr; do sleep 60; done
[ -f $G/STOP ] && { echo STOP; exit 0; }
bash $E/drive-probe.sh gate5-start; echo "$(date '+%F %T') probe start: $(ls -t $E/dumps/drive-gate5-start-*.out | head -1)"
BIN=$G/ntransformer-g7 bash $H/gate-cycles.sh 0 1 2 3 4 5 6 > $G/gate.out 2>&1; rc=$?
echo "$(date '+%F %T') cycles 0-6 rc=$rc"; tail -2 $G/gate.out
[ $rc = 3 ] && exit 3
python3 -I $R/tools/qwen4exp_bench.py --gate $G/sessions.jsonl --dumps $G --strata-prefix g7 --out $G/gate-pre.json \
  > $G/gate-pre.out 2>&1
nx=$(python3 -I -c "import json,sys; f=json.load(open(sys.argv[1]))['flagged_cycles']; print(len([c for c in f if 1 <= int(c) <= 6]))" $G/gate-pre.json)
echo "$(date '+%F %T') flagged measured cycles: ${nx:-?} ($(python3 -I -c "import json,sys; print(sorted(json.load(open(sys.argv[1]))['flagged_cycles']))" $G/gate-pre.json))"
if [ "${nx:-0}" -gt 0 ]; then
  ex=$(seq 7 $((6 + nx)) | tr '\n' ' ')
  echo "$(date '+%F %T') extra cycles: $ex"
  BIN=$G/ntransformer-g7 bash $H/gate-cycles.sh $ex >> $G/gate.out 2>&1; rc=$?
  echo "$(date '+%F %T') extra cycles rc=$rc"; [ $rc = 3 ] && exit 3
fi
bash $E/drive-probe.sh gate5-end; echo "$(date '+%F %T') probe end: $(ls -t $E/dumps/drive-gate5-end-*.out | head -1)"
bash $H/finish.sh
echo "$(date '+%F %T') timed done"
