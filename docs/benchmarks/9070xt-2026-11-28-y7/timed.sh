#!/bin/bash
# y7 timed acceptance, its own unit (ready to run; needs the clean box):
#   systemd-run --user --unit y7-timed --collect -p MemoryMax=14G bash timed.sh
# 1. checks both binaries' sha256 (gated 2e21ae50..., y7 = the sha in this directory's
#    BINARY or $Y_SHA); 2. waits for qwen38-engine/CLEAN_BOX (polled every 60 s, 20 h deadline -> exit 4);
# 3. drive-probe.sh y7-start; 4. cycles.sh 0..6; 5. drive-probe.sh y7-end; 6. score.py -> dumps/y7/ab/score.json.
set -u
H=$(cd "$(dirname "$0")" && pwd)
E=/home/prodrifterdk/.hermes/workspaces/qwen38-engine
O=$E/dumps/y7/ab; mkdir -p $O
FLAG=$E/CLEAN_BOX
BIN=$E/dumps/g7/ntransformer-g7
BIN_Y=$E/dumps/y7/ntransformer-y7
[ "$(sha256sum < $BIN | cut -d' ' -f1)" = 2e21ae50c1e9497384a9e715aaf7561662b10e08a1814a2bc7de35847309099f ] || { echo "gated binary sha mismatch"; exit 2; }
want=${Y_SHA:-$(cat $H/BINARY 2>/dev/null)}
[ -n "$want" ] && [ "$(sha256sum < $BIN_Y | cut -d' ' -f1)" = "$want" ] || { echo "y7 binary sha mismatch"; exit 2; }
t0=$(date +%s)
echo "$(date '+%F %T') waiting for $FLAG"
until [ -f $FLAG ]; do
  [ $(( $(date +%s) - t0 )) -ge $((20 * 3600)) ] && { echo "$(date '+%F %T') no CLEAN_BOX after 20 h" | tee $O/NO_CLEAN_BOX; exit 4; }
  sleep 60
done
[ -f $O/STOP ] && { echo STOP; exit 0; }
bash $E/drive-probe.sh y7-start
BIN=$BIN BIN_Y=$BIN_Y bash $H/cycles.sh 0 1 2 3 4 5 6 > $O/cycles.out 2>&1; rc=$?
echo "$(date '+%F %T') cycles rc=$rc"; [ $rc = 3 ] && exit 3
bash $E/drive-probe.sh y7-end
python3 -I $H/score.py $O > $O/score.out 2>&1; tail -30 $O/score.out
echo "$(date '+%F %T') timed done"
