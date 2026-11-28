#!/bin/bash
# Lane x7 timed acceptance run (ready to run; the lane's timebox ended before CLEAN_BOX appeared, or it ran):
# waits for CLEAN_BOX (60 s poll), drive probe, ab.sh cycles 0..6 (interleaved, reversed every cycle, Strata first in
# each pair), drive probe, then abscore.py (cycle 0 discarded, medians over cycles 1-6).
# Run as its own unit:
#   systemd-run --user --unit x7-timed --collect -p MemoryMax=4G bash <this dir>/timed.sh
# Arms (ab.sh): sb / sa / sc Strata (b) / (a) / (c); obn / oan / ocn = NEW (dumps/x7/ntransformer-x7, this lane's
# head, defaults); obb / oab / ocb = BASE (dumps/x7/ntransformer-base, the gated 2e21ae50).
set -u
D=$(cd "$(dirname "$0")" && pwd)
E=/home/prodrifterdk/.hermes/workspaces/qwen38-engine
O=$E/dumps/x7/ab; mkdir -p $O
until [ -f $E/CLEAN_BOX ]; do sleep 60; done
bash $E/drive-probe.sh x7-ab-start
for c in 0 1 2 3 4 5 6; do bash $D/ab.sh $c || [ $? != 3 ] || exit 3; done
bash $E/drive-probe.sh x7-ab-end
python3 $D/abscore.py $O --out $O/gate.json > $O/score.txt 2>&1
echo "x7 timed done $(date +%T)" >> $O/score.txt
