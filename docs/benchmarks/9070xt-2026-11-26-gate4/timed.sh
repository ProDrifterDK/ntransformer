#!/bin/bash
# g6 timed part, run as its own unit once the correctness runbook is done:
#   systemd-run --user --unit g6-timed --collect -p MemoryMax=14G bash timed.sh
# Waits for qwen38-engine/CLEAN_BOX (polled every 60 s) for at most 22 h from its start (then writes NO_CLEAN_BOX and
# exits 4: the lane reports blocked), then runs the lanes' A/Bs (lab), the gate cycles and the secondary table
# (run-all.sh lab gate post) and the scoring (finish.sh). Every session also re-checks the flag itself, so a
# window that closes mid-run pauses the sessions (recorded in each session's pre/post time) instead of measuring.
set -u
H=$(cd "$(dirname "$0")" && pwd)
G=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/g6
FLAG=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/CLEAN_BOX
t0=$(date +%s)
echo "$(date '+%F %T') waiting for $FLAG (deadline $(date -d @$((t0 + 22 * 3600)) '+%F %T'))"
until [ -f $FLAG ]; do
  [ $(( $(date +%s) - t0 )) -ge $((22 * 3600)) ] && { echo "$(date '+%F %T') no CLEAN_BOX after 22 h" | tee $G/NO_CLEAN_BOX; exit 4; }
  sleep 60
done
echo "$(date '+%F %T') CLEAN_BOX present: $(head -c 300 $FLAG | tr '\n' ' ')"
while systemctl --user is-active -q g6-corr; do sleep 60; done   # the correctness runbook first (det, KL)
bash $H/run-all.sh lab gate post; rc=$?
echo "$(date '+%F %T') run-all rc=$rc"
[ $rc = 3 ] && exit 3
bash $H/finish.sh
echo "$(date '+%F %T') timed done"
