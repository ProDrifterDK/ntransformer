#!/bin/bash
# y5 timed run (waits for qwen38-engine/CLEAN_BOX, polled every 60 s): interleaved sessions at Strata's budgets
# (sess.sh: Q4X_VRAM_GB=9.95, Q4X_DEVICE_MAX_GB=14.34, Q4X_RAM_GB=9.87, Strata's profile, normal I/O priority),
# one fresh process each = warm-up pass + 1 measured pass over S1 / S2 / P512, 128 tokens. Order flipped per cycle.
#   q11   Q11's binary (ca1eb4f, 14032151252767fa), its default      d06  d0616d2's binary (dfb06aa02777882d)
#   y5    this lane's binary, default (no head)                     y5op this lane, head given, planner's MTP choice
#   sa    Strata (a), IQ2_XS + MTP (strata-data run_qwen.sh mtp, the baseline's configuration)
# usage: t1.sh <y5 binary> <cycles...>      stop: touch dumps/y5/STOP (checked before each session)
set -u
Y=$1; shift
S=$(dirname "$(readlink -f "$0")")
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y5
B=$O/bin
F=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/CLEAN_BOX
HEAD=Q4X_MTP_HEAD=/home/prodrifterdk/.hermes/workspaces/strata-data/mtp/mtp-q2_0.gguf
until [ -f $F ]; do sleep 60; done
echo "$(date +%T) CLEAN_BOX present: $(cat $F)"
run() {   # run <cycle> <arm>
  [ -f $O/STOP ] && { echo "STOP"; exit 0; }
  local n=t1-c$1-$2
  case $2 in
    q11) bash $S/sess.sh $n iq $B/ntransformer-q11 ;;
    d06) bash $S/sess.sh $n iq $B/ntransformer-d0616d2 ;;
    y5) bash $S/sess.sh $n iq $Y ;;
    y5op) bash $S/sess.sh $n iq $Y $HEAD ;;
    sa) local pre=$(cat /sys/class/drm/card1/device/mem_info_vram_used)
        bash /home/prodrifterdk/.hermes/workspaces/strata-data/scripts/run_qwen.sh y5-$n 3600 mtp 1 128 1 \
          /home/prodrifterdk/.hermes/workspaces/strata-data/prompts/prompts.json > $O/s/$n.strata.out 2>&1
        echo "{\"name\": \"$n\", \"bin\": \"strata\", \"model\": \"iq\", \"env\": \"mtp\", \"rc\": $?, \"pre\": {\"vram_used\": $pre}}" >> $O/sessions.jsonl
        echo "$(date +%T) $n" ;;
  esac
  [ $? = 3 ] && { echo "ABORT present: stop"; exit 3; }
}
for c in "$@"; do
  if [ $((c % 2)) = 1 ]; then arms="q11 d06 y5 y5op sa"; else arms="sa y5op y5 d06 q11"; fi
  echo "$(date +%T) cycle $c: $arms"
  for a in $arms; do run $c $a; done
done
