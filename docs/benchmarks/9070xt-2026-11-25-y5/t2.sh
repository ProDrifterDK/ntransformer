#!/bin/bash
# y5 timed (waits for CLEAN_BOX): the same-text engine A/B. Both arms
# produce identical bits (accept.sh A5: Q11's binary at Q4X_PREFILL_CPU_SHARE=0 = d0616d2 with Q4X_PREFILL_MOE=f16
# Q4X_PREFILL_PREDICT=0 Q4X_PREFILL_Q8=0; E1 here: identical gen hashes and counters at one tier), so the decode
# difference is the engines' (decode code + tier), not the text. Order flipped per cycle.
#   q11s  Q11's binary, share 0      y5o  this lane's binary with Q11's share-0 prefill bits
# usage: t2.sh <y5 binary> <cycles...>
set -u
Y=$1; shift
S=$(dirname "$(readlink -f "$0")")
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y5
until [ -f /home/prodrifterdk/.hermes/workspaces/qwen38-engine/CLEAN_BOX ]; do sleep 60; done
for c in "$@"; do
  if [ $((c % 2)) = 1 ]; then arms="q11s y5o"; else arms="y5o q11s"; fi
  for a in $arms; do
    [ -f $O/STOP ] && exit 0
    case $a in
      q11s) bash $S/sess.sh t2-c$c-$a iq $O/bin/ntransformer-q11 Q4X_PREFILL_CPU_SHARE=0 ;;
      y5o) bash $S/sess.sh t2-c$c-$a iq $Y Q4X_PREFILL_MOE=f16 Q4X_PREFILL_PREDICT=0 Q4X_PREFILL_Q8=0 ;;
    esac
    [ $? = 3 ] && exit 3
  done
done
