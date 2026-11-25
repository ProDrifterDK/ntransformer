#!/bin/bash
# Lane x5 timed cycles: cycle 0 (discarded) + cycles 1..$N, interleaved Strata / ours, the order flipped per cycle.
# Every session waits for the clean-box flag (polled every 60 s). Normal I/O priority.
#   even cycles: sb on sa ob sc oc-n oc-b      odd cycles: ob sa on sb oc-b sc oc-n
# usage: cycles.sh [first_cycle] [last_cycle]   (default 0 6)
set -u
H=$(cd "$(dirname "$0")" && pwd)
FLAG=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/CLEAN_BOX
export O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/x5
export LOG=$O/sessions.jsonl
export NEW=${NEW:-$O/ntransformer-x5e}
first=${1:-0}; last=${2:-6}
for ((c = first; c <= last; c++)); do
  if ((c % 2 == 0)); then arms="sb on sa ob sc oc-n oc-b"; else arms="ob sa on sb oc-b sc oc-n"; fi
  for a in $arms; do
    [ -f $O/STOP ] && { echo "STOP flag"; exit 0; }
    until [ -f $FLAG ]; do sleep 60; done
    bash $H/run.sh $c $a || exit $?
  done
done
exit 0
