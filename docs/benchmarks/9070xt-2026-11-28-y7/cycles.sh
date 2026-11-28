#!/bin/bash
# y7 timed A/B cycles: gate 5's pair order with the y7 arm after each gated arm, the two of ours swapping each cycle.
#   even: sb ob yb | sa oa ya | sc oc yc        odd: sc yc oc | sa ya oa | sb yb ob
# Strata first in every triple (equal-RAM pins); cycle 0 is the warm-up (discarded), 1..6 measured.
# usage: cycles.sh <cycle>...   (env as ab.sh: BIN, BIN_Y, DEVMAX, Q8DEVMAX)
set -u
H=$(cd "$(dirname "$0")" && pwd)
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y7/ab; mkdir -p $O
D=/home/prodrifterdk/.hermes/workspaces/strata-data/prompts
python3 -I -c "import json,sys; a=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2])); json.dump(a+b, open(sys.argv[3],'w'))" \
  $D/p1_ours.json $D/prompts.json $O/q8set.json || exit 2
for c in "$@"; do
  if [ $((c % 2)) = 0 ]; then arms="sb ob yb sa oa ya sc oc yc"; else arms="sc yc oc sa ya oa sb yb ob"; fi
  echo "$(date +%T) cycle $c: $arms"
  bash $H/ab.sh $c $arms || exit $?
done
