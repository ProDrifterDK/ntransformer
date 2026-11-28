#!/bin/bash
# g8 (gate 6): the full section-10 arm set again (gate 4's, g6's gate-cycles.sh), on the wave-7 merged binary.
# Gate 5 re-measured only gate 4's missed rows; after a merge every row is re-measured, so op and oh are back:
#   even: sb ob sa oa op sc oc oh        odd: sc oc sa op oa sb ob oh
# Strata first in every pair (equal-RAM pins), the pairs' order reverses every cycle, sessions alternate engines.
# Cycle 0 is the warm-up cycle (discarded); 1..6 are measured; 7.. are extra cycles for flagged ones (timed.sh).
# usage: gate-cycles.sh <cycle>...   (env as gate.sh: BIN, DEVMAX, Q8DEVMAX)
set -u
H=$(cd "$(dirname "$0")" && pwd)
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/g8; mkdir -p $O
D=/home/prodrifterdk/.hermes/workspaces/strata-data/prompts
# Q8_0 prompt set: our 76-token chat (P1) and Strata's S1, S2, P512, the same ids as the baseline's two files.
python3 -I -c "import json,sys; a=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2])); json.dump(a+b, open(sys.argv[3],'w'))" \
  $D/p1_ours.json $D/prompts.json $O/q8set.json || exit 2
for c in "$@"; do
  if [ $((c % 2)) = 0 ]; then arms="sb ob sa oa op sc oc oh"; else arms="sc oc sa op oa sb ob oh"; fi
  echo "$(date +%T) cycle $c: $arms"
  bash $H/gate.sh $c $arms || exit $?
done
