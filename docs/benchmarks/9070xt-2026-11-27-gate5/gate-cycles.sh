#!/bin/bash
# g7 (gate 5): g6's gate-cycles.sh with the arms cut to gate 4's missed rows, outputs in dumps/g7.
#   sb ob   IQ2_XS decode without MTP (S1/S2/P512, geomean) and P512 prefill vs (b)
#   sa oa   P512 prefill vs (a) (qwen4exp_bench.py --gate reads oa for it)
#   sc oc   Q8_0 decode at equal RAM (P1chat76/S1/S2/P512, minimum)
# op and oh are dropped (their rows passed in gate 4 or are not gated). g6's pair order is kept with them removed:
#   even: sb ob | sa oa | sc oc        odd: sc oc | sa oa | sb ob
# Strata runs first in every pair (equal-RAM pins), the pairs' order reverses every cycle, and sessions alternate
# engines (S O S O S O). Cycle 0 is the warm-up cycle (discarded); 1..6 are measured; 7.. are extra cycles for
# flagged ones (timed.sh).
# usage: gate-cycles.sh <cycle>...   (env as gate.sh: BIN, DEVMAX, Q8DEVMAX)
set -u
H=$(cd "$(dirname "$0")" && pwd)
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/g7; mkdir -p $O
D=/home/prodrifterdk/.hermes/workspaces/strata-data/prompts
# Q8_0 prompt set: our 76-token chat (P1) and Strata's S1, S2, P512, the same ids as the baseline's two files.
python3 -I -c "import json,sys; a=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2])); json.dump(a+b, open(sys.argv[3],'w'))" \
  $D/p1_ours.json $D/prompts.json $O/q8set.json || exit 2
for c in "$@"; do
  if [ $((c % 2)) = 0 ]; then arms="sb ob sa oa sc oc"; else arms="sc oc sa oa sb ob"; fi
  echo "$(date +%T) cycle $c: $arms"
  bash $H/gate.sh $c $arms || exit $?
done
