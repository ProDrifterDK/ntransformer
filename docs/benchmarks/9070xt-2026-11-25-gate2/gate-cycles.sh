#!/bin/bash
# Q12 (Q11's harness, unchanged order): the interleaved cycles of DESIGN-v2b section 10. Cycle 0 is the warm-up cycle (discarded), 1..6 are
# measured, more are extra cycles for flagged SSD slowdowns. Sessions alternate Strata / ours and the order flips
# every cycle: even cycles  sb ob | oa sa | sc oc | oh,  odd cycles  ob sb | sa oa | oc sc | oh.
# usage: gate-cycles.sh <cycle>...   (env as gate.sh: DEVMAX, RAMGB, Q8RAMGB, BIN)
set -u
H=$(cd "$(dirname "$0")" && pwd)
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q12; mkdir -p $O
D=/home/prodrifterdk/.hermes/workspaces/strata-data/prompts
# Q8_0 prompt set: our 76-token chat (P1) and Strata's S1, S2, P512, the same ids as the baseline's two files.
python3 -I -c "import json,sys; a=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2])); json.dump(a+b, open(sys.argv[3],'w'))" \
  $D/p1_ours.json $D/prompts.json $O/q8set.json || exit 2
for c in "$@"; do
  if [ $((c % 2)) = 0 ]; then arms="sb ob oa sa sc oc oh"; else arms="ob sb sa oa oc sc oh"; fi
  echo "$(date +%T) cycle $c: $arms"
  bash $H/gate.sh $c $arms || exit $?
done
