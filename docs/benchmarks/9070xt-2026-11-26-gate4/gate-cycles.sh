#!/bin/bash
# g6: the interleaved cycles of DESIGN-v2b section 10 with the equal-RAM rule (g5's gate-cycles.sh). Cycle 0 is the warm-up cycle
# (discarded), 1..6 are measured, more are extra cycles for flagged SSD slowdowns.
# Order. Q12 ran  even: sb ob | oa sa | sc oc | oh   odd: ob sb | sa oa | oc sc | oh,  i.e. ours before Strata in
# half the pairs. Ours can only be pinned to Strata's actual RAM copy of the same cycle once that Strata session has
# run, so here every pair is Strata first, and the pairs' order is reversed every cycle instead:
#   even: sb ob | sa oa op | sc oc | oh        odd: sc oc | sa op oa | sb ob | oh
# Sessions still alternate engines (S O S O O S O O), and every arm takes both early and late positions in a cycle.
# op (head given, the planner's MTP choice) is a gated arm now: the planner turns MTP on for IQ2_XS (y5), so the
# planner row can no longer be read from ob as Q12 did.
# usage: gate-cycles.sh <cycle>...   (env as gate.sh: BIN, DEVMAX, Q8DEVMAX)
set -u
H=$(cd "$(dirname "$0")" && pwd)
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/g6; mkdir -p $O
D=/home/prodrifterdk/.hermes/workspaces/strata-data/prompts
# Q8_0 prompt set: our 76-token chat (P1) and Strata's S1, S2, P512, the same ids as the baseline's two files.
python3 -I -c "import json,sys; a=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2])); json.dump(a+b, open(sys.argv[3],'w'))" \
  $D/p1_ours.json $D/prompts.json $O/q8set.json || exit 2
for c in "$@"; do
  if [ $((c % 2)) = 0 ]; then arms="sb ob sa oa op sc oc oh"; else arms="sc oc sa op oa sb ob oh"; fi
  echo "$(date +%T) cycle $c: $arms"
  bash $H/gate.sh $c $arms || exit $?
done
