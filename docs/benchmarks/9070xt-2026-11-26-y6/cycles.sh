#!/bin/bash
# y6: the timed A/B's cycles (cycle 0 is discarded as warm-up, cycles 1..N-1 are scored). Strata first in every pair;
# the pairs' order is reversed every cycle, and ours / d9228f3 swap places inside each pair every cycle:
#   even: sb ob ob0 obp | sa op op0 opp      odd: sa opp op0 op | sb obp ob0 ob
# Run it as its own unit (about 33 min per cycle, 7 cycles about 4 h):
#   systemd-run --user --unit y6-gate --collect -p MemoryMax=14G bash docs/benchmarks/9070xt-2026-11-26-y6/cycles.sh 7
# then: python3 -I docs/benchmarks/9070xt-2026-11-26-y6/score.py > docs/benchmarks/9070xt-2026-11-26-y6/score.out
set -u
H=$(cd "$(dirname "$0")" && pwd)
n=${1:-7}
for ((c = 0; c < n; ++c)); do
  if (( c % 2 == 0 )); then bash $H/gate.sh $c sb ob ob0 obp sa op op0 opp
  else bash $H/gate.sh $c sa opp op0 op sb obp ob0 ob; fi
  rc=$?; [ $rc = 3 ] && exit 3
  [ -f /home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y6/gate/STOP ] && exit 0
done
exit 0
