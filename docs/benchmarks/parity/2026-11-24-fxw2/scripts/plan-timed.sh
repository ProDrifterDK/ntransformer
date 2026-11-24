#!/bin/bash
# fxw2 timed runs (normal I/O priority, Strata's budgets through bench.sh), interleaved A/B/C, two cycles with the
# order flipped. usage: plan-timed.sh <binary> <group>...
#   exact: cost of Q4X_PREFILL_EXACT=1 against the default (share 1) and share 0, IQ2_XS P512 and Q8_0 P1chat76
#   ring:  the next-layer stream (Q4X_PREFILL_RING_MB, default 1024) on a long chunk: IQ2_XS L1 (2,333 tokens) at
#          Q4X_PREFILL_CHUNK=8192 (one chunk), ring on vs Q4X_PREFILL_RING_MB=0
set -u
H=$(dirname "$(readlink -f "$0")")
PR=$(readlink -f "$H/../prompts")
B=$1; shift
python3 -c "import json;print(json.dumps([{'name':'L1','ids':json.load(open('$PR/l1.ids'))}]))" > $PR/l1.json
for g in "$@"; do
  case $g in
    exact)
      for m in iq2 q8; do
        P=$PR/p512.json; [ $m = q8 ] && P=$PR/p76.json
        bash $H/bench.sh ex-$m-def-a $m $P $B
        bash $H/bench.sh ex-$m-exact-a $m $P $B Q4X_PREFILL_EXACT=1
        bash $H/bench.sh ex-$m-sh0-a $m $P $B Q4X_PREFILL_CPU_SHARE=0
        bash $H/bench.sh ex-$m-sh0-b $m $P $B Q4X_PREFILL_CPU_SHARE=0
        bash $H/bench.sh ex-$m-exact-b $m $P $B Q4X_PREFILL_EXACT=1
        bash $H/bench.sh ex-$m-def-b $m $P $B
      done ;;
    ring)
      bash $H/bench.sh ring-on-a iq2 $PR/l1.json $B Q4X_PREFILL_CHUNK=8192
      bash $H/bench.sh ring-off-a iq2 $PR/l1.json $B Q4X_PREFILL_CHUNK=8192 Q4X_PREFILL_RING_MB=0
      bash $H/bench.sh ring-off-b iq2 $PR/l1.json $B Q4X_PREFILL_CHUNK=8192 Q4X_PREFILL_RING_MB=0
      bash $H/bench.sh ring-on-b iq2 $PR/l1.json $B Q4X_PREFILL_CHUNK=8192 ;;
    *) echo "unknown group $g" ;;
  esac
done
echo plan-timed-done
