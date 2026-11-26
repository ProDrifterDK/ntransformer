#!/bin/bash
# g6 scoring (no session is re-run): the lanes' scorers, score.py, extra.json, gate.json, compare against gate 3.
#   lab-x6.json   x6's abscore.py on dumps/g6/lab/x6 (cycle 0 discarded, Bonsai-overlapped sessions dropped)
#   lab-y6.json   y6's score.py on dumps/g6/lab/y6 (the same rules)
#   equal-ram.json, lab.json, gate2.json, lanes-acceptance.json   score.py
#   extra.json    build_extra.py;  gate.json  qwen4exp_bench.py --gate (sessions a Bonsai wake overlapped excluded)
#   compare.md / compare.json   compare.py g5=gate 3 g6=this run
set -u
H=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$H/../../.." && pwd)
G=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/g6
cd $H
python3 -I ../9070xt-2026-11-26-x6/abscore.py $G/lab/x6 --out lab-x6.json > lab-x6.out 2>&1; echo "x6 abscore rc=$?"
Y6_GATE_DIR=$G/lab/y6 Y6_SCORE_JSON=$H/lab-y6.json python3 -I ../9070xt-2026-11-26-y6/score.py > lab-y6.out 2>&1; echo "y6 score rc=$?"
# sessions whose Bonsai state was not inactive before and after (gate.sh's "bonsai" field)
excl=$(python3 -I -c "
import json, sys
s = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
print(','.join(x['name'] for x in s if x.get('bonsai', 'inactive/inactive') != 'inactive/inactive'))" $G/sessions.jsonl)
echo "excluded (Bonsai awake): ${excl:-none}"
gate() {
  python3 -I $R/tools/qwen4exp_bench.py --gate $G/sessions.jsonl --dumps $G --strata-prefix g6 --extra extra.json \
    ${excl:+--exclude $excl} --out gate.json > gate-summary.txt 2>&1; echo "gate rc=$?"
}
python3 -I score.py . > score.out 2>&1; echo "score (pass 1) rc=$?"
python3 -I build_extra.py . > /dev/null; gate
python3 -I score.py . > score.out 2>&1; echo "score (pass 2) rc=$?"
python3 -I build_extra.py . ; gate
python3 -I compare.py g5=../9070xt-2026-11-25-gate3/gate.json g6=gate.json --json compare.json > compare.md; echo "compare rc=$?"
tail -5 gate-summary.txt
