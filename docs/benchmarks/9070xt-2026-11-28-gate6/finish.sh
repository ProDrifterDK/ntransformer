#!/bin/bash
# g8 (gate 6) scoring (no session is re-run): g6's finish.sh order with wave 7's lane scorers.
#   lab-x7.json   x7's abscore.py on dumps/x7/ab (cycle 0 discarded, Bonsai-overlapped sessions dropped)
#   lab-y7.json   y7's score.py on dumps/y7/ab (the same rules)
#   equal-ram.json, lab.json, gate2.json, lanes-acceptance.json   score.py
#   extra.json    build_extra.py;  gate.json  qwen4exp_bench.py --gate (Bonsai-overlapped sessions excluded)
#   compare.md / compare.json   compare.py g6 = gate 4, g7 = gate 5, g8 = this run
set -u
H=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$H/../../.." && pwd)
E=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
G=$E/g8
cd $H
[ -f $E/x7/ab/sessions.jsonl ] && { python3 -I ../9070xt-2026-11-28-x7/abscore.py $E/x7/ab --out lab-x7.json > lab-x7.out 2>&1; echo "x7 abscore rc=$?"; }
[ -f $E/y7/ab/sessions.jsonl ] && { python3 -I ../9070xt-2026-11-28-y7/score.py $E/y7/ab --json lab-y7.json > lab-y7.out 2>&1; echo "y7 score rc=$?"; }
excl=$(python3 -I -c "
import json, sys
s = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
print(','.join(x['name'] for x in s if x.get('bonsai', 'inactive/inactive') != 'inactive/inactive'))" $G/sessions.jsonl)
echo "excluded (Bonsai awake): ${excl:-none}"
gate() {
  python3 -I $R/tools/qwen4exp_bench.py --gate $G/sessions.jsonl --dumps $G --strata-prefix g8 --extra extra.json \
    ${excl:+--exclude $excl} --out gate.json > gate-summary.txt 2>&1; echo "gate rc=$?"
}
python3 -I score.py . > score.out 2>&1; echo "score (pass 1) rc=$?"
python3 -I build_extra.py . > /dev/null; gate
python3 -I score.py . > score.out 2>&1; echo "score (pass 2) rc=$?"
python3 -I build_extra.py . ; gate
python3 -I compare.py g6=../9070xt-2026-11-26-gate4/gate.json g7=../9070xt-2026-11-27-gate5/gate.json g8=gate.json \
  --json compare.json > compare.md; echo "compare rc=$?"
tail -5 gate-summary.txt
