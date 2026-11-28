#!/bin/bash
# g7 scoring (no session is re-run): g6's finish.sh order without the lab scorers.
#   equal-ram.json, gate2.json   g6's score.py (G6_DIR = dumps/g7), run in dumps/g7/score; only these two are kept
#   extra.json                   build_extra.py;  gate.json  qwen4exp_bench.py --gate (Bonsai-overlapped sessions excluded)
#   compare.md / compare.json    compare.py g5 = gate 3, g6 = gate 4, g7 = this run
set -u
H=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$H/../../.." && pwd)
G=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/g7
S=$G/score; mkdir -p $S
cd $H
excl=$(python3 -I -c "
import json, sys
s = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
print(','.join(x['name'] for x in s if x.get('bonsai', 'inactive/inactive') != 'inactive/inactive'))" $G/sessions.jsonl)
echo "excluded (Bonsai awake): ${excl:-none}"
gate() {
  python3 -I $R/tools/qwen4exp_bench.py --gate $G/sessions.jsonl --dumps $G --strata-prefix g7 --extra extra.json \
    ${excl:+--exclude $excl} --out gate.json > gate-summary.txt 2>&1; echo "gate rc=$?"
}
score() {
  [ -f gate.json ] && cp gate.json $S/gate.json
  G6_DIR=$G python3 -I ../9070xt-2026-11-26-gate4/score.py $S > $S/score.out 2>&1; echo "score rc=$?"
  cp $S/equal-ram.json equal-ram.json; [ -f $S/gate2.json ] && cp $S/gate2.json gate2.json
  grep -E 'equal-RAM rule holds in every measured|^gate2' $S/score.out > score.out
}
score
python3 -I build_extra.py . > /dev/null; gate
score
python3 -I build_extra.py . ; gate
python3 -I compare.py g5=../9070xt-2026-11-25-gate3/gate.json g6=../9070xt-2026-11-26-gate4/gate.json g7=gate.json \
  --json compare.json > compare.md; echo "compare rc=$?"
tail -5 gate-summary.txt
