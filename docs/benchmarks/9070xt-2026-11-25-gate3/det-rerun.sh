#!/bin/bash
# g5: det's acc.sh cycles 0 and 1 (hog 0 / 300 MB) ran while a game held 8.3-9.3 GB of the device (16:16-16:43):
#   g5acc-iq-on-c0/-c1   VRAM tier cut to ~30 slots; the engine stopped with "expert store: batch of 20 GPU-lane
#                        experts exceeds 10 VRAM slots" (rc 1: an engine limit, reported)
#   g5acc-q8-off-c1, g5acc-q8-on-c1   the plan itself changed: regime R3 (VRAM below the dense part, experts on the
#                        CPU lane, its own arithmetic), so other bits (reported: determinism holds per regime)
#   g5acc-q8-on-c0       the plan dropped MTP (the head did not fit: "MTP off by the plan"), so the last rows of S2 /
#                        P512 are plain's (ids equal)
#   g5acc-iq-off-c0/-c1, g5acc-q8-off-c0   bits equal to the other sessions (iq-off at 754 / 142 slots), but the
#                        device total passed the cap because the game grew
# All eight cycle-0/1 sessions are run again here with det's session.sh, same names and hogs, once the desktop's VRAM
# is back (memwait.sh). det's analyze.py then scores a copy of the session log in which the re-run records replace
# the game-era ones (the raw log keeps both; det-determinism-all.json scores the raw log, game era included).
# usage: det-rerun.sh [name...]   (names already re-run with rc 0 after 18:00 are skipped)
set -u
H=$(cd "$(dirname "$0")" && pwd)
BIN=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/g5/ntransformer-g5
DS=/home/prodrifterdk/.hermes/workspaces/fanout/qwen4exp-p3w4-20261125/det/attempts/attempt-0001/outputs/scripts
L=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/det/g5-sessions.jsonl
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/g5
HEAD=/home/prodrifterdk/.hermes/workspaces/strata-data/mtp/mtp-q2_0.gguf
T0=1795640400   # 2026-11-25 18:00 -03: records after it are the re-runs
names=${*:-"g5acc-iq-on-c0 g5acc-iq-on-c1 g5acc-iq-off-c0 g5acc-iq-off-c1 g5acc-q8-off-c0 g5acc-q8-off-c1 g5acc-q8-on-c0 g5acc-q8-on-c1"}
mkdir -p $O/det-score && ln -sfn /home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/det/sessions $O/det-score/sessions
cp $L $O/det-score/all.jsonl
python3 -I $DS/analyze.py $O/det-score/all.jsonl $O/det-determinism-all.json g5acc-iq-off- g5acc-iq-on- g5acc-q8-off- g5acc-q8-on- \
  > $O/det-analyze-all.out 2>&1
mkdir -p $O/det-score/game-era   # the game-era session files, before the re-runs overwrite them
for n in $names; do cp -n /home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/det/sessions/$n.{json,err} $O/det-score/game-era/ 2>/dev/null; done
for n in $names; do
  python3 -I -c "import json,sys; sys.exit(0 if any(r['name']==sys.argv[2] and r['rc']==0 and r['t']>int(sys.argv[3]) for r in map(json.loads, open(sys.argv[1]))) else 1)" $L $n $T0 \
    && { echo "$n already re-run"; continue; }
  c=${n##*-c}; h=0; [ $c = 1 ] && h=300
  m=iq; [[ $n == *q8* ]] && m=q8
  x=(); [[ $n == *-on-* ]] && x=(Q4X_MTP_HEAD=$HEAD Q4X_MTP_DEPTH=3)
  bash $H/memwait.sh 13.5
  LOG=$L bash $DS/session.sh $BIN $n $m $h "${x[@]}" || exit $?
done
python3 -I - $L $O/det-score/sessions.jsonl $T0 <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
t0 = int(sys.argv[3])
rerun = {r['name'] for r in rows if r['t'] > t0 and r['rc'] == 0}
drop = [r for r in rows if r['name'] in rerun and r['t'] <= t0]
keep = [r for r in rows if r not in drop]
open(sys.argv[2], 'w').write(''.join(json.dumps(r) + '\n' for r in keep))
print('replaced (game-era records dropped from the scored copy):', [(r['name'], r['rc'], r['t']) for r in drop])
EOF
python3 -I $DS/analyze.py $O/det-score/sessions.jsonl $O/det-determinism.json g5acc-iq-off- g5acc-iq-on- g5acc-q8-off- g5acc-q8-on- \
  | tee $O/det-analyze.out
