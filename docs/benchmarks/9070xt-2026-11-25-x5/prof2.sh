#!/bin/bash
# Lane x5 profile 2 (non-gating, ionice idle): the arena's profile part (Q4X_RAM_PROFILE_PCT) under stream batches.
set -u
H=$(cd "$(dirname "$0")" && pwd)
export O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/x5
export LOG=$O/sessions-prof.jsonl
c=91
for pct in 50 90; do
  XENV="Q4X_RAM_PROFILE_PCT=$pct" IONICE=1 bash $H/run.sh $c on-x || exit $?
  mv $O/c$c-on-x.json $O/c$c-pct$pct.json; mv $O/c$c-on-x.err $O/c$c-pct$pct.err
  c=$((c + 1))
done
