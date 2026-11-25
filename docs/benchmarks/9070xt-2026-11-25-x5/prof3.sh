#!/bin/bash
# Lane x5 profile 3 (non-gating, ionice idle): reader count above pfx's 16 under stream batches.
set -u
H=$(cd "$(dirname "$0")" && pwd)
export O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/x5
export LOG=$O/sessions-prof.jsonl
c=93
for r in 32 64; do
  XENV="Q4X_READERS=$r" IONICE=1 bash $H/run.sh $c on-x || exit $?
  mv $O/c$c-on-x.json $O/c$c-r$r.json; mv $O/c$c-on-x.err $O/c$c-r$r.err
  c=$((c + 1))
done
