#!/bin/bash
# Lane x5 profile 9 (non-gating, ionice idle): the final default x5e (keep 2) on IQ2_XS, then d0616d2 again.
set -u
H=$(cd "$(dirname "$0")" && pwd)
export O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/x5
export LOG=$O/sessions-prof.jsonl
export NEW=$O/ntransformer-x5e
IONICE=1 bash $H/run.sh 130 on ob
