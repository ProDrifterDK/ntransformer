#!/bin/bash
# Lane x5 profile 8 (non-gating, ionice idle): Q8_0 P1chat76 + S1, x5d vs d0616d2's binary.
set -u
H=$(cd "$(dirname "$0")" && pwd)
export O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/x5
export LOG=$O/sessions-prof.jsonl
export NEW=$O/ntransformer-x5d
IONICE=1 bash $H/run.sh 120 oc-n oc-b
