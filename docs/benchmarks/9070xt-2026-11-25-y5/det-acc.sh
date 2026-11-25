#!/bin/bash
# y5 determinism (det's hog method, det-session.sh): 6 sessions per group, a separate process holding
# 0 / 300 / 150 / 450 / 75 / 600 MB of VRAM during each, warm-up + 2 measured passes (3 requests per prompt in one
# process). Groups: iq-off (default, no head), iq-op (head, planner's MTP choice: depth 3 on Box A2),
# q8-off (default), q8-on (head, Q4X_MTP_DEPTH=3: the planner keeps Q8_0 MTP off). Correctness: ionice idle.
# usage: det-acc.sh <binary> <tag> [cycles: 0..5]
set -u
bin=$1; tag=$2; shift 2
S=$(dirname "$(readlink -f "$0")")
HEAD=/home/prodrifterdk/.hermes/workspaces/strata-data/mtp/mtp-q2_0.gguf
HOG=(0 300 150 450 75 600)
for c in ${*:-0 1 2 3 4 5}; do
    h=${HOG[$c]}
    for g in iq-off iq-op q8-off q8-on; do
        m=${g%-*}; extra=()
        case ${g#*-} in op) extra=(Q4X_MTP_HEAD=$HEAD) ;; on) extra=(Q4X_MTP_HEAD=$HEAD Q4X_MTP_DEPTH=3) ;; esac
        [ -f /home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y5/STOP_DET ] && exit 0
        bash $S/det-session.sh $bin $tag-$g-c$c $m $h "${extra[@]}" || { [ $? = 3 ] && exit 3; }
    done
done
