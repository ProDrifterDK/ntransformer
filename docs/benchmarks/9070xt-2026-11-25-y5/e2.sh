#!/bin/bash
# y5 E2 (counters, not timed): which d0616d2 prefill default leaves the worse residency for the decodes after it
# (E1: same S2 text at the same tier, 66.6 MB/token default vs 57.3 with f16 + predict 0 + q8 0).
S=$(dirname "$(readlink -f "$0")")
B=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y5/bin
export IONICE=1
bash $S/sess.sh e2-f16 iq $B/ntransformer-d0616d2 Q4X_VRAM_GB=7.0 Q4X_PREFILL_MOE=f16 || [ $? != 3 ] || exit 3
bash $S/sess.sh e2-gemv iq $B/ntransformer-d0616d2 Q4X_VRAM_GB=7.0 Q4X_PREFILL_PREDICT=0 Q4X_PREFILL_Q8=0 || [ $? != 3 ] || exit 3
