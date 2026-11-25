#!/bin/bash
# y5 E1 (counters, not timed): Q11's binary vs d0616d2 at one fixed VRAM tier (Q4X_VRAM_GB=7.0, below both live caps),
# so the tier size cannot explain a difference. Compares VRAM hit / file MB / H2D per token on equal texts.
#   e1-q11s0  Q11 binary, prompt CPU share 0       e1-mq11  d0616d2 with Q11's share-0 prefill bits (A5)
#   e1-m      d0616d2 default                      e1-q11   Q11 binary default (share 1)
S=$(dirname "$(readlink -f "$0")")
B=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y5/bin
export IONICE=1
bash $S/sess.sh e1-q11s0 iq $B/ntransformer-q11 Q4X_VRAM_GB=7.0 Q4X_PREFILL_CPU_SHARE=0 || [ $? != 3 ] || exit 3
bash $S/sess.sh e1-mq11 iq $B/ntransformer-d0616d2 Q4X_VRAM_GB=7.0 Q4X_PREFILL_MOE=f16 Q4X_PREFILL_PREDICT=0 Q4X_PREFILL_Q8=0 || [ $? != 3 ] || exit 3
bash $S/sess.sh e1-m iq $B/ntransformer-d0616d2 Q4X_VRAM_GB=7.0 || [ $? != 3 ] || exit 3
bash $S/sess.sh e1-q11 iq $B/ntransformer-q11 Q4X_VRAM_GB=7.0 || [ $? != 3 ] || exit 3
