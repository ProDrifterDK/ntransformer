#!/bin/bash
# fxw2: the rest of plan-correct.sh's kl and cset groups, reordered when the shared GPU lock got busy
# (plan-correct.sh parity q8b i7 kl ran up to kl-iq2-pc-chat): IQ2_XS share 0, the C-set pair, then the
# IQ2_XS parity-cpu / mixed-fixed runs left (same budgets and settings as plan-correct.sh).
set -u
H=$(dirname "$(readlink -f "$0")")
PR=$(readlink -f "$H/../prompts")
B=$1
C=(Q4X_VRAM_GB=6 Q4X_RAM_GB=5 Q4X_DEVICE_MAX_GB=14.45)
for p in prose code chat spanish; do
  bash $H/run.sh kl-iq2-pg0-$p iq2 kl:$p 0 idle $B "${C[@]}" Q4X_MISS_SPLIT=gpu Q4X_PREFILL_CPU_SHARE=0
done
for c in 8192 64; do
  POSHASH=1 bash $H/run.sh cset-iq2-l1-ex-c$c iq2 $PR/l1.ids 1 idle $B Q4X_VRAM_GB=8 Q4X_RAM_GB=5 \
      Q4X_DEVICE_MAX_GB=14.45 Q4X_MISS_SPLIT=gpu Q4X_PREFILL_EXACT=1 Q4X_PREFILL_CHUNK=$c
done
bash $H/run.sh kl-iq2-pc-spanish iq2 kl:spanish 0 idle $B "${C[@]}" Q4X_MISS_SPLIT=cpu
for p in prose code chat spanish; do
  bash $H/run.sh kl-iq2-mx-$p iq2 kl:$p 0 idle $B "${C[@]}" Q4X_MISS_SPLIT=hybrid
done
echo plan-rest-done
