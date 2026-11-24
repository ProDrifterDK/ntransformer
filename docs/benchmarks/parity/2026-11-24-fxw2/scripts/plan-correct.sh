#!/bin/bash
# fxw2 correctness runs (ionice idle), Q5's budgets: Q4X_VRAM_GB=6 Q4X_RAM_GB=5 Q4X_DEVICE_MAX_GB=14.45, STAGE_MEM=16G.
# usage: plan-correct.sh <binary> <group>...   groups: parity q8b i7 kl kltok cset
set -u
H=$(dirname "$(readlink -f "$0")")
S=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/sset-prompts
PR=$(readlink -f "$H/../prompts")
STRATA_PROF=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin
B=$1; shift
C=(Q4X_VRAM_GB=6 Q4X_RAM_GB=5 Q4X_DEVICE_MAX_GB=14.45)
split() { case $1 in pc) echo cpu ;; pg|pg0) echo gpu ;; mx) echo hybrid ;; esac; }
for g in "$@"; do
  case $g in
    parity)   # exact-mode shas and two same-build runs (Q8_0 parity-gpu S1-S5; IQ2_XS S1)
      for p in s1 s2 s3 s4 s5; do for r in r1 r2; do
        bash $H/run.sh par-q8-pg-$p-$r q8 $S/$p.ids 32 idle $B "${C[@]}" Q4X_ACT_Q8=1 Q4X_MISS_SPLIT=gpu
      done; done
      bash $H/run.sh par-iq2-pg-s1-r1 iq2 $S/s1.ids 32 idle $B "${C[@]}" Q4X_ACT_Q8=1 Q4X_MISS_SPLIT=gpu ;;
    q8b)      # Q8b's S1 comparison: batched prefill share 1 (twice) vs share 0, prompt positions only
      for m in q8 iq2; do
        bash $H/run.sh s1-$m-sh1-a $m $S/s1.ids 0 idle $B "${C[@]}" Q4X_MISS_SPLIT=gpu
        bash $H/run.sh s1-$m-sh0 $m $S/s1.ids 0 idle $B "${C[@]}" Q4X_MISS_SPLIT=gpu Q4X_PREFILL_CPU_SHARE=0
        bash $H/run.sh s1-$m-sh1-b $m $S/s1.ids 0 idle $B "${C[@]}" Q4X_MISS_SPLIT=gpu
      done ;;
    i7)       # I7 with RAM hits: Strata's IQ2_XS profile seeds the arena (VRAM membership unchanged by load_profile)
      bash $H/run.sh s1-iq2-sh1-prof iq2 $S/s1.ids 0 idle $B "${C[@]}" Q4X_MISS_SPLIT=gpu Q4X_PROFILE=$STRATA_PROF ;;
    kl)       # KL set through the batched prefill (default arithmetic), Q5's three modes, share 1; share 0 in gpu
      for m in q8 iq2; do for mode in pg pc mx pg0; do for p in prose code chat spanish; do
        x=(); [ $mode = pg0 ] && x=(Q4X_PREFILL_CPU_SHARE=0)
        bash $H/run.sh kl-$m-$mode-$p $m kl:$p 0 idle $B "${C[@]}" Q4X_MISS_SPLIT=$(split $mode) "${x[@]}"
      done; done; done ;;
    kltok)    # diagnostic: the same KL set token by token in the default arithmetic (Q4X_PREFILL=0), gpu split
      for m in q8 iq2; do for p in prose code chat spanish; do
        bash $H/run.sh kl-$m-tok-$p $m kl:$p 0 idle $B "${C[@]}" Q4X_MISS_SPLIT=gpu Q4X_PREFILL=0
      done; done ;;
    cset)     # P3's C-set L1 pair on this tree (after Q8c's rope fix): exact mode, chunk 8192 (single shot) vs 64
      for c in 8192 64; do
        POSHASH=1 NGEN=1 bash $H/run.sh cset-iq2-l1-ex-c$c iq2 $PR/l1.ids 1 idle $B Q4X_VRAM_GB=8 Q4X_RAM_GB=5 \
            Q4X_DEVICE_MAX_GB=14.45 Q4X_MISS_SPLIT=gpu Q4X_PREFILL_EXACT=1 Q4X_PREFILL_CHUNK=$c
      done ;;
    *) echo "unknown group $g" ;;
  esac
done
echo plan-correct-done
