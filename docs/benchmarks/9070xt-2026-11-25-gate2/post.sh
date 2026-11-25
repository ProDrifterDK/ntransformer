#!/bin/bash
# Q12 (Q11's harness) runs after the gated cycles. usage: post.sh <step>...
#   mtpdiv  P512 alone, 128 tokens, the timed budgets, ionice idle, --dump-logits: plain vs MTP depth 3, and the
#           same pair with Q4X_PREFILL_CPU_SHARE=0 (attribution of a default-mode divergence); margin.py scores them
#   split   our split modes, non-gating: ob-hybrid ob-cpu oc-hybrid oc-cpu (gpu = the gated arms)
#   best    secondary table, each engine at its best inside the 16 GiB cap, interleaved, 2 cycles:
#           ours IQ2_XS MTP depth 3 + Q4X_HC_Q8=1 (approximate, labelled); Strata (a) with --prefill 512 (its #669
#           warning's advice for this RAM size)
#   od      Q8_0 MTP depth 3, 6 sessions (determinism with MTP on, Q8_0)
#   detfix  supplementary determinism: IQ2_XS plain and MTP with the VRAM tier fixed by Q4X_VRAM_GB=8.5, 6 sessions each
#   q8x     an extra Q8_0 pair (cycle 7) at the 14.20 cap
# Sessions go to sessions-post.jsonl (cycle numbers 100+).
set -u
H=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$H/../../.." && pwd)
BIN=${BIN:-/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q12/ntransformer-gate2}
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q12
export LOG=$O/sessions-post.jsonl Q8RAMGB=${Q8RAMGB:-8.85}
IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
PROF=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin
HEAD=/home/prodrifterdk/.hermes/workspaces/strata-data/mtp/mtp-q2_0.gguf
for st in "$@"; do
  case $st in
    mtpdiv)
      ids=$(python3 -I -c "import json,sys;print(','.join(map(str,[p for p in json.load(open(sys.argv[1])) if p['name']=='P512'][0]['ids'])))" \
            /home/prodrifterdk/.hermes/workspaces/strata-data/prompts/prompts.json)
      for v in plain mtp plain-sh0 mtp-sh0; do
        x=(); case $v in mtp*) x+=(Q4X_MTP_HEAD=$HEAD Q4X_MTP_DEPTH=3) ;; esac
        case $v in *sh0) x+=(Q4X_PREFILL_CPU_SHARE=0) ;; esac
        STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh q12-div-$v 900 \
          /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.34 Q4X_RAM_GB=9.87 \
          Q4X_PROFILE=$PROF Q4X_PROFILE_OUT=none "${x[@]}" $BIN -m $IQ --token-ids "$ids" -n 128 -c 4096 -t 0 -v \
          --dump-logits $O/div-$v.logits.f32 > /dev/null 2>&1
        rc=$?; cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-q12-div-$v.err $O/div-$v.err 2>/dev/null
        echo "div-$v rc=$rc sha $(sha256sum < $O/div-$v.logits.f32 | cut -c1-16) $(grep -o 'VRAM [0-9]* slots' $O/div-$v.err | head -1)"
        [ $rc = 3 ] && exit 3
      done
      NP=/home/prodrifterdk/.hermes/venvs/gguf-convert/bin/python
      $NP $H/../9070xt-2026-11-24-box-a2/margin.py $O/div-plain.logits.f32 $O/div-mtp.logits.f32 512
      $NP $H/../9070xt-2026-11-24-box-a2/margin.py $O/div-plain-sh0.logits.f32 $O/div-mtp-sh0.logits.f32 512 ;;
    split) bash $H/gate.sh 101 ob-hybrid ob-cpu oc-hybrid oc-cpu || exit $? ;;
    best)  for c in 102 103; do
             if [ $((c % 2)) = 0 ]; then a="best-strata best-ours"; else a="best-ours best-strata"; fi
             STRATA_EXTRA="--prefill 512" bash $H/gate.sh $c $a || exit $?
           done ;;
    detfix) for c in 121 122 123 124 125 126; do
              if [ $((c % 2)) = 0 ]; then a="oa-fix ob-fix"; else a="ob-fix oa-fix"; fi
              bash $H/gate.sh $c $a || exit $?
            done ;;
    q8x)   LOG=$O/sessions.jsonl bash $H/gate.sh 7 oc sc || exit $? ;;   # an extra Q8_0 pair at the 14.20 cap (cycle 1 ran at 14.34)
    od)    for c in 111 112 113 114 115 116; do bash $H/gate.sh $c od || exit $?; done ;;
    *) echo "unknown step $st" ;;
  esac
done
