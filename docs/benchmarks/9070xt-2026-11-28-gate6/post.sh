#!/bin/bash
# g8 (gate 6, wave 7): g6's post.sh (9070xt-2026-11-26-gate4); gate.sh is g7's (the same protocol) with names g8-*, outputs in dumps/g8, binary dumps/g8/ntransformer-g8 (merged 87ac469). Only names and paths changed; the older text follows.
# g5 (Q12's post.sh, names g6-*): runs around the gated cycles. usage: post.sh <step>...
#   mtpdiv  MTP exactness in the default mode: S1, S2 and P512 alone, 128 tokens, the timed budgets, ionice idle,
#           --dump-logits: plain vs the planner's MTP choice (head given) vs forced depth 3; margin.py scores each
#           MTP run against plain (first byte-different row, first different token and its margin). Correctness.
#   split   our split modes, non-gating: ob-hybrid ob-cpu oc-hybrid oc-cpu (gpu = the gated arms), pinned RAM = the
#           median of the gate's Strata copies per file (RAMGB_FIXED_iq2 / _q8 from the gate's copy files)
#   best    secondary table, each engine at its best inside the 16 GiB cap, interleaved, 2 cycles:
#           ours IQ2_XS MTP depth 3 + Q4X_HC_Q8=1 (approximate, labelled); Strata (a) with --prefill 512
# Gate-type sessions go to sessions-post.jsonl (cycle numbers 100+).
set -u
H=$(cd "$(dirname "$0")" && pwd)
BIN=${BIN:-/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/g8/ntransformer-g8}
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/g8
export LOG=$O/sessions-post.jsonl BIN
IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
PROF=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin
HEAD=/home/prodrifterdk/.hermes/workspaces/strata-data/mtp/mtp-q2_0.gguf
NP=/home/prodrifterdk/.hermes/venvs/gguf-convert/bin/python
medcopy() {   # median of the gate's Strata copies (cycles 1+) of the given arms, minus 0.13, capped at 9.87
  python3 -I - "$O/copy" "$@" <<'EOF'
import os, statistics, sys
d, arms = sys.argv[1], sys.argv[2:]
v = [float(open(os.path.join(d, f)).read()) for f in os.listdir(d)
     if f.split('-', 1)[1] in arms and f.startswith('c') and f.split('-')[0][1:].isdigit() and 1 <= int(f.split('-')[0][1:]) < 100]
print('%.2f' % min(9.87, statistics.median(v) - 0.13) if v else '')
EOF
}
for st in "$@"; do
  case $st in
    mtpdiv)
      for pr in S1 S2 P512; do
        ids=$(python3 -I -c "import json,sys;print(','.join(map(str,[p for p in json.load(open(sys.argv[1])) if p['name']==sys.argv[2]][0]['ids'])))" \
              /home/prodrifterdk/.hermes/workspaces/strata-data/prompts/prompts.json $pr)
        np=$(echo $ids | tr ',' '\n' | wc -l)
        for v in plain op mtp3; do
          x=(); case $v in op) x=(Q4X_MTP_HEAD=$HEAD) ;; mtp3) x=(Q4X_MTP_HEAD=$HEAD Q4X_MTP_DEPTH=3) ;; esac
          n=div-$pr-$v
          bash $H/memwait.sh 13.5
          STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh g8-$n 900 \
            /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.34 Q4X_RAM_GB=9.87 \
            Q4X_PROFILE=$PROF Q4X_PROFILE_OUT=none "${x[@]}" $BIN -m $IQ --token-ids "$ids" -n 128 -c 4096 -t 0 -v \
            --dump-logits $O/$n.logits.f32 > /dev/null 2>&1
          rc=$?; cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-g8-$n.err $O/$n.err 2>/dev/null
          echo "$n rc=$rc sha $(sha256sum < $O/$n.logits.f32 | cut -c1-16) $(grep -o 'VRAM [0-9]* slots' $O/$n.err | head -1) $(grep -o 'drafts offered [0-9]*, accepted [0-9]*' $O/$n.err | tail -1)"
          [ $rc = 3 ] && exit 3
        done
        for v in op mtp3; do
          echo "margin $pr plain vs $v: $($NP $H/../9070xt-2026-11-24-box-a2/margin.py $O/div-$pr-plain.logits.f32 $O/div-$pr-$v.logits.f32 $np 2>&1 | tr '\n' ' ')"
        done
        rm -f $O/div-$pr-*.logits.f32
      done ;;
    split) export RAMGB_FIXED_iq2=$(medcopy sb) RAMGB_FIXED_q8=$(medcopy sc)
           echo "split: pinned iq2 $RAMGB_FIXED_iq2 q8 $RAMGB_FIXED_q8 (median gate Strata copy - 0.13)"
           bash $H/gate.sh 101 ob-hybrid ob-cpu oc-hybrid oc-cpu || exit $? ;;
    best)  for c in 102 103; do
             if [ $((c % 2)) = 0 ]; then a="best-strata best-ours"; else a="best-ours best-strata"; fi
             STRATA_EXTRA="--prefill 512" bash $H/gate.sh $c $a || exit $?
           done ;;
    *) echo "unknown step $st" ;;
  esac
done
