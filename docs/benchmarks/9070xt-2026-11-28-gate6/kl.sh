#!/bin/bash
# g8 (gate 6, wave 7): g6's kl.sh (9070xt-2026-11-26-gate4) with names g8-*, outputs in dumps/g8, binary dumps/g8/ntransformer-g8 (merged 87ac469). Only names and paths changed; the older text follows.
# g5 quality gate (Q12 kl.sh, names g6-kl-*, dumps/g6/kl): KL(ours || llama.cpp CPU) <= KL(llama.cpp Vulkan || llama.cpp CPU) on Q5's fixed KL set
# (docs/benchmarks/parity/2026-11-24-q5/kl-set.json: prose, code, chat, spanish; 1,989 prompt positions), on the
# merged tree. References: Q5's CPU (-ub 512) and Vulkan dumps (reproduced byte for byte on Box A2 by fxw2).
# Modes:
#   gate  ours' exact default at the timed budgets (gate.sh: Q4X_VRAM_GB=9.95, device 14.34, pinned 9.87 GiB,
#         Strata's expert profile): the batched prefill, default arithmetic (prompt CPU share 0 since det)
#   par   Q8_0 parity mode Q4X_ACT_Q8=1 (token path), same budgets
# ionice idle (correctness run), -n 0: the logits of every prompt position.
# usage: kl.sh <binary> run [gate|par]... ; kl.sh <repo> score <outdir>
set -u
E=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/g8/kl; mkdir -p $E
H=/media/prodrifterdk/hdd4tb/Resyst/hermes-cold/qwen38-dumps/q5
R=$(cd "$(dirname "$0")/../../.." && pwd)
PROF=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin
model() { case $1 in
  q8)  echo /home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf ;;
  iq2) echo /home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf ;;
esac; }
if [ "$2" = run ]; then
  bin=$1; shift 2
  for mode in "$@"; do
    files="q8 iq2"; x=(); [ $mode = par ] && { files=q8; x=(Q4X_ACT_Q8=1); }
    for m in $files; do for p in prose code chat spanish; do
      n=kl-$m-$mode-$p
      ids=$(python3 -I -c "import json,sys;print(','.join(map(str,[q for q in json.load(open(sys.argv[1]))['prompts'] if q['name']==sys.argv[2]][0]['ids'])))" $R/docs/benchmarks/parity/2026-11-24-q5/kl-set.json $p)
      # g5: a run whose logits and rc-0 log are already there is reused (the KL runs went ahead in their own unit
      # while the runbook waited for the desktop's VRAM; the bits do not depend on the tier and KL has no MTP)
      if [ -s $E/$n.logits.f32 ] && grep -q 'stage g8-'$n' rc=0' $E/$n.stage 2>/dev/null; then
        echo "$n reused sha $(sha256sum < $E/$n.logits.f32 | cut -c1-16)"; continue
      fi
      bash $(dirname "$0")/memwait.sh 13.5 ${KL_VRAM_MAX:-3.5}
      STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh g8-$n 1500 \
        /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.34 Q4X_RAM_GB=9.87 \
        Q4X_PROFILE=$PROF Q4X_PROFILE_OUT=none "${x[@]}" $bin -m $(model $m) --token-ids "$ids" -n 0 -c 4096 -t 0 -v \
        --dump-logits $E/$n.logits.f32 > $E/$n.stage 2>&1
      rc=$?
      cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-g8-$n.err $E/$n.err 2>/dev/null
      echo "$n rc=$rc sha $(sha256sum < $E/$n.logits.f32 | cut -c1-16)"
      [ $rc = 3 ] && exit 3
    done; done
  done
  exit 0
fi
A=$3; mkdir -p $A
NP=/home/prodrifterdk/.hermes/venvs/gguf-convert/bin/python
for m in q8 iq2; do
  specs=()
  for p in prose code chat spanish; do
    specs+=(--kl $p:$H/kl-$m-$p-cpu:$H/kl-$m-$p-vk:vulkan)
    for mode in gate par; do [ -f $E/kl-$m-$mode-$p.logits.f32 ] && specs+=(--kl $p:$H/kl-$m-$p-cpu:$E/kl-$m-$mode-$p.logits.f32:$mode); done
  done
  $NP $R/tools/qwen4exp_parity.py --out $E/kl-$m.full.json --engine-sha $(git -C $R rev-parse HEAD) --kl-baseline vulkan "${specs[@]}" > $A/kl-$m.txt 2>&1
  echo "kl $m rc=$?"; cat $A/kl-$m.txt
  python3 -I -c "
import json,sys
d=json.load(open(sys.argv[1]))
for e in d['entries']:
    e.pop('kl_test_ref', None); e.pop('kl_ref_test', None)
json.dump(d, open(sys.argv[2], 'w'), indent=1)" $E/kl-$m.full.json $A/kl-$m.json
done
