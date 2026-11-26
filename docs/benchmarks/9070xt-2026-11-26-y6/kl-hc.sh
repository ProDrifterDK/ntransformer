#!/bin/bash
# y6: KL(ours || llama.cpp CPU) of the approximate Q4X_HC_Q8 mode on Q5's KL set (IQ2_XS; prose, code, chat,
# spanish; 1,989 prompt positions), next to Vulkan's and the exact default's (g5's gate-mode logits, same KL set and
# budgets). Engine runs: dumps/y6/hc.sh kl <bin> <tag> Q4X_HC_Q8=1 [Q4X_PREFILL=0] (ionice idle, RAM 5 GiB; the
# default's bits do not depend on the tier or the RAM size). Modes scored:
#   hc-batched  the batched prompt (the path the loop came from)
#   hc-token    Q4X_PREFILL=0: every prompt row through step(), the decode path's arithmetic
# usage: kl-hc.sh <batched tag> <token tag> <out dir>
set -u
bt=$1; tt=$2; A=$3; mkdir -p $A
R=$(cd "$(dirname "$0")/../../.." && pwd)
E=${HC_O:-/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y6/hc}   # g6: HC_O overridable
G=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/g5/kl
H=/media/prodrifterdk/hdd4tb/Resyst/hermes-cold/qwen38-dumps/q5
NP=/home/prodrifterdk/.hermes/venvs/gguf-convert/bin/python
specs=()
for p in prose code chat spanish; do
  specs+=(--kl $p:$H/kl-iq2-$p-cpu:$H/kl-iq2-$p-vk:vulkan)
  [ -f $G/kl-iq2-gate-$p.logits.f32 ] && specs+=(--kl $p:$H/kl-iq2-$p-cpu:$G/kl-iq2-gate-$p.logits.f32:exact)
  [ -f /media/prodrifterdk/hdd4tb/Resyst/hermes-cold/qwen38-dumps/g5/kl/kl-iq2-gate-$p.logits.f32 ] && [ ! -f $G/kl-iq2-gate-$p.logits.f32 ] && \
    specs+=(--kl $p:$H/kl-iq2-$p-cpu:/media/prodrifterdk/hdd4tb/Resyst/hermes-cold/qwen38-dumps/g5/kl/kl-iq2-gate-$p.logits.f32:exact)
  [ -f $E/hckl-$bt-$p.logits.f32 ] && specs+=(--kl $p:$H/kl-iq2-$p-cpu:$E/hckl-$bt-$p.logits.f32:hc-batched)
  [ -f $E/hckl-$tt-$p.logits.f32 ] && specs+=(--kl $p:$H/kl-iq2-$p-cpu:$E/hckl-$tt-$p.logits.f32:hc-token)
done
$NP $R/tools/qwen4exp_parity.py --out $A/kl-hc.full.json --engine-sha $(git -C $R rev-parse HEAD) --kl-baseline vulkan "${specs[@]}" > $A/kl-hc.txt 2>&1
echo "kl rc=$?"; cat $A/kl-hc.txt
