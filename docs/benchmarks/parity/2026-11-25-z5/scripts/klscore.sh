#!/bin/bash
# z5 KL scoring: Vulkan baseline + each tag (files $E/<tag>-<prompt>.logits.f32 that exist), Q5's CPU reference.
# usage: klscore.sh <out.txt> <file q8|iq2> <tag>...
set -u
out=$1; m=$2; shift 2
E=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/z5/kl
H=/media/prodrifterdk/hdd4tb/Resyst/hermes-cold/qwen38-dumps/q5
R=/home/prodrifterdk/Documentos/projects/ntransformer-q4x-p3w5-z
NP=/home/prodrifterdk/.hermes/venvs/gguf-convert/bin/python
specs=()
for p in prose code chat spanish; do
  specs+=(--kl $p:$H/kl-$m-$p-cpu:$H/kl-$m-$p-vk:vulkan)
  for t in "$@"; do [ -f $E/$t-$p.logits.f32 ] && specs+=(--kl $p:$H/kl-$m-$p-cpu:$E/$t-$p.logits.f32:$t); done
done
$NP $R/tools/qwen4exp_parity.py --out ${out%.txt}.json --engine-sha none --kl-baseline vulkan "${specs[@]}" > $out 2>&1
echo "rc=$?" >> $out
cat $out
