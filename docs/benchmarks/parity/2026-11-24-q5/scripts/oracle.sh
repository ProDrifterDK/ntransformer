#!/bin/bash
# Q5 oracle runs (llama.cpp e6d624b9a). usage: oracle.sh <job>...
#   kl-cpu-<q8|iq2>-<prompt>   KL set prompt, CPU oracle (oracle-run.sh, --device none -t 6), -ub 512, --n-gen 0
#   kl-vk-<q8|iq2>-<prompt>    KL set prompt, Vulkan oracle (P1 recipe: -ngl 99 -ncmoe 48, -ub 512), --n-gen 0
#   sset-iq2-<s2..s5>          S-set prompt on IQ2_XS, CPU oracle, 32 greedy tokens (result_output only)
# Prompt-pass logits only (--filter 'result_output$'): mid-graph dumps would split the Vulkan graph.
# Outputs: KL dumps on the HDD ($H/kl-...), S-set dumps in dumps/q5/.
set -u
Q=/home/prodrifterdk/.hermes/workspaces/qwen38-engine
H=/media/prodrifterdk/hdd4tb/Resyst/hermes-cold/qwen38-dumps/q5
S=$Q/dumps/q5
KL=/home/prodrifterdk/Documentos/projects/ntransformer-q4x-p3w2-q5/docs/benchmarks/parity/2026-11-24-q5/kl-set.json
CPU=$Q/q4x-oracle-p1-cpu-dump-build/qwen4exp_dump
VK=$Q/q4x-oracle-p1-vulkan-dump-build/qwen4exp_dump
mkdir -p $H $S
model() {
  case $1 in
    q8)  echo /home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf ;;
    iq2) echo /home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf ;;
  esac
}
klids() { python3 -c "import json,sys;print(','.join(map(str,[p for p in json.load(open('$KL'))['prompts'] if p['name']=='$1'][0]['ids'])))"; }
for job in "$@"; do
  IFS=- read -r a b m p <<< "$job"
  echo "=== $job start $(date -Is) load $(cut -d' ' -f1-3 /proc/loadavg)"
  case "$a-$b" in
    kl-cpu)
      out=$H/kl-$m-$p-cpu; rm -rf $out
      /usr/bin/time -v bash $Q/oracle-run.sh $CPU -m $(model $m) --ids "$(klids $p)" --out $out --n-gen 0 \
          --filter 'result_output$' --device none -t 6 -ub 512 > $H/kl-$m-$p-cpu.log 2>&1
      rc=$? ;;
    kl-vk)
      out=$H/kl-$m-$p-vk; rm -rf $out
      STAGE_MEM=14G bash $Q/gpu-test-mem.sh q5-vk-$m-$p 1500 /usr/bin/time -v /usr/bin/ionice -c 3 \
          $VK -m $(model $m) --ids "$(klids $p)" --out $out --n-gen 0 --filter 'result_output$' \
          --device Vulkan0 -ngl 99 -ncmoe 48 -t 6 -ub 512 > $H/kl-$m-$p-vk.log 2>&1
      rc=$?
      for x in out err; do cp $Q/../rocm-trial/stage-q5-vk-$m-$p.$x $H/kl-$m-$p-vk.$x 2>/dev/null; done
      [ $rc -eq 3 ] && { echo "ABORT file present, stopping"; exit 3; } ;;
    sset-iq2)
      p=$m; out=$S/$p-iq2xs-oracle-cpu-g32; rm -rf $out
      ids=$(tr -d '[] \n' < $Q/dumps/sset-prompts/$p.ids)
      /usr/bin/time -v bash $Q/oracle-run.sh $CPU -m $(model iq2) --ids "$ids" --out $out --n-gen 32 \
          --filter 'result_output$' --device none -t 6 > $S/$p-iq2xs-oracle.log 2>&1
      rc=$? ;;
    *) echo "unknown job $job"; continue ;;
  esac
  echo "=== $job exit $rc end $(date -Is)"
done
