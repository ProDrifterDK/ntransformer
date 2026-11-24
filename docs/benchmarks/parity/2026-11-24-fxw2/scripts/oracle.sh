#!/bin/bash
# fxw2 oracle runs (llama.cpp e6d624b9a, P1's dump builds), result_output only. usage: oracle.sh <job>...
#   ub512-iq2-<s1..s5>   IQ2_XS S-set prompt, CPU oracle at its default -ub 512, 32 greedy tokens
#   ub1-iq2-<s1..s5>     the same at -ub 1
#   vk-iq2-<s1..s5>      the same on Vulkan (P1 recipe: -ngl 99 -ncmoe 48, default -ub 512, STAGE_MEM=14G)
#   ub512-q8-<s1..s5>    Q8_0 S-set prompt, CPU oracle at -ub 512 (box-reproducibility check of P1's dumps)
#   klcpu-<q8|iq2>-<prompt>  KL set prompt, CPU oracle -ub 512, --n-gen 0 (box-reproducibility check of Q5's)
#   klvk-<q8|iq2>-<prompt>   KL set prompt, Vulkan oracle, --n-gen 0
# CPU runs: oracle-run.sh, --device none -t 12 (Box A2). Outputs dumps/fxw2/<job>.
set -u
Q=/home/prodrifterdk/.hermes/workspaces/qwen38-engine
O=$Q/dumps/fxw2
R=$(cd "$(dirname "$0")/../../../../.." && pwd)
KL=$R/docs/benchmarks/parity/2026-11-24-q5/kl-set.json
CPU=$Q/q4x-oracle-p1-cpu-dump-build/qwen4exp_dump
VK=$Q/q4x-oracle-p1-vulkan-dump-build/qwen4exp_dump
mkdir -p $O
model() {
  case $1 in
    q8)  echo /home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf ;;
    iq2) echo /home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf ;;
  esac
}
klids() { python3 -c "import json;print(','.join(map(str,[p for p in json.load(open('$KL'))['prompts'] if p['name']=='$1'][0]['ids'])))"; }
for job in "$@"; do
  IFS=- read -r k m p <<< "$job"
  out=$O/$job; rm -rf $out
  echo "=== $job start $(date -Is) load $(cut -d' ' -f1-3 /proc/loadavg) vram_used $(cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | tr '\n' ' ')"
  case $k in
    ub512|ub1)
      ids=$(tr -d '[] \n' < $Q/dumps/sset-prompts/$p.ids); ub=512; [ $k = ub1 ] && ub=1
      /usr/bin/time -v bash $Q/oracle-run.sh $CPU -m $(model $m) --ids "$ids" --out $out --n-gen 32 -ub $ub \
          --filter 'result_output$' --device none -t 12 > $out.log 2>&1; rc=$? ;;
    vk)
      ids=$(tr -d '[] \n' < $Q/dumps/sset-prompts/$p.ids)
      STAGE_MEM=14G bash $Q/gpu-test-mem.sh fxw2-$job 1500 /usr/bin/time -v /usr/bin/ionice -c 3 \
          $VK -m $(model $m) --ids "$ids" --out $out --n-gen 32 --filter 'result_output$' \
          --device Vulkan0 -ngl 99 -ncmoe 48 -t 12 > $out.log 2>&1; rc=$? ;;
    klcpu)
      /usr/bin/time -v bash $Q/oracle-run.sh $CPU -m $(model $m) --ids "$(klids $p)" --out $out --n-gen 0 \
          --filter 'result_output$' --device none -t 12 -ub 512 > $out.log 2>&1; rc=$? ;;
    klvk)
      STAGE_MEM=14G bash $Q/gpu-test-mem.sh fxw2-$job 1500 /usr/bin/time -v /usr/bin/ionice -c 3 \
          $VK -m $(model $m) --ids "$(klids $p)" --out $out --n-gen 0 --filter 'result_output$' \
          --device Vulkan0 -ngl 99 -ncmoe 48 -t 12 -ub 512 > $out.log 2>&1; rc=$? ;;
    *) echo "unknown job $job"; continue ;;
  esac
  echo "=== $job exit $rc end $(date -Is) sha $(sha256sum < $out/result_output.bin 2>/dev/null | cut -c1-16)"
  [ $rc -eq 3 ] && { echo "ABORT file present, stopping"; exit 3; }
done
exit 0
