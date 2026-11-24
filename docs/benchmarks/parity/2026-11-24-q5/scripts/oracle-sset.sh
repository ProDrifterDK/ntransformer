#!/bin/bash
# Q5: the IQ2_XS oracle's own S-set disagreement, measured as T2.2/P1 measured Q8_0's (S1-S5, 32 greedy tokens):
#   ub1-<s2..s5>  CPU oracle at -ub 1 (oracle-run.sh, --device none -t 6)
#   vk-<s1..s5>   Vulkan oracle (P1 recipe: -ngl 99 -ncmoe 48, -ub 512, STAGE_MEM=14G gpu-test-mem.sh)
# result_output only. Outputs dumps/q5/<p>-iq2xs-oracle-{cpu-ub1,vulkan}.
set -u
Q=/home/prodrifterdk/.hermes/workspaces/qwen38-engine
S=$Q/dumps/q5
M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
CPU=$Q/q4x-oracle-p1-cpu-dump-build/qwen4exp_dump
VK=$Q/q4x-oracle-p1-vulkan-dump-build/qwen4exp_dump
for job in "$@"; do
  IFS=- read -r k p <<< "$job"
  ids=$(tr -d '[] \n' < $Q/dumps/sset-prompts/$p.ids)
  echo "=== $job start $(date -Is) load $(cut -d' ' -f1-3 /proc/loadavg)"
  case $k in
    ub1) out=$S/$p-iq2xs-oracle-cpu-ub1; rm -rf $out
         /usr/bin/time -v bash $Q/oracle-run.sh $CPU -m $M --ids "$ids" --out $out --n-gen 32 -ub 1 \
             --filter 'result_output$' --device none -t 6 > $out.log 2>&1; rc=$? ;;
    vk)  out=$S/$p-iq2xs-oracle-vulkan; rm -rf $out
         STAGE_MEM=14G bash $Q/gpu-test-mem.sh q5-vks-$p 1500 /usr/bin/time -v /usr/bin/ionice -c 3 \
             $VK -m $M --ids "$ids" --out $out --n-gen 32 --filter 'result_output$' \
             --device Vulkan0 -ngl 99 -ncmoe 48 -t 6 > $out.log 2>&1; rc=$?
         [ $rc -eq 3 ] && { echo "ABORT file present, stopping"; exit 3; } ;;
  esac
  echo "=== $job exit $rc end $(date -Is)"
done
