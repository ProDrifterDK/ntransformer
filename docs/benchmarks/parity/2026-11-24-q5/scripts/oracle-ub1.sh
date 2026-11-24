#!/bin/bash
# Q5 diagnostic: llama.cpp CPU oracle of a KL set prompt on the one-token decode path (-ub 1), the same
# path our engine takes for prompts (token by token). usage: oracle-ub1.sh <q8|iq2>-<prompt>...
set -u
Q=/home/prodrifterdk/.hermes/workspaces/qwen38-engine
H=/media/prodrifterdk/hdd4tb/Resyst/hermes-cold/qwen38-dumps/q5
KL=/home/prodrifterdk/Documentos/projects/ntransformer-q4x-p3w2-q5/docs/benchmarks/parity/2026-11-24-q5/kl-set.json
CPU=$Q/q4x-oracle-p1-cpu-dump-build/qwen4exp_dump
for job in "$@"; do
  IFS=- read -r m p <<< "$job"
  case $m in
    q8)  M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf ;;
    iq2) M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf ;;
  esac
  ids=$(python3 -c "import json;print(','.join(map(str,[x for x in json.load(open('$KL'))['prompts'] if x['name']=='$p'][0]['ids'])))")
  out=$H/kl-$m-$p-cpu-ub1; rm -rf $out
  echo "=== $job ub1 start $(date -Is) load $(cut -d' ' -f1-3 /proc/loadavg)"
  /usr/bin/time -v bash $Q/oracle-run.sh $CPU -m $M --ids "$ids" --out $out --n-gen 0 \
      --filter 'result_output$' --device none -t 6 -ub 1 > $out.log 2>&1
  echo "=== $job ub1 exit $? end $(date -Is)"
done
