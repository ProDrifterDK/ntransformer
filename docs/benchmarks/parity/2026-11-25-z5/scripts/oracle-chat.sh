#!/bin/bash
# CPU oracle per-op dump of the KL set's chat prompt (Q8_0, -ub 512, the KL reference's settings) for the
# per-op attribution of the batched prefill (Q4X_PREFILL_DUMP). Output on the HDD (about 3 GB).
set -u
Q=/home/prodrifterdk/.hermes/workspaces/qwen38-engine
R=/home/prodrifterdk/Documentos/projects/ntransformer-q4x-p3w5-z
p=${1:-chat}
OUT=/media/prodrifterdk/hdd4tb/Resyst/hermes-cold/qwen38-dumps/z5/oracle-$p
CPU=$Q/q4x-oracle-p1-cpu-dump-build/qwen4exp_dump
M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
ids=$(python3 -I -c "import json,sys;print(','.join(map(str,[q for q in json.load(open(sys.argv[1]))['prompts'] if q['name']==sys.argv[2]][0]['ids'])))" $R/docs/benchmarks/parity/2026-11-24-q5/kl-set.json $p)
rm -rf $OUT; mkdir -p $(dirname $OUT)
F='(ple_embd|ple_gate|ple_gated_value|ple_conv_out|hc_combine|hc_mixed|linear_attn_qkv_mixed|z|conv_output_silu|q_conv_predelta|k_conv_predelta|beta_sigmoid|gate|final_output|linear_attn_out|attn_gated|attn_output|ffn_moe_topk|ffn_moe_weights_norm|ffn_out|result_output)(-[0-9]+)?$'
bash $Q/oracle-run.sh $CPU -m $M --ids "$ids" --out $OUT --n-gen 0 --filter "$F" --filter 'Qcur_full-[0-9]+$' \
  --device none -t 12 -ub 512 > $OUT.log 2>&1
echo "oracle $p rc=$? $(date +%T)"
cmp $OUT/result_output.bin /media/prodrifterdk/hdd4tb/Resyst/hermes-cold/qwen38-dumps/q5/kl-q8-$p-cpu/result_output.bin \
  && echo "result_output equals the KL reference (dumping does not change the oracle's bits)"
