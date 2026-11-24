#!/bin/bash
# Q5 diagnostic of the Q8_0 mixed-fixed S1 divergence at step 12 (oracle margin 3.15): the 20-token prompt
# S1 + the oracle's first 12 generated ids, fed teacher-forced to every mode and to the oracle.
# usage: s1x12.sh engine | oracle-ub512 | oracle-ub1
set -u
Q=/home/prodrifterdk/.hermes/workspaces/qwen38-engine
S=$Q/dumps/q5
H=/media/prodrifterdk/hdd4tb/Resyst/hermes-cold/qwen38-dumps/q5/eng
M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
BIN=/media/prodrifterdk/hdd4tb/Resyst/hermes-cold/qwen38-dumps/q5/bin/ntransformer-404501c
CPU=$Q/q4x-oracle-p1-cpu-dump-build/qwen4exp_dump
ids=$(python3 -c "import json;t=json.load(open('$Q/dumps/s1-oracle-cpu-g32/tokens.json'));print(','.join(map(str,t['prompt_ids']+t['gen_ids'][:12])))")
echo "ids $ids"
case $1 in
  engine)
    script=$H/q5-s1x12.sh; echo "#!/bin/bash" > $script
    for r in pc-a pg-a mx-a mx-b pc-b; do
      md=${r%-*}; case $md in pc) sp=cpu ;; pg) sp=gpu ;; mx) sp=hybrid ;; esac
      echo "/usr/bin/env Q4X_IGNORE_EOS=1 Q4X_ACT_Q8=1 Q4X_MISS_SPLIT=$sp Q4X_VRAM_GB=6 Q4X_RAM_GB=5 Q4X_DEVICE_MAX_GB=14.45 $BIN -m $M --token-ids $ids -n 1 -t 0 -v --dump-logits $H/s1x12-q8-$r.logits.f32 > $H/s1x12-q8-$r.out 2> $H/s1x12-q8-$r.err; echo \"s1x12 $r rc=\$?\"" >> $script
    done
    STAGE_MEM=16G bash $Q/gpu-test-mem.sh q5-s1x12 1800 /usr/bin/ionice -c 3 /bin/bash $script ;;
  oracle-ub512)
    bash $Q/oracle-run.sh $CPU -m $M --ids "$ids" --out $S/s1x12-q8-oracle-cpu --n-gen 0 --filter 'result_output$' --device none -t 6 > $S/s1x12-q8-oracle-cpu.log 2>&1 ;;
  oracle-ub1)
    bash $Q/oracle-run.sh $CPU -m $M --ids "$ids" --out $S/s1x12-q8-oracle-cpu-ub1 --n-gen 0 -ub 1 --filter 'result_output$' --device none -t 6 > $S/s1x12-q8-oracle-cpu-ub1.log 2>&1 ;;
esac
echo "$1 rc=$?"
