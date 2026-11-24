#!/bin/bash
# Q5 diagnostic: activation dumps (Q4X_DUMP, every tensor, all 20 positions) of the s1x12 prompt in
# parity-cpu, parity-gpu and mixed-fixed, to find the first tensor and position where the lanes differ.
set -u
Q=/home/prodrifterdk/.hermes/workspaces/qwen38-engine
H=/media/prodrifterdk/hdd4tb/Resyst/hermes-cold/qwen38-dumps/q5/eng
M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
BIN=/media/prodrifterdk/hdd4tb/Resyst/hermes-cold/qwen38-dumps/q5/bin/ntransformer-404501c
ids=$(python3 -c "import json;t=json.load(open('$Q/dumps/s1-oracle-cpu-g32/tokens.json'));print(','.join(map(str,t['prompt_ids']+t['gen_ids'][:12])))")
script=$H/q5-s1x12dump.sh; echo "#!/bin/bash" > $script
for md in pc pg mx; do
  case $md in pc) sp=cpu ;; pg) sp=gpu ;; mx) sp=hybrid ;; esac
  rm -rf $H/s1x12d-q8-$md
  echo "/usr/bin/env Q4X_IGNORE_EOS=1 Q4X_ACT_Q8=1 Q4X_MISS_SPLIT=$sp Q4X_VRAM_GB=6 Q4X_RAM_GB=5 Q4X_DEVICE_MAX_GB=14.45 Q4X_DUMP=$H/s1x12d-q8-$md $BIN -m $M --token-ids $ids -n 1 -t 0 -v --dump-logits $H/s1x12d-q8-$md.logits.f32 > $H/s1x12d-q8-$md.out 2> $H/s1x12d-q8-$md.err; echo \"s1x12d $md rc=\$?\"" >> $script
done
STAGE_MEM=16G bash $Q/gpu-test-mem.sh q5-s1x12d 1800 /usr/bin/ionice -c 3 /bin/bash $script
echo "dump rc=$?"
