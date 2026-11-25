#!/bin/bash
# Lane x5 correctness: one engine run per line, S1 (32 tokens) or P512 (1 token), --dump-logits of every position,
# sha256 (first 16 hex). Q12 accept.sh's configuration (ionice idle, Q4X_RAM_GB=5, Q4X_DEVICE_MAX_GB=14.45, no
# profile). Failure modes and the line that catches each:
#   X1 the parity arithmetic moved               par-q8 = 12429824f2e34af5, par-iq2 = 6016aeec93501ea8 (recorded)
#   X2 stream batches moved the default bits     def-<p> (this lane) = base-<p> (d0616d2's binary), S1 and P512, IQ2_XS
#                                                and Q8_0 S1: staging changes where an expert is read from, never
#                                                its arithmetic (CPU share 0)
#   X3 Q4X_PREFILL_ADMIT=1 is not the old rule   admit-<p> = base-<p>
#   X4 the default follows the tier              def-v4-<p> = def-<p> (Q4X_VRAM_GB 4 vs 8)
#   X5 readers moved bits                        r6-P512 (Q4X_READERS=6) = def-P512
# usage: acc.sh <new_bin>       (exit 3: ABORT present)
set -u
new=$1
D=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
O=$D/x5/acc; mkdir -p $O
BASE=$D/q12/ntransformer-gate2
S1=$D/sset-prompts/s1.ids
P512=$O/p512.ids
python3 -I -c "import json,sys; d=[p for p in json.load(open(sys.argv[1])) if p['name']=='P512'][0]; open(sys.argv[2],'w').write(','.join(map(str,d['ids'])))" \
  /home/prodrifterdk/.hermes/workspaces/strata-data/prompts/prompts.json $P512 || exit 2
Q8=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
G=Q4X_MISS_SPLIT=gpu
p() {   # p <bin> <name> <iq|q8> <idsfile> <n> [VAR=value ...]
  local bin=$1 name=$2 m=$3 idf=$4 n=$5 M=$IQ; shift 5
  [ $m = q8 ] && M=$Q8
  STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh x5-acc-$name 900 \
    /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 Q4X_RAM_GB=5 Q4X_DEVICE_MAX_GB=14.45 Q4X_PROFILE=none \
    Q4X_PROFILE_OUT=none "$@" $bin -m $M --token-ids "$(tr -d '[] \n' < $idf)" -n $n -c 4096 -t 0 -v \
    --dump-logits $O/$name.logits.f32 > /dev/null
  local rc=$?
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-x5-acc-$name.err $O/$name.err 2>/dev/null
  [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
  echo "$name rc=$rc sha=$(sha256sum < $O/$name.logits.f32 | cut -c1-16) $(grep -o '[0-9]* readers' $O/$name.err | head -1) $(grep -o 'prefill chunk [0-9]* tokens at 0: [0-9.]* s' $O/$name.err | tail -1) $(grep -o 'read [0-9.]* GB, prefetch' $O/$name.err | tail -1)"
}
p $new par-q8 q8 $S1 32 Q4X_VRAM_GB=8 $G Q4X_ACT_Q8=1
p $new par-iq2 iq $S1 32 Q4X_VRAM_GB=8 $G Q4X_ACT_Q8=1
p $new def-q8-S1 q8 $S1 32 Q4X_VRAM_GB=6
p $BASE base-q8-S1 q8 $S1 32 Q4X_VRAM_GB=6
for pr in S1:$S1:32 P512:$P512:1; do
  IFS=: read n f k <<< "$pr"
  p $new def-$n iq $f $k Q4X_VRAM_GB=8
  p $BASE base-$n iq $f $k Q4X_VRAM_GB=8
  p $new admit-$n iq $f $k Q4X_VRAM_GB=8 Q4X_PREFILL_ADMIT=1
  p $new def-v4-$n iq $f $k Q4X_VRAM_GB=4
done
p $new r6-P512 iq $P512 1 Q4X_VRAM_GB=8 Q4X_READERS=6
exit 0
