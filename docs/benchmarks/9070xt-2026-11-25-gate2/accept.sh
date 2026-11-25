#!/bin/bash
# Q12 acceptance on the merged tree (feature/q4x-p3w4-x + feature/q4x-p3w4-y), before the gate: one engine run per
# line, S1 (32 tokens) or P512 (1 token), --dump-logits of every position, sha256 (first 16 hex). Correctness runs:
# ionice idle, Q4X_RAM_GB=5, Q4X_DEVICE_MAX_GB=14.45, no profile (det/pfx probe config).
# Failure modes and the line that catches each:
#   A1 the parity arithmetic moved                 par-q8 = 12429824f2e34af5, par-iq2 = 6016aeec93501ea8 (recorded)
#   A2 the token-path default moved                tok = 53cb28b3d00dbe34 (q7c; det D2, pfx C2)
#   A3 merge: kl8's Q8_0 prefill lost or changed   q8def (merged) = kl8 v1 at Q4X_PREFILL_CPU_SHARE=0 (Q8_0 has no
#                                                  grouped-kernel layers, so pfx cannot move it; det's share 0 is set)
#   A4 merge: pfx's grouped experts lost/changed   iq2-q8off (merged, Q4X_PREFILL_Q8=0) = pfx v1 default, S1 and P512
#   A5 merge: the old prefill path broke           f16-old (merged, MOE=f16 PREDICT=0 Q8=0) = Q11's binary at share 0
#   A6 Q4X_PREFILL_Q8=0 restores Q8a's bits        q8-q8off (merged) = Q11's binary Q8_0 at share 0
#   A7 default bits follow the tier (det D3, C5)   def-v8 = def-v6 = def-v4 (S1, P512), def-v6-mtp = def-v6 (S1),
#                                                  q8def-v6 = q8def-v4
#   A8 prediction / prefetch moves bits (pfx C4)   nopred = def-v8 (S1, P512)
#   A9 chunk invariance (I6, pfx C7)               exact-c64 = exact-c512 (P512)
#   A10 bite: the opt-in CPU share follows the tier share1-v6 != share1-v8 (det D4)
# usage: accept.sh <merged_bin>       (exit 3: ABORT present)
set -u
new=$1
D=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
O=$D/q12/acc; mkdir -p $O
F=/home/prodrifterdk/.hermes/workspaces/fanout/qwen4exp-p3w4-20261125
BASE=$F/kl8/attempts/attempt-0001/outputs/bin/base/ntransformer   # 14032151252767fa = Q11's gate binary (ca1eb4f)
KL8=$F/kl8/attempts/attempt-0001/outputs/bin/v1/ntransformer      # 01a111461479855e = ae9c59e
PFX=$D/pfx/ntransformer-v1                                        # 8a07d56462704a58 = 2cc1730
S1=$D/sset-prompts/s1.ids
P512=$O/p512.ids
python3 -I -c "import json,sys; d=[p for p in json.load(open(sys.argv[1])) if p['name']=='P512'][0]; open(sys.argv[2],'w').write(','.join(map(str,d['ids'])))" \
  /home/prodrifterdk/.hermes/workspaces/strata-data/prompts/prompts.json $P512 || exit 2
Q8=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
MT="Q4X_MTP_HEAD=/home/prodrifterdk/.hermes/workspaces/strata-data/mtp/mtp-q2_0.gguf Q4X_MTP_DEPTH=3"
G=Q4X_MISS_SPLIT=gpu
p() {   # p <bin> <name> <iq|q8> <idsfile> <n> [VAR=value ...]
  local bin=$1 name=$2 m=$3 idf=$4 n=$5 M=$IQ; shift 5
  [ $m = q8 ] && M=$Q8
  STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh q12-acc-$name 900 \
    /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 Q4X_RAM_GB=5 Q4X_DEVICE_MAX_GB=14.45 Q4X_PROFILE=none \
    Q4X_PROFILE_OUT=none "$@" $bin -m $M --token-ids "$(tr -d '[] \n' < $idf)" -n $n -c 4096 -t 0 -v \
    --dump-logits $O/$name.logits.f32 > /dev/null
  local rc=$?
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-q12-acc-$name.err $O/$name.err 2>/dev/null
  [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
  echo "$name rc=$rc sha=$(sha256sum < $O/$name.logits.f32 | cut -c1-16) $(grep -o 'expert tiers ([^)]*): VRAM [0-9]* slots' $O/$name.err | head -1) $(grep -o 'device used peak [0-9.]* GB' $O/$name.err | tail -1)"
}
p $new par-q8 q8 $S1 32 Q4X_VRAM_GB=8 $G Q4X_ACT_Q8=1
p $new par-iq2 iq $S1 32 Q4X_VRAM_GB=8 $G Q4X_ACT_Q8=1
p $new tok iq $S1 32 Q4X_VRAM_GB=8 $G Q4X_PREFILL=0
p $new q8def-v6 q8 $S1 32 Q4X_VRAM_GB=6
p $KL8 kl8-q8def-sh0 q8 $S1 32 Q4X_VRAM_GB=6 Q4X_PREFILL_CPU_SHARE=0
p $new q8-q8off q8 $S1 32 Q4X_VRAM_GB=6 Q4X_PREFILL_Q8=0
p $BASE base-q8-sh0 q8 $S1 32 Q4X_VRAM_GB=6 Q4X_PREFILL_CPU_SHARE=0
p $new q8def-v4 q8 $S1 32 Q4X_VRAM_GB=4
for pr in S1:$S1:32 P512:$P512:1; do
  IFS=: read n f k <<< "$pr"
  p $new def-v8-$n iq $f $k Q4X_VRAM_GB=8
  p $new def-v6-$n iq $f $k Q4X_VRAM_GB=6
  p $new def-v4-$n iq $f $k Q4X_VRAM_GB=4
  p $new nopred-$n iq $f $k Q4X_VRAM_GB=8 Q4X_PREFILL_PREDICT=0
  p $new iq2-q8off-$n iq $f $k Q4X_VRAM_GB=8 Q4X_PREFILL_Q8=0
  p $PFX pfx-def-$n iq $f $k Q4X_VRAM_GB=8
  p $new f16-old-$n iq $f $k Q4X_VRAM_GB=8 Q4X_PREFILL_MOE=f16 Q4X_PREFILL_PREDICT=0 Q4X_PREFILL_Q8=0
  p $BASE base-sh0-$n iq $f $k Q4X_VRAM_GB=8 Q4X_PREFILL_CPU_SHARE=0
done
p $new def-v6-mtp-S1 iq $S1 32 Q4X_VRAM_GB=6 $MT
p $new exact-c512 iq $P512 1 Q4X_VRAM_GB=8 Q4X_PREFILL_EXACT=1
p $new exact-c64 iq $P512 1 Q4X_VRAM_GB=8 Q4X_PREFILL_EXACT=1 Q4X_PREFILL_CHUNK=64
p $new share1-v8 iq $S1 32 Q4X_VRAM_GB=8 Q4X_PREFILL_CPU_SHARE=1
p $new share1-v6 iq $S1 32 Q4X_VRAM_GB=6 Q4X_PREFILL_CPU_SHARE=1
exit 0
