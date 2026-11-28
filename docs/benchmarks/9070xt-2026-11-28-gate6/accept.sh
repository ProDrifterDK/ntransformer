#!/bin/bash
# g8 (gate 6, wave 7): g6's accept.sh (9070xt-2026-11-26-gate4), A1-A15 and every recorded sha unchanged with names g8-*, outputs in dumps/g8, binary dumps/g8/ntransformer-g8 (merged 87ac469). Only names and paths changed; the older text follows.
# g6 acceptance on the merged tree (feature/qwen4exp at d9228f3 + feature/q4x-p3w6-x, -y, -s), before the gates:
# g5's accept.sh A1-A12 unchanged (every recorded sha is g5's: wave 6 claims no default-bit change), plus the merge
# checks A13-A15 for this wave. g5's text:
# one engine run per line, S1 (32 tokens) or P512 (1 token), --dump-logits of every position, sha256 (first 16 hex),
# compared with the recorded value. Correctness runs: ionice idle, Q4X_RAM_GB=5, Q4X_DEVICE_MAX_GB=14.45, no profile
# (Q12 accept.sh's configuration). Failure modes and the line that catches each:
#   A1 the parity arithmetic moved                 par-q8 = 12429824f2e34af5, par-iq2 = 6016aeec93501ea8 (recorded)
#   A2 the token-path default moved                tok = 53cb28b3d00dbe34
#   A3 merge: z5's Q8_0 prefill lost or changed    q8def-v6 = q8def-v4 = 04c6fe8e573c34db (z5's binary, acc.txt)
#   A4 merge: z5's shared ops on IQ2_XS changed    def-v8-S1 = 6a48508206a61cdc (z5 acc.txt), def-v8-P512 = z5's
#                                                  binary on P512 (run here: z5-def-v8-P512)
#   A5 Q4X_PREFILL_Q8=0 restores the old bits      q8-q8off = c04eeb2ba8cee6e2, iq2-q8off-S1 = 3845dad5029c7b04,
#                                                  iq2-q8off-P512 = afc085495f1b42a8 (Q12 accept: pfx default)
#   A6 the old prefill path (y5's t2 arm) broke    f16-old-S1 = 2c46696977198c04, f16-old-P512 = 589de46f78bd6ded
#                                                  (Q11's binary at share 0, Q12 accept)
#   A7 default bits follow the tier (det, y5)      def-v6 = def-v4 = def-v8 (S1, P512); q8def-v4 = q8def-v6
#   A8 prediction moves bits (pfx, x5)             nopred = def-v8 (S1, P512)
#   A9 chunk invariance (I6)                       exact-c64 = exact-c512 = 8953ad935b0dfcb7 (z5 acc.txt)
#   A10 x5's prompt-read options move bits         admit1 (Q4X_PREFILL_ADMIT=1), keep0 (KEEP_TOKENS=0), merge0
#                                                  (Q4X_READ_MERGE_KB=0), r6 (Q4X_READERS=6) = def-v8 (P512; admit1 S1 too)
#   A11 y5's planner MTP not exact / not on        def-op-S1 = def-oa-S1 (forced depth 3) = def-v8-S1, and op's log
#                                                  names "MTP depth 3: predicted"
#   A12 MTP in parity-gpu not exact (y5)           par-q8-mtp = par-q8, par-iq2-mtp = par-iq2, drafts accepted > 0
#   A13 merge: the hc_mix resolution (y6's FP16 mixer path for Q4X_HC_Q8 + s6's inj_type()) changed the approximate
#       mode's bits                                hcq8-S1 = hcq8-P512's partner on y6's final binary (59e26fdd88a789b0):
#                                                  hcq8-S1 = y6-hcq8-S1, hcq8-P512 = y6-hcq8-P512
#   A14 x6's diagnostics / rank windows move bits  rank-P512 (Strata's profile, both rank windows 100000, both traces
#                                                  on) = prof-P512 = def-v8-P512 (x6 acc.sh C3; S1 too)
#   A15 x6's Q4X_PREFILL_CANCEL changes bits       cancel0-P512 (Q4X_PREFILL_CANCEL=0) = def-v8-P512; q8-cancel0 = q8def-v6
#   bite: merge mutants (mutant.sh): M1 drops s6's inj_type() for the separate inject rows (serve E2E fnvs move),
#         M2 drops y6's FP16 mixer path under Q4X_HC_Q8 (A13 moves)
# usage: accept.sh <merged_bin>       (exit 3: ABORT present)
set -u
new=$1
D=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
O=${ACC_O:-$D/g8/acc}; mkdir -p $O
Y6=$D/y6/ntransformer-final   # 59e26fdd88a789b0 (a66bfc8 + docs)
PROF=Q4X_PROFILE=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin
W="Q4X_RAM_RANK_WINDOW=100000 Q4X_VRAM_RANK_WINDOW=100000"
Z5=/home/prodrifterdk/.hermes/workspaces/fanout/qwen4exp-p3w5-20261125/z5/attempts/attempt-0001/outputs/bin/n   # aff53fb2461de20c = d7be235
S1=$D/sset-prompts/s1.ids
P512=$O/p512.ids
python3 -I -c "import json,sys; d=[p for p in json.load(open(sys.argv[1])) if p['name']=='P512'][0]; open(sys.argv[2],'w').write(','.join(map(str,d['ids'])))" \
  /home/prodrifterdk/.hermes/workspaces/strata-data/prompts/prompts.json $P512 || exit 2
Q8=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
HEAD=Q4X_MTP_HEAD=/home/prodrifterdk/.hermes/workspaces/strata-data/mtp/mtp-q2_0.gguf
G=Q4X_MISS_SPLIT=gpu
declare -A SHA
p() {   # p <bin> <name> <iq|q8> <idsfile> <n> [VAR=value ...]
  local bin=$1 name=$2 m=$3 idf=$4 n=$5 M=$IQ; shift 5
  [ $m = q8 ] && M=$Q8
  bash $(dirname "$0")/memwait.sh 9.5
  STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh g8-acc-$name 900 \
    /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 Q4X_RAM_GB=5 Q4X_DEVICE_MAX_GB=14.45 Q4X_PROFILE=none \
    Q4X_PROFILE_OUT=none "$@" $bin -m $M --token-ids "$(tr -d '[] \n' < $idf)" -n $n -c 4096 -t 0 -v \
    --dump-logits $O/$name.logits.f32 > /dev/null
  local rc=$?
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-g8-acc-$name.err $O/$name.err 2>/dev/null
  [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
  SHA[$name]=$(sha256sum < $O/$name.logits.f32 | cut -c1-16)
  echo "$name rc=$rc sha=${SHA[$name]} $(grep -o 'expert tiers ([^)]*): VRAM [0-9]* slots' $O/$name.err | head -1) $(grep -o 'device used peak [0-9.]* GB' $O/$name.err | tail -1) $(grep -o 'drafts offered [0-9]*, accepted [0-9]*' $O/$name.err | tail -1) $(grep -o 'MTP depth [0-9]: predicted[^,;]*' $O/$name.err | head -1)$(grep -o 'MTP off: predicted[^;]*' $O/$name.err | head -1)"
  rm -f $O/$name.logits.f32
}
ck() {   # ck <label> <name> <expected sha or name of another run>
  local want=$3; [ -n "${SHA[$3]:-}" ] && want=${SHA[$3]}
  [ "${SHA[$2]:-x}" = "$want" ] && echo "CHECK $1 $2 = $3 ($want): pass" || echo "CHECK $1 $2 ${SHA[$2]:-missing} != $3 ($want): FAIL"
}
p $new par-q8 q8 $S1 32 Q4X_VRAM_GB=8 $G Q4X_ACT_Q8=1
p $new par-q8-mtp q8 $S1 32 Q4X_VRAM_GB=8 $G Q4X_ACT_Q8=1 $HEAD Q4X_MTP_DEPTH=3
p $new par-iq2 iq $S1 32 Q4X_VRAM_GB=8 $G Q4X_ACT_Q8=1
p $new par-iq2-mtp iq $S1 32 Q4X_VRAM_GB=8 $G Q4X_ACT_Q8=1 $HEAD Q4X_MTP_DEPTH=3
p $new tok iq $S1 32 Q4X_VRAM_GB=8 $G Q4X_PREFILL=0
p $new q8def-v6 q8 $S1 32 Q4X_VRAM_GB=6
p $new q8def-v4 q8 $S1 32 Q4X_VRAM_GB=4
p $new q8-q8off q8 $S1 32 Q4X_VRAM_GB=6 Q4X_PREFILL_Q8=0
p $Z5 z5-def-v8-P512 iq $P512 1 Q4X_VRAM_GB=8
for pr in S1:$S1:32 P512:$P512:1; do
  IFS=: read n f k <<< "$pr"
  p $new def-v8-$n iq $f $k Q4X_VRAM_GB=8
  p $new def-v6-$n iq $f $k Q4X_VRAM_GB=6
  p $new def-v4-$n iq $f $k Q4X_VRAM_GB=4
  p $new nopred-$n iq $f $k Q4X_VRAM_GB=8 Q4X_PREFILL_PREDICT=0
  p $new iq2-q8off-$n iq $f $k Q4X_VRAM_GB=8 Q4X_PREFILL_Q8=0
  p $new f16-old-$n iq $f $k Q4X_VRAM_GB=8 Q4X_PREFILL_MOE=f16 Q4X_PREFILL_PREDICT=0 Q4X_PREFILL_Q8=0
  p $new admit1-$n iq $f $k Q4X_VRAM_GB=8 Q4X_PREFILL_ADMIT=1
done
p $new keep0-P512 iq $P512 1 Q4X_VRAM_GB=8 Q4X_PREFILL_KEEP_TOKENS=0
p $new merge0-P512 iq $P512 1 Q4X_VRAM_GB=8 Q4X_READ_MERGE_KB=0
p $new r6-P512 iq $P512 1 Q4X_VRAM_GB=8 Q4X_READERS=6
p $new def-op-S1 iq $S1 32 Q4X_VRAM_GB=8 $HEAD
p $new def-oa-S1 iq $S1 32 Q4X_VRAM_GB=8 $HEAD Q4X_MTP_DEPTH=3
p $new exact-c512 iq $P512 1 Q4X_VRAM_GB=8 Q4X_PREFILL_EXACT=1
p $new exact-c64 iq $P512 1 Q4X_VRAM_GB=8 Q4X_PREFILL_EXACT=1 Q4X_PREFILL_CHUNK=64
for pr in S1:$S1:32 P512:$P512:1; do
  IFS=: read n f k <<< "$pr"
  p $new hcq8-$n iq $f $k Q4X_VRAM_GB=8 Q4X_HC_Q8=1
  p $Y6 y6-hcq8-$n iq $f $k Q4X_VRAM_GB=8 Q4X_HC_Q8=1
  p $new prof-$n iq $f $k Q4X_VRAM_GB=8 $PROF
  p $new rank-$n iq $f $k Q4X_VRAM_GB=8 $PROF $W Q4X_PREFILL_TRACE=1 Q4X_READ_TRACE=$O/rank-$n.reads.tsv
  rm -f $O/rank-$n.reads.tsv
done
p $new cancel0-P512 iq $P512 1 Q4X_VRAM_GB=8 Q4X_PREFILL_CANCEL=0
p $new q8-cancel0 q8 $S1 32 Q4X_VRAM_GB=6 Q4X_PREFILL_CANCEL=0
ck A1 par-q8 12429824f2e34af5; ck A1 par-iq2 6016aeec93501ea8
ck A2 tok 53cb28b3d00dbe34
ck A3 q8def-v6 04c6fe8e573c34db; ck A3 q8def-v4 04c6fe8e573c34db
ck A4 def-v8-S1 6a48508206a61cdc; ck A4 def-v8-P512 z5-def-v8-P512
ck A5 q8-q8off c04eeb2ba8cee6e2; ck A5 iq2-q8off-S1 3845dad5029c7b04; ck A5 iq2-q8off-P512 afc085495f1b42a8
ck A6 f16-old-S1 2c46696977198c04; ck A6 f16-old-P512 589de46f78bd6ded
for n in S1 P512; do ck A7 def-v6-$n def-v8-$n; ck A7 def-v4-$n def-v8-$n; ck A8 nopred-$n def-v8-$n; ck A10 admit1-$n def-v8-$n; done
ck A9 exact-c512 8953ad935b0dfcb7; ck A9 exact-c64 8953ad935b0dfcb7
ck A10 keep0-P512 def-v8-P512; ck A10 merge0-P512 def-v8-P512; ck A10 r6-P512 def-v8-P512
ck A11 def-op-S1 def-v8-S1; ck A11 def-oa-S1 def-op-S1
grep -q 'MTP depth 3: predicted' $O/def-op-S1.err && echo "CHECK A11 def-op-S1 planner turned MTP on: pass" || echo "CHECK A11 def-op-S1 planner MTP on: FAIL"
ck A12 par-q8-mtp par-q8; ck A12 par-iq2-mtp par-iq2
for n in par-q8-mtp par-iq2-mtp; do
  a=$(grep -o 'drafts offered [0-9]*, accepted [0-9]*' $O/$n.err | tail -1 | grep -o '[0-9]*$')
  [ "${a:-0}" -gt 0 ] && echo "CHECK A12 $n drafts accepted $a > 0: pass" || echo "CHECK A12 $n drafts accepted ${a:-none}: FAIL"
done
for n in S1 P512; do ck A13 hcq8-$n y6-hcq8-$n; ck A14 prof-$n def-v8-$n; ck A14 rank-$n def-v8-$n; done
[ "${SHA[hcq8-S1]:-x}" != "${SHA[def-v8-S1]:-y}" ] && echo "CHECK A13 hcq8-S1 != def-v8-S1 (the mode is on): pass" || echo "CHECK A13 hcq8-S1 = def-v8-S1 (mode not applied): FAIL"
ck A15 cancel0-P512 def-v8-P512; ck A15 q8-cancel0 q8def-v6
printf '%s\n' "${!SHA[@]}" | sort | while read k; do echo "$k ${SHA[$k]}"; done > $O/shas.txt
exit 0
