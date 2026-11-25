#!/bin/bash
# det: one engine session (fresh process, --bench over S1/S2/P512: a warm-up pass + REPS measured passes, so
# 1 + REPS repeated requests per prompt in one process) while a separate small process holds <hog_mb> MB of
# device memory (vram_hog: hipMalloc + hipMemset), varying the "desktop's" VRAM between sessions.
# The GPU lock is held from before the hog starts until after it released its memory, so no other lane's
# GPU run ever sees the hog.
# usage: session.sh <binary> <name> <iq|q8> <hog_mb> [VAR=value ...]
#   env: REPS (2), NGEN (128 iq / 32 q8), TIMED=1 (normal I/O priority; default ionice -c 3)
# Budgets = Q11's (Strata's): Q4X_VRAM_GB=9.95 (tier <= 9.27 GiB), Q4X_DEVICE_MAX_GB 14.34 (IQ2_XS) / 14.20 (Q8_0),
# Q4X_RAM_GB 9.87, Strata's expert profile, no learned profile written, STAGE_MEM=16G.
set -u
bin=$1; name=$2; m=$3; hog=$4; shift 4
T=/home/prodrifterdk/.hermes/workspaces/rocm-trial
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y5/det; mkdir -p $O/sessions
LOG=${LOG:-$O/sessions.jsonl}
Q8=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
PROMPTS=/home/prodrifterdk/.hermes/workspaces/strata-data/prompts/prompts.json
PROF=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin
if [ $m = q8 ]; then M=$Q8; DM=14.20; N=${NGEN:-32}; else M=$IQ; DM=14.34; N=${NGEN:-128}; fi
vram() { cat /sys/class/drm/card1/device/mem_info_vram_used; }
exec 9>/home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu.lock; flock 9
[ -f $T/ABORT ] && { echo "ABORT present: stop"; exit 3; }
pre=$(vram)
stop=$O/sessions/$name.stop; rm -f $stop
hogpid=
if [ "$hog" -gt 0 ]; then
    HIP_VISIBLE_DEVICES=0 bash $T/stage.sh y5-hog-$name 3600 /home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/det/vram_hog $hog $stop 3500 > $O/sessions/$name.hog.log 2>&1 &
    hogpid=$!
    for i in $(seq 1 120); do grep -q '^held' $T/stage-y5-hog-$name.out 2>/dev/null && break; sleep 0.5; done
    grep -q '^held' $T/stage-y5-hog-$name.out 2>/dev/null || { echo "hog did not start"; touch $stop; wait $hogpid; exit 5; }
fi
held=$(vram)
io=/usr/bin/ionice; [ "${TIMED:-0}" = 1 ] && io=/usr/bin/nice
HIP_VISIBLE_DEVICES=0 STAGE_MEM=16G bash $T/stage-mem.sh y5-det-$name 2400 \
    $io $([ $io = /usr/bin/ionice ] && echo "-c 3" || echo "-n 0") /usr/bin/env Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=$DM Q4X_RAM_GB=9.87 \
    Q4X_PROFILE=$PROF Q4X_PROFILE_OUT=none "$@" \
    $bin -m $M --bench $PROMPTS --bench-reps ${REPS:-2} --bench-json $O/sessions/$name.json -n $N -c 4096 -t 0 -v > /dev/null 2>&1
rc=$?
cp $T/stage-y5-det-$name.err $O/sessions/$name.err 2>/dev/null
post=$(vram)
touch $stop
[ -n "$hogpid" ] && wait $hogpid
after=$(vram)
rm -f $stop
printf '{"name": "%s", "bin": "%s", "model": "%s", "hog_mb": %s, "rc": %s, "vram_used_pre": %s, "vram_used_held": %s, "vram_used_post": %s, "vram_used_after_release": %s, "env": "%s", "t": %s}\n' \
    "$name" "$(sha256sum < $bin | cut -c1-16)" $m $hog $rc $pre $held $post $after "$*" "$(date +%s)" >> $LOG
echo "$(date +%T) $name hog=$hog rc=$rc vram pre/held/after $pre/$held/$after"
[ $rc = 3 ] && exit 3
exit 0
