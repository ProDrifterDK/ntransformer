#!/bin/bash
# g8 (gate 6, wave 7): g6's serve-e2e.sh (9070xt-2026-11-26-gate4) with names g8-*, outputs in dumps/g8, binary dumps/g8/ntransformer-g8 (merged 87ac469). Only names and paths changed; the older text follows.
# g6: s6's serve-e2e.sh (fanout .../s6/attempts/attempt-0001/outputs/e2e/serve-e2e.sh) on the merged binary, outputs in
# dumps/g6/serve-<tag>, then fnvcmp.py: every logits_fnv of the recover / chat / cache checks must equal s6's run-v1
# (binary e757bd5b3b36814f, the s6 lane's accepted run). s6's text:
# s6 serve E2E on one server process (the UD-Q4_K_XL file, the unit's budgets, port 18321, the shared
# GPU lock through gpu-test-mem.sh): check_recover.py first (its R0 is the process's first request),
# then the srv lane's checks (static: /tokenize vs llama-tokenize, /apply-template vs jinja2; chat:
# reasoning split, stream tool_calls, stop; cache: warm bytes == cold bytes).
# usage: serve-e2e.sh <tag> <binary> [extra VAR=value for the server]
#   run as: systemd-run --user --unit s6-<tag> --collect -p MemoryMax=2G bash serve-e2e.sh <tag> <bin>
set -u
tag=$1 bin=$2; shift 2
E=/home/prodrifterdk/.hermes/workspaces/fanout/qwen4exp-p3w6-20261126/s6/attempts/attempt-0001/outputs/e2e
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/g8/serve-$tag; mkdir -p $O
M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-UD-Q4_K_XL-V2/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
F=$O/fault; rm -f $F
URL=http://127.0.0.1:18321
log() { echo "$(date '+%F %T') $*" | tee -a $O/driver.log; }
while [ $(awk '/MemAvailable/{print $2}' /proc/meminfo) -lt 8388608 ]; do log "waiting: MemAvailable $(awk '/MemAvailable/{print $2}' /proc/meminfo) kB"; sleep 30; done
log "start $bin sha256 $(sha256sum $bin | cut -c1-16) extra: $*"
STAGE_MEM=6G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh g8-serve-$tag 2400 \
    /usr/bin/env Q4X_VRAM_GB=9.95 Q4X_RAM_GB=3 Q4X_DEVICE_MAX_GB=14.34 Q4X_FAULT_FILE=$F "$@" \
    $bin -m $M --serve --host 127.0.0.1 --port 18321 --alias qwen3.8-flash-next-abliterated-q4kxl -c 65536 -v \
    > $O/stage.txt 2>&1 &
wp=$!
up=0
for i in $(seq 1800); do   # the lock may be held by another lane: wait for it, then for /health
    curl -sf -m 2 $URL/health > /dev/null && { up=1; break; }
    kill -0 $wp 2>/dev/null || break
    sleep 1
done
log "server up=$up"
rc_all=0
if [ $up = 1 ]; then
    for c in "check_recover.py $O $F" "srvchecks/check_static.py $O/static" "srvchecks/check_chat.py $O" "srvchecks/check_cache.py $O"; do
        set -- $c
        [ "$1" = srvchecks/check_static.py ] && { mkdir -p $O/static; cp -r $E/srvchecks/tok $E/srvchecks/cases.json $E/srvchecks/jinja_ref.jsonl $O/static/; }
        python3 -I $E/$c $URL > $O/$(basename $1 .py).out 2>&1
        r=$?
        log "$1 rc=$r $(tail -1 $O/$(basename $1 .py).out | cut -c1-300)"
        [ $r = 0 ] || rc_all=1
    done
else
    rc_all=2
fi
systemctl --user stop rocm-stage-g8-serve-$tag 2>/dev/null
wait $wp
cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-g8-serve-$tag.err $O/serve.err 2>/dev/null
cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-g8-serve-$tag.out $O/serve.out 2>/dev/null
log "done rc_all=$rc_all"
echo $rc_all > $O/RC
python3 -I $(dirname "$0")/fnvcmp.py $E/run-v1 $O | tee $O/fnvcmp.out
