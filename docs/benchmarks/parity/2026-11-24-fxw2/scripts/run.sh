#!/bin/bash
# fxw2 engine run through gpu-test-mem.sh (STAGE_MEM=16G), greedy, every evaluated position's logits.
# usage: run.sh <name> <q8|iq2> <prompt> <n_gen> <idle|normal> <binary> [VAR=value ...]
#   prompt: an .ids file ([a, b, ...]) or kl:<prose|code|chat|spanish> (docs/benchmarks/parity/2026-11-24-q5/kl-set.json)
# Every run: Q4X_IGNORE_EOS=1 Q4X_PROFILE_OUT=none, Q4X_PROFILE=none unless given; the caller passes budgets.
# env POSHASH=1: logits through a fifo into poshash.py (per-position sha256, no big file); CTX (default 4096).
# Output: dumps/fxw2/eng/<name>.{logits.f32 | json + hash.txt, err}
set -u
name=$1; model=$2; prompt=$3; ngen=$4; io=$5; bin=$6; shift 6
H=$(dirname "$(readlink -f "$0")")
R=$(cd "$H/../../../../.." && pwd)
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/fxw2/eng; mkdir -p $O
case $model in
  q8)  M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf ;;
  iq2) M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf ;;
  *) echo "model q8|iq2"; exit 2 ;;
esac
case $prompt in
  kl:*) ids=$(python3 -c "import json,sys;print(','.join(map(str,[p for p in json.load(open('$R/docs/benchmarks/parity/2026-11-24-q5/kl-set.json'))['prompts'] if p['name']=='${prompt#kl:}'][0]['ids'])))") ;;
  *)    ids=$(tr -d '[] \n' < "$prompt") ;;
esac
pre=(); [ "$io" = idle ] && pre=(/usr/bin/ionice -c 3)
prof=(Q4X_PROFILE=none); for a in "$@"; do case $a in Q4X_PROFILE=*) prof=() ;; esac; done
hp=
if [ "${POSHASH:-0}" = 1 ]; then
  dl=$O/$name.fifo; rm -f $dl; mkfifo $dl
  python3 -I "$H/poshash.py" $dl $O/$name.json > $O/$name.hash.txt 2>&1 &
  hp=$!
else
  dl=$O/$name.logits.f32
fi
vram=$(cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | tr '\n' ' ')
echo "$name loadavg $(cut -d' ' -f1-3 /proc/loadavg) vram_used $vram start $(date +%T)"
STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh fxw2-$name ${TMO:-1500} \
    "${pre[@]}" /usr/bin/env Q4X_IGNORE_EOS=1 Q4X_PROFILE_OUT=none "${prof[@]}" "$@" \
    $bin -m $M --token-ids "$ids" -n $ngen -c ${CTX:-4096} -t 0 -v --dump-logits $dl
rc=$?
if [ -n "$hp" ]; then
  [ $rc -ne 0 ] && { exec 3>$dl; exec 3>&-; }
  wait $hp; rm -f $dl
fi
cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-fxw2-$name.err $O/$name.err 2>/dev/null
cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-fxw2-$name.out $O/$name.out 2>/dev/null
if [ -n "$hp" ]; then sha=$(cat $O/$name.hash.txt); else sha=$(sha256sum < $dl 2>/dev/null | cut -c1-16); fi
echo "$name rc=$rc end $(date +%T) sha $sha | $(grep -o 'prefill chunk [0-9]* tokens at [0-9]*: [0-9.]* s' $O/$name.err | tr '\n' ';') $(grep -o 'non-finite logits: [0-9]* over [0-9]*' $O/$name.err) | $(grep -o 'NVMe miss [0-9.]*% ([0-9]* accesses)' $O/$name.err | head -1)"
exit $rc
