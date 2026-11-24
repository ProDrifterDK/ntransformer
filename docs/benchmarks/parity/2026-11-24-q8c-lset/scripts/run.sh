#!/bin/bash
# q8c engine run (copy of P3 run.sh): every prompt position's logits streamed through a fifo into poshash.py (no big dump).
# usage: run.sh <name> <q8|iq2> <ids file> <binary> [VAR=value ...]
set -u
name=$1; model=$2; P=$3; bin=$4; shift 4
H=$(dirname "$(readlink -f "$0")")
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q8c; mkdir -p $O
case $model in
  q8)  M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf ;;
  iq2) M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf ;;
  *) echo "model q8|iq2"; exit 2 ;;
esac
ids=$(tr -d '[] \n' < "$P")
fifo=$O/$name.fifo; rm -f $fifo; mkfifo $fifo
python3 -I "$H/poshash.py" $fifo $O/$name.json > $O/$name.hash.txt 2>&1 &
hp=$!
echo "$name loadavg $(cut -d' ' -f1-3 /proc/loadavg) start $(date +%T)"
STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh q8c-$name ${TMO:-1500} \
    /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 "$@" \
    $bin -m $M --token-ids "$ids" -n ${NGEN:-1} -c ${CTX:-4096} -t 0 -v --dump-logits $fifo
rc=$?
if [ $rc -ne 0 ]; then exec 3>$fifo; exec 3>&-; fi   # unblock the reader if the engine never opened the fifo
wait $hp
rm -f $fifo
cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-q8c-$name.err $O/$name.err 2>/dev/null
echo "$name rc=$rc end $(date +%T) $(cat $O/$name.hash.txt)"
exit $rc
