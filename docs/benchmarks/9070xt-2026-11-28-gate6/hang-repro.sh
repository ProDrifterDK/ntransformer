#!/bin/bash
# g8: reproduce the MTP decode hang under gdb (after the timed window; a correctness-class run, ionice idle), its own unit:
#   systemd-run --user --unit g8-hang --collect -p MemoryMax=2G bash hang-repro.sh <binary> <max sessions> [VAR=value ...]
# The gate's oa arm (IQ2_XS, MTP depth 3, Strata's head, gate budgets, bench prompts, warm-up + 1 pass) runs as the
# inferior of gdb, which is the stage unit's main process: kernel.yama.ptrace_scope=1 lets only an ancestor trace, so
# attaching later is refused. A watcher sends SIGINT to the engine when its log has been silent for 120 s while its
# main thread runs; gdb stops it and prints every thread's backtrace (the binary keeps its symbols), then batch mode
# kills it. Stops at the first captured hang. Output: dumps/g8/hang/<n>.out (gdb + engine stdout), <n>.err.
set -u
bin=$1; max=$2; shift 2
E=/home/prodrifterdk/.hermes/workspaces/qwen38-engine
T=/home/prodrifterdk/.hermes/workspaces/rocm-trial
O=$E/dumps/g8/hang; mkdir -p $O
IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
D=/home/prodrifterdk/.hermes/workspaces/strata-data
PROF=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin
tag=$(sha256sum < $bin | cut -c1-8)
for i in $(seq 1 $max); do
  n=g8-hang-$tag${HANG_SUFFIX:-}-$i
  bash /home/prodrifterdk/Documentos/projects/ntransformer-q4x/docs/benchmarks/9070xt-2026-11-27-gate5/memwait.sh 12 3.5
  ( # watcher: SIGINT the engine (a child of gdb inside the stage) after 120 s of log silence with its main thread running
    sleep 20
    while systemctl --user is-active -q rocm-stage-$n 2>/dev/null || [ ! -f $T/stage-$n.err ]; do
      gp=$(systemctl --user show -p MainPID --value rocm-stage-$n 2>/dev/null)
      ep=$(pgrep -P "${gp:-0}" 2>/dev/null | head -1)
      if [ -n "$ep" ] && [ -f $T/stage-$n.err ] && [ $(( $(date +%s) - $(stat -c %Y $T/stage-$n.err) )) -ge 120 ] &&
         [ "$(awk '{print $3}' /proc/$ep/stat 2>/dev/null)" = R ]; then
        echo "$(date '+%F %T') $n: log silent 120 s, engine $ep running: SIGINT" | tee -a $O/watch.log
        kill -INT $ep; break
      fi
      sleep 10
    done ) &
  w=$!
  STAGE_MEM=16G bash $E/gpu-test-mem.sh $n 1500 /usr/bin/ionice -c 3 /usr/bin/gdb -q -batch \
    -ex 'set pagination off' -ex 'set print thread-events off' -ex 'set print inferior-events off' \
    -ex 'handle SIGPIPE nostop noprint pass' -ex run -ex 'info threads' -ex 'thread apply all bt 25' \
    --args /usr/bin/env Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.34 Q4X_RAM_GB=9.87 Q4X_PROFILE=$PROF Q4X_PROFILE_OUT=none \
    Q4X_MTP_HEAD=$D/mtp/mtp-q2_0.gguf Q4X_MTP_DEPTH=3 "$@" $bin -m $IQ --bench $D/prompts/prompts.json --bench-reps 1 \
    --bench-json $O/$n.json -n 128 -c 4096 -t 0 -v > /dev/null 2>&1
  rc=$?
  kill $w 2>/dev/null; wait $w 2>/dev/null
  cp $T/stage-$n.out $O/$n.out 2>/dev/null; cp $T/stage-$n.err $O/$n.err 2>/dev/null
  hung=$(grep -c 'SIGINT' $O/$n.out 2>/dev/null)
  echo "$(date '+%F %T') $n rc=$rc hang=${hung:-0} $(grep -o 'bench P512 pass 1[^)]*)' $O/$n.err | head -1)" | tee -a $O/runs.log
  [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
  [ "${hung:-0}" -gt 0 ] && { echo "hang captured in $O/$n.out"; exit 0; }
done
echo "no hang in $max sessions"
