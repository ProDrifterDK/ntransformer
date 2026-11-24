#!/bin/bash
# Q5 engine runs, all Q4X_ACT_Q8=1 (parity mode), greedy, ionice idle, through gpu-test-mem.sh STAGE_MEM=16G.
# usage: engine.sh <stage>...   stage = job[+job...]: the jobs of one stage run one after another under one
#                               GPU-lock hold (one process each, fresh engine per job)
#   job = <kind>-<q8|iq2>-<pc|pg|mx>-<prompt>-<run>
#   kind sset  : S-set prompt (s1..s5), 32 generated tokens; s1 run r1 also writes Q4X_DUMP (free-running dump)
#   kind kl    : KL set prompt (prose, code, chat, spanish), -n 0 (prompt positions only)
#   kind forced: S1 prompt pass with Q4X_DUMP + Q4X_FORCE=<oracle dump>, 1 generated token
# Modes (DESIGN-v2b 4.5 -> docs/QWEN4EXP.md): pc = parity-cpu (Q4X_MISS_SPLIT=cpu), pg = parity-gpu (gpu),
# mx = mixed-fixed (hybrid, Q4X_MISS_SHARE fixed from the probe cache).
# Budgets: Q4X_VRAM_GB=6 (expert tier below the load-time cap, so its size does not follow the desktop's VRAM use),
# Q4X_RAM_GB=5, Q4X_DEVICE_MAX_GB=14.45, STAGE_MEM=16G. Env BIN overrides the binary.
set -u
Q=/home/prodrifterdk/.hermes/workspaces/qwen38-engine
H=/media/prodrifterdk/hdd4tb/Resyst/hermes-cold/qwen38-dumps/q5/eng
KL=/home/prodrifterdk/Documentos/projects/ntransformer-q4x-p3w2-q5/docs/benchmarks/parity/2026-11-24-q5/kl-set.json
BIN=${BIN:-/home/prodrifterdk/Documentos/projects/ntransformer-q4x-p3w2-q5/build-hip/ntransformer}
mkdir -p $H
cmd_for() {   # job -> one shell line
  local job=$1 kind m mode p run M FORCE split ids ngen
  IFS=- read -r kind m mode p run <<< "$job"
  case $m in
    q8)  M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
         FORCE=$Q/dumps/s1-oracle-cpu-x ;;
    iq2) M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
         FORCE=$Q/dumps/s1-iq2xs-oracle-cpu-g32x ;;
    *) return 1 ;;
  esac
  case $mode in pc) split=cpu ;; pg) split=gpu ;; mx) split=hybrid ;; *) return 1 ;; esac
  local envs="Q4X_IGNORE_EOS=1 Q4X_ACT_Q8=1 Q4X_MISS_SPLIT=$split Q4X_VRAM_GB=6 Q4X_RAM_GB=5 Q4X_DEVICE_MAX_GB=14.45"
  case $kind in
    sset)   ids=$(tr -d '[] \n' < $Q/dumps/sset-prompts/$p.ids); ngen=32
            [ "$p-$run" = s1-r1 ] && { rm -rf $H/$job; envs="$envs Q4X_DUMP=$H/$job"; } ;;
    kl)     ids=$(python3 -c "import json;print(','.join(map(str,[x for x in json.load(open('$KL'))['prompts'] if x['name']=='$p'][0]['ids'])))"); ngen=0 ;;
    forced) ids=$(tr -d '[] \n' < $Q/dumps/sset-prompts/s1.ids); ngen=1; rm -rf $H/$job; envs="$envs Q4X_DUMP=$H/$job Q4X_FORCE=$FORCE" ;;
    *) return 1 ;;
  esac
  echo "echo \"--- $job \$(date -Is)\"; /usr/bin/env $envs $BIN -m $M --token-ids $ids -n $ngen -t 0 -v --dump-logits $H/$job.logits.f32 > $H/$job.out 2> $H/$job.err; echo \"--- $job rc=\$? \$(date -Is)\""
}
for stage in "$@"; do
  name=q5-${stage%%+*}; [ "$stage" != "${stage%%+*}" ] && name=$name-b
  script=$H/$name.sh
  echo "#!/bin/bash" > $script
  for job in ${stage//+/ }; do cmd_for $job >> $script || { echo "bad job $job"; continue 2; }; done
  echo "=== $stage start $(date -Is) load $(cut -d' ' -f1-3 /proc/loadavg)"
  STAGE_MEM=16G bash $Q/gpu-test-mem.sh $name 2400 /usr/bin/ionice -c 3 /bin/bash $script
  rc=$?
  for job in ${stage//+/ }; do
    sha=$(sha256sum < $H/$job.logits.f32 2>/dev/null | cut -c1-16)
    echo "=== $job sha $sha $(grep -o 'non-finite logits: [0-9]* over [0-9]*' $H/$job.err) | $(grep -o 'VRAM [0-9]* slots = [0-9.]* GB' $H/$job.err | head -1) | $(grep -o 'prompt [0-9.]* s ([0-9.]* s/token)' $H/$job.err)"
  done
  echo "=== $stage exit $rc end $(date -Is)"
  [ $rc -eq 3 ] && { echo "ABORT file present, stopping"; exit 3; }
done
