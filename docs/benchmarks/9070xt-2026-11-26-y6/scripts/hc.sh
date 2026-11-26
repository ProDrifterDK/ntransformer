#!/bin/bash
# y6: Q4X_HC_Q8 checks (correctness runs, ionice idle, Q4X_RAM_GB=5, device 14.45, Strata's profile).
#   bench <bin> <tag>  : prompts.json S1/S2/P512, warm-up + 1 pass, 128 tokens: distinct ids per request (the loop:
#                        12 distinct of 128 on d9228f3) and the text, approximate flag in the JSON
#   kl <bin> <tag> [VAR=value ...] : Q5's KL set, -n 0 logits of every prompt position (Q4X_PREFILL=0 = token path)
#   json <bin> <tag>   : Q8_0 S1 bench (its 128-token text ends inside an emoji): strict JSON / UTF-8 load
set -u
what=$1; bin=$2; tag=$3; shift 3
D=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
O=${HC_O:-$D/y6/hc}; mkdir -p $O   # g6: HC_O overridable
R=/home/prodrifterdk/Documentos/projects/ntransformer-q4x-p3w6-y
PROF=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin
IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
Q8=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
MW="bash $R/docs/benchmarks/9070xt-2026-11-25-gate3/memwait.sh 9.5 16"
run() {   # run <name> <timeout> <args...>
  local name=$1 to=$2; shift 2
  $MW
  STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh y6-$name $to "$@" > $O/$name.stage 2>&1
  local rc=$?
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-y6-$name.err $O/$name.err 2>/dev/null
  echo "$name rc=$rc"; [ $rc = 3 ] && exit 3
}
case $what in
bench)
  run hcb-$tag 1500 /usr/bin/ionice -c 3 /usr/bin/env Q4X_HC_Q8=1 Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.45 Q4X_RAM_GB=5 \
    Q4X_PROFILE=$PROF Q4X_PROFILE_OUT=none "$@" $bin -m $IQ --bench /home/prodrifterdk/.hermes/workspaces/strata-data/prompts/prompts.json \
    --bench-reps 1 --bench-json $O/hcb-$tag.json -n 128 -c 4096 -t 0 -v
  python3 -I -c "
import json,sys
j=json.loads(open(sys.argv[1],errors='replace').read())
print('approximate', j.get('approximate'), 'hc_q8_tensors', j.get('hc_q8_tensors'))
for r in j['runs']:
    print(r['prompt'], 'pass', r['pass'], 'distinct ids', len(set(r['gen_ids'])), 'of', len(r['gen_ids']), 'tok/s', r['decode_tok_s'], 'file MB/tok', r['file_mb_per_token'], repr(r['gen_text'][:160]))
" $O/hcb-$tag.json ;;
kl)
  for p in prose code chat spanish; do
    n=hckl-$tag-$p
    ids=$(python3 -I -c "import json,sys;print(','.join(map(str,[q for q in json.load(open(sys.argv[1]))['prompts'] if q['name']==sys.argv[2]][0]['ids'])))" $R/docs/benchmarks/parity/2026-11-24-q5/kl-set.json $p)
    run $n 1500 /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.45 Q4X_RAM_GB=5 \
      Q4X_PROFILE=$PROF Q4X_PROFILE_OUT=none "$@" $bin -m $IQ --token-ids "$ids" -n 0 -c 4096 -t 0 -v --dump-logits $O/$n.logits.f32
    echo "$n sha $(sha256sum < $O/$n.logits.f32 | cut -c1-16)"
  done ;;
json)
  python3 -I -c "
import json,sys; p=json.load(open('/home/prodrifterdk/.hermes/workspaces/strata-data/prompts/prompts.json'))
json.dump([q for q in p if q['name']=='S1'], open(sys.argv[1],'w'))" $O/s1.json
  run js-$tag 1500 /usr/bin/ionice -c 3 /usr/bin/env Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.20 Q4X_RAM_GB=5 \
    Q4X_PROFILE=$PROF Q4X_PROFILE_OUT=none $bin -m $Q8 --bench $O/s1.json --bench-reps 1 --bench-json $O/js-$tag.json \
    -n 128 -c 4096 -t 0 -v
  python3 -I -c "
import json,sys
b=open(sys.argv[1],'rb').read()
try:
    j=json.loads(b.decode('utf-8'))
except Exception as e:
    print('STRICT LOAD FAIL', type(e).__name__, e); sys.exit(1)
for r in j['runs']: print('strict load ok', r['prompt'], r['pass'], r['gen_hash'], repr(r['gen_text'][-30:]))
" $O/js-$tag.json ;;
esac
