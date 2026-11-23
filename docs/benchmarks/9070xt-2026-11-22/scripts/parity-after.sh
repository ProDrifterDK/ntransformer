#!/bin/bash
# T2.3 post-change parity: S1..S5, Q4X_ACT_Q8=1, 32 tokens, logits sha256 against T2.2's
# (docs/benchmarks/parity/2026-11-22/report.json). Engine only; the oracle dumps are reused.
# usage: parity-after.sh <tag> [ENV=VAL ...]   (extra env goes to the engine, e.g. Q4X_READ_CHUNK_KB=256)
set -u
tag=$1; shift
D=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
P=$D/sset-prompts
B=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/bench-t23
WT=/home/prodrifterdk/Documentos/projects/ntransformer-q4x
M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
mkdir -p $B/parity
for p in s1 s2 s3 s4 s5; do
    ids=$(tr -d '[] ' < $P/$p.ids)
    out=$B/parity/$p-$tag.logits.f32
    bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test.sh t23-par-$tag-$p 1800 \
        /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 Q4X_VRAM_GB=8 Q4X_RAM_GB=5 Q4X_ACT_Q8=1 "$@" \
        $WT/build-hip/ntransformer -m $M --token-ids "$ids" -n 32 -t 0 -v --dump-logits $out
    rc=$?
    [ $rc = 3 ] && { echo "ABORT file present: stop"; exit 3; }
    cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-t23-par-$tag-$p.err $B/parity/$p-$tag.err 2>/dev/null
    echo "$p rc=$rc"
done
python3 - "$tag" <<'EOF'
import hashlib, json, sys
tag = sys.argv[1]
B = '/home/prodrifterdk/.hermes/workspaces/qwen38-engine/bench-t23/parity'
r = json.load(open('/home/prodrifterdk/Documentos/projects/ntransformer-q4x/docs/benchmarks/parity/2026-11-22/report.json'))
ref = {q['prompt']: q['determinism']['sha256'] for q in r['modes']['Q4X_ACT_Q8=1']['prompts']}
res = {}
for p in ['s1', 's2', 's3', 's4', 's5']:
    try:
        h = hashlib.sha256(open(f'{B}/{p}-{tag}.logits.f32', 'rb').read()).hexdigest()
    except OSError as e:
        h = f'missing: {e}'
    res[p] = {'sha256': h, 't22_sha256': ref[p], 'byte_identical': h == ref[p]}
    print(p, h == ref[p], h[:16], ref[p][:16])
json.dump(res, open(f'{B}/parity-{tag}.json', 'w'), indent=1)
EOF
