#!/usr/bin/env bash
# P4 oracle run: pinned llama.cpp (CPU only) -> qwen4exp_dump -> qwen4exp_compare.
#
# Reproduces the Qwen4-35B-A3B oracle dumps of the S set (S1, S2, P512) used by
# tools/qwen4exp_compare.py and tools/qwen4exp_parity.py. Nothing here touches a GPU
# or the ntransformer build: every step is CPU, mmap, inside a 9 GiB memory scope.
#
#   bash tools/qwen4exp_oracle/run.sh              # build + dump + self-compare
#   N_GEN=8 bash tools/qwen4exp_oracle/run.sh      # fewer generated tokens
#   SKIP_BUILD=1 bash tools/qwen4exp_oracle/run.sh # dumps only
#
# Outputs: $DUMPS/{s1,s2,p512}-oracle-cpu/ (qwen4exp-dump-v1), each with
# manifest.json, tokens.json, logits_top5.json and the f32 tensors.
set -euo pipefail

# --- absolute paths ---------------------------------------------------------
ORACLE_DIR=/home/prodrifterdk/Documentos/projects/llama.cpp-q4x-oracle
ORACLE_SHA=59b716523f1ba73be12a9f0f51eb4c072b7fa523
LLAMA_BUILD=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/llama-oracle-cpu-build-p4
DUMP_BUILD=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/q4x-oracle-dump-build-p4
DUMPS=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q4-oracle
MODEL=/home/prodrifterdk/.hermes/models/qwen4-35b-a3b/main/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
MODEL_BYTES=23664328800
TOOLS=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PROMPTS=$TOOLS/tools/qwen4exp_oracle/prompts

N_GEN=${N_GEN:-32}
N_THREADS=${N_THREADS:-8}
JOBS=${JOBS:-12}

# Expected byte counts of the reference run (2026-12-04, this pin, N_GEN=32).
declare -A EXPECTED_BYTES=(
  [s1]=103774336
  [s2]=194290160
  [p512]=6624190464
)
declare -A EXPECTED_IDS=([s1]=8 [s2]=15 [p512]=512)

# --- preconditions ----------------------------------------------------------
test -f "$MODEL" || { echo "missing model: $MODEL" >&2; exit 2; }
test "$(stat -c %s "$MODEL")" = "$MODEL_BYTES" || { echo "model size mismatch" >&2; exit 2; }
git -C "$ORACLE_DIR" rev-parse --git-dir > /dev/null 2>&1 || {
  echo "missing oracle checkout: $ORACLE_DIR" >&2; exit 2; }

got_sha=$(git -C "$ORACLE_DIR" rev-parse HEAD)
if [ "$got_sha" != "$ORACLE_SHA" ]; then
  echo "oracle checkout is $got_sha, pinning $ORACLE_SHA" >&2
  git -C "$ORACLE_DIR" checkout -f "$ORACLE_SHA"
fi
test -z "$(git -C "$ORACLE_DIR" status --porcelain --untracked-files=no)" || {
  echo "oracle checkout is dirty" >&2; exit 2; }

# --- build: llama.cpp, CPU only, out of tree --------------------------------
if [ "${SKIP_BUILD:-0}" != 1 ]; then
  nice -n 10 cmake -S "$ORACLE_DIR" -B "$LLAMA_BUILD" \
    -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_HIP=OFF \
    -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
  nice -n 10 cmake --build "$LLAMA_BUILD" -j "$JOBS" \
    --target llama llama-tokenize llama-completion

  nice -n 10 cmake -S "$TOOLS/tools/qwen4exp_oracle" -B "$DUMP_BUILD" \
    -DLLAMA_DIR="$ORACLE_DIR" -DLLAMA_BUILD_DIR="$LLAMA_BUILD"
  nice -n 10 cmake --build "$DUMP_BUILD" -j "$JOBS" --target qwen4exp_dump
fi
DUMP=$DUMP_BUILD/qwen4exp_dump
TOKENIZE=$LLAMA_BUILD/bin/llama-tokenize
test -x "$DUMP" && test -x "$TOKENIZE"

# Every dump runs under the shared machine rules: CPU only, 9 GiB, no swap, low
# priority. `timeout 3600` bounds a stalled run.
WRAP=(timeout 3600 systemd-run --user --scope -q -p MemoryMax=9G -p MemorySwapMax=0 --
      nice -n 10 ionice -c3)

mkdir -p "$DUMPS"

run_one() {  # name prompt-file [out-dir-name]
  local name=$1 pf=$2
  local ids out=$DUMPS/${3:-$name-oracle-cpu}
  ids=$("$TOKENIZE" -m "$MODEL" -f "$pf" --ids --log-disable --device none \
        -t "$N_THREADS" | tr -d '[] ' )
  local n=${ids//[^,]/}
  n=$(( ${#n} + 1 ))
  echo "== $name: $n prompt ids"
  test "$n" = "${EXPECTED_IDS[$name]}" || { echo "unexpected $name token count: $n" >&2; exit 3; }
  rm -rf "$out"
  if ! "${WRAP[@]}" "$DUMP" -m "$MODEL" --ids "$ids" --out "$out" \
      --n-gen "$N_GEN" --device none -t "$N_THREADS" \
      > "$DUMPS/$name-dump.log" 2>&1; then
    tail -40 "$DUMPS/$name-dump.log" >&2
    echo "$name dump failed" >&2
    exit 5
  fi
  local bytes
  bytes=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['bytes'])" \
      "$out/manifest.json")
  echo "   $name: $bytes B (expected ${EXPECTED_BYTES[$name]})"
  test "$bytes" = "${EXPECTED_BYTES[$name]}" || {
    echo "unexpected $name dump size" >&2; exit 4; }
  echo "$bytes"
}

for p in s1 s2 p512; do
  run_one "$p" "$PROMPTS/$p.txt"
done

# --- verify: a second S1 pass must be bit-identical (determinism) -----------
# The compare is oracle-vs-oracle: no engine is built here. Every tensor, the
# prompt ids and the 32 greedy ids must agree exactly.
run_one s1 "$PROMPTS/s1.txt" s1-oracle-cpu-rerun > /dev/null
python3 "$TOOLS/tools/qwen4exp_compare.py" \
    "$DUMPS/s1-oracle-cpu" "$DUMPS/s1-oracle-cpu-rerun"
python3 - "$DUMPS" <<'PY'
import json, sys, os
d = sys.argv[1]
a = json.load(open(os.path.join(d, "s1-oracle-cpu", "tokens.json")))
b = json.load(open(os.path.join(d, "s1-oracle-cpu-rerun", "tokens.json")))
assert a == b, "s1 rerun changed the token stream"
print("s1 rerun: prompt_ids and gen_ids identical")
PY

echo "== sizes"
du -sb "$DUMPS"/s1-oracle-cpu "$DUMPS"/s2-oracle-cpu "$DUMPS"/p512-oracle-cpu
echo "== done"
