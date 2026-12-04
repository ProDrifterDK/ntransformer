# qwen4exp oracle dump

`dump.cpp` runs the pinned llama.cpp on a prompt given as token ids and writes the
activations listed in section 5.3 of the qwen4exp design (DESIGN.md) as full f32 tensors, for per-layer comparison
with the ntransformer `qwen4exp` engine (`tools/qwen4exp_compare.py`). It is built out of tree
against a built llama.cpp; it is not part of the root `CMakeLists.txt`.

## Pinned oracle

- Pin and rationale: `tools/qwen4exp_oracle/PIN.md`. Current: llama.cpp
  `59b716523f1ba73be12a9f0f51eb4c072b7fa523` (master 2026-12-04, contains `model: qwen4`),
  clean checkout at `/home/prodrifterdk/Documentos/projects/llama.cpp-q4x-oracle`.
- Built Release, CPU only (`-DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_HIP=OFF`), out of tree.
- The SHA is compiled into the tool (`git rev-parse` at configure time, `-dirty` if the tree has
  tracked changes) and written to every `manifest.json` as `oracle_sha`.
- Qwen4-35B-A3B run: `tools/qwen4exp_oracle/run.sh` (S1, S2, P512; absolute paths, expected
  sizes, CPU-only 9 GiB scope). Dumps land in
  `/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q4-oracle/`.

## Build

```bash
cmake -S tools/qwen4exp_oracle -B /home/prodrifterdk/.hermes/workspaces/qwen38-engine/q4x-oracle-dump-build \
      -DLLAMA_DIR=/home/prodrifterdk/Documentos/projects/llama.cpp-q4x-oracle
cmake --build /home/prodrifterdk/.hermes/workspaces/qwen38-engine/q4x-oracle-dump-build
```

It links `libllama`, `libggml` and `libggml-base` from `$LLAMA_DIR/build/bin` (rpath set).

Vulkan build (P1, the CPU-vs-Vulkan datum): the same pinned checkout, configured out of tree with
the Vulkan SDK 1.4.357.1 (`glslc`, Vulkan and SPIRV-Headers headers; the loader is the system
`libvulkan.so` 1.3.280); the checkout stays clean. Then point `LLAMA_BUILD_DIR` at that build:

```bash
SDK=/home/prodrifterdk/.hermes/vendor/vulkan-sdk/1.4.357.1/x86_64
Q=/home/prodrifterdk/.hermes/workspaces/qwen38-engine
VULKAN_SDK=$SDK PATH=$SDK/bin:$PATH cmake -S $LLAMA_DIR -B $Q/llama-oracle-vulkan-build -DCMAKE_BUILD_TYPE=Release \
    -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DCMAKE_PREFIX_PATH=$SDK \
    -DVulkan_INCLUDE_DIR=$SDK/include -DVulkan_LIBRARY=/usr/lib/x86_64-linux-gnu/libvulkan.so \
    -DVulkan_GLSLC_EXECUTABLE=$SDK/bin/glslc
VULKAN_SDK=$SDK PATH=$SDK/bin:$PATH cmake --build $Q/llama-oracle-vulkan-build -j 8 --target llama llama-completion llama-tokenize
cmake -S tools/qwen4exp_oracle -B $Q/q4x-oracle-p1-vulkan-dump-build -DLLAMA_DIR=$LLAMA_DIR \
      -DLLAMA_BUILD_DIR=$Q/llama-oracle-vulkan-build
cmake --build $Q/q4x-oracle-p1-vulkan-dump-build --target qwen4exp_dump
```

## Usage

```
qwen4exp_dump -m MODEL.gguf --ids 1,2,3 --out DIR [--n-gen 8] [--filter REGEX]... [--dump-gen]
              [--device none|NAME [-ngl N] [-ncmoe N]] [-t N] [-c N_CTX] [-ub N] [--ub1-from POS]
```

- `--device NAME` (a GPU build only, e.g. `Vulkan0`): offload `-ngl` layers to that device; `-ncmoe N`
  keeps the routed experts of layers 0..N-1 in host memory (llama.cpp's `--n-cpu-moe`, the same
  `blk.<il>.ffn_(up|down|gate|gate_up)_(ch|)exps` overrides). `--device none` (the default) is the
  CPU oracle and refuses `-ngl`/`-ncmoe`. CPU weight repacking stays off in both cases.

- `--ub1-from POS`: prompt positions from `POS` on are decoded one token per `llama_process`
  call (the `-ub 1` decode path; earlier positions in chunks of `-ub`, the last one cut at
  `POS`). One-token calls in an `-ub 512` context give the same bits as a `-ub 1` context: on
  S1, `-ub 512 --ub1-from 0` reproduced T2.2's `-ub 1` dump byte for byte (all 1316 tensors,
  gen ids, top-5 logits). The L set uses `--ub1-from 2048`: a pure `-ub 1` run of its 2,333
  tokens measured 10-13 s per token here (about 6.5 h); the hybrid took 72 min.

- `--filter` uses the `--tensor-filter` mechanism (`"^" + pattern`, `std::regex_search` on the
  ggml tensor name). The default is the section 5.3 list, anchored at the end:
  `(ple_embd|hc_init|...|result_output)(-[0-9]+)?$`.
- The prompt is decoded in chunks of `-ub` (default 512) tokens, one `llama_process` call per
  chunk, with logits for every position. Generation is greedy (argmax, lowest id on ties) for
  `--n-gen` tokens. Only the prompt pass is dumped unless `--dump-gen`.
- Model parameters: no devices by default (`--device none`, `n_gpu_layers 0`; a GPU build also takes
  `--device NAME -ngl N -ncmoe N`, see above), CPU weight repacking off (it would copy the mmapped weights into anonymous memory).
  Context: `n_ctx 4096`, `n_batch = n_ubatch = -ub`, KV cache f16, flash attention auto
  (llama.cpp defaults).

## Output format (`qwen4exp-dump-v1`)

- `<name>.bin`: the tensor whose ggml name is `<name>`, as set by `cb()`; layer tensors are
  `<name>-<il>` (e.g. `l_last-3.bin`), global ones have no suffix (`result_output.bin`).
  Raw little-endian f32 in ggml order (`ne0` fastest). Integer tensors (`ffn_moe_topk`,
  `ffn_moe_argsort`) are converted to f32 (exact below 2^24). One chunk per dumped
  `llama_process` call, appended in call order.
- `<name>.dupN.bin`: the N-th repeat of the same name in one graph evaluation. In qwen4exp:
  - `hc_norm-<il>`, `hc_mixed-<il>`, `hc_inject-<il>`: attention-side HC mix; `.dup1` is the
    FFN-side mix. `hc_norm.bin` (no layer) is the output head mix.
  - `Kcur-<il>`: raw `Wk` projection; `Kcur-<il>.dup1`: normed and roped K.
  - `Vcur-<il>`: raw `Wv` projection; `Vcur-<il>.dup1`: reshaped to heads.
  - `attn_output-<il>`: the GDN o (`[128, 48, T]`) in linear layers, the `Wo` output in full
    attention layers (`il % 4 == 3`).
- `manifest.json`: oracle SHA, model, settings (device, `n_gpu_layers`, `n_cpu_moe`), wall times, peak RSS, total bytes and, per
  tensor in graph order of first appearance: `key`, `name`, `layer` (-1 for global), `occurrence`,
  `file`, source `type`, ggml `op`, `src0`/`src1` names, `shape` (`ne[0..3]`), `chunks`, `bytes`.
- `tokens.json`: `prompt_ids`, `gen_ids`, `gen_pieces`.
- `logits_top5.json`: per evaluated position, the input id and the top-5 `[id, logit]`.

Caveat for comparisons: `indexer_k` and `indexer_score` cover all pool slots of the indexer cache
(64 at `n_ctx` 4096), not just the filled ones; only the first `floor((r+1)/4)` pools of a row at
position `r` are meaningful.

## Compare

```bash
python3 tools/qwen4exp_compare.py REF_DIR TEST_DIR [--act-q8] [--allow-missing] [--json OUT]
```

Standard library only. Per tensor: rel-L2, cosine, max-abs, max|ref|, the op class and its
tolerance (the corrected table of DESIGN-v2b 7.2, `docs/QWEN4EXP.md` "Parity tolerances";
`--act-q8` is the gate, `--free` for runs without `Q4X_FORCE`); the first failing tensor in
graph order; exit 0 when all pass, 1 on any failure or missing tensor, 2 on usage or I/O errors.

## Recorded runs (S1)

Machine rules: every run against the 188 GB model is CPU only and wrapped in the shared lock and
a 14 GiB memory scope. `M` is
`/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf`
and `WRAP` is
`flock /home/prodrifterdk/.hermes/workspaces/qwen38-engine/oracle.lock systemd-run --user --scope -q -p MemoryMax=14G -p MemorySwapMax=0 -- nice -n 10 ionice -c 3`.
The first S1 dump and the first stock run used the same wrapper without `ionice -c 3` (it was
made mandatory afterwards); `ionice` changes I/O priority only, not results. The stock rerun and
the re-tokenize check below used the full wrapper.
`LB=/home/prodrifterdk/Documentos/projects/llama.cpp-q4x-oracle/build/bin`.

S1 prompt: `The quick brown fox jumps over the lazy`.

```bash
# tokenize: [760, 3841, 13477, 37550, 33075, 888, 279, 15217] (no BOS)
$WRAP $LB/llama-tokenize -m $M -p "The quick brown fox jumps over the lazy" --ids --log-disable --device none -t 6

# dump (cwd /home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps)
/usr/bin/time -v $WRAP /home/prodrifterdk/.hermes/workspaces/qwen38-engine/q4x-oracle-dump-build/qwen4exp_dump \
    -m $M --ids 760,3841,13477,37550,33075,888,279,15217 --out s1-oracle-cpu --n-gen 8 --device none -t 6

# stock greedy reference (same oracle build)
$WRAP $LB/llama-completion -m $M -p "The quick brown fox jumps over the lazy" -n 8 -c 4096 \
    --temp 0 --top-k 1 --repeat-penalty 1.0 -no-cnv --no-repack --special --verbose-prompt --device none -t 6

# stock ids: re-tokenize the generated continuation (stdout minus the 39-byte prompt and the
# trailing "\n\n" that llama-completion prints at exit); vocab only, special tokens parsed
tail -c +40 s1-stock.stdout | head -c -2 > s1-stock-continuation.txt
$WRAP $LB/llama-tokenize -m $M -f s1-stock-continuation.txt --ids --log-disable --device none -t 6

# compare self-test
python3 tools/qwen4exp_compare.py s1-oracle-cpu s1-oracle-cpu

# perturbation test, on a scratch copy outside the repo: scale hc_mixed-5 by 1.0001 (within
# tolerance) and l_last-20 by 1.1, then compare; expect first failure l_last-20 and exit 1
python3 tools/qwen4exp_compare.py s1-oracle-cpu $SCRATCH/s1-perturbed
```

Results (2026-11-22, Ryzen 5 8600G, 6 threads, model streamed from NVMe via mmap):

| Run | Wall | Peak RSS | Notes |
|---|---|---|---|
| dump S1, `--n-gen 8` | 179.4 s (load 159.8, prompt 9.2, gen 10.4) | 13883 MB (mostly mapped model pages; the scope caps at 14 GiB) | 1172 tensors, 154,892,416 B |
| `llama-completion` S1, `-n 8` | 151.4 s (load 128.3) | 13653 MB | |
| `llama-completion` S1, `-n 8`, rerun with `ionice -c 3` | 170.9 s (load 155.2) | 13806 MB | stdout byte-identical to the first run |

- Dump greedy ids: `[5388, 13, 271, 248045, 271, 248045, 271, 248045]`
  (`" dog"`, `"."`, `"\n\n"`, `<|im_start|>`, then `"\n\n"`, `<|im_start|>` twice more).
- `llama-completion` printed the same prompt ids (`--verbose-prompt`) and the same text,
  `The quick brown fox jumps over the lazy dog.\n\n<|im_start|>\n\n<|im_start|>\n\n<|im_start|>`.
  It prints pieces, not ids. Re-tokenizing the continuation gives
  `[5388, 13, 271, 248045, 271, 248045, 271, 248045]`, the dump's ids; and since it generated
  exactly 8 tokens (1 from the prompt pass + 7 eval runs) for 8 non-empty pieces, each piece is
  one token, so the mapping is one to one.
- No Vulkan or other GPU buffer is allocated (CPU-only build; the logs contain no `Vulkan`).
- The llama.cpp CPU vs Vulkan comparison asked for by section 5.1 was deferred here. P1 measured
  it later on the S set with the Vulkan build above: `docs/benchmarks/parity/2026-11-22/README.md`,
  "llama.cpp CPU vs Vulkan".
- All 36 section 5.3 names are emitted by the graph. PLE runs only at layer 1
  (`qwen4exp.ple.layers = [1]`), so `ple_gate`, `ple_gated_value` and `ple_conv_out` exist for
  layer 1 only.
- Compare self-test: 1172 tensors identical, all metrics exactly 0 (cos 1), exit 0. A scratch copy
  with `hc_mixed-5` scaled by 1+1e-4 (passes, rel-L2 1.0e-4) and `l_last-20` scaled by 1.1 reports
  `l_last-20` as the first failing tensor (rel-L2 1.0e-1 > 2.7e-2) and exits 1.
