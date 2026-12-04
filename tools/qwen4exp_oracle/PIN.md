# qwen4exp oracle pin (P4)

Pinned llama.cpp commit, CPU-only oracle for Qwen4-35B-A3B.

| Field | Value |
|---|---|
| Commit | `59b716523f1ba73be12a9f0f51eb4c072b7fa523` |
| Date | 2026-12-03 13:43:35 -0800 |
| Subject | `hexagon: move conv2d_dw kernels to a separate file (#32982)` |
| Remote | `https://github.com/ggerganov/llama.cpp.git` (branch `master` as fetched 2026-12-04) |
| Checkout | `/home/prodrifterdk/Documentos/projects/llama.cpp-q4x-oracle` (detached HEAD, clean) |

Why this commit: it is tip of upstream `master` on 2026-12-04 and contains the release
support for the family, `74e7f44650e264c311e777cd894e24f9847dc050` `model: qwen4 (#33626)`
(chat template, vocab, `models/qwen4exp.cpp`, conversion), plus
`7dca4a8da` `qwen4exp : simplify the PLE conv graph (#33380)`.

The previous pin `e6d624b9a` (2026-11-21) already carried a pre-release `qwen4exp`
architecture name, but predates `model: qwen4`; it is not the oracle for the released
`UD-Q4_K_M` GGUF.

## Build (CPU only)

Out-of-tree build, outside both the llama.cpp and ntransformer repos:

```bash
cmake -S /home/prodrifterdk/Documentos/projects/llama.cpp-q4x-oracle \
      -B /home/prodrifterdk/.hermes/workspaces/qwen38-engine/llama-oracle-cpu-build-p4 \
      -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_HIP=OFF \
      -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build /home/prodrifterdk/.hermes/workspaces/qwen38-engine/llama-oracle-cpu-build-p4 \
      -j 12 --target llama llama-tokenize llama-completion
```

The oracle SHA is compiled into the dump tool at configure time
(`git rev-parse --short=9 HEAD`, `-dirty` if tracked files changed) and recorded in every
`manifest.json` as `oracle_sha`.

## Model

Original llama.cpp-layout release, not the ntransformer repack:

```
/home/prodrifterdk/.hermes/models/qwen4-35b-a3b/main/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
/home/prodrifterdk/.hermes/models/qwen4-35b-a3b/main/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf
```

## What llama.cpp detects (verbose load)

```
print_info: arch       = qwen4exp
print_info: n_ctx_train = 1048576
print_info: n_embd      = 2048
print_info: n_layer     = 40      (n_layer_all = 41, blk.40 is the MTP/nextn block)
print_info: n_expert    = 256     (n_expert_used = 8)
print_info: model type  = 35B.A3B
print_info: model params = 56,38 B
```

No architecture errors: load is rc=0 and the only lines about the model are the expected
`model has unused tensor blk.40.* -- ignoring` warnings (the MTP block is loaded as
`nextn`, not into a default 40-layer graph).
