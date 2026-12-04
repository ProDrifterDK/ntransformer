# QWEN4EXP MTP head: producing and checking the draft-block GGUF

Row D-MTP of DESIGN-v2b (section 5), under binding upstream decisions 3, 4 and 11
(`launch-v2/DECISIONS-upstream-2026-11-22.md`). The engine loads an MTP head GGUF when one is
given (`Q4X_MTP_HEAD`, CLI `--mtp-head`); producing that GGUF is a **procedure outside this
repository** (decision 3: no checkpoint-fetching code or artifacts in the repo), and the layout is
Strata's `qwen4exp-mtp` layout (decision 11) — not llama.cpp's `blk.48.*` layout, which comes from
the original implementation for single-block models without experts. No tool produces a
`blk.48.*` qwen4exp MTP file today: llama.cpp's qwen4exp converter drops the head entirely
(`supports_mtp_export = False`, per Strata's `mtp_pack.py` header). The engine side (loader, draft
loop, verify windows) is task Q7c; this page is the contract it implements against and the whole of
what the repo holds for head production.

Everything below was measured on this box (Box A) on 2026-11-22/23 by reading the artifacts on
disk: `~/.hermes/workspaces/strata-data/mtp/` and `~/.hermes/workspaces/strata-data/RESULTS.md`
(preparation table, "Exact commands"), the Strata checkout, and the pack's own header. Nothing was
downloaded for this page and nothing in the repo fetches the head.

## 1. Tools and pins

| Item | Value |
|---|---|
| Tool source | Strata checkout `~/.hermes/vendor/strata` (read-only), commit `c6f6427d9de9016fd92d13e29740f65625261df7` (release 0.2.19, engine 0.1.65) |
| Tool licence | MIT, `Copyright (c) 2026 Niko1221 and the Strata contributors` (`LICENSE` in the checkout) |
| Checkpoint | Hugging Face `Qwen/Qwen3.8-Flash-Next`, BF16, 360 GB in 131 safetensors shards |
| Pinned checkpoint revision | `de4b8e4d43b917e7706784d8bb445c9af86a3540` (the `sha` from the model API; hard-coded in `mtp_fetch.py` as `PINNED_REVISION`) |
| MTP block in the checkpoint | 31 `mtp.*` tensors scattered over 28 shards, 5,214,301,696 bytes (5.21 GB) |
| Tools used | `terminal/tools/mtp_fetch.py` (inventory / fetch / verify), `terminal/tools/mtp_pack.py` |

`mtp_fetch.py` never downloads the checkpoint: safetensors shards carry a JSON header
(name -> dtype, shape, byte range) at the front, so it reads shard headers plus only the byte
ranges of the `mtp.*` tensors, with HTTP range requests. Every range read must answer 206 with
the exact `Content-Range` asked for (a mirror that ignores `Range` answers 200 with the whole
shard, which neither a size nor a hash check would catch; `mtp_fetch.py` refuses it), every
fetched tensor is checked against the pinned revision's SHA-256, and `fetch` is resumable — a
tensor is kept only if it hashes to the pinned value. `HF_ENDPOINT` selects a mirror (the SHA-256
checks still apply); `STRATA_MTP_REVISION` names another revision to fetch; the pinned revision
itself is never silently replaced (`STRATA_ALLOW_UNPINNED=1` is the explicit opt-out if the pin
ever 404s).

`mtp_pack.py` packs the 31 fetched tensors into one GGUF: dense tensors (attention, indexer,
hyper-connections, shared expert, router, fc/norms) stay BF16, 1-D norms are widened to F32, and
the two routed-expert tensors are quantized to `--experts {q2_0,q4_0,q8_0}` keeping the
checkpoint's fused layout, quantized along the input axis, streamed one expert at a time (the
fused gate/up tensor alone would be 6.7 GB as float32 and is never materialized whole). It writes
a per-tensor report next to the output (`<out>.report.json`).

`mtp_rt.py` (+ `terminal/data/draft_vocab.bin`) builds Strata's **own** drafter runtime
(`experts.bin`, `dense.bin`, a draft vocab subset). ntransformer does not need it: the engine reads
the GGUF directly. It is listed here only because the Box A procedure ran it for Strata's
baseline.

## 2. The procedure, as run on this box (2026-11-22/23)

CPU-only, no GPU involved. Each step ran under
`systemd-run --user --scope -q -p MemoryHigh=9G -p MemoryMax=11G -p MemorySwapMax=0 -- nice -n 10
ionice -c 3` from a Strata checkout; `--out mtp` is a directory of your choice (Box A:
`~/.hermes/workspaces/strata-data/mtp`).

```
/usr/bin/python3 -B terminal/tools/mtp_fetch.py inventory --out mtp   # shard headers only (KBs per shard)
/usr/bin/python3 -B terminal/tools/mtp_fetch.py fetch --out mtp      # the 31 tensors, resumable; 5.21 GB
/usr/bin/python3 -B terminal/tools/mtp_fetch.py verify --out mtp     # re-hashes all tensors; exit 3 if any bad
/usr/bin/python3 -B terminal/tools/mtp_pack.py --src mtp --experts q2_0 --out mtp/mtp-q2_0.gguf
# Strata's own drafter only (not needed by ntransformer):
/usr/bin/python3 -B terminal/tools/mtp_rt.py --gguf mtp/mtp-q2_0.gguf --out mtp/rt
cp terminal/data/draft_vocab.bin mtp/rt/
```

What each step leaves behind (Box A sizes, `ls`/`du` of the directory):

| Artifact | Content | Size |
|---|---|---|
| `mtp-inventory.json` / `.md` | shard map of the 31 tensors at the pinned revision (`repo` = the pinned URL, `total_bytes` 5,214,301,696) | 7.5 KB / 2.4 KB |
| `tensors/` | 31 raw BF16 tensor files + `mtp-manifest.json` (dtype, shape, source shard, byte range, SHA-256 per tensor) | 4.9 GiB on disk |
| `mtp-q2_0.gguf` | the pack | 889,017,216 B (889 MB) |
| `mtp-q2_0.gguf.report.json` | per-tensor format/bytes; for the experts also the relative RMS error of the first 8 experts | 3.6 KB |
| `rt/` (Strata only) | `experts.bin` 707,788,800 B, `dense.bin` 116,099,072 B, `draft_vocab.bin` 425,196 B | 0.8 GB |

`verify` prints only bad tensors, so its pass record on Box A is the empty `mtp_verify.log` plus
the run continuing; re-running it on 2026-11-23 gave rc=0, silent (all 31 SHA-256s match the
pinned revision). Disk cost of the whole procedure: about 6.1 GB without `rt/`, 6.9 GB with it.
Box A timings (file mtimes): fetch 02:15-02:17 (CDN waits visible in `mtp_fetch.log`), pack
02:17-02:19 — the two expert tensors dominate it (38.5 s down, 74.6 s gate/up in the report).

## 3. The pack: sizes and hashes (Box A, q2_0)

| Quantity | Value |
|---|---|
| File size | 889,017,216 B (889 MB decimal, 848 MiB); tensor data 889,014,272 B, ending exactly at EOF |
| sha256 (file) | `a22206a4d74eafbf31063a84610292535fb3b49af9a339963817fd04aed81e4d` |
| Routed experts (Q2_0) | 707,788,800 B (0.71 GB): `gate_up_proj` 471,859,200 + `down_proj` 235,929,600 |
| Dense BF16 + F32 norms | about 0.18 GB |
| Quantizer | q2_0, 64-element blocks, per-block MSE scale search over the grid {-1, 0, 1, 2} x d (not ggml reference rounding; the ggml reference sets d = max|w| and never uses +2) |
| Reconstruction error (sanity only, first 8 experts per tensor) | relative RMS 0.429 (gate/up), 0.424 (down) — draft acceptance is what decided the format, not this number |
| Alternative arms | `--experts q4_0` ~1.42 GB, `q8_0` ~2.67 GB (Strata kept for acceptance comparison; the engine's contract is q2_0) |

## 4. The GGUF contract the engine checks (Q7c)

GGUF v3, alignment 32, 5 metadata keys, 31 tensors — 20 BF16, 9 F32, 2 Q2_0. Names, `ne` (ggml
order, innermost dimension first, in elements) and byte counts exactly as in the Box A header:

| Metadata key | Value |
|---|---|
| `general.architecture` | `qwen4exp-mtp` (anything else is refused) |
| `strata.mtp.source` | `Qwen/Qwen3.8-Flash-Next BF16 checkpoint, mtp.* tensors` |
| `strata.mtp.source_sha256` | `4ef372235caf4a756be32c0c62856c251d24df3d785a0c7a9e8c7181e27a6e8c` — sha256 of `json.dumps({name: sha256}, sort_keys=True)` over the fetch manifest; recomputed from the on-disk `mtp-manifest.json` it matches, so it ties the pack to the exact pinned-revision tensors |
| `strata.mtp.expert_format` | `q2_0` |
| `strata.mtp.expert_quantizer` | `per-block MSE scale search` |

| Tensor | Type | ne | Bytes |
|---|---|---|---:|
| `mtp.fc_embedding.weight` | BF16 | [2560, 2560] | 13,107,200 |
| `mtp.fc_hidden.weight` | BF16 | [2560, 2560] | 13,107,200 |
| `mtp.hyper_connection_mixer.hc_norm.weight` | F32 | [10240] | 40,960 |
| `mtp.hyper_connection_mixer.input_mix_weight_down.weight` | BF16 | [10240, 320] | 6,553,600 |
| `mtp.hyper_connection_mixer.input_mix_weight_up.weight` | BF16 | [320, 10240] | 6,553,600 |
| `mtp.layers.0.attn_hyper_connection.block_inject_weight.weight` | BF16 | [10240, 4] | 81,920 |
| `mtp.layers.0.attn_hyper_connection.hc_norm.weight` | F32 | [10240] | 40,960 |
| `mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight` | BF16 | [10240, 320] | 6,553,600 |
| `mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight` | BF16 | [320, 10240] | 6,553,600 |
| `mtp.layers.0.mlp.experts.down_proj` | **Q2_0 (type 42)** | [640, 2560, 512] | 235,929,600 |
| `mtp.layers.0.mlp.experts.gate_up_proj` | **Q2_0 (type 42)** | [2560, 1280, 512] | 471,859,200 |
| `mtp.layers.0.mlp.gate.weight` | BF16 | [2560, 512] | 2,621,440 |
| `mtp.layers.0.mlp.shared_expert.down_proj.weight` | BF16 | [640, 2560] | 3,276,800 |
| `mtp.layers.0.mlp.shared_expert.gate_proj.weight` | BF16 | [2560, 640] | 3,276,800 |
| `mtp.layers.0.mlp.shared_expert.up_proj.weight` | BF16 | [2560, 640] | 3,276,800 |
| `mtp.layers.0.mlp.shared_expert_gate.weight` | BF16 | [2560, 1] | 5,120 |
| `mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight` | BF16 | [10240, 4] | 81,920 |
| `mtp.layers.0.mlp_hyper_connection.hc_norm.weight` | F32 | [10240] | 40,960 |
| `mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight` | BF16 | [10240, 320] | 6,553,600 |
| `mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight` | BF16 | [320, 10240] | 6,553,600 |
| `mtp.layers.0.self_attn.indexer.index_qk_proj.weight` | BF16 | [2560, 640] | 3,276,800 |
| `mtp.layers.0.self_attn.indexer.k_layernorm.weight` | F32 | [128] | 512 |
| `mtp.layers.0.self_attn.indexer.q_layernorm.weight` | F32 | [128] | 512 |
| `mtp.layers.0.self_attn.k_norm.weight` | F32 | [256] | 1,024 |
| `mtp.layers.0.self_attn.k_proj.weight` | BF16 | [2560, 512] | 2,621,440 |
| `mtp.layers.0.self_attn.o_proj.weight` | BF16 | [6144, 2560] | 31,457,280 |
| `mtp.layers.0.self_attn.q_norm.weight` | F32 | [256] | 1,024 |
| `mtp.layers.0.self_attn.q_proj.weight` | BF16 | [2560, 12288] | 62,914,560 |
| `mtp.layers.0.self_attn.v_proj.weight` | BF16 | [2560, 512] | 2,621,440 |
| `mtp.pre_fc_norm_embedding.weight` | F32 | [2560] | 10,240 |
| `mtp.pre_fc_norm_hidden.weight` | F32 | [10240] | 40,960 |

Notes the loader relies on:

- **Type 42 is Q2_0 in Strata's GGUF numbering** (`strata_gguf.py:74`), the GSQ-RCO routed-expert
  encoding; `gguf-py` has no member for it (as of 0.19), which is why stock GGUF tooling refuses
  these files. The engine reads it with its existing type-42 parser (Q1). Block geometry: 64
  elements -> 18 bytes, so a tensor's bytes = elements / 64 * 18.
- **`ne` is in elements and ggml order** (innermost first). The checkpoint/manifest shapes are the
  reverse: `gate_up_proj` is `[512, 1280, 2560]` in HF order (512 experts, rows, input). One
  expert is [2560, 1280] fused gate+up (2 x 640 rows) plus [640, 2560] down, matching the main
  model's expert geometry.
- **Fused experts**: 2 tensors, not 3 — gate and up share one tensor, unlike the main model's
  separate `ffn_gate_exps` / `ffn_up_exps`.
- **The head carries no embedding and no LM head**: drafts reuse the main model's. The MTP
  experts (0.71 GB) live in their own VRAM slots.

Compatibility with the model (DESIGN-v2b 5: the loader refuses a head whose `n_embd`, `n_expert`
or vocabulary differ from the model). Both supported files carry identical hparams (read from
their GGUF headers): `embedding_length` 2560, `expert_count` 512, `expert_used_count` 10,
`expert_feed_forward_length` 640, `block_count` 48, vocab 248,320, `hyper_connection.count` 4
(hidden 4 x 2560 = 10,240 — exactly the HC tensor widths above). The head matches both.

Runtime parameters (DESIGN-v2b 8): `Q4X_MTP_HEAD` (CLI `--mtp-head`); default none, MTP off and
nothing allocated. `Q4X_MTP_DEPTH` (planner chooses, at most 3), `Q4X_MTP_MIN_P` (default 0.5).

### 4b. The Qwen4-35B-A3B release head: accepted types (P3)

`tools/q4x_repack` carries the release's tensor types over unchanged, so the loader accepts them
instead of requantising (`mtp_contract` in `src/model/q4x_mtp.cu` derives every shape from `Config`
and every type list from the kernel that runs the tensor). The 31 names are the same as above.

| Role | Accepted types | On the device |
|---|---|---|
| dense (fc, hc mixers, q/k/v/o, shared expert) | `Q8_0` (release), `BF16` (Flash-Next pack) | verbatim; `DenseW` carries the type into the GEMV |
| norms (pre_fc, q/k, hc, indexer layernorms) | `F32` | verbatim, or `1 + w` for a raw pack (see below) |
| router `mlp.gate`, `mlp.shared_expert_gate` | `F32` (release) or `BF16` (Flash-Next pack) | F32 always: F32 verbatim, BF16 widened exactly once |
| routed experts `gate_up_proj` / `down_proj` | a pair `moe::expert_kernels` wires: fused `Q2_0`/`Q2_0`, `Q8_0`/`Q8_0`, `Q4_K`/`Q8_0`, `Q4_K`/`Q5_1`, `Q5_K`/`Q8_0`, (`IQ2_S`/`IQ2_XXS`/`IQ1_M`)/`Q2_0` | `Q2_0` fused; the others split the fused rows into gate then up (same bytes), `Q8_0` on f32 activations |
| indexer `index_qk_proj` | `Q8_0`, `BF16` | not uploaded (the head's indexer is unused) |

`Q4_0` and `Q6_K` have no `expert_kernels` instance: such a head is refused by name (the refusal
lists the wired pairs and says nothing is requantised). The mixer's `down`/`up`/`inject` matrices
must share one type (`HcMixWeights` carries one), and a `q8_1` expert pair needs `ff / 32 <= 32`
for the f32-h down stage.

**Norm convention.** The Flash-Next pack was cut from the raw HF tensors, whose norms are the
Gemma-style `w` the runtime adds 1 to; the release is an already-converted GGUF, where the
converter folded each gamma to `1 + w` (`llama.cpp src/models/qwen4exp.cpp`, `build_hc_mix`), and
the trunk engine loads its own norms verbatim. The loader therefore folds only when the file
declares the raw pack's `strata.mtp.source` key (the Flash-Next pack), and uses the release's
values verbatim. Measured on the two files: the pack's `pre_fc_norm_embedding` is
`[-0.88 .. -0.28]`, mean `-0.764` (+1 gives `[0.12 .. 0.72]`, mean `0.236`, the shape of a gamma);
the release's is `[0.090 .. 0.529]`, mean `0.144`, and its hc norms reach `12.0`, which is a
multiplicative gamma, not a zero-centred delta.

**Acceptance telemetry.** Every request that drafts logs its counters once and prints one line per
session: `drafts offered N, accepted M, acceptance r` (`mtp_accept_line` in `q4x_run_cli.cpp`, used
by the generate session line and by each `--bench` pass line; the benchmark JSON keeps
`mtp_offered` / `mtp_accepted` / `mtp_acceptance` per run). The counters never enter the generated
ids: the verify window decides every emitted token.

## 5. Licences

- The tools are Strata's, MIT (`Copyright (c) 2026 Niko1221 and the Strata contributors`). This
  page documents their use; no part of them is vendored here.
- The fetched tensors and the packed GGUF are **weights of `Qwen/Qwen3.8-Flash-Next`**, under that
  repository's licence (the Qwen licence), entirely separate from ntransformer and its MIT
  licence. Do not redistribute the pack without checking that licence.
- Nothing checkpoint-derived enters this repository (decision 3). The engine only ever *reads* a
  head file the user produced and keeps it outside the repo.

## 6. Check commands

Integrity of a copy (Box A digest):

```
sha256sum mtp-q2_0.gguf
# a22206a4d74eafbf31063a84610292535fb3b49af9a339963817fd04aed81e4d  mtp-q2_0.gguf
```

Fetched tensors (prints only bad ones; exit 3 if any):

```
/usr/bin/python3 -B <strata>/terminal/tools/mtp_fetch.py verify --out mtp
```

Header contract, read-only (header only, tensor data never read; handles type 42). Asserts the
architecture, the KV set, 31 tensors with the 20/9/2 type split, the two expert tensors' exact
`ne` and byte counts, per-tensor block geometry, and that the tensor data ends exactly at EOF:

```
/usr/bin/python3 - <<'PY'
import pathlib, sys
sys.path.insert(0, "<strata>/terminal/tools")     # Strata checkout (MIT), read-only
from gguf_reader import GGUFFile
g = GGUFFile(pathlib.Path("mtp-q2_0.gguf"))
assert g.version == 3
assert g.metadata["general.architecture"] == "qwen4exp-mtp"
assert g.metadata["strata.mtp.expert_format"] == "q2_0"
assert g.metadata["strata.mtp.expert_quantizer"] == "per-block MSE scale search"
assert len(g.tensors) == 31
assert g.by_type() == {"BF16": 20, "F32": 9, "Q2_0": 2}
exp = {"mtp.layers.0.mlp.experts.gate_up_proj": ([2560, 1280, 512], 471859200),
       "mtp.layers.0.mlp.experts.down_proj":   ([640, 2560, 512],  235929600)}
for t in g.tensors:
    b = t.expected_bytes()
    assert b is not None, t.name                       # block geometry known for the type
    assert g.data_start + t.offset + b <= g._size, t.name
    if t.name in exp:
        ne, want = exp[t.name]
        assert t.shape == ne and b == want, t.name
assert max(g.data_start + t.offset + t.expected_bytes() for t in g.tensors) == g._size
print("mtp head contract OK")
PY
```

All three were run on the Box A pack on 2026-11-23 and passed (the header check also refuses a
mutated header: flipping one byte of `general.architecture` fails the first assert).

Engine-side check (DESIGN-v2b 5; arrives with the Q7c head loader):

```
./build/ntransformer -m <model.gguf> --inspect --mtp-head mtp-q2_0.gguf
```

`--inspect` exists today for the model's hparams and tensor inventory; the `--mtp-head` form
prints the head's names, shapes and types against section 4 and refuses a mismatch, naming the
tensor (a head whose `n_embd`, `n_expert` or vocabulary differ from the model is refused with a
clear error, not loaded).

## 7. What to expect from this head (Q7c acceptance)

The head is produced from the **original** checkpoint. Both supported quantizations therefore use
a head whose dense weights differ (slightly for ISTA IQ2_XS, more for the huihui-abliterated
Q8_0 fine-tune):

- Acceptance measured by Strata with this exact head on Box A (drafts accepted / offered, greedy,
  128 tokens): IQ2_XS 0.805 / 0.921 / 0.656 (S1 / S2 / P512); Q8_0 0.646 / 0.895 / 0.732.
- The engine's MTP block check (Q7c) is acceptance-based, not oracle-based (llama.cpp has no MTP
  for this model to compare bits with): within +/-0.05 of Strata's 0.805 / 0.921 / 0.656 on the
  same prompts and head, plus a forced-wrong-draft test. A wrong MTP block cannot change committed
  output (verify guarantees it); it only lowers acceptance.
- **The comparator (main's ruling, 2026-11-25).** The gated comparison is acceptance teacher-forced
  on Strata's own token ids (`Q4X_MTP_REF`), so both drafters score identical text. On that protocol
  ours is within the band on every prompt: S1 0.853 vs 0.805 (+0.048), S2 0.958 vs 0.921 (+0.037),
  P512 0.671 vs 0.656 (+0.015) (Q7c, medians over Strata's reps 1-6, Box A,
  `docs/benchmarks/9070xt-2026-11-24-q7c/README.md`). Free-running acceptance on our own greedy text
  is **reported, not gated**. The two engines produce different texts, and Strata's own free-running
  acceptance varies widely from rep to rep: S1 0.74-0.91 on Box A, 0.70-0.90 on Box A2.
- Free-running acceptance on Box A2, n = 6 sessions per prompt, depth 3, min-p 0.5, 128 tokens, the
  section-10 gate budgets. These are Q11's gated cycles 1-6: ours is arm `oa` (binary
  `14032151252767fa`, tree `ca1eb4f` without the KL8 prefill change), Strata is config (a). Raw data:
  `qwen38-engine/dumps/q11/c{1..6}-oa.json`, `strata-data/runs/q11-c{1..6}-sa.jsonl`.

  | prompt | ours: median [min-max], distinct texts | Strata (a): median [min-max] |
  |---|---|---|
  | S1 | 0.924 [0.924-0.924], 1 text in 6 | 0.733 [0.696-0.903] |
  | S2 | 0.949 [0.948-0.949], 2 | 0.908 [0.885-0.935] |
  | P512 | 0.731 [0.581-0.989], 3 | 0.844 [0.629-0.929] |

  Ours repeats its text when the VRAM tier repeats (4,534-4,537 slots here), so its spread on S1 and S2
  is the spread of one or two texts, not of the drafter. Six more sessions at `Q4X_VRAM_GB=8.5`
  (Q11 `detfix`, `c12{1..6}-oa-fix.json`, tiers 4,079-4,274) give six S1 texts: S1 0.940 [0.580-1.000],
  S2 0.963 [0.949-0.979], P512 0.658 [0.589-0.989]. On S1, ours on its own text ranges from 0.58 to 1.00,
  wider than the gap to Strata's median. The free-running numbers therefore describe the text more
  than the drafter. The teacher-forced row is the one that compares drafters.
- Exactness (decision 4): in single-lane modes (parity-gpu, parity-cpu) greedy with MTP is
  token-identical to greedy without; in default mixed mode it is repeatable (I7) and any
  difference from plain greedy is reported with its first step and the margin there.
- On Q8_0, MTP **loses** speed on this box (Strata: S1 decode 1.92 -> 1.50 tok/s; a 4-token verify
  window routes more distinct experts and the extra misses come from the NVMe). The planner keeps
  MTP off there (predicted 0.99x).
- Speed with MTP in R2, by tree. In Q7c, verify rows were token-major (a window cost about T decode steps),
  and forced depth 3 lost on IQ2_XS: S1 20.29 vs plain 24.65 tok/s, P512 19.40 vs 33.31 (0.82x / 0.58x,
  Box A). Q7d batches the window rows (multi-column GEMVs, `launch_verify_attn`, the MoE union). On Box A2
  at the gate budgets (Q11), forced depth 3 now beats plain on IQ2_XS: 31.58 / 24.41 / 23.50 vs
  24.34 / 17.54 / 18.98 tok/s (S1 / S2 / P512, 1.30x / 1.39x / 1.24x). On Q8_0 it still loses
  (3.1-3.7 vs 4.2 tok/s, Q11 `od`). Since wave 5 (y5) the planner decides R2 by DESIGN-v2 3.3's window
  cost model (`moe/planner.h`, kMtpAcceptPrior and the constants beside it): MTP stays on when
  A * pass(plain plan, 1) / (pass(plan with the head, T) + drafts) >= 1.05. On Box A2 at the gate budgets it
  predicts 1.17-1.25x for IQ2_XS (on, depth 3; Q12 measured forced depth 3 at 1.19 / 1.27 / 1.00x plain)
  and 0.99x for Q8_0 (off). MTP in the default mode is repeatable per request
  (byte-identical logits for one P512 request, Q11 `mtpdiv`), but it holds a smaller VRAM tier (0.9 GB
  reservation), so it is not bitwise equal to plain across sessions.

## 7a. The engine side (Q7c)

- `Q4X_MTP_HEAD=<gguf>` or `--mtp-head <gguf>`: `plan_engine` checks the head against section 4 with
  shapes derived from the model's hparams (`mtp_head_check`, `q4x_mtp.cu`). A refused head is an
  error naming the tensor or key. Its device bytes (0.898 GB at ctx 4096) become the planner's MTP
  reservation. The planner keeps MTP on in R0/R1, and in R2 where the window cost model predicts >= 1.05x
  plain (this box: IQ2_XS on, Q8_0 off); `Q4X_MTP_DEPTH` forces it (0: off). With MTP off, nothing is
  allocated; with it on, the verify-window buffers are allocated before the VRAM tier is cut.
- The block (`MtpBlock`) reuses the engine's kernels: HC K9-K11, K18-K20 (dense attention over its own
  f16 K/V), the router, S4's fused Q2_0 expert instance and the dense BF16 GEMVs. It adds two small kernels:
  expert groups built from device ids, and the softmax probability of the argmax. Norms are loaded as `1 + w`.
  `pre_fc_norm_hidden` is one RMS over the 4 x 2560 streams (Strata's default). Drafts use the
  model's full LM head (Strata uses a vocabulary subset and Q8_0 projections).
- Draft loop: after each `step()` or `commit()`, the block's K/V is caught up to `n_past - 1`. Then
  `Engine::mtp_draft(next, depth)` runs the chain. Strata's window rule applies: a draft is offered while
  its probability is >= `Q4X_MTP_MIN_P` (0.5), and the first weak draft ends the chain without being offered.
  The window then verifies the drafts (Q7b), and `commit` replays or restores the state.
- Test hooks: `Q4X_MTP_TEST=wrong` (CLI) forces one wrong draft per window. `Q4X_MTP_REF=<file>`
  (bench) teacher-forces a reference text, for example Strata's own outputs, so that acceptance is compared
  on identical tokens. Measured results: `docs/benchmarks/9070xt-2026-11-24-q7c/README.md`.

## 8. Where the Box A artifacts live (read-only, outside the repo)

`~/.hermes/workspaces/strata-data/mtp/`: `mtp-inventory.{json,md}`, `mtp-manifest.json`,
`tensors/` (31 raw BF16 tensors, 4.9 GiB), `mtp-q2_0.gguf` + `.report.json`, `rt/` (Strata's own
drafter, not used by ntransformer). Logs: `strata-data/logs/mtp_{fetch,inventory,verify,pack,rt}.log`.
The Strata checkout pin and the checkpoint pin are in section 1; re-fetching reproduces the same
tensors bit for bit (SHA-256 per tensor against the pinned revision).
