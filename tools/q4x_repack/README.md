# q4x_repack — Qwen4-35B-A3B → ntransformer inventory

The engine's `qwen4exp` loader was written against the Strata layout: fused weights
split into the pairs its inventory calls `Separate`
(`src/model/qwen4exp/q4x_model.cpp`, `build_inventory`). The Unsloth release of
Qwen4-35B-A3B ships the llama.cpp layout, with those weights fused. This tool
rewrites the published GGUF into the inventory the engine already supports, byte
for byte, with no dequantisation and no external packages (Python 3 stdlib only).

```
tools/q4x_repack/
  repack.py               entry point
  q4x_repack/ggml_types.py  ggml type geometry + reference dequantizers (tests)
  q4x_repack/gguf_reader.py GGUF v3 header/KV/tensor-info reader, range IO over shards
  q4x_repack/inventory.py   the engine's config + inventory port (Separate/Merged/Mixed)
  q4x_repack/recipe.py      the split/fuse/rename plans
  q4x_repack/writer.py      slicing (Piece) + streaming GGUF v3 writer
  q4x_repack/cli.py         CLI: --inspect, repack, verification, manifest
  tests/                    synthetic GGUF fixtures + unittest suite
```

## Usage

```bash
M=~/.hermes/models/qwen4-35b-a3b/main/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
H=~/.hermes/models/qwen4-35b-a3b/mtp/mtp-Qwen4-35B-A3B-Q8_0.gguf
O=~/.hermes/models/qwen4-35b-a3b/engine

# inventory of the source, nothing written (same detection logic as the engine)
python3 tools/q4x_repack/repack.py --inspect -i "$M"
python3 tools/q4x_repack/repack.py --inspect --per-tensor -i "$O/engine.gguf"

# the repack; 35 GB read + 35 GB written, CPU/IO only
ionice -c3 nice -n 15 python3 tools/q4x_repack/repack.py \
    -i "$M" -o "$O" --mtp "$H" --ram-mb 1500
```

`--mtp` without a path takes the MTP block (`blk.40`) out of the model shards
instead of the standalone head GGUF; either source is accepted and the block is
located by its `nextn.*` tensors.

Output directory:

| file | content |
|---|---|
| `engine.gguf` | the trunk (40 blocks) with every fused weight split; all metadata copied except `split.*` |
| `mtp.gguf` | (with `--mtp`) the 31 tensors of the `qwen4exp-mtp` contract from `src/model/qwen4exp/q4x_mtp.cu` |
| `manifest.json` | per tensor: source, destination, `ne`, type, bytes, sha256; per split: the source sha256 and the tiling proof; the type blockers |

## The splits, and why they are byte-exact

A quantised tensor stores `block_elems` weights in `block_bytes` bytes (Q8_0: 32/34,
the K-quants: 256/144..292, IQ4_XS: 256/136). Cutting a tensor along an axis at
boundary `b` moves `b * prod(ne[:axis])` elements, so the cut is only defined when
that product is a multiple of `block_elems`. `writer.axis_piece` enforces exactly
that and raises `BoundaryError` (exit 2, no output written) otherwise — the tool
never approximates a boundary.

| source (release) | destination (engine) | cut |
|---|---|---|
| `blk.N.attn_qkv_gate.weight` `[2048, 12288]` | `attn_qkv` `[2048, 8192]` + `attn_gate` `[2048, 4096]` | `ne[1]` at row 8192 |
| `blk.N.ssm_beta_alpha.weight` `[2048, 64]` | `ssm_beta` `[2048, 32]` + `ssm_alpha` `[2048, 32]` | `ne[1]` at row 32 |
| `blk.N.hc_attn_down_inject.weight` `[8192, 260]` | `hc_attn_down` `[8192, 256]` + `hc_attn_inject` `[8192, 4]` | `ne[1]` at row 256 |
| `blk.N.hc_ffn_down_inject.weight` `[8192, 260]` | `hc_ffn_down` + `hc_ffn_inject` | `ne[1]` at row 256 |

Boundary arithmetic on the real file (Q8_0, 32-element blocks; 8192 is 32×256):

- `attn_qkv_gate`: `8192 rows × 2048 = 16,777,216` elements, `% 32 == 0`;
  4,194,304 blocks per half exactly.
- `ssm_beta_alpha`: `32 × 2048 = 65,536` elements, `% 32 == 0`.
- `hc_*_down_inject`: `256 × 8192 = 2,097,152` elements, `% 32 == 0` (and `% 256 == 0`
  for the MTP block's Q5_K copy).

The hyper-connection pair is split too even though the engine tolerates the merged
form (`q4x_forward.cpp:1190` only rejects `Mixed`): the acceptance criterion for
this phase is that `--inspect` reports `separate` for **every** variant, and the cut
is free.

## Why the fused order is q|k|v|gate, and beta|alpha

Read from the pinned llama.cpp oracle `llama.cpp-q4x-oracle` @ `e6d624b9a4b9`
(the same revision `docs/QWEN4EXP.md` cites), which is what produced the release:

1. The converter merges the pair, so the merged tensor is `[a | b]` in rows:
   `conversion/qwen.py:528` — `yield (merged, torch.cat([halves[0], halves[1]], dim=0))`
   (`dim=0` is the output/row dimension of a `[out, in]` weight → in GGUF `ne[1]`).
   For the GDN layers `conversion/qwen4exp.py:188-193` registers
   `ATTN_QKV_GATE = (ATTN_QKV, ATTN_GATE)`; the llama.cpp runtime allocates the
   merged tensor as `{n_embd, key_dim*2 + value_dim}` then `… , value_dim`
   (`src/models/qwen4exp.cpp:280`), i.e. qkv rows first, gate rows second.
2. The qkv part is `q | k | v`, not something else:
   `conversion/qwen.py:670-680` slices `q = w[:q_dim]`, `k = w[q_dim:q_dim+k_dim]`,
   `v = w[q_dim+k_dim:]` and returns `torch.cat([q, k, v], dim=0)`.
   The runtime splits it back at the same offsets: after `ssm_conv1d`
   (`conv_channels = head_k_dim*num_k_heads*2 + head_v_dim*num_v_heads`,
   `src/models/qwen4exp.cpp:1149-1183`) it views q at offset 0, k at
   `head_k_dim*num_k_heads` elements and v at `2*head_k_dim*num_k_heads` elements.
   `ssm_conv1d [4, 8192]` with `conv_dim = 2*2048 + 4096` is the same statement in
   the file itself.
3. beta|alpha: `conversion/qwen.py:684-690` reorders each of the two source
   tensors and the merge is again `cat([beta, alpha], dim=0)`; the runtime reads
   beta from offset 0 and alpha from `ggml_row_size(type, num_v_heads)` of the
   merged rows (`src/models/qwen4exp.cpp:1112-1121`). Row 0..31 = beta, 32..63 =
   alpha.

V heads: `_LinearAttentionVReorderBase` (`conversion/qwen.py:483`) permutes the V
heads from grouped to tiled order, but it does so *inside* the v rows
(`in_proj_qkv`: `v = reorder_rows(v)` before the concat, `conversion/qwen.py:670-680`)
and inside `in_proj_b`/`in_proj_a` (head_dim 1, `conversion/qwen.py:686-690`). Both
permutations are strictly inside a part, so neither moves the 8192-row or the
32-row boundary this tool cuts on. Head *order within* the v/alpha parts is left
exactly as the release wrote it; if the engine's GDN kernels expect a different
internal order that is a separate (kernel-side) question, not a repack one.

Residual risk: this is a proof from the converter and runtime that produced and
consumes the file, not from a numeric oracle dump of the release. Lane P4's
oracle comparison (`qwen4exp_compare.py`) is what closes that loop.

## MTP → `qwen4exp-mtp`

Sources: `blk.40.nextn.*` (fused fc, norms, head mixer) plus the block's own
attention/MoE/hyper-connection tensors and `ffn_{gate,up,down}_exps`, either from
the model shards or from the standalone `mtp-…-Q8_0.gguf` (which carries the same
30 tensors at Q8_0).

| release | contract | operation |
|---|---|---|
| `nextn.eh_proj` `[4096, 2048]` | `mtp.fc_embedding` + `mtp.fc_hidden` `[2048, 2048]` | split `ne[0]` at 2048 (the converter writes `cat([fc_embedding, fc_hidden], dim=1)`, `conversion/qwen4exp.py:158-165`) |
| `nextn.enorm` / `hnorm` | `mtp.pre_fc_norm_embedding` / `_hidden` | rename |
| `nextn.hc_head_{norm,down,up}` | `mtp.hyper_connection_mixer.*` | rename |
| `hc_{attn,ffn}_down_inject` `[8192, 260]` | `…_hyper_connection.input_mix_weight_down` `[8192,256]` + `block_inject_weight` `[8192,4]` | split `ne[1]` at 256 (or pass separate `hc_*_down` + `hc_*_inject` through) |
| `hc_{attn,ffn}_{norm,up}` | `…_hyper_connection.{hc_norm,input_mix_weight_up}` | rename |
| `ffn_gate_exps` + `ffn_up_exps` | `mtp.layers.0.mlp.experts.gate_up_proj` `[2048,1024,256]` | per expert: gate rows then up rows (`q4x_mtp.cu` reads `gu` as one buffer and `up=nullptr`) |
| `ffn_down_exps` | `mtp.layers.0.mlp.experts.down_proj` | rename |
| `ffn_gate_inp` / `ffn_gate_inp_shexp` | `mlp.gate` / `mlp.shared_expert_gate` | rename; the release's 1-D `[2048]` is emitted as `[2048,1]` (same bytes) |
| `ffn_{gate,up,down}_shexp` | `mlp.shared_expert.{gate,up,down}_proj` | rename |
| `attn_{q,k,v,output}` | `self_attn.{q,k,v,o}_proj` | rename |
| `attn_{q,k}_norm` | `self_attn.{q,k}_norm` | rename |
| `indexer.q_proj` + `k_proj` | `indexer.index_qk_proj` `[2048,640]` | fuse rows (q then k) |
| `indexer.{q,k}_norm` | `indexer.{q,k}_layernorm` | rename |

### Type blockers (not requantised)

The contract in `q4x_mtp.cu` pins BF16 for the dense weights, F32 for the norms and
Q2_0 for the routed experts. The release does not have those types, and this tool
does not requantise. Every difference is written to `manifest.json["blockers"]`
(`{tensor, source_type, contract_type, reason}`) and summarised in the `mtp.gguf`
metadata as `q4x.repack.type_blockers`. On `UD-Q4_K_M` + the Q8_0 head the dense
tensors are Q5_K/Q8_0 (BF16 expected) and the experts Q4_K/Q5_K/Q8_0 (Q2_0
expected), so the produced `mtp.gguf` is structurally correct (names, shapes,
fusions) but `mtp_head_check` will refuse it until the contract or the quantiser
decision changes. That is a declared blocker, not a silent conversion.

## Verification (runs on every real invocation)

1. Plan coverage: every source tensor's bytes are tiled exactly once across the
   outputs (gap/overlap check on file offsets). Replaced-by-head inputs are listed
   as `accounting.unused_inputs` instead of failing.
2. Output header re-read with the same reader, tensor-by-tensor `ne`/type/bytes.
3. Every transformed output tensor is re-read from disk and compared byte for byte
   with its source runs (`bytes_compared`, `mismatches`).
4. For each transformed source: sha256 of the source (contiguous read) and, when
   the destinations are the source read straight through, sha256 of their
   concatenation — equality asserted. `eh_proj` (column split) is reordered by
   construction and is proven by the tiling check instead; fused sources (gate|up,
   indexer q|k) name the destination they were fused into.
5. `engine.gguf` is re-opened, `build_inventory` re-run: the run fails unless every
   variant is `separate` with no inventory errors.

## Memory, IO, machine

- Streaming only: one `chunk` buffer at a time, `chunk = min(64 MiB, ram_mb/8)`,
  default `--ram-mb 1500` → 64 MiB. No tensor and no header array is ever fully
  materialised (tokenizer arrays are skipped and copied verbatim from the file).
- Suggested cap:

  ```bash
  systemd-run --user --scope -q -p MemoryHigh=2G -p MemoryMax=3G \
      -p MemorySwapMax=0 -- ionice -c3 nice -n 15 \
      python3 tools/q4x_repack/repack.py -i "$M" -o "$O" --mtp "$H"
  ```
- Output is written to `<out>.partial` and renamed on success, so a killed run
  leaves no half file pretending to be `engine.gguf`.
- No GPU, no network.

## Tests

```bash
python3 tools/q4x_repack/tests/test_repack.py -v
```

19 tests, no pytest. Fixtures are synthetic GGUFs written by a second, independent
encoder in `tests/synth.py` (2 trunk layers of Q8_0 and Q4_K + one MTP block, plus
a deliberately misaligned geometry). Covered: reader round-trip, `--inspect` on a
merged source and on the repacked output, exact dequantised row equality for the
Q8_0 and Q4_K splits, hyper-connection split, MTP contract names/shapes,
gate|up per-expert fusion, `eh_proj` column split, indexer q|k fusion, type
blockers, byte accounting, refusal of a misaligned boundary, and the
standalone-head input path.
