# qwen4exp batched prefill, Q8a (RX 9070 XT, 2026-11-24)

Phase 3B wave 2, row Q8a: layer-major ubatch prefill (`src/model/qwen4exp/q4x_prefill.{h,cpp}`,
`q4x_moe_prefill.cu`), reached through `Engine::prefill` (CLI prompt and `--bench`). HIP, gfx1201, ROCm 10.2.
Engine commits on `feature/q4x-p3w2-fp`: 20ffac4 (core), a2b10b8 (comments), 8eeea1e (weight ring on a
second stream). Binaries: v2 = 20ffac4, v3 = 8eeea1e.

## What runs

Per chunk of up to `Q4X_PREFILL_CHUNK` tokens (default 512), layer by layer for all T tokens: PLE, hc_mix,
GDN conv + delta scan over T or attention (K21 dense causal; past 2051 tokens K23 selection + K20 per row,
through `launch_verify_attn`), the router for T rows (one CTA per row, `launch_router_topk_rows`), one
readback, then the union of the routed experts in demand batches through the expert store (VRAM-resident
first, then ascending id). Each expert: FP16 dequant of gate|up and down into a 3-slot weight ring on a
second stream, then two hipBLAS GemmEx (FP16 in, FP32 accumulate) with the SwiGLU between, over the expert's
token rows (gathered once per layer in expert order). Outputs stay in expert order; the ordered reduce sums
each token's rows in rank order k with the router weights (k_weighted_sum's arithmetic) and adds the gated
shared expert. Dense projections: FP16 dequant + GemmEx; the F32-widened router / indexer / shared gate:
SGEMM. Atomics are disallowed in hipBLAS/cuBLAS, so the bits repeat.

`Q4X_ACT_Q8=1` (parity mode), `Q4X_DUMP`, `Q4X_TRACE` and `Q4X_PREFILL=0` keep the token-by-token prompt.

## Correctness

S1 (8 prompt ids), every position's logits, `Q4X_VRAM_GB=8 Q4X_RAM_GB=5`, gpu split, ionice idle.

| check | result |
|---|---|
| parity mode unchanged, Q8_0 S1 `Q4X_ACT_Q8=1`, 32 tokens | sha256 `12429824f2e34af5`, 0 non-finite over 39 |
| parity mode unchanged, IQ2_XS S1 `Q4X_ACT_Q8=1`, 32 tokens | sha256 `6016aeec93501ea8`, 0 non-finite over 39 |
| F2 repeatable (IQ2_XS prefill, two processes) | byte-identical (`900a0c7bc818fb9c`); v3 (ring) = v2 bytes |
| F3 chunk 3 vs chunk 512 (state across chunks) | both pass F1 (max rel-L2 6.726e-2 vs 6.727e-2) |
| F4 index asserts (NaN poison) | 0 non-finite in every run, including PP4096 on both files |
| ctest `test_q4x\|test_moe\|test_quant` (HIP) | 19/19 pass |

F1, prompt logits against the llama.cpp CPU oracle (`-ub 1` dump as reference), 8 positions. The bound is
the parity table's free-running rule: <= 1.25 x the oracle's own `-ub 512` vs `-ub 1` drift
(`e2e_check.py`; `e2e-*.json` here).

| file | run | max rel-L2 | mean KL (nats) | prompt argmax |
|---|---|---|---|---|
| IQ2_XS | oracle ub512 (self) | 5.81e-2 | 2.06e-3 | 7/8 |
| IQ2_XS | ours token by token (default mode) | 6.25e-2 | 1.39e-3 | 7/8 |
| IQ2_XS | **ours batched prefill** | **6.73e-2** (bound 7.26e-2) | **1.91e-3** (bound 2.57e-3) | 8/8 |
| Q8_0 | oracle ub512 (self) | 7.85e-2 | 1.52e-3 | 8/8 |
| Q8_0 | ours token by token (default mode) | 8.15e-2 | 1.55e-3 | 8/8 |
| Q8_0 | **ours batched prefill** | **8.85e-2** (bound 9.81e-2) | **1.64e-3** (bound 1.90e-3) | 8/8 |

The FP16 GEMM moves the prompt logits a little further from the oracle than the f32-activation
token-by-token path (KL +37 % IQ2_XS, +6 % Q8_0), and stays inside the oracle's own batching drift.
`Q4X_PREFILL=0` gives the token-by-token bits back.

Mutation: `k_moe_combine` pairing rank k with router weight n_used-1-k: F1 fails (max rel-L2 0.595 vs 0.0726,
KL 0.169 vs 0.0026) and F2 fails; `e2e_check.py` exits 1 (`mutant-combine-weights.txt`).

## Speed

`--bench`, one process per row, a warm-up pass (discarded) then 1-2 measured passes, 4 generated tokens,
ctx 4096 (4200 for PP4096). Strata's budgets: `Q4X_VRAM_GB=9.95` (9.27 GiB tier asked; the device rule cut it
to 7.8-7.9 GB IQ2_XS / 6.8 GB Q8_0 with the 0.37 GB prefill scratch in place, 8.34 / 7.29 GB in the
token-by-token runs; device peak 14.48-14.54 GB incl. the desktop, sysfs), `Q4X_DEVICE_MAX_GB=14.45`, pinned arena
`Q4X_RAM_GB=10` (IQ2_XS) / `8.88` (Q8_0, Strata's guard value), 16 GiB cgroup, Strata's expert profile for
IQ2_XS, gpu split, normal I/O priority. **Loaded box** (three lanes, load average 9-14 logged per run): these
are interleaved A/B numbers; the gates against Strata are Q11's on an idle box.

| file, prompt | ours, token by token (`Q4X_PREFILL=0`) | ours batched v2 | ours batched v3 | Strata |
|---|---|---|---|---|
| IQ2_XS P512 | 16.70 s (30.7 tok/s) | 4.03 / 3.91 s (129.1 tok/s), between the two v3 runs | **3.51 / 3.56 s (144.9 tok/s); again after v2: 3.52 / 3.54 s (145.0)** | 137.6 tok/s (no-MTP), 159.8 (MTP config) |
| Q8_0 P1chat76 | 23.02 s | **11.02 / 11.38 s** | 12.76 / 12.83 s (SSD wait 11.5 s vs 10.2 s, load 14-16) | 14.4 s |
| Q8_0 P512 | - | 17.65 / 20.46 s (27.0 tok/s) | - | 21.6 tok/s |
| IQ2_XS PP4096 | - | 70.5 s (58.1 tok/s) | - | - |
| Q8_0 PP4096 | - | 184.2 s (22.2 tok/s) | - | - |

The 4 greedy tokens after P512 are the same in the batched and token-by-token runs (gen hash
`8e284779b1030aaf`), and so are those after P1chat76 (`ab12e16a6a...`).

Per-chunk counters (stderr `prefill chunk` lines): IQ2_XS P512 warm pass, v3: union 261 experts/layer,
56 store batches, router-readback wait 1.5 s, SSD wait 0.85-0.88 s of 3.5 s. Q8_0 and every PP4096 chunk are
SSD-bound (Q8_0 P76: 10.2 s of 11.4 s waiting for reads; PP4096 at chunk 512: each chunk re-reads its union,
17-27 s SSD wait per Q8_0 chunk). The next-layer stream did not fire in any measured run (it needs a union
>= 90 % of the experts, i.e. longer chunks); Q8b sizes the chunk to the prompt.

GPU time, IQ2_XS P512, v1 profile (rocprofv3, before the row-batched router and the ring): 2.15 s busy of a
6.9 s profiled chunk; FP16 dequant 0.89 s, per-row router top-k 0.39 s (now one launch per layer), GEMMs
~0.45 s, the rest elementwise/attention/GDN.

## Known limits

- Prefill demand batches go through the store's SLRU tiers: the prompt's union is admitted like decode
  traffic (no scan-resistant staging pool; the store has no non-inserting demand mode). After PP4096 the
  tiers are turned over (P512 measured right after it in one process: 6.69 s).
- The CPU lane is not used during prefill (Q8b: CPU share for small prompts).
- FP16 range: an activation or BF16 weight beyond 65504 would become inf (the finite checks above held on
  every run, including PP4096).
- `Q4X_STEP_LOG` has no lines for batched chunks (the per-chunk stderr line carries the counters).

## Regenerate

Scripts in the lane outputs (`qwen4exp-p3w2-20261124/q8a/.../outputs/scripts`): `mkprompts.py` (P512,
PP4096 = first 4096 ids of L1 + P512 + L1, P1chat76), `run2.sh` (S1 logits), `bench2.sh` (benches, budgets
above), `plan2.sh` / `plan3.sh` (the runs here), `e2e_check.py`, `oracle_cmp.py`, `bench_sum.py`. Dumps under
`qwen38-engine/dumps/q8a/`, never in the repo.
