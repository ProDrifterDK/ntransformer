# Q8b: prompt-sized prefill chunk and the CPU share (RX 9070 XT box, 2026-11-24)

Task Q8b of DESIGN-v2b (section 6): the prefill chunk and its scratch are sized to the prompt, and the CPU pool
computes a fixed share of the experts few tokens route to, kept as the default only if faster.

## What changed

- **Chunk = the prompt, at most `Q4X_PREFILL_CHUNK` (default 512)** (`moe::prefill_chunk_for`). The CLI announces the
  prompt length and `--bench` the longest prompt of its file (`EngineOptions::prefill_tokens`). The prefill scratch is
  allocated before the VRAM expert tier, so the tier keeps what a short prompt does not use. In our engine this is
  what Strata's #669 cost becomes: Strata's 8,192-token chunk lent 2,910 cache slots to a 512-token prompt. Here the
  0.41 GB of chunk-512 scratch was taken from the tier for every request, including 8-token prompts.
- **`Q4X_PREFILL_CPU_SHARE` (0..1, default 1)**. Take the non-VRAM experts that at most 8 of a chunk's tokens route to,
  in the stable split order of `moe/miss_split.h` (count desc, id asc). The pool computes the trailing share of them,
  from their host bytes in the store's CPU lane: no VRAM slot, no FP16 dequant. Their output rows go up into Y at
  their CSR positions, and the ordered k-rank reduce is unchanged (I4). The lane depends only on the routing, the VRAM
  residency at the layer's start and the share, never on RAM vs SSD (I7 rule 1). The pool is the engine's decode pool
  when there is one, otherwise the prefill makes its own (physical cores - 1, `Q4X_CPU_WORKERS`). `0` restores the
  all-GPU prefill bits.

## Timed A/B (interleaved, loaded box)

Same budgets as Q8a/Strata: `Q4X_VRAM_GB=9.95`, `Q4X_DEVICE_MAX_GB=14.45`, pinned RAM 10 GiB (IQ2_XS, with Strata's
expert profile) / 8.88 GiB (Q8_0), `STAGE_MEM=16G`, `Q4X_MISS_SPLIT=gpu`, normal I/O priority. One `--bench` process
per row: a warm-up pass (pass 0, discarded), then 2 measured passes, 4 generated tokens. base = Q8a HEAD `0fbaec8`;
v1 = this lane with the share given explicitly; v2 = the final default (share 1). Three lanes shared the box (load
average 9-17, logged per run in `plan1.log` / `plan4.log` of the lane outputs). The authoritative gates are Q11's.

### IQ2_XS P512 (prompt tok/s, median of the 2 measured passes; chunk 512 in every build)

| run (order) | prompt s (pass 1, 2) | prompt tok/s | union experts/layer | CPU experts / s per chunk |
|---|---|---|---|---|
| base-a | 4.32, 4.17 | 120.6 | 261.2 | - |
| v1 share 1 -a | 2.38, 2.65 | **203.9** | 260.9 | 5,862 / 1.51 s |
| v1 share 0 -a | 3.78, 3.74 | 136.0 | 261.2 | 0 |
| v2 default -b | 3.19, 2.67 | **176.0** | 260.9 | 5,862 / 1.91 s |
| base-b | 3.58, 3.61 | 142.6 | 261.2 | - |

Over both cycles: share 1 (v1 -a, v2 -b) median prompt 2.66 s = **192 tok/s**; base median 3.89 s = 131.6 tok/s,
which makes share 1 **1.46x** (cycle a 1.69x, cycle b 1.23x).

Share 1: SSD wait per chunk 1.0-1.4 s -> 0.01 s (the CPU experts stay in the RAM arena and no GPU upload evicts the
VRAM set), router sync 1.7 s -> 0.35 s (the GPU no longer runs 47 % of the experts' dequants). Decode right after
the prompt (4 tokens, small sample) was 33.8 tok/s against 26.5 / 23.3. Against Strata's P512 prefill (137.6 no-MTP
config, 159.8 MTP config), from the two-cycle median of 192 tok/s: 1.40x / 1.20x on this loaded box (cycle a alone,
203.9 tok/s, would give 1.48x / 1.28x). These are Box A numbers (Ryzen 5 8600G); Box A2's are in
`docs/benchmarks/parity/2026-11-24-fxw2/`, and Q11's idle-box runs are the gate.

### Q8_0 P1chat76 (prompt seconds)

| run (order) | chunk / scratch / VRAM tier | prompt s (pass 1, 2) | CPU experts / s |
|---|---|---|---|
| base-a | 512 / 0.41 GB / 1,298 slots (6.78 GB) | 11.33, 11.43 | - |
| v1 share 0 -a | 76 / 0.14 GB / 1,354 slots (7.07 GB) | 11.26, 12.77 | 0 |
| v1 share 1 -a | 76 / 0.14 GB / 1,354 slots (7.07 GB) | **10.79, 10.94** | 6,722 / 3.2-5.4 s |
| base-b | 512 / 0.41 GB / 1,298 slots | 11.78, 13.11 | - |
| v2 default -b | 76 / 0.14 GB / 1,354 slots | **11.83, 10.90** | 6,722 / 2.7-3.1 s |

Q8_0 P76 is SSD-bound (SSD wait 10.1-11.9 s of 11.3-13.1 s). The prompt-sized chunk gives the tier 56 more slots, but
the prompt time does not move measurably (share 0: 11.26, 12.77). Over both cycles share 1 has a median of **10.92 s**,
the base 11.61 s (-6 %). Strata: 14.4 s (ours 0.76x the time). Decode right after the prompt (4 tokens) was 10.7-11.0
tok/s with the share and 3.0-3.9 without: the share's experts do not evict the VRAM set.

## Correctness

| check | result |
|---|---|
| parity mode unchanged: Q8_0 S1 `Q4X_ACT_Q8=1`, 32 tokens | sha256 `12429824f2e34af5` (v1 and v2) |
| parity mode unchanged: IQ2_XS S1 `Q4X_ACT_Q8=1`, 32 tokens | sha256 `6016aeec93501ea8` (v1 and v2) |
| chunk sizing changes no bits: IQ2_XS S1 batched prefill, share 0, chunk 8 | sha256 `900a0c7bc818fb9c` = Q8a's chunk-512 bytes |
| share 1 repeatable, I7: IQ2_XS S1 with pinned RAM 5 GiB vs 2.5 GiB | byte-identical (`c61e26f7288e3116`) |
| share 1 vs llama.cpp CPU oracle, Q8_0 S1 (bound 1.25 x oracle ub512 drift) | PASS: max rel-L2 9.59e-2 <= 9.81e-2, KL 1.62e-3 <= 1.90e-3 (share 0: 8.85e-2 / 1.64e-3) |
| share 1 vs oracle, IQ2_XS S1 | max rel-L2 **7.33e-2 vs bound 7.26e-2 (1 % over)**; KL 1.76e-3 <= 2.57e-3 (share 0: 6.73e-2 / 1.91e-3); KL max 4.7e-3 (share 0 6.7e-3); argmax 8/8 |
| default (v2) = share 1: IQ2_XS S1 | `c61e26f7288e3116`, the same bytes as v1 with the share given |
| ctest `test_q4x\|test_moe\|test_quant` (HIP) | 19/19 pass |
| mutant: CPU rows never uploaded into Y (scratch build) | caught: max rel-L2 0.790, KL 1.94 (bounds 0.073 / 0.0026), F2 sha differs |

The CPU rows use the CPU lane's arithmetic (ggml-cpu's Q8_K / Q8_0 activations, bit-equal to the oracle per dot,
S2). The GPU's rows use FP16 GEMMs. A mixed prompt is closer to the oracle in KL (mean and max) on both files. On
IQ2_XS S1 (8 tokens: every non-VRAM expert goes to the CPU) its worst position's rel-L2 is 1 % above the 1.25x
free-running bound. `Q4X_PREFILL_CPU_SHARE=0` gives the all-GPU bits back.

Limit of the I7 check: in both S1 runs the prompt is the first request, so every expert of the prompt came from the
SSD (the arena was still empty). The RAM size changed the decode tiers (RAM hit 19.0 vs 18.2 %) but not the source of
the prompt's CPU experts. The lane rule itself reads only `in_vram` and the routing counts (`q4x_prefill.h`).

Runs, scripts and logs: the q8b lane outputs (`plan1.log`, `plan4.log`, `scripts/`, `e2e-*.json`,
`oracle-*.txt`, `mutant-no-h2d.txt`, `ctest-hip.out`); dumps under `qwen38-engine/dumps/q8b` (< 1 GB).
