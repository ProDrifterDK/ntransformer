# A1: approximate modes on the RX 9070 XT (2026-11-24)

Task A1 of DESIGN-v2b section 9: `Q4X_ROUTE_TAIL_SKIP`, `Q4X_ROUTE_PRIOR` and `Q4X_HC_Q8` as Strata v0.2.19
defines them (`docs/DETAILS.md:1143-1172` for the tail skip, `:1203` for the prior; the HC read is
`engine/src/core/native_dense.cpp` `hc_q8_env` and `weights.cpp` `load_hc_q8`). All three are off by default.
Any of them on is named in `--plan` ("approximate: ..."), in the stats line and in the bench JSON
(`"approximate": [...]`, `tail_skipped`, `hc_q8_tensors`, and the three variables under `env`). Engine commit
`8170119`. Box: Ryzen (Zen 4), RX 9070 XT 16 GB with the desktop on it, ROCm 10.2 build. Three fanout lanes
were running, so the load average was 6-13 and every timed number below is an interleaved A/B, not an
idle-box gate.

## What each mode does in this engine

| Variable | Definition (Strata) | Here |
|---|---|---|
| `Q4X_ROUTE_TAIL_SKIP=R` (1-9) | A missed expert (not in VRAM) that every token of the window routes at rank >= R is neither copied nor computed; its weight is dropped, the others keep theirs (no renormalisation). Off when 90 % or more of the experts are cached. | Decode windows are one token, so "every token" is that token. Rank = position in the router's top-k order (0-based, descending p). `moe_layer` drops those entries before the lanes are chosen; `launch_route_tail_compact` moves the kept weights to slots `[0, n_keep)` in router order and zeroes the rest and their `yd` rows, so the ordered sum (K6) adds exactly the kept experts in their order. Same 90 % rule (VRAM tier slots / (layers x experts)). |
| `Q4X_ROUTE_PRIOR=L` (> 0) | The top-10 is picked on logit + L for experts in VRAM; the weights stay the router's softmax over the unbiased logits, renormalised over the 10 picked. | `k_router_topk` scans biased scores (`RouterParams::prior_res`, `prior`) and takes the picked experts' unbiased p through the usual normalisation (sum in double, clamp, w_scale). Residency is a per-step snapshot (`ExpertStore::vram_resident`, one 24 KiB H2D at the step's start), so the routing of a step does not depend on upload timing inside it. The Q10 prediction router stays unbiased. |
| `Q4X_HC_Q8=1` | The hyper-connection projections are read as Q8_0: the GGUF's own Q8_0 rows, or for a BF16 pack a Q8_0 copy made at load with ggml's reference rounding; the BF16-exact inject rows stay as stored; f32 activations. | For BF16 `blk.*.hc_{attn,ffn}_{down,up}` (192 tensors in the ISTA file): Q8_0 at load (`d = amax/127` as fp16 RNE, `q = round(x * 1/d)`), read through the existing Q8_0 path (ds41 projection, f32 activations); inject (BF16) through its own GEMV; the head mixer stays BF16 (Strata quantizes only `blk.` rows of a BF16 pack). The planner counts the smaller dense part, so the VRAM tier grows (IQ2_XS: 5,784 -> 6,342 slots). On the Unsloth Q8_0 file the projections are Q8_0 already: no-op. |

## Correctness (correct.sh, S1, 32 tokens, VRAM 8 GB / RAM 5 GiB, gpu split, ionice idle)

| Run | logits sha256[:16] | |
|---|---|---|
| Q8_0 `Q4X_ACT_Q8=1` | `12429824f2e34af5` | unchanged (T2.2 / wp2 / q10 value) |
| Q8_0 `Q4X_ACT_Q8=1 Q4X_HC_Q8=1` | `12429824f2e34af5` | no-op on this file, 0 tensors quantized |
| IQ2_XS `Q4X_ACT_Q8=1` | `6016aeec93501ea8` | unchanged (Q2 / wp2 / q10 value) |
| IQ2_XS default, exact | `53cb28b3d00dbe34` | routing trace: `check_trace.py exact` PASS (VRAM share 0.709) |
| IQ2_XS TAIL 7, with / without trace | `606ec29e2492f362` / same | repeatable; 64.9 entries/token dropped; `check_trace.py tail 7` PASS (1,575 of 1,872 layer-steps short, 2,798 entries, none at rank < 7, no kept non-VRAM entry at rank >= 7, short lines sum < 1) |
| IQ2_XS PRIOR 1.5, with / without trace | `55de92531371ac9c` / same | repeatable; `check_trace.py prior 0` PASS (weights sum 1 on every line; VRAM share 0.916) |
| IQ2_XS PRIOR 100 | `390b7307df629fbb` | VRAM share 0.974 (`check_trace.py prior 0.97` PASS) |
| IQ2_XS HC_Q8, twice | `fd0440d80a6e2bc3` / same | repeatable; 192 projections Q8_0 |

Mutation check: `k < tail_skip` -> `k <= tail_skip` in `moe_layer` (keeps a missed rank-7 expert). Built
from the worktree, run as `correct.sh <mutant> mut iq2-tail7`: `check_trace.py tail 7` FAILs with 821
failures ("non-VRAM entry kept at rank >= 7"). Reverted (`grep -c MUTANT` = 0); the clean rebuild is
byte-identical to the measured binary.

ctest `test_q4x|test_moe|test_quant` on HIP: 19/19 passed (`ctest-hip.out` in the lane outputs).

## Quality: forced-token KL against exact mode (kl_runs.sh, kl.py, kl-summary.json)

The yardstick is Strata's (KL against exact routing at forced-token positions): per prompt, the prompt plus
exact mode's 128 greedy tokens (the bench's measured pass) are fed as one prompt to each mode at the bench
budgets, and KL(exact || mode) is taken at the 128 continuation positions. `ACTQ8` is a reference: the
exact engine's own rounding choice (parity mode `Q4X_ACT_Q8=1` against the default), i.e. the size of a
difference that is pure GEMV rounding.

| IQ2_XS | S1 KL / top-1 | S2 KL / top-1 | P512 KL / top-1 |
|---|---|---|---|
| ACTQ8 (reference) | 0.0034 / 0.977 | 0.0008 / 1.000 | 0.0028 / 0.961 |
| HC_Q8 | 0.0025 / 0.961 | 0.0006 / 1.000 | 0.0022 / 0.953 |
| TAIL 7 | 0.0125 / 0.953 | 0.0018 / 1.000 | 0.0103 / 0.945 |
| PRIOR 1.5 | 0.1409 / 0.844 | 0.0104 / 0.992 | 0.1003 / 0.844 |

Q8_0 (S1, 48 continuation positions, Strata's budgets, VRAM tier 1,394 slots): TAIL 7 KL 0.136 (top-1 0.938),
PRIOR 1.5 KL 0.488 (top-1 0.771). The Q8_0 tier holds far fewer experts, so both modes change much more.

For comparison, Strata's figures: tail skip rank 7 KL 0.0126 (UD-Q4_K_XL, RTX 5090, 12,288 positions);
HC Q8 KL 0.0003-0.0010 over its noise floor (R9700); the prior has no KL figure, only the quality warnings
(repetition, weaker agent runs; 2.0 showed copy and code defects).

## Speed: interleaved A/B (queue.sh, queue_q8.sh, ab_sum.py)

IQ2_XS, Strata's budgets (bench1.sh: VRAM tier <= 9.27 GiB, device <= 14.45 GB, pinned 10 GiB, 16 GiB cgroup,
gpu split, Strata's profile), S1 / S2 / P512, 128 tokens, warm-up pass + 1 measured pass per process,
3 cycles, order rotated (EXACT TAIL PRIOR HCQ8 / HCQ8 PRIOR TAIL EXACT / TAIL EXACT HCQ8 PRIOR), load 6-10.
Medians of 3 (decode tok/s; work and SSD wait in ms/token; VRAM hit; file MB/token):

| Mode | S1 | S2 | P512 | vs exact (S1 / S2 / P512, geomean) |
|---|---|---|---|---|
| EXACT | 25.69 (27.2 / 11.3, 0.846, 27.5) | 17.29 (32.6 / 24.3, 0.773, 61.9) | 33.09 (23.7 / 6.0, 0.917, 14.5) | - |
| TAIL 7 | 29.04 (25.1 / 8.9, 0.902, 21.0) | 18.93 (29.3 / 22.0, 0.850, 42.5) | 29.72 (26.0 / 7.2, 0.878, 16.5) | 1.130 / 1.095 / 0.898, 1.036 |
| PRIOR 1.5 | 49.02 (19.1 / 1.1, 0.988, 2.5) | 49.98 (19.1 / 0.8, 0.984, 1.5) | 51.41 (18.9 / 0.5, 0.992, 0.8) | 1.908 / 2.891 / 1.554, 2.047 |
| HC_Q8 | 27.76 (23.7 / 12.0, 0.905, 29.3) | 19.82 (30.3 / 19.6, 0.804, 50.3) | 22.53 (31.7 / 12.3, 0.890, 17.5) | 1.081 / 1.146 / 0.681, 0.945 |

Per-cycle ratios (`ab-summary.json`): PRIOR is steady (1.53-1.64, 1.91-1.95, 2.81-2.92); TAIL and HC_Q8 are
not (TAIL S1 0.93-1.18, P512 0.67-0.90; HC_Q8 P512 0.60-0.87, S2 0.83-1.15). P512 on this box is bimodal in
every config (q10 saw ~23 vs ~33 tok/s too), so the P512 losses of TAIL and HC_Q8 are not resolved here.
The deterministic counters are: TAIL raises the VRAM hit (fewer misses are fetched: file MB/token -24 % S1,
-31 % S2); HC_Q8 frees 0.59 GB of dense VRAM for +558 expert slots and lowers the work part on S1/S2 by
3.6 / 2.3 ms. Q11 should re-measure TAIL and HC_Q8 on the idle box.

Q8_0, the same budgets without a profile, S1 / S2, 48 tokens, 2 cycles (EXACT TAIL PRIOR / PRIOR TAIL EXACT):

| Mode | S1 | S2 | vs exact |
|---|---|---|---|
| EXACT | 3.33 (VRAM hit 0.583, 622 MB/token) | 2.27 (0.188, 903) | - |
| TAIL 7 | 5.38 (0.720, 311) | 4.18 (0.606, 469) | 1.62 / 1.84 |
| PRIOR 1.5 | 7.17 (0.862, 211) | 10.42 (0.940, 102) | 2.16 / 4.59 |

## Repeatability

EXACT and HC_Q8 gave identical ids in every cycle (exact routing; the gpu split does not depend on residency).
TAIL and PRIOR depend on VRAM residency, which depends on the VRAM tier's slot count, and that count moved
between processes (5,778 / 5,783 / 5,784 slots on IQ2_XS; the sysfs free figure counts the desktop). Runs with
the same count gave the same ids (PRIOR cycles 1 and 2, 5,784 slots: identical on every prompt; correct.sh's
pairs at a fixed 8 GB tier: identical logits); runs with different counts differ (PRIOR P512, S1/S2 pass 1;
TAIL P512 and S1 pass 1). So the routing modes are repeatable at an equal tier, not across tier sizes. On Q8_0
the tier was 1,393-1,394 slots and every mode repeated.

## Reproduce

    bash correct.sh <binary> <tag>                       # shas, traces
    python3 check_trace.py <trace> tail 7 | prior <share> | exact
    bash queue.sh <binary>                               # IQ2_XS A/B + KL (kl_runs.sh) ~35 min
    bash kl_runs.sh <binary> <dumps>/ab-c1-EXACT.json <prompts.json> ACTQ8   # the reference row
    bash queue_q8.sh <binary>                            # Q8_0 A/B + KL ~16 min
    python3 ab_sum.py <dumps/a1> --json ab-summary.json; python3 ab_sum.py <dumps/a1> --prefix q8 --json q8-summary.json

The KL runs write their logits to the HDD (`hermes-cold/qwen38-dumps/a1`, 4.5 GB); they were removed after
kl.py (the numbers are in `kl-summary.json`). Bench JSONs, step logs and traces stay in `dumps/a1`.
