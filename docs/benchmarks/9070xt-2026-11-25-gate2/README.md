# Q12: DESIGN-v2b section 10 speed gates again, Box A2, 2026-11-25

Lane q12 of Phase 3B wave 4. Tree: `feature/qwen4exp` at ca1eb4f (Q11) with `feature/q4x-p3w4-x` merged (f60a6a6:
det 60d572b 5d62229, pfx 4cf720b a6d3546 2cc1730) and `feature/q4x-p3w4-y` merged (fdd43e6: kl8 ae9c59e, wp3
f68c4f6 add987c). One conflict, in `src/model/qwen4exp/q4x_prefill.h`, was resolved per layer: grouped expert
kernels where the layer's pair has them (pfx), else the q8_0 GEMMs for a Q8_0 pair (kl8), else the FP16 path. The
binary is the frozen copy `dumps/q12/ntransformer-gate2`, sha256 `dfb06aa02777882d`. None of the four lanes had run
on the GPU (rocm-trial/ABORT from 2026-11-24 22:29 until main cleared it at 07:36 today), so this run is the first
GPU evidence for their code.

Same protocol as Q11 (`docs/benchmarks/9070xt-2026-11-24-box-a2`): the same scripts (renamed q12-*), arms,
budgets and order. Interleaved Strata / ours sessions, the order flipped every cycle, cycle 0 discarded, 6
measured cycles, medians [min-max], n = 6. No cycle was flagged for an SSD slowdown. The desktop held 1.48-2.21 GB
of VRAM before sessions (median 1.77). In Q11 it held 1.785-1.797.

**Result: Gate 1 is missed** on four rows:
- IQ2_XS P512 prefill, 0.44x (b) and 0.39x (a). It is worse than Q11's 0.49x / 0.45x.
- IQ2_XS decode with MTP at the planner's choice, S1 only, 0.90x. The planner keeps MTP off, so these are the
  plain sessions.
- Q8_0 quality: KL 0.0138, above Vulkan's 0.0116. This is better than Q11's 0.0219.
- Q8_0 Gate 2 rows (decode min 1.41 < 1.5, prefill 0.905 > 0.8) are missed too.

Gates now passing:
- Determinism passes, 6 of 6, after Q11's miss.
- Every other decode row passes, as does Q8_0 P1 prefill (Gate 1), MTP exactness and IQ2_XS KL.

## Row by row against Q11 (`compare.md`, `compare.json`)

| gate | prompt | Q11 ours | Q12 ours | Q11 Strata | Q12 Strata | Q11 ratio | Q12 ratio | Q11 | Q12 |
|---|---|---|---|---|---|---|---|---|---|
| Decode IQ2_XS no MTP vs (b) | S1 | 24.34 [24.20-24.48] | 22.33 [21.73-22.65] | 23.46 | 21.68 [17.81-25.16] | 1.038 | 1.030 | pass | pass |
| | S2 | 17.54 | 16.64 [15.87-16.88] | 14.33 | 13.18 [11.03-14.64] | 1.224 | 1.262 | pass | pass |
| | P512 | 18.98 | 19.14 [18.67-19.39] | 17.22 | 16.05 [14.76-21.38] | 1.102 | 1.192 | pass | pass (geomean 1.16 < 1.3: Gate 2 miss) |
| Decode IQ2_XS MTP, planner's choice (MTP off) vs (a) | S1 | 24.34 | 22.33 | 24.22 | 24.73 [19.73-35.87] | 1.005 | **0.903** | pass | **MISS** |
| | S2 | 17.54 | 16.64 | 10.91 | 11.70 [8.33-12.80] | 1.608 | 1.422 | pass | pass |
| | P512 | 18.98 | 19.14 | 17.92 | 16.23 [13.10-17.70] | 1.059 | 1.180 | pass | pass |
| Decode IQ2_XS MTP depth 3 vs (a) | S1 | 31.58 [31.42-31.77] | 26.63 [20.33-28.13] | 24.22 | 24.73 | 1.304 | 1.077 | pass | pass |
| | S2 | 24.41 | 21.21 [20.78-22.09] | 10.91 | 11.70 | 2.238 | 1.812 | pass | pass |
| | P512 | 23.50 | 19.09 [17.45-19.70] | 17.92 | 16.23 | 1.312 | 1.177 | pass | pass (geomean 1.32: Gate 2 pass; Q11 1.56) |
| Decode Q8_0 vs (c) | P1 | 4.29 [4.22-4.31] | 4.70 [4.56-4.73] | 3.23 | 3.01 [2.96-3.22] | 1.327 | 1.560 | pass | pass |
| | S1 | 4.15 | 3.93 [3.84-3.96] | 2.87 | 2.60 [2.45-2.77] | 1.448 | 1.507 | pass | pass |
| | S2 | 3.55 | 3.45 [3.42-3.50] | 2.49 | 2.45 [2.36-2.50] | 1.427 | 1.408 | pass | pass |
| | P512 | 3.62 | 3.79 [3.72-3.82] | 2.57 | 2.42 [2.23-2.81] | 1.409 | 1.568 | pass | pass (min 1.41 < 1.5: Gate 2 miss) |
| Prefill IQ2_XS P512 tok/s | vs (b) | 99.5 | 86.95 [84.84-87.91] | 202.6 | 198.05 [188.12-206.14] | 0.491 | **0.439** | MISS | **MISS** |
| | vs (a) | 92.8 | 80.40 [68.03-82.46] | 205.7 | 205.76 [188.08-217.90] | 0.451 | **0.391** | MISS | **MISS** |
| Prefill Q8_0 P1 s (time ratio) | | 7.50 | 8.74 [8.73-8.88] | 9.53 | 9.66 [9.44-10.37] | 0.787 | 0.905 | pass (Gate 2 pass) | pass (Gate 2 **miss**) |
| Determinism, 6 of 6 | ob / oa / oc | 2/3, 1/3, 2/2 ... | 1/1 every prompt, every arm | Strata distinct outputs of 6: (b) S1 5, S2 1, P512 5; (a) 6, 2, 4; (c) P1 5, S1 4, S2 1, P512 6 | | | | MISS | **pass** |
| MTP exactness | default mode | sessions diverged (S1 token 3, P512 11-29) | no divergence in any cycle; P512 alone byte-identical over 639 positions | | | | | reported | pass |
| Quality KL vs llama.cpp CPU | IQ2_XS | 0.008193 / 0.008298 | 0.008338 / 0.008295 | Vulkan 0.009530 / 0.009869 | | | | pass | pass |
| | Q8_0 | 0.021912 / 0.022929 | **0.013804 / 0.013986** | Vulkan 0.011606 / 0.011952 | | | | MISS | **MISS** |
| | Q8_0 parity mode | 0.012489 / 0.012784 | 0.012489 / 0.012784 (same path) | | | | | MISS | MISS |

Strata's numbers moved between the two days by up to 13 % (e.g. (b) S2 14.33 -> 13.18, (c) P1 3.23 -> 3.01) with the
same binary and configuration. The desktop state differed: 1.48-2.21 GB of VRAM today, against 1.79 in Q11.

## Why each row moved

- **Determinism (fixed by det).** Q11's sessions followed the VRAM tier size. Now every group is identical
  across tier sizes: in the gated cycles the tier varied with the desktop (ob 5,025-5,199 slots, oa 3,985-4,505).
  det's own acceptance, with a separate process holding 0-600 MB of VRAM during sessions, held too (below).
- **IQ2_XS decode, slower than Q11** (S1 24.34 -> 22.33; MTP depth 3 31.58 -> 26.63). There are three causes:
  - The tier is smaller: 5,025 slots against 5,175. det rounds it to 0.25 GB steps and leaves 0.2 GB for
    allocations after the tier.
  - The generated text is different. The default prefill bits changed (pfx's grouped experts, kl8's q8_0
    GEMMs on the file's Q8_0 tensors), so routing and file MB per token change: S1 27.8 -> 31.2 MB per token.
  - MTP acceptance on the new texts is lower: P512 0.731 -> 0.555, S1 0.924 -> 0.802.

  Q11's binary in today's desktop state (attribution 134, n = 1) decodes at 25.87 / 18.75 / 20.34 tok/s on 5,283
  slots, against the merged tree's 22.33 / 16.64 / 19.14. wp3's work part did not move: S1 28.08 ms against
  Q11's 26.39, and the <= 22 ms target is not met.
- **IQ2_XS P512 prefill, worse than Q11.** Q11's default prompt CPU share (1) put 4,935 experts on the CPU.
  det's R1 default (share 0) puts every expert through the GPU path. The 512-token chunk then waits on the SSD:
  5.38 of 5.90 s, 15 GB read. pfx's predicted next-layer stream is active (85 % of predicted experts are routed)
  but did not shorten the wait. With `Q4X_PREFILL_PREDICT=0` the prompt took 5.36 s (n = 1).
  - pfx's reader default of 16 never reaches the engine. `moe/planner.h` kReadersDefault feeds only the plan; the
    store takes `EngineOptions::readers = 6` (`q4x_forward.h:170`, `q4x_forward.cpp:1159`), and every session
    log prints "6 readers".
  - With `Q4X_READERS=16` P512 takes 4.80 s (106.7 tok/s, n = 1). That is still 0.54x of (b).
- **Q8_0 P1 prefill** (7.50 -> 8.74 s): SSD wait 8.21 s against 6.35 s. Q11's CPU share took 6,777 experts.
  Without prediction it took 7.84 s; Q11's binary today took 7.50 s.
- **Q8_0 decode, better than Q11** (P1 1.33 -> 1.56, P512 1.41 -> 1.57). Strata (c) was slower today, and our
  VRAM hit rate on P1 is higher (0.26 -> 0.34).
- **Q8_0 KL** (kl8): 0.0219 -> 0.0138. q8_0 activations close about 78 % of the gap to Vulkan, which is still
  missed in both directions. kl8's next candidates are the f32 router and indexer inputs and attention rounding.

## Acceptance of each wave-4 lane on the merged binary

| lane | verified here | result |
|---|---|---|
| det | `acc.sh`: 24 sessions with a separate process holding 0/300/150/450/75/600 MB of VRAM during each; 3 requests per prompt in one process; `analyze.py` | 1 distinct (ids, logits) per prompt over 18 requests in every group (IQ2_XS / Q8_0, MTP off / depth 3), at 4-5 tier sizes per group; within-session 1. The device cap held in 23 of 24 sessions; acc c1 peaked at 14.561 GB against 14.34 while the desktop grew 0.43 GB (placement 7.30 + 6.75 = 14.05 GB). The gate's determinism is 6/6. D1-D3 shas pass. The D4 bite is vacuous here (A10). |
| kl8 | unit test and its mutant; Q8_0 KL both directions; shas; IQ2_XS KL | unit PASS, mutant FAIL (caught); Q8_0 KL 0.013804 / 0.013986 > Vulkan 0.011606 / 0.011952: **missed**; IQ2_XS KL pass; `Q4X_PREFILL_Q8=0` restores Q8a's bits (A6) |
| pfx | correctness C1-C5, C7 (accept A1-A9), test_moe_store, P512 prefill vs Strata | all bit checks pass; P512 0.439 (b) / 0.391 (a): **missed**; reader default inert (above) |
| wp3 | test_q4x_moe M1-M5 and its mailbox mutant; shas; work part | 81/81 PASS, mutant 78/81 (M1/M5 caught); shas unchanged; S1 work 28.08 ms > 22 ms: **not met** |

`accept.sh` (all pass except A10):
- A1: parity shas `12429824f2e34af5` (Q8_0) and `6016aeec93501ea8` (IQ2_XS).
- A2: token path `53cb28b3d00dbe34`.
- A3: Q8_0 default `8d9975f7ad2ca7e9`, equal to kl8's own binary at share 0.
- A4: IQ2_XS with `Q4X_PREFILL_Q8=0` equals pfx's binary (S1 and P512).
- A5: f16 + no prediction + `Q4X_PREFILL_Q8=0` equals Q11's binary at share 0.
- A6: Q8_0 with `Q4X_PREFILL_Q8=0` equals Q11's binary at share 0.
- A7: tier invariance at three tiers (S1, P512, Q8_0, MTP).
- A8: prediction is bit-neutral.
- A9: Q4X_PREFILL_EXACT chunk 64 equals chunk 512.
- A10: the opt-in CPU share gives the same bits at two tiers. That proves nothing here: with no profile the VRAM
  tier starts empty, so both runs give the same 1,946 experts to the CPU.

A deliberate merge mutant (`mutant.sh`: Q8_0 routed input rounded the Ref way) is caught by A3. ctest
`test_q4x|test_moe|test_quant` on HIP: 20/20.

## Secondary, non-gating

Best inside the 16 GiB cap (2 sessions ours, 3 Strata):

| engine | S1 | S2 | P512 | P512 prompt |
|---|---|---|---|---|
| ours, MTP depth 3 + `Q4X_HC_Q8=1` (approximate) | 34.39 / 34.17 | 56.39 / 57.50 | 44.45 / 43.99 | 4.53 / 4.52 s (113 tok/s) |
| Strata (a) + `--prefill 512` | 26.85 / 32.63 / 22.11 | 11.91 / 10.63 / 12.11 | 16.74 / 18.11 / 18.15 | 200.7 / 217.9 / 203.0 tok/s |

Split modes (n = 1; gpu = the gated medians):

| split | IQ2_XS S1 / S2 / P512, P512 prompt | Q8_0 P1 / S1 / S2 / P512 |
|---|---|---|
| gpu | 22.33 / 16.64 / 19.14, 5.89 s | 4.70 / 3.93 / 3.45 / 3.79 |
| hybrid fixed | 19.71 / 16.36 / 15.35, 5.30 s | 4.35 / 3.79 / 3.53 / 3.75 |
| cpu | 20.37 / 15.96 / 8.74, 5.28 s | 3.71 / 3.61 / 3.32 / 3.46 |

Attribution (`attrib.sh`, n = 1 each, gate budgets):

| variant | IQ2_XS S1 / S2 / P512, P512 prompt s | Q8_0 P1 / S1 / S2 / P512, P1 prompt s |
|---|---|---|
| merged default (gate medians) | 22.33 / 16.64 / 19.14, 5.89 | 4.70 / 3.93 / 3.45 / 3.79, 8.74 |
| `Q4X_PREFILL_CPU_SHARE=1` | 18.15 / 9.48 / 16.20, 5.33 | 4.39 / 4.04 / 3.55 / 3.29, 8.90 |
| `Q4X_PREFILL_PREDICT=0` | 21.29 / 15.96 / 19.01, 5.36 | 4.42 / 4.03 / 3.45 / 3.76, 7.84 |
| `Q4X_READERS=16` | 21.95 / 16.51 / 18.88, 4.80 | 4.46 / 3.60 / 3.18 / 3.79, 8.72 |
| Q11's binary (14032151252767fa) | 25.87 / 18.75 / 20.34, 5.13 | 4.42 / 4.26 / 3.65 / 3.84, 7.50 |

## Budgets and configuration

As Q11:
- Ours: `Q4X_VRAM_GB=9.95`, `Q4X_DEVICE_MAX_GB=14.34` (IQ2_XS) / `14.20` (Q8_0), `Q4X_RAM_GB=9.87` (9.94 GiB pinned in
  total), Strata's expert profile, `Q4X_PROFILE_OUT=none`, STAGE_MEM=16G, normal I/O priority. Tiers: ob 5,025-5,199
  slots, oa 3,985-4,505, oc 1,148, oh 5,545-5,718.
- Device peaks: at most 14.18 GB (oa) and 14.02 GB (oc). Two sessions went over 14.5 GB: c2-ob 14.576 and c3-oh
  14.536. In both the desktop grew 0.43 GB during the session.
- Strata: `--vram-reserve-mib 3072 --resident-budget-gib 10`. Sysfs peaks 15.93 / 15.95 / 16.04 GB ((b) / (a) / (c)).
- PC801 temperature peaked at 49.9 C.

## Deviations

1. A gateway restart at about 10:31 killed the runbook during c6-sc. That Strata stage ran to rc 0 alone on the
   GPU, and its session record was appended by hand: pre = c6-sa's post at its start, post after the unit ended.
   Main and this lane then both resumed. c6-oc and c6-oh ran twice, one at a time under the GPU lock. The
   summarizer keeps the last record of each name, which is this lane's run. That c6-oc's pre snapshot (13.995 GB)
   was taken while the other c6-oc held the GPU, so it is not desktop VRAM. The Q8_0 gate-mode KL runs (identical
   shas) and post split/best also ran twice.
2. The GPU was blocked until 07:36, so the run went past the 5 h timebox (07:36-12:02).
3. As in Q11, op is not in the gated cycles. One op session (c135) confirms that the planner keeps MTP off and that
   it is bitwise the plain session at another tier size.
4. Q8_0 is gated on cycles 1-6 (Q11: 2-7, after its cap change).

## Files

- `gate.sh`, `gate-cycles.sh`, `post.sh`, `kl.sh`: Q11's scripts, renamed q12-*.
- `accept.sh`, `mutant.sh`, `run-all.sh`, `run2.sh`, `attrib.sh`.
- `compare.py` / `compare.md` / `compare.json`: Q11 against Q12, row by row.
- `gate.json`: `qwen4exp_bench.py --gate sessions.jsonl --strata-prefix q12 --op-equals-ob --extra extra.json`.
- `kl-{q8,iq2}.{txt,json}`.
- Raw data (not in the repo): `qwen38-engine/dumps/q12/` (bench JSONs, logs, sessions*.jsonl, acc/, det-*.json,
  unit-*.out) and `dumps/det/q12-sessions.jsonl` + `dumps/det/sessions/q12acc-*`; Strata as
  `strata-data/runs/q12-*`.
