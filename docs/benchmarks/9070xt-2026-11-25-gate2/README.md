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

Lane q12r (wave 4 recovery) scored this run again from the raw files and corrected this README and `gate.json`
(section "Scoring check and corrections (q12r)" below). The gate verdicts did not change. The corrections are box
snapshots, the fairness of the RAM budgets, the MTP-exactness row, and the checks main asked for.

**Result: Gate 1 is missed** on four rows:
- IQ2_XS P512 prefill, 0.44x (b) and 0.39x (a). It is worse than Q11's 0.49x / 0.45x.
- IQ2_XS decode with MTP at the planner's choice, S1 only, 0.90x. The planner keeps MTP off, so these are the
  plain sessions.
- Q8_0 quality: KL 0.0138, above Vulkan's 0.0116. This is better than Q11's 0.0219.
- Q8_0 Gate 2 rows (decode min 1.41 < 1.5, prefill 0.905 > 0.8) are missed too.

Gates now passing:
- Determinism passes, 6 of 6, after Q11's miss.
- Every other decode row passes, as does Q8_0 P1 prefill (Gate 1) and IQ2_XS KL. The IQ2_XS no-MTP S1 pass
  (1.030x) is fragile: Strata's memory guard cut its RAM copy in three of the six (b) sessions. Over the full-copy
  sessions alone the ratio is 0.939x (see Fairness).
- MTP exactness is only partly shown. In default mode no token diverges. The parity-gpu half (MTP on vs off with
  `Q4X_ACT_Q8=1`) was not run on this tree, so that part of the row is open.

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
| MTP exactness | default mode | sessions diverged (S1 token 3, P512 11-29) | no token divergence in any cycle; S2's last-row logits differ (MTP `aebe5967...`, plain `8cf79d24...`, every cycle); P512 alone byte-identical over 639 positions | | | | | reported | reported |
| | parity-gpu (`Q4X_ACT_Q8=1`) | IQ2_XS MTP = plain on Q11's tree | not run on this tree (accept.sh has MTP off only) | | | | | pass | **open** |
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
| det | `acc.sh`: 24 sessions with a separate process holding 0/300/150/450/75/600 MB of VRAM during each; 3 requests per prompt in one process; `analyze.py` | 1 distinct (ids, logits) per prompt over 18 requests in every group (IQ2_XS / Q8_0, MTP off / depth 3), at 4-5 tier sizes per group; within-session 1. The device cap held in 23 of 24 sessions; acc c1 peaked at 14.561 GB against 14.34 while the desktop grew 0.43 GB (placement 7.30 + 6.75 = 14.05 GB). The gate's determinism is 6/6. D1-D3 shas pass. The D4 bite is vacuous here (A10). The device-cap item (D8) is **missed** in 1 of 24. det's `ab.sh` decode A/B against ca1eb4f was not run; attribution 134 stands in for it (n = 1, Q11's binary 13-16 % faster on S1/S2). |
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

Split modes (n = 1; gpu = the gated medians). The cpu split's IQ2_XS P512 decode, 8.74 tok/s with the pool at 6.7 GB/s
(against 35-37 GB/s on S1/S2 in the same session), is an outlier whose cause is not established:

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

As Q11, except the Q8_0 RAM budget:
- Ours: `Q4X_VRAM_GB=9.95`, `Q4X_DEVICE_MAX_GB=14.34` (IQ2_XS) / `14.20` (Q8_0), `Q4X_RAM_GB=9.87` on both files
  (9.94 GiB pinned in total). Q11 ran Q8_0 at 8.85, Strata's cut copy. Here `gate.sh` defaulted `Q8RAMGB` to 9.87
  because `gate-cycles.sh` did not export it (see Fairness). Strata's expert profile, `Q4X_PROFILE_OUT=none`,
  STAGE_MEM=16G, normal I/O priority. Tiers: ob 5,025-5,199 slots, oa 3,985-4,505, oc 1,148, oh 5,545-5,718.
- Device peaks: at most 14.18 GB (oa) and 14.02 GB (oc). Two sessions went over 14.5 GB: c2-ob 14.576 and c3-oh
  14.536. In both the desktop grew 0.43 GB during the session.
- Strata: `--vram-reserve-mib 3072 --resident-budget-gib 10`. Sysfs peaks 15.93 / 15.95 / 16.04 GB ((b) / (a) / (c)).
- PC801 temperature peaked at 49.9 C.

## Scoring check and corrections (q12r)

q12r recomputed every row from the raw files in `qwen38-engine/dumps/q12/` and `strata-data/runs/q12-*`. It re-ran
no gate session. The `gates` section of `gate.json` came out identical to q12's (every median, range, n, ratio and
distinct count), and so did `compare.md`. What changed:

- **Two harness copies after the restart.** Main's `q12-finish` unit and the resumed q12 agent (`run3.log`)
  both resumed, serialized by the GPU lock. c6-oc, c6-oh, the four splits and the c102 pair each ran twice. The
  later run overwrote the earlier one's JSON and `.err` (ours), or was appended to the same JSONL (Strata c102). A
  `gate.sh` that waited for the lock logged its "pre" snapshot inside the other copy's session. `timeline.py`
  rebuilds the unit windows from the journal (`units.tsv`: one lock, so a unit ends when the next one starts). It
  then writes scoring copies (`dumps/q12/score/`, raw logs untouched):
  - it keeps the run whose files survive and drops the 8 overwritten ones;
  - it re-takes a snapshot that falls inside another unit, using the snapshot at the unit boundary;
  - it splits the appended Strata JSONL.

  In the gate this fixes three box snapshots: c6-oc's pre (13.995 -> 1.937 GB), c6-oh's pre, and the post of the
  hand-appended c6-sc record (taken 21 s into the next unit, at 13.988 GB). `arms.oc.box_pre_vram_used_gb` now
  reads 1.742-1.961, and the per-session SSD reads of oc / oh / sc lose the other session's reads (max 2188.6 /
  105.6 / 1555.8 -> 1144.5 / 54.1 / 1549.8 GB). The secondary and attribution sessions had the same fixes. c131-ob's
  box pre stays invalid because a KL unit with no snapshot preceded it. Decode, prefill and bit hashes come from
  the engines' own logs, so none of them moved.
- **KL re-run.** The KL logits (`dumps/q12/kl/*.logits.f32`) and accept's logits were deleted at 12:10:07, after
  q12's scoring. q12r re-ran `kl.sh <bin> run gate par` once through the same harness (12 sessions, frozen binary,
  12:11-12:23). All 12 shas equal the recorded ones. `kl.sh <repo> score` reproduces `kl-*.txt` byte for byte, and
  `kl-*.json` differs only in the engine-sha field (q12's files are kept). The dumps are in
  `hermes-cold/qwen38-dumps/q12r/kl/` (with `SHA16.txt`).
- **Builds, tests, shas on HEAD.** HIP build rc 0, nothing to rebuild, `build-hip/ntransformer` = the frozen gate
  binary `dfb06aa02777882d`. CUDA build (compile-only) rc 0, 0 compiler warnings. `ctest -R
  "test_q4x|test_moe|test_quant"` on HIP: 20/20. The exact-mode shas are accept's A1 lines from this binary:
  Q8_0 `12429824f2e34af5`, IQ2_XS `6016aeec93501ea8`.

### Fairness: Strata's RAM copy and our RAM budget

The design rule is the same pinned RAM for both engines, with ours run at Strata's value when its memory guard
cuts its copy. The box had less free RAM than in Q11 (MemAvailable 13.7-17.4 GiB before sessions), and Strata's
guard cut its copy in many sessions (`engine.log`: "RAM copy built (X GiB)"):

| Strata arm | RAM copy, cycles 1-6 (GiB) | ours |
|---|---|---|
| (b) IQ2_XS | 10.00, 10.00, 9.04, 9.13, 9.45, 10.00 | 9.94 pinned |
| (a) IQ2_XS MTP | 10.00, 10.00, 8.77, 10.00, 9.48, 10.00 | 9.94 |
| (c) Q8_0 | 8.02, 7.42, 7.71, 8.86, 8.08, 8.69 | 9.94 (Q11: 8.85 / 8.97 pinned) |

Strata's (b) S1 decode was lower in the cut sessions (20.22 / 17.81 / 20.38) than in the full ones (25.16 / 22.97 /
23.79). The verdicts above use all six sessions, as the harness defines them. Over Strata's full-copy sessions
only:

| row | all sessions | full-copy Strata sessions only |
|---|---|---|
| Decode IQ2_XS no MTP (b, cycles 1, 2, 6) | 1.030 / 1.262 / 1.192 | **0.939** / 1.200 / 1.101 |
| Decode IQ2_XS MTP depth 3 (a, cycles 1, 2, 4, 6) | 1.077 / 1.812 / 1.177 | 1.077 / 1.766 / 1.177 |
| Decode IQ2_XS MTP planner (a) | 0.903 / 1.422 / 1.180 | 0.903 / 1.385 / 1.180 |
| Prefill P512 vs (b) / (a) | 0.439 / 0.391 | 0.426 / 0.391 |
| Decode Q8_0 | 1.41-1.57 | not computable (no full-copy (c) session) |

So the no-MTP S1 pass is not robust. The Q8_0 rows ran ours with 1.1-2.5 GiB more RAM tier than Strata had
(2,024 RAM slots; the split sessions at 8.85 GiB held 1,815). The Q8_0 decode margin (min 1.41x against 1.2x) is
wide, but the equal-RAM rule was not met for Q8_0 in this run.

### Cycle 6's last two arms (restart)

The gateway restart at about 10:31 came during c6-sc, after c6-sb, c6-ob, c6-oa and c6-sa (10:24:56-10:29:35).
c6-sc's unit survived and ran 10:29:35-10:37:27. The scored c6-oc ran 10:42:56-10:48:32 and the scored c6-oh
10:49:18-10:50:04: about 13 and 20 minutes after c6-sa ended, and after the other copy's c6-oc and c6-oh. Checked
against cycles 1-5, they are flagged and kept:
- c6-oc decodes P1 4.72 [4.56-4.73], S1 3.95 [3.84-3.96], S2 3.50 [3.42-3.48] and P512 3.82 [3.72-3.82]. Its work
  ms on P1 / S1 / S2 is 0.8-1.8 % below the cycle 1-5 minimum. Same tier (1,148 slots) and identical bits.
- c6-oh: S1 30.45 [28.51-30.58], S2 42.25 [42.00-42.74], P512 34.87 [22.85-35.01]. Tier 5,718 (as c5), identical
  bits.
- c6-sc (across the restart) has the highest Strata (c) S1 and P512 decode of the six (2.77, 2.81).

At most 0.6 % falls outside the earlier range, so this is no different regime. Without c6-sc, c6-oc and c6-oh,
Q8_0 decode is 1.569 / 1.559 / 1.399 / 1.577, P1 prefill 0.902, and the oh medians move by at most 0.16 tok/s. No
verdict changes.

### Cycle 1: desktop GPU ring resets

The kernel log shows `ring comp_1.x timeout` and a ring reset in the desktop's llama-server (Vulkan) at 08:49:50
(during c1-ob), 08:50:16 (c1-sb) and 08:51:43 (c1-sa): "device wedged, but no recovery needed". The guard did not
abort. c1-ob is identical to the other ob sessions, in bits and speed. c1-oa's S1 (20.33 tok/s) is oa's low outlier
(others 26.46-28.13). c1-sb and c1-sa are inside Strata's wide spread. Flagged and kept.

### MTP in the default mode, last rows

oa and ob give identical ids in all 18 measured requests. Their last-row logits hashes are equal on S1 and P512 and
different on S2 in every cycle (oa `aebe59679e0aa076`, ob `8cf79d242df40fe8`, each constant over the 6 sessions).
det's Q8_0 sessions show the same pattern, MTP on vs off: identical ids, different last rows on S1 and S2, equal on
P512. No token diverges. The margin is not measurable from the bench JSON, which has no per-position dumps.

## Deviations

1. A gateway restart at about 10:31 killed the runbook during c6-sc. That Strata stage ran to rc 0 alone on the
   GPU, and its session record was appended by hand: pre = c6-sa's post at its start, post after the unit ended.
   Main and this lane then both resumed. c6-oc and c6-oh ran twice, one at a time under the GPU lock. The
   summarizer keeps the last record of each name, which is this lane's run. That c6-oc's pre snapshot (13.995 GB)
   was taken while the other c6-oc held the GPU, so it is not desktop VRAM. The Q8_0 gate-mode KL runs (identical
   shas) and post split/best also ran twice. (q12r: the c6-sc record's post was taken 21 s into the next unit, and
   the c6-oc pre is not desktop VRAM. Both are re-taken at the unit boundary in the scoring copies.)
2. The GPU was blocked until 07:36, so the run went past the 5 h timebox (07:36-12:02).
3. As in Q11, op is not in the gated cycles. One op session (c135) confirms that the planner keeps MTP off and that
   it is bitwise the plain session at another tier size.
4. Q8_0 is gated on cycles 1-6 (Q11: 2-7, after its cap change).
5. (q12r) The equal-RAM rule is not met. Q8_0 ran ours at 9.87 GiB while Strata (c) had 7.42-8.86, and Strata's
   IQ2_XS copy was cut in 5 of 12 sessions (see Fairness).
6. (q12r) The KL sessions were re-run once because their dumps had been deleted. The shas reproduce.
7. (q12r) The q12 agent kept running after the restart and committed the first version of this directory
   (99b8589, 12:09) after q12r had started. q12r re-scored it and corrected it in place.

## Files

- `gate.sh`, `gate-cycles.sh`, `post.sh`, `kl.sh`: Q11's scripts, renamed q12-*.
- `accept.sh`, `mutant.sh`, `run-all.sh`, `run2.sh`, `attrib.sh`.
- `timeline.py` (q12r): scoring copies of the session logs after the two-copy overlap (`dumps/q12/score/`,
  `fixes.json`). `units.tsv` holds the unit start times from the journal.
- `compare.py` / `compare.md` / `compare.json`: Q11 against Q12, row by row.
- `gate.json`: `timeline.py dumps/q12 dumps/q12/score`, then `qwen4exp_bench.py --gate dumps/q12/score/sessions.jsonl
  --dumps dumps/q12 --strata-runs dumps/q12/score/runs --strata-prefix q12 --op-equals-ob --extra extra.json`.
- `kl-{q8,iq2}.{txt,json}`.
- Raw data (not in the repo): `qwen38-engine/dumps/q12/` (bench JSONs, logs, sessions*.jsonl, acc/, det-*.json,
  unit-*.out) and `dumps/det/q12-sessions.jsonl` + `dumps/det/sessions/q12acc-*`; Strata as
  `strata-data/runs/q12-*`.
