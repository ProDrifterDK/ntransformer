# g5: DESIGN-v2b section 10 gates after wave 5, equal-RAM rule enforced, Box A2, 2026-11-25/26

Lane g5 of Phase 3B wave 5. Tree: `feature/qwen4exp` at d0616d2 (Q12) with three merges:
- be560b9 `feature/q4x-p3w5-x` (x5: 25fc040 5781025 617b72b c144ab4 + docs 7fac7d6 b7c3158 df57bfe b8d9ba5);
- 48ac2dc `feature/q4x-p3w5-y` (y5: 3995a28 1dbf26b da91217 0902e7f);
- 565fa76 `feature/q4x-p3w5-z` (z5: 5a1b164 d7be235, plus a4cf5fd, which this lane committed on z5's branch: z5's
  uncommitted parity artifacts and its README brought up to date from z5's final message).

The only conflict was a comment block in `src/model/qwen4exp/q4x_prefill.h` (the parameter list: x5 added
`Q4X_PREFILL_ADMIT`, z5 reworded `Q4X_PREFILL_Q8`). Both texts are kept. The frozen binary is
`dumps/g5/ntransformer-g5`, sha256 `303361f0905fd46c`. A rebuild after the mutant build is byte-identical.

Timed window: CLEAN_BOX appeared at 2026-11-25 23:24:50. The lanes' A/Bs ran 23:24-01:31, the gate cycles
01:31-03:38, splits and the secondary table 03:38-03:54. All 94 lab sessions and 64 gate/post sessions returned rc 0.
No cycle was flagged for an SSD slowdown. Before every session the desktop held 0.880-0.886 GB of VRAM (Q12:
1.48-2.21) and MemAvailable was 21.1-21.6 GiB. The PC801 peaked at 53.9 C.

## Result

**Gate 1 is missed on two rows:**
- **IQ2_XS P512 prefill:** 0.944x (b) and 0.837x (a). Q12 had 0.439x / 0.391x, so this is now 2.2x faster, but
  still short of Strata.
- **IQ2_XS decode without MTP, S1:** 0.963x (b). S2 (1.195x) and P512 (1.006x) pass. Q12's pass (1.030x) relied on
  Strata (b) sessions whose RAM copy had been cut. Here Strata had its full 10.00 GiB copy in every IQ2_XS session,
  and S1 is a miss, as q12r's full-copy check (0.939x) predicted.

Gate 1 passes on:
- IQ2_XS decode at the planner's MTP choice: 1.086 / 2.232 / 1.294 (Q12's S1 miss is fixed, because the planner now
  turns MTP on).
- MTP depth 3.
- Q8_0 decode at equal RAM: 1.48 / 1.62 / 1.35 / 1.48.
- Q8_0 P1 prefill: 0.782.
- Determinism: 6/6 for every arm, plus the hog sessions.
- MTP exactness: parity-gpu on both files; in default mode the tokens are identical.
- Quality: **Q8_0 KL now passes**, at 0.000099 / 0.000102 against Vulkan's 0.011606 / 0.011952. IQ2_XS passes at
  0.009146 / 0.009263.

Gate 2: the planner-MTP and depth-3 geomeans (1.464 / 1.462) and the Q8_0 P1 prefill (0.782 <= 0.8) pass. The no-MTP
geomean (1.050), the Q8_0 decode minimum (1.346 on S2 < 1.5) and P512 prefill (< 1.3) are missed.

## Rows: Q11, Q12, g5 (`compare.md`, `compare.json`)

| gate | prompt | Q11 | Q12 | g5 ours | g5 Strata | Q11 ratio | Q12 ratio | g5 ratio | g5 Gate 1 |
|---|---|---|---|---|---|---|---|---|---|
| Decode IQ2_XS no MTP vs (b) | S1 | 24.34 | 22.33 | 23.20 [23.15-23.38] | 24.10 [23.78-24.16] | 1.038 | 1.030 | **0.963** | **MISS** |
| | S2 | 17.54 | 16.64 | 17.86 [17.81-17.89] | 14.95 [13.22-15.00] | 1.224 | 1.262 | 1.195 | pass |
| | P512 | 18.98 | 19.14 | 17.80 [17.75-17.85] | 17.69 [17.05-20.86] | 1.102 | 1.192 | 1.006 | pass (geomean 1.050: Gate 2 miss) |
| Decode IQ2_XS, planner's MTP choice vs (a) | S1 | 24.34 (ob) | 22.33 (ob) | 30.93 [30.83-31.06] (op) | 28.49 [22.53-37.37] | 1.005 | 0.903 | 1.086 | pass |
| | S2 | 17.54 | 16.64 | 24.13 [23.99-24.20] | 10.81 [9.65-12.64] | 1.608 | 1.422 | 2.232 | pass |
| | P512 | 18.98 | 19.14 | 23.93 [23.85-24.02] | 18.49 [16.68-24.87] | 1.059 | 1.180 | 1.294 | pass (geomean 1.464: Gate 2 pass) |
| Decode IQ2_XS MTP depth 3 vs (a) | S1 | 31.58 | 26.63 | 30.94 [30.74-31.03] | 28.49 | 1.304 | 1.077 | 1.086 | pass |
| | S2 | 24.41 | 21.21 | 24.14 [24.01-24.28] | 10.81 | 2.238 | 1.812 | 2.233 | pass |
| | P512 | 23.50 | 19.09 | 23.84 [23.78-23.99] | 18.49 | 1.312 | 1.177 | 1.289 | pass (geomean 1.462) |
| Decode Q8_0 vs (c), equal RAM | P1 | 4.29 | 4.70 | 4.87 [4.82-4.91] | 3.28 [3.27-3.29] | 1.327 | 1.560 | 1.484 | pass |
| | S1 | 4.15 | 3.93 | 4.66 [4.63-4.70] | 2.88 [2.88-2.96] | 1.448 | 1.507 | 1.616 | pass |
| | S2 | 3.55 | 3.45 | 3.37 [3.35-3.40] | 2.50 [2.50-2.50] | 1.427 | 1.408 | 1.346 | pass (min 1.346 < 1.5: Gate 2 miss) |
| | P512 | 3.62 | 3.79 | 3.85 [3.82-3.88] | 2.60 [2.51-2.62] | 1.409 | 1.568 | 1.480 | pass |
| Prefill IQ2_XS P512 tok/s | vs (b) | 99.5 | 86.95 | 191.44 [190.76-192.05] | 202.74 [200.16-213.03] | 0.491 | 0.439 | **0.944** | **MISS** |
| | vs (a) | 92.8 | 80.40 | 179.18 [178.83-179.90] | 214.17 [196.08-228.71] | 0.451 | 0.391 | **0.837** | **MISS** |
| Prefill Q8_0 P1 s (time ratio) | | 7.50 | 8.74 | 7.44 [7.43-7.46] | 9.52 [9.48-9.57] | 0.787 | 0.905 | 0.782 | pass (Gate 2 pass) |
| Determinism 6 of 6 | ob oa op oc | miss | pass | 1 / 1 every prompt and arm | | | | | pass |
| MTP exactness | parity-gpu | pass (IQ2_XS) | not run | Q8_0 and IQ2_XS: MTP = plain, sha `12429824f2e34af5` / `6016aeec93501ea8`, drafts accepted 17 / 9 | | | | | pass |
| | default | diverged | no token divergence | no token divergence (18 requests); single requests byte-identical in every row (below) | | | | | reported |
| Quality KL vs llama.cpp CPU | Q8_0 | 0.021912 / 0.022929 | 0.013804 / 0.013986 | **0.000099 / 0.000102** | Vulkan 0.011606 / 0.011952 | MISS | MISS | | **pass** |
| | IQ2_XS | 0.008193 / 0.008298 | 0.008338 / 0.008295 | 0.009146 / 0.009263 | Vulkan 0.009530 / 0.009869 | pass | pass | | pass |
| | Q8_0 parity mode | 0.012489 | 0.012489 | 0.012489 / 0.012784 (same bits) | | | | | above Vulkan (not a gate) |

Where the rows moved:
- **Prefill.** x5's stream batches, merged reads, predicted-stream threshold and plan readers took IQ2_XS P512 from
  5.89 s to 2.67 s. Reads per decode token also changed: S1 34.8 file MB/token against Strata's 43.5. Q8_0 P1 went
  from 8.74 s to 7.44 s.
- **Planner MTP.** y5's window cost model predicts 1.08x for MTP on IQ2_XS S1 (acceptance 0.871 / 0.939 / 0.989
  today), so op equals oa bit for bit.
- **The no-MTP S1 miss.** It comes from Strata, not from us. Strata (b) S1 ran 24.10 here against Q12's 21.68 median
  over cut-copy sessions. Ours went from 22.33 to 23.20.
- **Q8_0 KL.** z5 put the batched prefill in the CPU oracle's exact arithmetic. Prose, code and spanish logits are
  byte-identical to the oracle's. Chat is identical up to row 457.

## Equal-RAM rule (rv4's third major), applied per session

`gate.sh` reads each Strata session's RAM copy from its engine log ("RAM copy built (X GiB)"). Our partner session in
the same cycle then runs at `Q4X_RAM_GB = min(9.87, copy - 0.13)`, so our total pinned RAM (arena plus staging, about
+0.07 GiB) never exceeds Strata's copy. Partners: ob and oh take sb's copy, oa and op take sa's, oc takes sc's. Both
values are recorded in every session record (`strata_copy_gib`, `ours_ram_gb`) and in `equal-ram.json` with our
engine's reported `pinned_gib`. If the partner copy were missing, ours would not run (rc 7). That never happened.

| Strata arm | RAM copy, cycles 0-6 | ours Q4X_RAM_GB -> pinned |
|---|---|---|
| (b) IQ2_XS | 10.00 in every cycle | 9.87 -> 9.939 GiB |
| (a) IQ2_XS MTP | 10.00 in every cycle | 9.87 -> 9.939 |
| (c) Q8_0 | 8.94 in every cycle (guard cut) | **8.81 -> 8.878** (Q12 ran 9.94) |

The rule held in 35 of 35 of our gate sessions (`score.py`). For ours to be pinned to the same cycle's copy, Strata
must run first in every pair. So the pairs' order is reversed every cycle (even: `sb ob | sa oa op | sc oc | oh`,
odd: `sc oc | sa op oa | sb ob | oh`) instead of flipping the engine order inside a pair. In Q12's data, ours'
medians after Strata and before Strata differ by at most 0.2 tok/s (ob S1 22.44 against 22.23), so no position bias
is expected. op is a gated arm now: since y5 the planner turns MTP on, so the planner row can no longer be read from
ob (`--op-equals-ob` is gone).

## The lanes' timed A/Bs (`lab.sh`, `lab.json`, `lanes-acceptance.json`)

Same window, before the gates. Each lane's own session script was used: x5 `run.sh`, y5 `sess.sh`, z5 `bench.sh`.
Cycle 0 is discarded, cycles 1-6 are measured (t2: 1-4), all interleaved with the order reversed every cycle.
Values are medians [min-max], n = 6. "Beyond noise" means the ranges are disjoint.

**x5** (Q12 gate budgets; x5f = c144ab4 binary `2d0f51973b4d4fba`, d0616d2 = `dfb06aa02777882d`). In every pair
the two binaries generate identical texts and use identical tiers (IQ2_XS 5,545 slots, Q8_0 1,388):

| | x5f | d0616d2 | ratio |
|---|---|---|---|
| IQ2_XS P512 prompt s | 2.58 [2.55-2.59] | 5.68 [5.65-5.69] | 0.454 |
| Q8_0 P1 prompt s | 6.89 [6.88-6.90] | 8.61 [8.60-9.42] | 0.800 |
| IQ2_XS decode S1 / S2 / P512 | 22.62 / 16.93 / 19.50 | 23.10 / 17.18 / 19.77 | 0.979 (beyond noise) / 0.985 / 0.986 |
| Q8_0 decode P1 / S1 | 5.01 / 4.18 | 5.10 / 4.26 | 0.983 / 0.983 (both beyond noise) |
| c144ab4's effect (x5f vs x5e `fc64401cf71c4baf`), Q8_0 decode P1 / S1 | 5.01 / 4.18 | 4.89 / 4.04 | **1.024 / 1.035**; P1 prompt 0.968 |

x5 acceptance:
- P512 >= Strata (b) and (a): **missed** (0.944 / 0.837).
- Q8_0 P1 <= 0.8x Strata: **met** (0.782, at equal RAM).
- Decode not lower than d0616d2: **missed**, by 1.5-2 %. The gap is beyond noise on IQ2_XS S1 and on both Q8_0
  prompts, with the same text and the same tier.
- c144ab4 (6 readers for Q8_0's > 3 MB experts) recovers about 60 % of x5e's Q8_0 decode loss (x5e was 0.959 /
  0.948 of d0616d2).

**y5** (Strata's budgets through `sess.sh`; Q11 = `14032151252767fa`; merged = `303361f0905fd46c`):

| | merged | Q11's binary | ratio |
|---|---|---|---|
| decode, defaults, S1 / S2 / P512 | 23.20 / 17.83 / 17.75 | 25.82 / 19.38 / 18.89 | 0.898 / 0.920 / 0.940 (all beyond noise) |
| decode, same text (t2: Q11 at share 0 vs merged with Q11's prefill bits) | 25.77 / 18.40 / 17.50 | 25.84 / 18.64 / 17.87 | 0.997 (noise) / 0.987 / 0.979 |
| tier slots | 5,746 (t2 5,718) | 5,801 | |

The default-vs-default gap is mostly the generated text. On S1 the merged tree reads 34.8 file MB/token on its text
`ef5e53c5`; Q11's text is `6b4ba9ef`. At the same text the engine is 0-2 % below Q11, and 55 slots remain unrecovered.

y5 acceptance:
- Decode >= Q11's binary: **missed**.
- Planner's MTP >= 1.0x (a) on all three prompts: **met** (1.086 / 2.232 / 1.294).
- Determinism 6/6 with varied desktop VRAM: **met** (below).
- Device cap held by the engine: **met**. The one total over the cap (14.499 > 14.34, iq-off c1) had the engine's own
  peak at 11.746 GB, within its share of 11.777 (cap minus others at tier, 2.563). The other processes grew 0.19 GB
  after the tier was placed.
- Parity-gpu MTP exactness on both files: **met**.
- The work part is still above Q3's 22 ms: S1 24.38 ms (Q12 28.08).

**z5** (its `bench.sh`: P76 + P512, 16 tokens, warm-up + 2 passes; z5 = d7be235 `aff53fb2461de20c` vs d0616d2):

| prompt time, z5 / d0616d2 | P76 | P512 |
|---|---|---|
| Q8_0 | 8.44 / 8.44 s = 1.001 | 12.55 / 12.54 s = 1.001 |
| IQ2_XS | 1.85 / 1.88 s = 0.987 | 4.56 / 4.50 s = 1.014 |

z5's exact Q8_0 prefill costs nothing measurable on Q8_0 prompts (SSD-bound) and 1.4 % on IQ2_XS P512. The decode
differences are text differences: z5's prefill bits change the texts, except Q8_0 P512.

z5 acceptance: Q8_0 KL <= Vulkan in both directions **met**; IQ2_XS still passes **met**; speed cost measured as above
**met**.

## Correctness on the merged binary (before the window)

- **Builds:** HIP and CUDA (compile only) rc 0, 0 warnings in either log.
- **ctest:** `ctest -R "test_q4x|test_moe|test_quant"` on HIP passes 20/20.
- **`accept.sh`:** all 32 checks pass (`accept.out`; failure modes listed in the script):
  - A1: exact-mode shas Q8_0 S1 `Q4X_ACT_Q8=1` `12429824f2e34af5` and IQ2_XS `6016aeec93501ea8`, unchanged.
  - A2: token path `53cb28b3d00dbe34`.
  - A3: z5's Q8_0 default `04c6fe8e573c34db` at two tiers.
  - A4: IQ2_XS default S1 `6a48508206a61cdc`; P512 `f76e267c85963417`, equal to z5's own binary.
  - A5: `Q4X_PREFILL_Q8=0` restores `c04eeb2ba8cee6e2`, `3845dad5029c7b04` and `afc085495f1b42a8`.
  - A6: Q11's old path bits (`2c46696977198c04` / `589de46f78bd6ded`).
  - A7: tier invariance.
  - A8: prediction neutral.
  - A9: chunk invariance `8953ad935b0dfcb7`.
  - A10: x5's `Q4X_PREFILL_ADMIT=1`, `KEEP_TOKENS=0`, `READ_MERGE_KB=0`, `READERS=6` change no bits.
  - A11: the planner turns MTP on ("predicted decode 1.08x"), op = oa = plain.
  - A12: parity-gpu MTP = plain on both files (drafts accepted 17 / 9).
- **Merge mutant (`mutant.sh`):** z5's HC RMS norm takes the native `__fsqrt_rn`. A3 catches it (`eccbf067d6132b4e`
  != `04c6fe8e573c34db`), and the parity sha stays unchanged, as expected for a prefill-only mutation.
- **KL (`kl-q8.*`, `kl-iq2.*`):** the 12 logits files equal z5's and Q12's byte for byte (gate mode = z5's
  `SHA256.txt`; parity = Q12's). The dumps are in `hermes-cold/qwen38-dumps/g5/kl/` (`SHA256.txt`).
- **MTP in the default mode (`post.sh mtpdiv`):** S1, S2 and P512 alone, 128 tokens, with `--dump-logits`. Plain,
  the planner's choice (op) and forced depth 3 give byte-identical logits in every row (135 / 142 / 639 rows), with
  acceptance 88/101, 92/98 and 87/88. In the gate's bench sessions the ids are identical in all 18 requests, but the
  last-row logits hash differs between oa/op and ob on S2 and P512 (constant per arm over 6 cycles), as in Q12.
  Cause not established. The `--dump-logits` runs show no row difference.
- **Determinism with varied desktop VRAM (det's `acc.sh` and `analyze.py`):** 24 sessions, a separate process holding
  0 / 300 / 150 / 450 / 75 / 600 MB, warm-up + 2 passes, 3 requests per prompt.
  - Result: exactly 1 distinct (ids, logits) per prompt in all four groups (IQ2_XS / Q8_0, MTP off / depth 3), at 6
    tier sizes per group (IQ2_XS 4,431-4,996, MTP 3,774-4,355, Q8_0 1,010-1,137, Q8_0 MTP 833-960), and 1 within each
    session.
  - The 8 cycle-0/1 sessions ran first while a game held 8.3-9.3 GB of the device. IQ2_XS still matched at
    142 / 754 slots. But IQ2_XS MTP stopped at a ~30-slot tier, an engine limit: "expert store: batch of 20
    GPU-lane experts exceeds 10 VRAM slots". Q8_0 changed regime: R3, experts on the CPU lane, with other bits. In
    one session Q8_0 MTP was dropped by the plan.
  - Those 8 sessions were re-run after the desktop recovered (`det-rerun.sh`). `det-determinism.json` scores the
    re-runs; `det-determinism-all.json` scores the raw log with the game era included.
  - In the c1 re-runs det's `session.sh` read the hog's stale "held" line from the earlier run, so its "held"
    snapshot was taken before the hog allocated. The engine's `others_at_tier` (2.56 GB against the desktop's 1.95)
    shows the 300 MB hog was in place at tier time.

## Secondary, non-gating

Splits (n = 1, pinned at the gate's median Strata copy: IQ2_XS 9.87, Q8_0 8.81):

| split | IQ2_XS S1 / S2 / P512, P512 prompt | Q8_0 P1 / S1 / S2 / P512, P1 prompt |
|---|---|---|
| gpu (gate medians) | 23.20 / 17.86 / 17.80, 2.67 s | 4.87 / 4.66 / 3.37 / 3.85, 7.44 s |
| hybrid | 23.27 / 17.22 / 17.54, 2.68 s | 4.58 / 4.74 / 3.71 / 3.70, 7.31 s |
| cpu | 24.17 / 17.75 / 18.97, 2.59 s | 4.29 / 4.05 / 3.42 / 3.44, 7.26 s |

Best inside the 16 GiB cap (2 cycles):
- **Strata (a) with `--prefill 512`:** S1 32.45 / 28.68, S2 10.07 / 12.86, P512 25.09 / 18.23, P512 prompt
  226.2 / 204.7 tok/s.
- **Ours, MTP depth 3 + `Q4X_HC_Q8=1`:** reads 62.3 / 75.0 / 74.8 tok/s, but these numbers are **not a speed
  comparison**. The approximate HC mode falls into a 12-token loop ("Based on the provided text, here is the
  translation:" repeated, 12 distinct ids of 128). Every expert hits (0 file MB/token) and MTP acceptance is
  0.99-1.0. The gated `oh` arm (`Q4X_HC_Q8=1`, no MTP) shows the same loop: S1 47.8 tok/s, P512 prompt 252 tok/s.
  The approximate mode degenerated in Q12 too (Q12 c1/c3-oh: S1 "yyyy...", 1 distinct id; S2 4 ids; P512 5 ids),
  so the like-for-like `oh` row has not measured real text in either run. The exact default does not loop: ob S1
  has 65 distinct ids of 128. The approximate mode's quality is a defect to look at, not a speed result. Not
  investigated further here.

## Budgets

- **Ours (gate):** `Q4X_VRAM_GB=9.95` (tier <= 9.27 GiB), `Q4X_DEVICE_MAX_GB` 14.34 (IQ2_XS) / 14.20 (Q8_0), pinned
  RAM per the equal-RAM rule (9.939 / 8.878 GiB), Strata's expert profile, `Q4X_PROFILE_OUT=none`, STAGE_MEM=16G,
  normal I/O priority. Tiers: ob 5,745-5,746 slots, oa/op 5,087-5,089, oc 1,373, oh up to 6,305. Device peaks:
  ob 14.312, oa 14.317, oc 14.134 GB.
- **Strata:** `--vram-reserve-mib 3072 --resident-budget-gib 10`, sysfs peaks 14.61 / 14.63 / 14.69 GB ((b) / (a) /
  (c)).
- **Lab:** each lane's own budgets (x5 = the gate's at 9.87 GiB, y5 the same, z5 Q8_0 8.88 / IQ2_XS 10 GiB, device
  14.45).
- **Correctness runs:** ionice idle, accept at `Q4X_RAM_GB=5`; KL and mtpdiv at the gate budgets.

## Deviations

1. The pair order differs from Q12 (Strata first in every pair, pairs reversed per cycle), as the equal-RAM rule
   requires. op is a gated arm.
2. `memwait.sh` (new) holds every correctness and timed session until MemAvailable and the device's VRAM in use allow
   it (timed: >= 12 GiB, <= 3.5 GB). It was added after the game episode. It never delayed a timed session (the
   window had 0.88 GB of desktop VRAM).
3. The KL runs went ahead in their own unit (g5-kl) while the runbook waited for the desktop. The runbook's KL step
   reused them (`kl.sh` reuses a run whose log ends rc 0).
4. The 8 game-era det sessions were replaced by re-runs in the scored copy. The raw log keeps both.
5. Lab: y5's t1 arms d06 / y5op / sa are read from x5:ob (same binary, budgets and prompts) and from the gate's op /
   sa (same window).
6. z5's own `z5-qbench2` unit, left waiting by z5, was gone when the window opened (its transient unit file was
   removed around 23:24, its log is empty, and `dumps/z5/bench` holds no non-g5 session). It added no sessions.
7. `tools/qwen4exp_bench.py`: the determinism row includes op (one line).

## Files

- `run-all.sh` (runbook), `gate.sh`, `gate-cycles.sh`, `post.sh`, `kl.sh`, `lab.sh`, `accept.sh`, `mutant.sh`,
  `memwait.sh`, `det-rerun.sh`.
- `score.py`: equal-ram.json, lab.json, gate2.json, lanes-acceptance.json.
- `build_extra.py`: extra.json.
- `gate.json`: `qwen4exp_bench.py --gate dumps/g5/sessions.jsonl --dumps dumps/g5 --strata-prefix g5 --extra
  extra.json`.
- `gate-summary.txt`, `compare.py` / `compare.md` / `compare.json` (Q11, Q12, g5), `kl-{q8,iq2}.{txt,json}`,
  `accept.out`, `score.out`.
- Raw data (not in the repo): `qwen38-engine/dumps/g5/` (bench JSONs, logs, sessions*.jsonl, copy/, lab/, acc/,
  det-*.json); y5 lab sessions `dumps/y5/s/g5lab-*`; z5 lab `dumps/z5/bench/g5lab-*`; det sessions
  `dumps/det/g5-sessions.jsonl` + `dumps/det/sessions/g5acc-*` (game era in `dumps/g5/det-score/game-era/`); Strata
  `strata-data/runs/g5-*`; KL logits `hermes-cold/qwen38-dumps/g5/kl/`.
