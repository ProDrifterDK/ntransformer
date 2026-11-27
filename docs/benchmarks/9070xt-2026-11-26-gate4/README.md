# g6: DESIGN-v2b section 10 gates after wave 6, equal-RAM rule per session, Box A2, 2026-11-26/27

Lane g6 of Phase 3B wave 6. Tree: `feature/qwen4exp` at d9228f3 (gate 3) with three merges and one test fix:
- 3d2a05e `feature/q4x-p3w6-x` (x6: 4ef1c4d 94efd38 60c5be1, docs 92be631 7c167aa). No conflict.
- 7a7c84a `feature/q4x-p3w6-y` (y6: 420d79d 8035a70 6e95925 df3f7cf c1eb59b a66bfc8, docs 7aae0d4 d838ece 02278f1).
  No conflict.
- 03de720 `feature/q4x-p3w6-s` (s6: 57c2b9d, the feature/q4x-serve merge with c036655 4d3b9b1 88a4bd2 094e96d; then
  68c6f33 ca5bfa9 431fe4f). Two conflicts:
  - `q4x_prefill.h` `hc_mix`. y6 sends `Q4X_HC_Q8`'s mixers through the FP16 GEMM (`mix_dense`) and types the separate
    inject rows `inject_bf16 ? BF16 : type`. The serve file types them `inj_type()`, which also covers the
    UD-Q4_K_XL file's own-type (F32) inject rows. Kept: `mix_dense` with `inj_type()`. `inj_type()` returns BF16 under
    HC_Q8, so y6's bits stay as they were (A13).
  - `expert_store.cpp`: x6's `cancel_prefetch` and s6's `cancel_batch` are adjacent new functions. Both are kept.
    They act on disjoint slots: unclaimed transient prefetches versus the active batch's claimed items.
- 0fb32c5 `tests/test_moe_store.cpp`, test only (see Correctness).

The frozen binary is `dumps/g6/ntransformer-g6`, sha256 `2e21ae50c1e94973`. The rebuild after 0fb32c5 is byte-identical.
After the gates, `scripts/deploy.sh build-hip/ntransformer 2e21ae50c1e9497384a9e715aaf7561662b10e08a1814a2bc7de35847309099f`
(05:42:57) installed that binary as `~/.local/lib/ntransformer/ntransformer`, the path the Hermes profile's
qwen38-ntransformer unit runs:
- `ntransformer.sha256` reads `2e21ae50...`; `ntransformer.prev` is s6's `e757bd5b`;
- deploy.log records commit 252a6ab (this README's later fixes are docs only);
- the unit was inactive at deploy time, so its next start runs the gated binary.

Timed window: CLEAN_BOX appeared at 2026-11-27 00:24:42. Lab A/Bs ran 00:24-03:04, the gate cycles 03:04-05:20, and
splits plus the secondary table 05:20-05:38.

Session counts, counted from the raw records (rv5's minor):
- g6 ran **183 timed sessions**, every one rc 0, with no duplicate names:
  - 63 x6 lab sessions (9 arms x 7 cycles);
  - 56 y6 lab sessions (8 x 7);
  - 56 gate sessions (8 x 7);
  - 8 post sessions.
- For gate 3 the correct counts are 92 lab sessions and 156 timed sessions in total (92 + 56 + 8). The gate-3 README
  said 94 and 158.

Before every gate session the desktop held 0.687-0.699 GB of VRAM, and MemAvailable was 20.8-21.5 GiB. bonsai27b was
inactive before and after all 56 gate sessions and all 119 lab sessions, so no session was dropped. The PC801 peaked
at 52.9 C.

Disturbance: main deleted 50 GB on the HDD (/dev/sdb, not the model drive) at 00:25:00-00:25:40, and the load
average reached 6.7. That overlapped one session, lab x6 c0-sb. Cycle 0 is the discarded warm-up cycle in every
scorer, and that session's RAM copy (10.00 GiB) only pinned cycle-0 sessions, so x6 keeps 6 clean measured cycles.
Details: `dumps/g6/DISTURBANCES.txt`.

## The drive was slower all night (every cycle is flagged)

`qwen4exp_bench.py --gate` flags all 7 cycles: our IQ2_XS ob/oh sessions read at 1.44-1.55 GB/s while waiting,
below the 0.6 x 2.59 GB/s floor. Gate 3 had no flagged cycle. The cause is the drive, not the merge:
- **Same binary, two nights.** d9228f3, g5's own gate binary, ran in tonight's y6 lab (ob0) at 1.56-1.68 GB/s,
  against 1.88-1.99 GB/s in g5's window. File MB/token was identical (33.7 vs 34.8 on S1: same text class).
- **Strata slowed too.** Its IQ2_XS read rate fell (sb P512 1.53 -> 1.31 GB/s, sa 1.73 -> 1.47). Its Q8_0 large
  reads barely moved (3.32 -> 3.25).
- **Direct probe.** x6's `drive.sh`, rerun at 05:39-05:40 under the GPU lock with the box still clean
  (`dumps/g6/drive.out`): random 520 KiB O_DIRECT reads gave 2.20 / 3.23 / 2.26 / 2.24 / 2.24 GB/s at
  8 / 16 / 32 / 64 / 128 threads. x6 measured 2.89 / 3.11 / 2.99 / 2.85 / 3.47 on 11-26, on a loaded box.
- **Not heat.** The drive was cooler than in gate 3 (median 49.9 C vs 51.9). It is 89 % full (50 GB free).

The protocol runs one extra cycle per flagged cycle, but every cycle had the same drive state, so an extra cycle
would be flagged too. None was run (deviation 1). The interleaved ratios compare both engines on the same drive.
Absolute tok/s, however, sit 8-15 % below gate 3 for both engines on every IQ2_XS row. Small-read-bound rows move
the most, and Strata reads more file MB per token than we do. So read the **no-MTP S1 pass as fragile**: it
depends on Strata (b)'s S1 range, which was 14.38-21.46 tonight.

## Result

**Gate 1 is missed on one gate, IQ2_XS P512 prefill:** 0.981x (b) and 0.869x (a). Gate 3 had 0.944 / 0.837.

Gate 1 passes on every other row:
- IQ2_XS decode without MTP: S1 **1.158** (gate 3 0.963 MISS; fragile, see above), S2 1.327, P512 1.024.
- Planner's MTP: 1.174 / 2.157 / 1.351. MTP depth 3: 1.173 / 2.153 / 1.350.
- Q8_0 decode at equal RAM: 1.494 / 1.672 / 1.343 / 1.459.
- Q8_0 P1 prefill: 0.756.
- Determinism: 6/6 in every arm, and in the hog sessions.
- MTP exactness: parity-gpu on both files; in default mode the ids are identical in all 18 requests.
- KL: Q8_0 0.000099 / 0.000102 and IQ2_XS 0.009146 / 0.009263, both below Vulkan.

Gate 2: the planner-MTP and depth-3 geomeans (1.507 / 1.505) and Q8_0 P1 (0.756 <= 0.8) pass. The no-MTP geomean
(1.163), the Q8_0 decode minimum (1.343 on S2) and P512 prefill (< 1.3x) are missed.

## Rows: gate 3 (g5) vs gate 4 (g6) (`compare.md`, `compare.json`)

| gate | prompt | g5 ours | g6 ours | g5 Strata | g6 Strata | g5 ratio | g6 ratio | g6 Gate 1 |
|---|---|---|---|---|---|---|---|---|
| Decode IQ2_XS no MTP vs (b) | S1 | 23.20 | 21.54 [21.45-21.70] | 24.10 | 18.60 [14.38-21.46] | 0.963 | **1.158** | pass (fragile) |
| | S2 | 17.86 | 15.86 [15.79-15.95] | 14.95 | 11.95 [11.02-12.25] | 1.195 | 1.327 | pass |
| | P512 | 17.80 | 16.11 [16.06-16.18] | 17.69 | 15.73 [15.23-17.16] | 1.006 | 1.024 | pass (geomean 1.163: Gate 2 miss) |
| Decode IQ2_XS planner MTP vs (a) | S1 | 30.93 | 27.29 [26.84-27.45] | 28.49 | 23.24 [20.95-25.73] | 1.086 | 1.174 | pass |
| | S2 | 24.13 | 20.66 [20.59-20.84] | 10.81 | 9.58 [7.67-10.85] | 2.232 | 2.157 | pass |
| | P512 | 23.93 | 20.82 [20.72-20.96] | 18.49 | 15.41 [13.95-17.75] | 1.294 | 1.351 | pass (geomean 1.507) |
| Decode IQ2_XS MTP depth 3 vs (a) | S1 | 30.94 | 27.26 [27.17-27.31] | 28.49 | 23.24 | 1.086 | 1.173 | pass |
| | S2 | 24.14 | 20.62 [20.55-20.86] | 10.81 | 9.58 | 2.233 | 2.153 | pass |
| | P512 | 23.84 | 20.80 [20.03-21.02] | 18.49 | 15.41 | 1.289 | 1.350 | pass (geomean 1.505) |
| Decode Q8_0 vs (c), equal RAM | P1 | 4.87 | 4.83 [4.79-4.85] | 3.28 | 3.23 [3.01-3.28] | 1.484 | 1.494 | pass |
| | S1 | 4.66 | 4.72 [4.70-4.76] | 2.88 | 2.83 [2.77-2.92] | 1.616 | 1.672 | pass |
| | S2 | 3.37 | 3.32 [3.31-3.33] | 2.50 | 2.47 [2.33-2.53] | 1.346 | 1.343 | pass (min < 1.5: Gate 2 miss) |
| | P512 | 3.85 | 3.80 [3.78-3.81] | 2.60 | 2.60 [2.40-2.78] | 1.480 | 1.459 | pass |
| Prefill IQ2_XS P512 tok/s | vs (b) | 191.44 | 162.51 [161.51-162.85] | 202.74 | 165.63 [159.06-172.73] | 0.944 | **0.981** | **MISS** |
| | vs (a) | 179.18 | 149.03 [148.62-150.90] | 214.17 | 171.54 [161.00-178.87] | 0.837 | **0.869** | **MISS** |
| Prefill Q8_0 P1 s (time ratio) | | 7.44 | 7.18 [7.12-7.21] | 9.52 | 9.50 [9.41-9.62] | 0.782 | 0.756 | pass |
| Determinism 6 of 6 | ob oa op oc | 1 / 1 | 1 / 1 every prompt and arm | | | | | pass |
| MTP exactness | parity-gpu | pass | Q8_0 / IQ2_XS MTP = plain (`12429824f2e34af5` / `6016aeec93501ea8`), drafts accepted 17 / 9 | | | | | pass |
| | default | no token divergence | no token divergence (18 requests); single requests byte-identical (mtpdiv) | | | | | reported |
| KL vs llama.cpp CPU | Q8_0 | 0.000099 / 0.000102 | 0.000099 / 0.000102 (same 12 logits files byte for byte) | Vulkan 0.011606 / 0.011952 | | | | pass |
| | IQ2_XS | 0.009146 / 0.009263 | 0.009146 / 0.009263 | Vulkan 0.009530 / 0.009869 | | | | pass |
| `Q4X_HC_Q8=1` (oh, labelled, not gated) | S1 / S2 / P512 | 47.85 / 52.86 / 51.43 (12 / 3 / 3 distinct ids: the loop) | 23.37 / 14.94 / 15.76 (87 / 44 / 91 distinct ids) | | | | | real text now |

Where the rows moved:
- **P512 prefill.** x6's `Q4X_PREFILL_CANCEL` raises the prompt rate by 5.1 % against d9228f3, beyond noise on
  the same drive (lab: obn 173.3 [171.1-174.9] vs obb 164.9 [163.5-166.5] tok/s). The ratio to Strata moved from 0.944
  to 0.981 (b). It is still a miss. Prompt bytes are still the cost (x6's profile: our 10.4 GB against Strata's
  ~6.1 GB). The (a) row also carries MTP's VRAM head and the per-token catch-up.
- **No-MTP S1.** Ours lost 7 % tonight (drive), Strata (b) lost 23 %. y6's kernel work moves the engine by +1.7 %
  against d9228f3 (lab ob/ob0 1.017, inside the noise). On the same night the lanes' own labs gave ob/sb 0.976 (y6)
  and obn/sb 1.025 (x6) on S1. The gate's 1.158 sits above both.
- **HC_Q8.** y6's fix ends the loop. oh now generates real text (87 / 44 / 91 distinct ids, equal to y6's lane
  numbers), so its tok/s is a like-for-like number for the first time. It is not gated.

## Equal-RAM rule, per session

Applied as in gate 3, in 35 of 35 gate sessions of ours (`equal-ram.json`) and in all 84 of ours' lab sessions
(`lab.json`).

| Strata arm | RAM copy, cycles 0-6 | ours Q4X_RAM_GB -> pinned |
|---|---|---|
| (b) IQ2_XS | 10.00 every cycle | 9.87 -> 9.939 GiB |
| (a) IQ2_XS MTP | 10.00 every cycle | 9.87 -> 9.939 |
| (c) Q8_0 | 8.94 (one cycle 8.93), guard cut | 8.81 / 8.80 -> 8.878 / 8.869 |

## The lanes' timed A/Bs (`lab.sh`, `lab-x6.json`, `lab-y6.json`, `lanes-acceptance.json`)

Same window, before the gates, through each lane's own script: x6 `ab.sh` (binary 60de1756b781935f vs d9228f3
0b8f071ddf4180be), y6 `gate.sh` in `cycles.sh`'s order (59e26fdd88a789b0 vs d9228f3 303361f0905fd46c). Cycle 0 is
discarded, cycles 1-6 are measured; medians [min-max], n = 6. "Beyond noise" means the ranges are disjoint.

**x6:**

| | new (x6) | d9228f3 | Strata | new / base | new / Strata |
|---|---|---|---|---|---|
| IQ2_XS P512 prompt tok/s (plain) | 173.32 [171.12-174.90] | 164.92 [163.51-166.47] | (b) 178.02 | **1.051 (beyond noise)** | **0.974** |
| IQ2_XS P512 prompt tok/s (MTP) | 157.93 [96.34-159.21] | 152.64 | (a) 178.08 | 1.035 | **0.887** |
| Q8_0 P1chat76 prompt s | 6.535 [6.506-6.750] | 7.000 [6.987-7.010] | (c) 9.346 | **0.934 (beyond noise)** | 0.699 |
| decode IQ2_XS S1 / S2 / P512, plain | 21.66 / 16.20 / 16.45 | 21.62 / 16.17 / 16.35 | | 1.002 / 1.002 / 1.007 (noise) | |
| decode IQ2_XS S1 / S2 / P512, MTP | 27.93 / 21.29 / 21.58 | 27.92 / 21.40 / 21.40 | | 1.000 / 0.995 / 1.008 (noise) | |
| decode Q8_0 P1 / S1 | 5.02 / 4.89 | 5.05 / 4.90 | | 0.995 / 0.996 (noise) | |

x6 acceptance:
- P512 >= Strata (b) and (a): **missed**, 0.974 / 0.887 in the lab and 0.981 / 0.869 in the gate.
- Q8_0 P1 better: **met** (-6.6 % against d9228f3).
- Decode not lower: **met**, every row within noise.

**y6** (ratios of medians; S1 ranges in `lab-y6.json`):

| S1 / S2 / P512 | tok/s ob (y6) | ob0 (d9228f3) | ob / ob0 | ob / sb | obp (Q4X_PREFETCH=1) / sb | op / op0 |
|---|---|---|---|---|---|---|
| decode | 22.0 / 16.4 / 16.6 | 21.6 / 16.2 / 16.4 | 1.017 / 1.013 / 1.011 (noise) | **0.976** / 1.426 / 1.006 | 1.002 / 1.395 / 1.056 | 1.002 / 0.999 / 1.001 |

y6 acceptance:
- No-MTP S1 >= 1.0x Strata (b): **missed** in the lab (0.976). The gate's ob row passed at 1.158 on the same night
  (fragile, see above).
- No-MTP S1 >= 1.0x (a): 1.000 in the lab.
- Work part <= 22 ms: **missed**. S1 ob median 23.67 ms (lab), d9228f3 24.40.
- MTP rows not lower than d9228f3: **met**.
- Equal RAM and determinism in the lab: **met**.
- `Q4X_PREFETCH=1` (obp) is +2.7 % / -2.2 % / +5.0 % against ob. S1 and P512 are beyond noise, S2 is not. It is still
  default off, because y6 measured a Q8_0 loss.

## Correctness on the merged binary (before the window)

- **Builds:** HIP and CUDA (compile only) rc 0. No warnings in any file this wave touched. The only warnings are in
  legacy files (device.cu, gemm.cu, streamer.cu, peer_cache.cu, glm5, ds41, transformer.cpp, loader.cpp).
- **ctest** (`ctest -R "test_q4x|test_moe|test_quant"`, HIP):
  - First run: 19/20. test_moe_store failed in two phases this wave added: x6's [cancel] ("9 never read / 15 run")
    and the [merge] failure count ("3 errors").
  - x6's own build failed the same way on run 1 and passed on run 2 (`dumps/g6/store/`). So the failures are races in
    the tests, not the merge:
    - [cancel]: the one reader thread had not yet taken its first request when `cancel_prefetch` ran.
    - [merge]: `read_errors` was read before the last failed merged request's completions had landed.
  - 0fb32c5 waits for the reader to hold its request and drains before counting. After it: 6/6 runs pass, then
    ctest 20/20 (`ctest2.out`).
- **`accept.sh`:** 41 of 41 checks pass (`accept.out`):
  - g5's A1-A12 with g5's recorded shas, all unchanged: parity `12429824f2e34af5` / `6016aeec93501ea8`, token path
    `53cb28b3d00dbe34`, Q8_0 default `04c6fe8e573c34db`, IQ2_XS default `6a48508206a61cdc` / `f76e267c85963417`,
    and so on. The planner's prediction is now "1.21x" (g5 1.08x); MTP is still on and op = oa = plain.
  - A13: Q4X_HC_Q8 S1 / P512 equal y6's binary (`27b0483e41581e96` / `eb9950bf658015e7`), and differ from the
    default.
  - A14: x6's profile, both rank windows at 100000 and both traces leave the S1 / P512 bits unchanged.
  - A15: `Q4X_PREFILL_CANCEL=0` leaves the IQ2_XS P512 and Q8_0 bits unchanged.
- **y6's checks** (`y6.out`):
  - HC_Q8 bench: 87 / 44 / 91 distinct ids.
  - KL logits: all 8 files byte-identical to y6's v5b (batched prompt) and v4t (token path) records. KL batched
    0.008613 / 0.008601, token 0.009975 / 0.010192, Vulkan 0.009530 / 0.009869.
  - Q8_0 S1 bench JSON: strict UTF-8 load, gen_hash `bbe9362a2d63b08f`.
  - `json_fuzz.sh` on the merged source: 6,016 cases, 0 failures.
- **s6's serve E2E** (`serve-e2e.sh`, the UD-Q4_K_XL file, the unit's budgets):
  - `check_recover` 15/15, static 19/19 tokenize + 5/5 template, cache D2/D3/D4 pass. chat A/B/C pass. D "fails"
    exactly as in s6 and srv: its prompts are under 512 tokens, so no snapshot is taken.
  - `fnvcmp.py`: all 20 logits_fnv equal s6's run-v1.
- **Merge mutants** (`mutant.sh`, built from a `git archive` copy, so build-hip stayed untouched):
  - M1 drops `inj_type()`: the serve run completes, and fnvcmp finds 20 of 20 fnvs different. Caught.
  - M2 drops y6's FP16 mixer path: A13 S1 `1768bca20ce082ce` and P512 `fe788af4945158cb` differ from the merged
    bits. Caught.
- **KL** (`kl.sh`, `kl-q8.*`, `kl-iq2.*`): all 12 logits files are byte-identical to g5's (cold-drive
  `SHA256.txt`); the sha lists are in `dumps/g6/kl/SHA256.txt`.
- **mtpdiv:** plain = op = forced depth 3, byte for byte, on S1 / S2 / P512 (135 / 142 / 639 rows). Acceptance
  88/101, 92/98, 87/88.
- **Determinism with varied desktop VRAM** (det's `acc.sh`, 24 sessions, hog 0 / 300 / 150 / 450 / 75 / 600 MB):
  - Exactly 1 distinct (ids, logits) per prompt in all four groups, at 6 tier sizes per group (IQ2_XS
    5,019-5,596, MTP 4,362-4,944, Q8_0 1,173-1,334, Q8_0 MTP 912-1,156).
  - The hog's "held" snapshot is now taken after its allocation (e.g. 1.09 -> 1.61 GB at 300 MB), so rv5's
    stale-line minor did not recur.
  - One cap flag: in g6acc-q8-off-c5 (600 MB hog) the device peak reached 14.561 GB against the 14.20 cap. Other
    processes grew after the tier was placed (others at tier 2.025 GB). The engine's own peak, 12.108 GB, stayed
    inside its share (12.175).

## Secondary, non-gating

Splits (n = 1, pinned at the gate's median Strata copy: IQ2_XS 9.87, Q8_0 8.81):

| split | IQ2_XS S1 / S2 / P512, P512 prompt s | Q8_0 P1 / S1 / S2 / P512, P1 prompt s |
|---|---|---|
| gpu (gate medians) | 21.54 / 15.86 / 16.11, 3.15 | 4.83 / 4.72 / 3.32 / 3.80, 7.18 |
| hybrid | 21.90 / 14.84 / 18.83, 3.07 | 4.52 / 3.66 / 3.59 / 3.64, 7.07 |
| cpu | 22.24 / 15.63 / 16.95, 3.13 | 4.08 / 3.96 / 3.42 / 3.46, 6.89 |

Best inside the 16 GiB cap (2 cycles each):
- **Strata (a) with `--prefill 512`:** S1 16.18 / 23.72, S2 10.09 / 9.71, P512 16.07 / 18.87, P512 prompt 172.2 /
  170.4 tok/s.
- **Ours, MTP depth 3 + `Q4X_HC_Q8=1`:** S1 23.27 / 23.28, S2 18.79 / 18.78, P512 19.59 / 19.55; acceptance
  0.70 / 0.95 / 0.99; real text. In gate 3 this mode read 62-75 tok/s while it looped.

## Budgets

- **Ours (gate):** `Q4X_VRAM_GB=9.95` (tier <= 9.27 GiB), `Q4X_DEVICE_MAX_GB` 14.34 (IQ2_XS) / 14.20 (Q8_0), pinned
  RAM per the equal-RAM rule (9.939 / 8.878 GiB), Strata's expert profile, `Q4X_PROFILE_OUT=none`, STAGE_MEM=16G,
  normal I/O priority.
  - Tiers: ob 5,877-5,880 slots, oa / op 5,219-5,224, oc 1,409-1,411, oh 6,438. All are larger than in gate 3 (5,745
    / 5,087 / 1,373), because the desktop held 0.19 GB less.
  - Device peaks: ob 14.312, oa 14.309, op 14.322, oc 14.135 GB.
- **Strata:** `--vram-reserve-mib 3072 --resident-budget-gib 10`.
- **Lab:** each lane's own budgets (the same as the gate's).
- **Correctness runs:** ionice idle; accept at `Q4X_RAM_GB=5`; KL, mtpdiv and det at the gate budgets.

## Deviations

1. Every cycle is flagged for the SSD rate (the drive state above). No extra cycle was run, because an extra cycle
   would run on the same drive.
2. Bonsai guard: x6's `ab.sh` probed 127.0.0.1:18120/health. That port is bonsai27b.socket, so the probe starts the
   server, and while it loads the probe times out with 000, which reads as "asleep". The probe now reads the units'
   state. `gate.sh` also waits for both units to be inactive and records their state in each session (`"bonsai"`).
   Dropped sessions: none.
3. Lane scripts adapted for running here: x6's `abscore.py` reads bench JSONs with replacement (d9228f3 writes raw
   gen_text bytes, fixed by y6's 8035a70), and its new/base rows carry the arm names (the MTP pair's row had
   overwritten the plain pair's). y6's `gate.sh`, `hc.sh` and `kl-hc.sh` take their output directory from the
   environment.
4. 0fb32c5 changes a test (two races). No engine code changed in this lane.
5. `compare.py` compares gate 3 and gate 4 (Q11 / Q12 are in gate 3's compare.md). It adds the labelled oh row and a
   ratio-delta column.

## Files

- Harness and scoring:
  - `run-all.sh` (correctness runbook), `timed.sh` (CLEAN_BOX wait, 22 h deadline), `lab.sh`, `gate.sh`,
    `gate-cycles.sh`, `post.sh`, `kl.sh`, `accept.sh`, `mutant.sh`, `serve-e2e.sh`, `fnvcmp.py`, `memwait.sh`;
  - `finish.sh` (scoring), `score.py`, `build_extra.py`, `compare.py`.
- Results:
  - `gate.json` (`qwen4exp_bench.py --gate dumps/g6/sessions.jsonl --strata-prefix g6 --extra extra.json`),
    `gate-summary.txt`, `gate2.json`, `equal-ram.json`;
  - `lab.json`, `lab-x6.json` / `.out`, `lab-y6.json` / `.out`, `lanes-acceptance.json`, `extra.json`;
  - `compare.md` / `.json`, `kl-q8.*`, `kl-iq2.*`, `score.out`.
- Raw data (not in the repo): `qwen38-engine/dumps/g6/`. It holds the bench JSONs and logs, `sessions*.jsonl`,
  `copy/`, `lab/x6`, `lab/y6`, `acc/`, `accept.out`, `mutant.out`, `ctest*.out`, `store/`, `serve-v1/`,
  `serve-mut1/`, `hc/`, `kl/` (sha lists), `drive.out`, `DISTURBANCES.txt` and the det-*.json files. det's
  sessions are in `dumps/det/g6-sessions.jsonl` and `dumps/det/sessions/g6acc-*`; Strata's runs are
  `strata-data/runs/{g6,x6ab,y6}-*`.
