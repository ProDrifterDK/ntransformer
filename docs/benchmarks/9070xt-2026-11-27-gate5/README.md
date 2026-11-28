# g7: gate 5, gate 4's missed rows re-measured on the rewritten model files, Box A2, 2026-11-28

Lane g7 (Phase 3B wave 3, gate 5). Tree `feature/qwen4exp` at d46fb77, no engine or harness change. Binary: the gated
one, sha256 `2e21ae50c1e9497384a9e715aaf7561662b10e08a1814a2bc7de35847309099f`. The deployed
`~/.local/lib/ntransformer/ntransformer`, `dumps/g6/ntransformer-g6` and `build-hip/ntransformer` all have that sha.
`hip-build.sh` and `cuda-build.sh` both returned rc 0 with "ninja: no work to do". The timed copy is
`dumps/g7/ntransformer-g7`, and timed.sh checks its sha before running.

Why: gate 4 ran while the PC801 read random 520 KiB blocks at 2.20-2.26 GB/s. On 11-27 main rewrote the IQ2_XS and Q8_0
shards in place (same bytes, sha256-checked: `dumps/rewrite-1127-0853.log`). g7 re-measures only the rows gate 4 missed:
- IQ2_XS P512 prefill vs Strata (b) and (a);
- IQ2_XS decode without MTP on S1, S2 and P512, plus its geomean;
- Q8_0 decode at equal RAM, all four rows plus their minimum.

## Window and box

- CLEAN_BOX appeared at 2026-11-28 01:37:45.
- `drive-probe.sh gate5-start` ran at 01:38:17. Cycles 0-6 ran from 01:39:12 to 03:26:27: 42 sessions, all rc 0, no
  duplicates. `drive-probe.sh gate5-end` ran at 03:26:27.
- No cycle was flagged by `qwen4exp_bench.py --gate`, which uses gate 4's rule. The extra-cycle rule therefore added no
  cycle.
- bonsai27b was inactive before and after all 42 sessions, so none was excluded.
- Before every session the desktop held 0.821-0.825 GB of VRAM (gate 4: 0.687-0.699), and MemAvailable was 18.9-20.3
  GiB. The PC801 peaked at 54.85 C.
- Equal RAM held in all 18 measured sessions of ours (`equal-ram.json`):
  - Strata (b) and (a) built a 10.00 GiB copy in every cycle, so ours ran at Q4X_RAM_GB 9.87 (9.939 GiB pinned).
  - Strata (c) built 8.93-8.94 GiB, so ours ran at 8.80-8.81 (8.878 GiB pinned).
- Tiers were smaller than in gate 4 because the desktop held 0.13 GB more: ob 5,789 slots (gate 4: 5,880), oa 5,132
  (5,223), oc 1,385 (1,411). Device peaks: ob 14.313, oa 14.309, oc 14.137 GB.

## Drive state (x6's `drive.sh`, random O_DIRECT reads in IQ2_XS shard 1, GB/s)

| probe | 520 KiB at 8 / 16 / 32 / 64 / 128 threads | 2068 KiB, 16 threads |
|---|---|---|
| gate 3 (11-25 night) | no probe in the window (x6, 11-26 daytime, loaded box: 2.89 / 3.11 / 2.99 / 2.85 / 3.47) | - |
| gate 4, 11-27 05:39 (`dumps/g6/drive.out`) | 2.20 / 3.23 / 2.26 / 2.24 / 2.24 | 3.72 |
| 11-27 08:32, after moving files (`drive-after-move-1127-0832.out`) | 2.21 / 2.38 / 2.27 / 2.24 / 2.23 | 3.73 |
| 11-27 08:50, shard 1 rewritten (`drive-after-rewrite-1127-0848.out`) | 3.14 / 3.36 / 4.38 / 3.18 / 3.01 | 5.83 |
| 11-27 15:00, aged 6 h (`drive-aged-1500-1127-1500.out`) | 3.27 / 3.43 / 3.30 / 3.67 / 3.07 | 5.92 |
| 11-27 23:40, aged 15 h (`drive-aged-2340-1127-2340.out`) | 3.25 / 3.44 / 4.02 / 3.66 / 3.08 | 5.91 |
| **gate5-start, 11-28 01:38** (`drive-gate5-start-1128-0138.out`) | 3.26 / 3.44 / 3.31 / 3.11 / 3.07 | 5.93 |
| **gate5-end, 11-28 03:26** (`drive-gate5-end-1128-0326.out`) | 3.26 / 3.43 / 3.30 / 3.10 / 3.07 | 5.90 |

The aged probes (15:00 and 23:40) read as fast as the probe right after the rewrite. So the rewrite's speed-up held
for 17-19 h, through the whole gate window.

In-run read rates (medians; ours = SSD rate while waiting, Strata = OS reads over the request's wall time):

| | gate 3 | gate 4 | gate 5 |
|---|---|---|---|
| ob S1 / S2 / P512 | 1.90 / 1.99 / 1.97 | 1.50 / 1.57 / 1.54 | 2.12 / 2.23 / 2.19 |
| oc S1 / S2 / P512 | 4.30 / 4.49 / 4.42 | 4.23 / 4.43 / 4.36 | 4.80 / 5.06 / 4.94 |
| sb S1 / S2 / P512 | 1.10 / 1.37 / 1.53 | 0.99 / 1.20 / 1.31 | 1.11 / 1.51 / 1.59 |
| sa P512 | 1.73 | 1.47 | 1.81 |
| sc S1 / S2 / P512 | 3.24 / 3.31 / 3.46 | 3.19 / 3.24 / 3.39 | 3.55 / 3.62 / 3.80 |
| flagged cycles | 0 of 6 | 6 of 6 | 0 of 6 |

## Rows (medians [min-max], n = 6, cycles 1-6; `compare.md`, `compare.json`, `gate.json`)

| row | gate 5 ours | gate 5 Strata | gate 3 ratio | gate 4 ratio | **gate 5 ratio** | Gate 1 |
|---|---|---|---|---|---|---|
| IQ2_XS P512 prefill tok/s vs (b) | 215.76 [214.59-217.97] | 225.85 [212.81-227.86] | 0.944 | 0.981 | **0.955** | **MISS** (>= 1.0) |
| IQ2_XS P512 prefill tok/s vs (a) | 203.30 [200.63-204.64] (oa) | 238.60 [220.70-239.76] | 0.837 | 0.869 | **0.852** | **MISS** |
| decode IQ2_XS no MTP S1 vs (b) | 24.94 [24.89-25.83] | 25.33 [25.25-25.76] | 0.963 | 1.158 | **0.985** | **MISS** |
| decode IQ2_XS no MTP S2 vs (b) | 19.21 [19.15-19.73] | 14.23 [14.15-16.10] | 1.195 | 1.327 | **1.350** | pass |
| decode IQ2_XS no MTP P512 vs (b) | 19.34 [19.32-19.92] | 22.13 [18.73-22.30] | 1.006 | 1.024 | **0.874** | **MISS** |
| decode Q8_0 P1chat76 vs (c) | 5.27 [5.00-5.29] | 3.60 [3.53-3.62] | 1.484 | 1.494 | **1.465** | pass (>= 1.2) |
| decode Q8_0 S1 vs (c) | 5.04 [4.99-5.07] | 3.13 [2.90-3.29] | 1.616 | 1.672 | **1.609** | pass |
| decode Q8_0 S2 vs (c) | 3.68 [3.62-3.71] | 2.76 [2.69-2.79] | 1.346 | 1.343 | **1.335** | pass |
| decode Q8_0 P512 vs (c) | 4.17 [4.11-4.20] | 2.88 [2.77-3.15] | 1.480 | 1.459 | **1.451** | pass |

Gate 2:
- No-MTP geomean: **1.051 MISS** (>= 1.3). Gate 3 had 1.050, gate 4 1.163.
- Q8_0 decode minimum: **1.335 MISS** (>= 1.5, on S2). Gate 3 had 1.346, gate 4 1.343.
- P512 prefill: **0.955 / 0.852 MISS** (>= 1.3).

Facts per row (gate 4 -> gate 5):
- **P512 prefill (b).** Ours 162.51 -> 215.76 tok/s (+33 %), Strata (b) 165.63 -> 225.85 (+36 %). Both gained about
  the same from the faster drive, and the ratio stayed below 1.0.
- **P512 prefill (a).** Ours (oa) 149.03 -> 203.30 (+36 %), Strata (a) 171.54 -> 238.60 (+39 %).
- **No-MTP S1.** Ours 21.54 -> 24.94 (+16 %): SSD wait 22.3 -> 16.1 ms/token, work 23.77 -> 23.62 ms, file 33.4 ->
  34.2 MB/token. Strata (b) 18.60 [14.38-21.46] -> 25.33 [25.25-25.76] (+36 %), reading 41.6 MB/token. Gate 4's 1.158
  rested on Strata's slow S1 sessions. On the fast drive the row is 0.985, close to gate 3's 0.963.
- **No-MTP S2.** Ours +21 %, Strata (b) +19 %. It passes at 1.350.
- **No-MTP P512.** Ours 16.11 -> 19.34 (+20 %): wait 35.9 -> 25.5 ms/token, work 25.7 ms, 56.0 MB/token. Strata (b)
  15.73 -> 22.13 (+41 %): its file MB/token fell from 62.0 to 51.8, and its VRAM hit rose from 0.695 to 0.738. One
  Strata session read 18.73, the other five 22.1-22.3. The row moved from 1.024 to 0.874.
- **Q8_0 decode.** Ours rose 7-10 % per row (SSD rate 4.2-4.4 -> 4.8-5.1 GB/s), and Strata (c) rose 10-11 %. Every row
  stays >= 1.2x. The minimum (S2, 1.335) stays below Gate 2.

## By-products of the same sessions (not among the re-measured rows; reported, not re-gated)

- oa (MTP depth 3) vs Strata (a) decode. oa ran for the P512 prefill (a) row. S1 / S2 / P512 = 32.76 / 25.60 / 25.61
  against 34.60 [25.80-35.48] / 11.52 / 21.25, ratios **0.947** / 2.222 / 1.205, geomean 1.364. Gate 4's depth-3 row
  was 1.173 / 2.153 / 1.350. On the fast drive the S1 depth-3 row is below 1.0x. The planner row (op) was not run
  (`gate.json` has no `decode_iq2xs_mtp_planner`).
- Q8_0 P1 prefill time ratio 0.684 (ours 6.00 s, Strata 8.78 s; gate 4 0.756).
- Determinism: ob, oa and oc each gave 1 distinct ids / logits per prompt in 6 of 6 sessions.
- MTP default mode: oa = ob ids on all 18 measured requests (first divergence -1).

## Correctness (before the window; `corr.sh`, `dumps/g7/corr.out`)

- `ctest -R "test_q4x|test_moe|test_quant"` on HIP: 20/20 pass (`dumps/g7/ctest.out`).
- Exact-mode logits on the rewritten files use g6 accept.sh's A1 configuration: S1, 32 tokens, Q4X_ACT_Q8=1,
  Q4X_MISS_SPLIT=gpu, sha256 over every position. Both match their recorded values:
  - Q8_0 `12429824f2e34af5`: pass;
  - IQ2_XS `6016aeec93501ea8`: pass.

## Harness (g6's, unchanged in protocol)

- `gate.sh`: g6's gate.sh with only the names and paths changed (g7-*, dumps/g7, ntransformer-g7). It keeps the
  equal-RAM pin per session, runs Strata first in each pair, uses the Bonsai guard by unit state, memwait, and
  re-checks CLEAN_BOX before each session.
- `gate-cycles.sh`: g6's order with op and oh removed. Even cycles run `sb ob | sa oa | sc oc`, odd cycles `sc oc | sa oa
  | sb ob`.
- `timed.sh`:
  - waits for CLEAN_BOX, with a 20 h deadline;
  - runs the start probe, then cycles 0-6;
  - scores the cycles with `qwen4exp_bench.py --gate` and runs one extra cycle per flagged measured cycle (none was
    needed);
  - runs the end probe, then `finish.sh`.
- `finish.sh`: g6's score.py (`G6_DIR=dumps/g7`) for equal-ram.json and gate2.json, then `build_extra.py` for
  extra.json (probes, model file stat, correctness, window), `qwen4exp_bench.py --gate` for gate.json, and
  `compare.py` (gate 3 / gate 4 / gate 5 rows and drive state) for compare.md / compare.json.
- `memwait.sh`: g6's.
- Budgets (gate 4's):
  - ours: Q4X_VRAM_GB=9.95 (tier <= 9.27 GiB), Q4X_DEVICE_MAX_GB 14.34 (IQ2_XS) / 14.20 (Q8_0), pinned RAM by the
    equal-RAM rule, Strata's expert profile, Q4X_PROFILE_OUT=none, STAGE_MEM=16G, normal I/O priority;
  - Strata: `--vram-reserve-mib 3072 --resident-budget-gib 10`.
- Raw data (not in the repo): `qwen38-engine/dumps/g7/` (bench JSONs, logs, sessions.jsonl, copy/, gate.out,
  timed.out, corr.out, ctest.out) and `strata-data/runs/g7-*`.

## Deviations

1. Only the missed rows' arms ran (sb ob sa oa sc oc). op (the planner's MTP row) and oh (HC_Q8, not gated) did not.
2. The desktop held 0.82 GB of VRAM against 0.69 GB in gate 4, so our tiers were 1.5-1.8 % smaller (the slots above).
3. `compare.py` is new: gate 4's compare.py cut to these rows, plus Gate 2 per group and each gate's drive state.
