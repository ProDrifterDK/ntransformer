# Q7d: batched verify windows (MTP that pays), Box A2, 2026-11-24

Lane q7d of Phase 3B wave 3. Before Q7d, the rows of a verify window ran token-major (Q7b): each row
was a decode step, so a window of T rows cost about T steps, and MTP decoded slower than plain decode
(q7c, old box). Q7d runs the T rows of a window through each layer together (`Engine::window`,
`Q4X_VERIFY_BATCH=1`, the default; `docs/QWEN4EXP.md`, "Verify windows and commit"). Every kernel computes
each row with its single-row arithmetic, so MTP output stays bitwise equal to plain greedy output.

Box A2: Ryzen 9 9950X, RX 9070 XT on PCIe 5.0 x16, models on the PC801. The desktop holds 1.22 GB of
VRAM (sysfs, before each run). Other lanes and users ran jobs during these measurements (load average
8-16). Every GPU run went through the shared GPU lock, so no GPU run of ours overlapped another. One
v2 MTP process overlapped a compile of mine; that is flagged below.

## Exactness (`e2e.sh`)

S1, 32 generated tokens, the logits of every committed position, sha256 (first 16 hex digits).
Correctness budgets: `Q4X_VRAM_GB=8 Q4X_RAM_GB=5 Q4X_MISS_SPLIT=gpu Q4X_PROFILE=none`, ionice idle.

| run | v2 | v3 (final) | batched windows | expected |
|---|---|---|---|---|
| IQ2_XS default, plain (batched prompt) | `41473df51153cd29` | `41473df51153cd29` | - | m0's merge check |
| IQ2_XS default, MTP depth 3 | `41473df51153cd29` | `41473df51153cd29` | 9 of 15 rounds | = plain |
| IQ2_XS default, MTP, `Q4X_MTP_TEST=wrong` (14 forced-wrong drafts) | `41473df51153cd29` | `41473df51153cd29` | 14 of 25 | = plain |
| IQ2_XS default, MTP, `Q4X_VERIFY_BATCH=0` (token-major, Q7c path) | `41473df51153cd29` | | 0 | = plain |
| IQ2_XS `Q4X_PREFILL=0`, plain / MTP | `53cb28b3d00dbe34` / `53cb28b3d00dbe34` | MTP `53cb28b3d00dbe34` | 8 | q7c |
| IQ2_XS `Q4X_ACT_Q8=1`, plain / MTP | `6016aeec93501ea8` / `6016aeec93501ea8` | | 0 (parity: token-major) | recorded |
| Q8_0 `Q4X_ACT_Q8=1`, plain / MTP | `12429824f2e34af5` / `12429824f2e34af5` | | 0 (K4/K5 experts: token-major) | recorded |

In the default mode, MTP with batched windows has no first divergence from plain greedy on S1. The logits
are byte-identical, so there is no margin to report. This holds for the gpu split (the planner's pick on
this box). Hybrid and cpu splits keep the token-major rows (see QWEN4EXP.md).

Mutation checks. One scratch build carried env-gated mutants marked `// MUTANT`. They were removed
afterwards (`grep MUTANT` = 0), and the clean rebuild is byte-identical to the measured v2 binary.

| mutant | caught by | result |
|---|---|---|
| `launch_dense_gemv_cols` ignores the output stride (ldy = rows) | `test_q4x_dense` | FAIL 10 of 76 checks (strided cases); the same binary without the env var passes 76/76 |
| the same mutant | E2E MTP-wrong | `d91ca7e08377494b` != `41473df51153cd29` |
| union groups feed every token the first token's activation column | E2E MTP-wrong | `9fbbe8f241fc5942` != `41473df51153cd29` |

## Decode tok/s, interleaved A/B (`bench1.sh`, `bench2.sh`, `ab_summary.py`)

Settings: IQ2_XS at Strata's budgets. `Q4X_VRAM_GB=9.95` (VRAM tier at most 9.27 GiB), pinned RAM
`Q4X_RAM_GB=10`, STAGE_MEM=16G, Strata's expert profile, gpu split (the planner's pick), normal I/O
priority, ctx 4096, 128 tokens. Each process ran one warm-up pass, then 2 measured passes over S1, S2 and
P512. Arms alternate, and the order flips each cycle. MTP is forced with `Q4X_MTP_DEPTH=3` and min-p 0.5,
Strata's `--spec 4 --spec-min-p 0.5`, because the planner keeps MTP off in R2. Its 0.90 GB head comes out
of the VRAM tier. The device cap is `Q4X_DEVICE_MAX_GB`. At 14.45 the sysfs total including the desktop
peaked at 14.53 GB (plain) and 14.56 GB (MTP), over the 14.5 GB limit, so the later runs use 14.38, then
14.34.

The prompt's CPU share (`Q4X_PREFILL_CPU_SHARE=1`, the default) follows VRAM residency, so passes
generate different texts (m0's finding). The arms then compare different texts: on P512, plain drew
cheaper texts more often. The same-text runs set the share to 0, which gives identical texts in both
arms and every pass, a like-for-like comparison.

### Final (v3, commit `2d9decd`), device cap 14.34

Peaks: 14.42-14.49 GB sysfs including the desktop. VRAM tier 4,719-4,734 slots with MTP, 5,349-5,364
plain. Pinned memory 10.12 GiB: the 10 GiB arena plus staging. Each row is the median of 3 cycles x 2
passes.

| prompt | plain | MTP (batched) | MTP / plain | Strata (a), this box | MTP / Strata | MTP acceptance |
|---|---|---|---|---|---|---|
| default prompt CPU share (`ab2-v3`) | | | | | | |
| S1 | 25.21 | **32.95** | 1.31 | 21.52 | 1.53 | 0.934 |
| S2 | 18.40 | **24.44** | 1.33 | 12.28 | 1.99 | 0.958 |
| P512 | 17.84 | **22.19** | 1.24 | 16.29 | 1.36 | 0.905 |
| same text, `Q4X_PREFILL_CPU_SHARE=0` (`ab3-v3`; passes within 1 %) | | | | | | |
| S1 | 24.49 | **33.25** | 1.36 | | | 0.956 |
| S2 | 17.88 | **24.24** | 1.36 | | | 0.929 |
| P512 | 17.00 | **21.50** | 1.26 | | | 0.957 |

#### With total pinned memory at or below 10 GiB (`Q4X_RAM_GB=9.87`)

The runs above pin 10.12 GiB: the 10 GiB arena, Strata's `--resident-budget-gib 10`, plus staging. This
run brings the total to 9.99 GiB, with the desktop at 2.0 GB of VRAM (it had grown from 1.22 GB).

| prompt | plain | MTP | MTP / plain | vs Strata (a) |
|---|---|---|---|---|
| S1 | 23.29 | **28.24** | 1.21 | 1.31 |
| S2 | 17.58 | **23.14** | 1.32 | 1.88 |
| P512 | 17.13 | **21.65** | 1.26 | 1.33 |

These are the medians of 3 cycles x 2 passes (`pinned10-v3-summary.json`). The cycles are `ab4-v3-c2`,
`ab5-v3-c1` and `ab5-v3-c2`. `ab4-v3-c1` is excluded: before it the desktop services held 7.0-7.5 GB of
VRAM (sysfs), and the tier came out at 730 / 1,515 slots.

One MTP process (`ab5-v3-c1`) peaked at 14.534 GB in sysfs: the desktop's share moved during the run.
Every other process peaked at or below 14.47 GB.

Where the time goes, per committed token, in `ab2-v3`:

- Work part (step time minus SSD wait): MTP 15.4 / 14.4 / 18.0 ms, plain 25.7 / 27.7 / 30.2 ms. It
  drops 40-48 %.
- SSD wait is about the same per committed token (MTP 14.3 / 24.9 / 24.2 ms, plain 13.3 / 25.4 /
  25.1 ms). The MTP arm has about 630 fewer VRAM slots (the head) and reads 8-21 % more file MB per
  token.

A window of about 3.6 rows (S2) costs about 2 decode steps of work, not T of them.

A rocprofv3 trace (S2 + 64 tokens at the correctness budget, v2) shows 980 kernels and 14.8 ms of GPU
busy per committed token, against 1,810 kernels and 19.1 ms for plain.

### Strata (a) on Box A2 (`strata_summary.py`)

Strata (a) is `run_qwen.sh mtp 6 128 1 prompts.json`, unchanged from RESULTS.md (`--spec 4 --spec-min-p
0.5 --mtp`, reserve 3072 MiB, resident budget 10 GiB). Three sessions bracket ours: before v1, after v2,
after v3. Each had 6 measured reps.

| session | S1 | S2 | P512 | acceptance S1/S2/P512 | sysfs peak |
|---|---|---|---|---|---|
| c1 (16:13) | 21.23 | 12.13 | 16.14 | 0.827 / 0.923 / 0.880 | 14.97 GB |
| c2 (16:50) | 20.91 | 13.74 | 15.98 | 0.867 / 0.907 / 0.714 | 14.98 GB |
| c3 (17:39) | 22.84 | 12.04 | 17.12 | 0.778 / 0.908 / 0.793 | 15.27 GB |
| all 18 reps, median | **21.52** | **12.28** | **16.29** | 0.832 / 0.908 / 0.867 | |

On the old box, RESULTS.md recorded 20.29 / 10.66 / 16.06. Strata's own config peaks above 14.5 GB in
sysfs. Ours was held at or below 14.5 GB.

### Earlier versions (same protocol, history)

| run | cap | S1 plain / MTP | S2 plain / MTP | P512 plain / MTP | note |
|---|---|---|---|---|---|
| v1 `ab-v1` (2 cycles) | 14.45 | 24.30 / 32.54 | 17.71 / 24.23 | 22.14 / 22.74 | the P512 arms drew different texts (see above); peak 14.53 / 14.56 GB |
| v2 `ab-v2` (3 cycles) | 14.45 | 22.17 / 33.53 | 17.82 / 24.79 | 21.59 / 22.91 | the c1 MTP process overlapped a compile (passes of 3.4 / 6.2 tok/s, kept in the medians) |
| v2 `ab2-v2` (2 cycles) | 14.38 | 22.43 / 29.61 | 17.25 / 23.96 | 17.93 / 22.16 | MTP peak 14.501-14.504 GB |
| v2 `ab3-v2` same text (2 cycles) | 14.38 | 25.18 / 33.09 | 18.30 / 24.16 | 17.41 / 21.57 | |

v1 was the first batched window. v2 runs a round without drafts as a plain `step()`. v3 runs the F32
GEMVs over T columns and K6 + K8 as one launch.

## Reproduce

- `e2e.sh <binary> <tag> [runs]`: exactness.
- `bench1.sh` / `bench2.sh <name> <binary> prompts.json 128 PLAIN|MTP|MTPTM [VAR=value]`, with
  `DEVMAX=14.34`: one bench process.
- `ab_summary.py '<glob>' [--json out]`: A/B medians.
- `strata_summary.py <jsonl>...`: Strata's rates.
- `logits.sha256`: every E2E logits file, including the mutants.
