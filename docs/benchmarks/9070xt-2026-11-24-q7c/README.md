# Q7c: MTP head loader and draft loop on the RX 9070 XT (2026-11-24)

Head: Strata's `mtp-q2_0.gguf` (sha256 `a22206a4…`, docs/QWEN4EXP_MTP.md). The file is IQ2_XS
(ISTA GSQ-RCO); Q8_0 is used only for the exactness check. Commit `322340e`. All runs use
greedy decoding, depth 3 (`Q4X_MTP_DEPTH=3`, Strata's `--spec 4`) and min-p 0.5. The planner turns
MTP off in R2 (the regime on this box at 10 GiB of pinned RAM), so the depth is forced in every run.

## Exactness (e2e.sh; S1, 32 tokens, logits of every committed position)

Correctness configuration: `Q4X_VRAM_GB=8 Q4X_RAM_GB=5 Q4X_MISS_SPLIT=gpu`, run at ionice idle.

| run | sha256 (16) | note |
|---|---|---|
| IQ2_XS `Q4X_ACT_Q8=1`, plain / MTP / MTP + forced-wrong | 6016aeec93501ea8 (all three) | 9/12 drafts accepted; with 8 forced-wrong drafts |
| IQ2_XS default, plain / MTP / MTP again / MTP + forced-wrong | 53cb28b3d00dbe34 (all four) | 10/12 drafts accepted; with 10 forced-wrong drafts |
| Q8_0 `Q4X_ACT_Q8=1`, plain / MTP | 12429824f2e34af5 (both) | 17/25 drafts accepted |
| mutant: the verify loop accepts every draft, forced-wrong run | dab1d73c62e8d192 | caught: the ids diverge at index 1 |

At Strata's budgets (below), the generated ids of S1, S2 and P512 (128 tokens) are identical with and
without MTP in both cycles (`gen_hash` d23be64e…, c2c860b0…, 29855e7f…).

## Acceptance (acc_compare.py)

The 128-token texts differ between the two engines. Strata's own output also changes from run to run
(6 distinct outputs for S1 in 6 runs). Its acceptance per run ranges over 0.74-0.91 on S1 and
0.63-0.88 on P512. For a like-for-like comparison, `Q4X_MTP_REF` teacher-forces our drafter on the exact
ids Strata produced in each of its runs:

| prompt | ours on Strata's texts (median of reps 1-6) | Strata | diff | ours, free-running on our own greedy text |
|---|---|---|---|---|
| S1 | 0.853 | 0.805 | +0.048 | 0.875 (+0.070) |
| S2 | 0.958 | 0.921 | +0.037 | 0.958 (+0.037) |
| P512 | 0.671 | 0.656 | +0.015 | 0.697 (+0.041) |

On identical text the offered counts track Strata's (for example P512 rep 1: 95 offered vs 95).
Before the window rule was aligned with Strata's `choose_window` (offer a draft only while
p >= min-p), the first version also offered the weak draft and scored S1/S2/P512 0.819/0.929/0.581
on the same texts. Our drafter is BF16 with the full head; Strata uses Q8_0 projections and a
vocabulary subset. That plausibly explains why ours runs slightly higher.

## Decode tok/s: interleaved A/B, 2 cycles (bench1.sh, queue-final.sh)

Budgets: `Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.45 Q4X_RAM_GB=10`, gpu split, Strata's expert
profile, 16 GiB cgroup, normal I/O priority, warm-up pass plus 1 measured pass, load average 6.7-8.3
(other lanes running). MTP reserves 0.90 GB: VRAM tier 5,143 slots vs 5,784 (8.12 vs 9.02 GB planned).
Device peak 14.51 GB with MTP vs 14.49 without (sysfs, includes the desktop).

| prompt | plain (no MTP) | MTP | Strata (a) MTP | Strata (b) no MTP |
|---|---|---|---|---|
| S1 | 24.65 | 20.29 | 20.3 | 20.0 |
| S2 | 15.35 | 15.77 | 10.7 | 10.2 |
| P512 | 33.31 | 19.40 | 16.1 | 13.9 |

MTP work part: 34-39 ms/token, vs 23-42 ms/token plain. MTP loses on S1 and P512 because Q7b's verify
rows are token-major: a window of T rows costs about T decode steps, with no multi-column GEMVs and
no MoE union. The rows per committed token were 137/127, 131/127 and 160/127 (S1, S2, P512). In addition,
the draft chain costs 2.0-2.4 ms per committed token (5.5-6.1 ms per chain, one host sync per draft step). These speed
numbers come from a loaded box and are an A/B only; the authoritative gates are Q11's.

Later (wp3, 2026-11-25): Q7d batched the verify rows. On Box A2, Q11 measured forced depth 3 above plain
on IQ2_XS (1.30x / 1.39x / 1.24x) and still below it on Q8_0. The planner keeps MTP off in R2 either way.
The acceptance comparator is now main's ruling: teacher-forced on Strata's ids is gated, and free-running
is reported with its n = 6 spread. Both are in `docs/QWEN4EXP_MTP.md` section 7.
