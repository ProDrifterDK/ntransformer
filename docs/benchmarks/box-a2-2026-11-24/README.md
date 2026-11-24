# Box A2 (2026-11-24): wave-3 merge check and rebaseline

Lane m0 of Phase 3B wave 3. On 2026-11-24 the box got new hardware under the same name:

- CPU: Ryzen 9 9950X (Zen 5, 16C/32T; CCD0 = CPUs 0-7 and 16-23, CCD1 = CPUs 8-15 and 24-31; AVX-512).
- Board and link: ASUS ProArt X870E, with the RX 9070 XT on PCIe 5.0 x16 (was 4.0 x8).
- RAM: unchanged, 2 x 16 GB DDR5-4800 (30.5 GiB visible).
- Models: on an SK hynix PC801 512 GB (`nvme2n1`, PCIe 4.0 x4, ext4).

Box A (Ryzen 5 8600G, PCIe 4.0 x8, models on the Kingston NV3) numbers are history. Compare them only
with each other.

Conditions for every number here: the desktop holds 1.17-1.19 GB of VRAM (sysfs, before each run), and
other users' jobs run on the box (postgres, a node build, firefox), with load average 6-22. All runs go
through the GPU lock, so no other GPU or SSD job of ours overlaps them. Timed runs use normal I/O
priority. Treat these as orientation numbers, not gates.

## 1. Merge (feature/qwen4exp)

| commit | what |
|---|---|
| `22fcc77` | Merge `feature/q4x-p3w2-fp` (Q8a `20ffac4 a2b10b8 8eeea1e 457eb24 0fbaec8 e448a4c`, Q8b `d8fa87a 36e52a5 5ca3fdc`, P3 `aec13e3 7672535`, Q8c `363f3a9 20ac893`) |
| `6a2364a` | Merge `feature/q4x-p3w2-q5` (Q5 `9845ed9 b95e7cc`: parity artifact and KL tool; no engine source) |

There were three textual conflicts, and both sides were kept in each:

- `q4x_forward.cpp` includes: Q10's `q4x_prefetch.h` and Q8a's `q4x_prefill.h`.
- `q4x_forward.cpp` `Impl` members: the engine chain's profile prior, swap timer, Q7b verify window and
  Q7c MTP block, plus Q8a's prefill state.
- `q4x_moe.h`: `launch_router_topk` keeps wp2's optional mailbox, and Q8a's `launch_router_topk_rows`
  stays.

The two chains also needed four semantic fixes to work together:

1. Name clash. Q10's `NextLayerPrefetch` is also a member called `pf`, so the prefill state is now
   `pfill`, and `q4x_prefill.h` follows.
2. `k_router_topk` gained wp2's mailbox argument. The rows launch now passes an empty `RouterMailbox{}`.
3. MTP catch-up in the batched prefill (`q4x_prefill.h`). Before this fix, the first `mtp_draft()`
   after a batched prompt threw `block not caught up`. That happens in the CLI or bench default whenever
   `Q4X_MTP_HEAD` is set.
   - Cell c pairs position c's final residual (`P.X` row c) with token c + 1, the same pairing step()
     uses per token.
   - The chunk catches up cells p0 - 1 .. p0 + T - 2. Its last row becomes `mtp_rows[0]`.
   - Embedding slots wrap every `kMtpEmbSlots`, so the stream syncs then.
4. `prefill_chunk` refuses to run while a verify window is open.

### What the merged tree was checked against

Binary `ntransformer-v1` = `build-hip/ntransformer` at `22fcc77`, sha256 `874967170bd2f7fd`. The rebuild
after the mutant is byte-identical to it. Script: `merge-check.sh`. Shas are in `logits.sha256`, and
the logs are in `raw/merge/`.

Correctness budgets were those of q7c, p3 and q8c: `Q4X_VRAM_GB=8 Q4X_RAM_GB=5 Q4X_MISS_SPLIT=gpu
Q4X_DEVICE_MAX_GB=14.45 Q4X_PROFILE=none Q4X_PROFILE_OUT=none`, STAGE_MEM=16G, and ionice idle.

| check (failure mode) | run | result |
|---|---|---|
| decode arithmetic (M1) | S1 `Q4X_ACT_Q8=1`, 32 tokens | Q8_0 `12429824f2e34af5`, IQ2_XS `6016aeec93501ea8` (= recorded) |
| MTP exactness, parity mode (M2) | the same with `Q4X_MTP_HEAD` depth 3, and with `Q4X_MTP_TEST=wrong` | the same shas; acceptance Q8_0 0.680 / IQ2_XS 0.750; forced-wrong 19 / 8 drafts |
| token-path default arithmetic (M3) | IQ2_XS S1, `Q4X_PREFILL=0`: plain, MTP, MTP forced-wrong | `53cb28b3d00dbe34` (= q7c), all three |
| batched prompt plus MTP (M4) | IQ2_XS S1 default: plain, MTP, MTP forced-wrong | `41473df51153cd29`, all three; acceptance 0.842 (token path 0.833) |
| MTP catch-up from the prefill, bitwise proxy (M4) | IQ2_XS P512, `Q4X_PREFILL_EXACT=1`, chunk 512 vs chunk 1, MTP | `56917c98f901f157` both; draft stream identical (13 windows, 36 rows, 23 offered, 18 accepted) |
| the M4 check bites | mutant: catch-up row t instead of t - 1 | chunk 512 stream 16 windows, 20 offered, 15 accepted (differs); logits sha unchanged, as MTP never changes output |
| P3 C-set (M5) | IQ2_XS S3, `Q4X_PREFILL_EXACT=1`, chunk 19 / 3 / 1 | `1e8f4458e97939d5` at every chunk, 0 non-finite (= P3) |
| Q8c rope form (M6) | Q8c's forced L1 run, Q8_0, `Q4X_ACT_Q8=1`, `Q4X_FORCE=l1-oracle-cpu` | `qwen4exp_compare.py --act-q8 --rechunk --allow-missing`: 36/36 pass, QSA sets 3384/3384 (= Q8c). Prompt 2,333 tokens in 11 min |

Acceptance alone did not catch the mutant: on default-arithmetic P512 it gave 14/14 vs 16/17. The
exact-mode chunk-invariance comparison is the check that bites.

Builds and ctest:

- HIP clean build (`rm -rf build-hip`): rc 0. Warnings appear only in files nobody touched
  (`core/device.cu`, `cuda/gemm.cu`, `memory/*`, `model/{ds41,glm5}/*`, `model/transformer.cpp`). There
  are none in `src/model/qwen4exp/` or `tests/test_moe_planner.cpp`.
- CUDA compile-only build (clean `build/`): rc 0. Warnings are only in the pre-existing `ds41_gpu.cu`,
  `glm5_gpu*.cu` and `loader.cpp`.
- `ctest -R "test_q4x|test_moe|test_quant"` on HIP: 19/19 (log in the m0 attempt outputs,
  `ctest-hip.out`).

## 2. Rebaseline (`rebaseline.sh`, raw data in `raw/`)

### Host-device link and probe (`test_hwprobe --file <IQ2_XS shard> --out`, 3 probes)

| | engine cache 15:14 (`hwprobe.json`) | r1 15:30 | r2 15:30 | Box A (2026-11-23) |
|---|---|---|---|---|
| H2D pinned GB/s | 28.54 | 28.39 | 28.39 | 14.42 |
| D2H pinned GB/s | 28.05 | 28.08 | 28.08 | 14.03 |
| H2D with RAM reads running | 25.55 | 25.48 | 25.82 | 12.88 |
| SSD 1.74 MB QD 1 / 3 / 6 GB/s | 2.54 / 3.88 / 4.12 | 2.35 / 4.05 / 4.14 | 2.34 / 4.07 / 4.14 | 0.90 / 2.67 / 3.27 |
| SSD 5.22 MB QD 1 / 3 / 6 GB/s | 3.31 / 4.11 / 4.10 | 3.28 / 4.08 / 4.04 | 3.29 / 4.10 / 4.06 | 3.05 / 3.89 / 3.84 |
| CPU-lane R, Q8_0 / IQ2_S / IQ2_XXS / IQ1_M GB/s | 62.7 / 50.3 / 54.3 / 44.3 | 64.2 / 58.2 / 50.6 / 44.5 | 70.2 / 58.6 / 56.4 / 43.9 | 45.6 / 21.3 / 14.6 / 13.2 |
| workers (physical cores - 1) | 15 | 15 | 15 | 5 |

`hwprobe.json` is the engine's own cache (`~/.cache/ntransformer/hwprobe.json`), written by the first
engine run on this box. It is now the planner test's Box A2 fixture. The probe's "RAM read" reports
141-153 GB/s, above the 76.8 GB/s peak of 2 x DDR5-4800. I have not explained that number. The planner
only prints it and never uses it.

### SSD read GB/s at expert-sized O_DIRECT reads (`test_q4x_streamer --bench`, the engine's reader, 8 s each)

The reads are random expert slices of the real files on the PC801, with 2 x readers requests in flight.

| readers | 1 | 2 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|
| Q8_0 (1,744,896 B reads) GB/s | 2.94 | 3.25 | 5.28 | 5.29 | 5.28 | 5.28 | 5.28 |
| Q8_0 p50 latency ms | 1.17 | 2.13 | 2.61 | 3.93 | 5.25 | 7.88 | 10.52 |
| IQ2_XS (532,480 B reads) GB/s | 1.48 | 2.05 | 2.56 | 2.59 | 2.66 | 2.93 | 3.03 |

Q8_0 slices saturate the drive at about 5.28 GB/s from 8 requests in flight. The engine's 6 decode
readers with one request each correspond to the probe's QD 6 row, about 4.1 GB/s. IQ2_XS reads are a
third of that size and keep gaining up to 16 readers.

### CPU expert pool GB/s (`test_cpu_pool --bench`, S5's measure, HIP build = ROCm clang `-march=native`)

The benchmark uses 1 token, 10 experts per layer, about 300 MB per type set (from DRAM), and AVX2 kernels
(AVX-512 is opt-in). Threads are the caller plus workers. Workers are pinned physical-first inside the
`taskset` CPU set. Each cell is the median of 3 runs, with the 3 values in brackets.

| threads, placement | Q8_0 GB/s | IQ2_XS mix GB/s | hot dispatch + join per layer, us |
|---|---|---|---|
| 8, CCD0 only (CPUs 0-7) | 53.6 [52.4 53.6 54.3] | **41.9** [41.6 41.9 42.3] | 2.2 |
| 8, 4 + 4 across CCDs (0-3, 8-11) | 54.3 [52.6 54.3 54.3] | 37.4 [36.6 37.4 37.4] | 4.2 |
| 16, both CCDs (0-15: the engine default, 15 workers) | 51.6 [50.0 51.6 53.6] | **42.5** [42.2 42.5 43.2] | 6.9 |
| 16, CCD0 with SMT (0-7, 16-23) | 53.8 [51.0 53.8 54.7] | 45.1 [43.8 45.1 46.3] | 3.4 |

On Box A, the 8600G's HIP build measured an IQ2_XS mix of 13.7 GB/s (g++ 18.5-19.8) and Q8_0 41.7. Q8_0
stays flat at about 52-54 GB/s at every thread count and placement, which is consistent with a DRAM
limit (not profiled). The IQ2_XS mix gets no faster from 8 threads on one
CCD to 16 threads on both. Splitting 8 threads across the CCDs costs 11 %, and dispatch is 3x cheaper on
one CCD.

### Planner `--plan` at Strata's budgets (`Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.45 Q4X_RAM_GB=10`; `raw/plan-*.txt`)

| file | regime | VRAM tier | RAM arena | SSD | predicted MoE path gpu / hybrid / cpu ms/token | picked | hybrid fixed shares |
|---|---|---|---|---|---|---|---|
| Q8_0 | R2 | 7.98 GB = 1,524 experts | 10 GiB = 2,051 | 109.9 GB | 6.8 / 12.6 / 15.4 | **gpu** | 0.20 |
| IQ2_XS | R2 | 9.35 GB = 6,386 experts | 10 GiB = 7,334 | 15.9 GB | 1.9 / 3.6 / 4.2 | **gpu** | 0.25 / 0.20 / 0.25 |

The planner keeps gpu on both files. The reason is in `predict_moe_step` (`planner.cpp`): in R2 every miss
already waits for its SSD read, and in gpu mode the PCIe upload is only counted beyond that SSD time. At
28.5 GB/s against an SSD at about 4.1 GB/s, the upload is fully hidden. A miss on the CPU lane instead
adds its own time to the layer: 35 us of fixed cost plus bytes / R, at R 44-63 GB/s. So the gpu mode's
predicted MoE path is shorter than hybrid's or cpu's, even though R is now above the link rate.

The fixed hybrid share still follows Strata's rule, link / (link + 1.85 R). Both terms grew, and the
share drops from Box A's 0.15 / 0.35 / 0.50 / 0.55 to 0.20 / 0.25 / 0.20 / 0.25. MTP stays off (R2,
SSD on the decode path).

The planner fixture is updated. `tests/test_moe_planner.cpp` now reads this `hwprobe.json` as Box A2,
with these expectations:

- shares 0.20 / 0.25 / 0.20 / 0.25 (derived from link / (link + 1.85 R) rounded to 0.05);
- 15 pool workers;
- H2D between 27 and 30 GB/s, and AVX-512 present;
- split choice gpu on both files. That is the mode measured faster below, on both files.

Mutation check: setting the fixture's `h2d_gbps` back to Box A's 14.42 makes 4 checks fail (shares,
hybrid auto start, probe range). The fixture was restored afterwards.

## 3. Sanity decode (`sanity.sh`): S1, 128 tokens, Strata's budgets, warm-up + 3 measured passes, medians

The IQ2_XS runs use Strata's expert profile, and the Q8_0 runs use none. Pinned memory is 10 GiB,
STAGE_MEM=16G, and normal I/O priority.

| file | split | decode tok/s median [min-max] | prompt tok/s | distinct outputs over the 3 passes | device used peak GB (sysfs) |
|---|---|---|---|---|---|
| IQ2_XS | planner default (gpu) | 28.5 [23.8-36.1] | 35.7 | 3 | 14.54 |
| IQ2_XS | gpu | 40.9 [22.1-44.8] | 42.9 | 3 | 14.54 |
| IQ2_XS | hybrid | 25.7 [24.0-30.0] | 37.9 | 3 | 14.53 |
| IQ2_XS | cpu | 17.4 [17.4-17.5] | 10.7 | 1 | 14.53 |
| Q8_0 | planner default (gpu) | 4.87 [4.74-4.87] | 5.23 | 3 | 14.53 |
| Q8_0 | gpu | 4.87 [4.75-4.88] | 5.22 | 3 | 14.53 |
| Q8_0 | hybrid | 4.62 [4.55-4.81] | 5.69 | 3 | 14.53 |
| Q8_0 | cpu | 3.57 [3.57-3.58] | 4.54 | 1 | 14.53 |

How to read this table:

- The planner default and gpu are the same configuration. On Q8_0 their per-pass numbers and lane counts
  are identical (same bits across processes). On IQ2_XS they are 28.5 vs 40.9 tok/s. That gap is this
  box's noise floor for IQ2_XS in these conditions, because decode speed still rises from pass to pass
  as swaps and the arena warm up.
- gpu is the fastest split on both files, which matches the planner's pick.

Finding: the passes of one process generate different text in every split except cpu. Two attribution
runs (IQ2_XS gpu, `raw/sanity/attr-*.json`) narrow down the cause:

- `Q4X_PREFILL_CPU_SHARE=0`: 1 distinct output, 51.9 tok/s.
- `Q4X_PREFILL=0`: 1 distinct output, 43.3 tok/s.

So Q8b's default prompt CPU share is the cause. The share computes the non-VRAM experts of a chunk on the
CPU lane, so the prompt's bits depend on VRAM residency at prompt start. That dependence is allowed by I7
(DESIGN-v2b 4.4). Q9's swaps, now in the same tree, change that residency between requests, so the same
prompt gives a different prompt result in a later request. Q8b alone (no swaps) measured 1 distinct
output. Fresh processes still repeat bitwise: the Q8_0 plan and gpu runs match pass for pass.

Two consequences:

1. tok/s across passes of the default compares different texts.
2. Same prompt, same process, different answer.

Whether that is acceptable for the default is a design call. The options are share 0 as the default, or
a share whose expert set does not depend on residency.

Device use: every run peaks at 14.53-14.54 GB (sysfs, including the desktop's ~1.19 GB), with
`Q4X_DEVICE_MAX_GB=14.45`. That is 0.03-0.04 GB over the 14.5 GB budget even without MTP. q7c reported
14.51 with MTP.

## Files

- `merge-check.sh`: the merged-tree checks (steps `e2e cset forced mtp512 mtpx`).
- `rebaseline.sh`: probe, SSD readers sweep, CPU pool and plan.
- `sanity.sh`: the orientation decodes.
- `hwprobe.json`: the Box A2 probe and planner fixture.
- `logits.sha256`: the merge-check logits shas.
- `raw/`: the probe outputs and JSONs, `ssd-*.json`, `pool-*.jsonl`, `plan-*.txt`, the sanity bench JSONs
  and stats logs, and the merge chain logs (including `l1-compare-forced-v1.txt`).
