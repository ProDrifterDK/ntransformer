# wp3: Q3's work part on Box A2, and the wave-2 review minors (2026-11-25)

Lane wp3 of Phase 3B wave 4, branch `feature/q4x-p3w4-y` (on top of KL8's `ae9c59e`). The GPU was blocked for
this lane's whole run: the kernel-log guard wrote `rocm-trial/ABORT` at 2026-11-24 22:29:02 for a ring timeout on
the iGPU (0000:7c:00.0, a desktop llama-server). The file stayed in place. Nothing below was run on the GPU by
this lane. The numbers are Q11's raw Box A2 data, the GGUF headers and gfx1201 ISA from the HIP compiler.

## Q3 work part (<= 22 ms, IQ2_XS S1, gpu split, Strata's budgets): not met

Q11's gated sessions already are the requested re-gate of the decode code: arm `ob`, 6 measured cycles
interleaved with Strata, `Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.34 Q4X_RAM_GB=9.87` (9.99 GiB pinned), STAGE_MEM=16G,
Strata's profile, gpu split (the planner's pick), binary `14032151252767fa` (`ca1eb4f`). Re-summarized from the
raw bench JSONs (`dumps/q11/c{1..6}-ob.json`) with this lane's `gate_sum.py`:

| prompt | decode tok/s | work ms | SSD wait ms | file MB/token |
|---|---|---|---|---|
| S1 | 24.34 [24.20-24.48] | **26.39 [25.74-27.42]** | 14.26 | 27.8 |
| S2 | 17.54 [16.90-18.21] | 27.55 [27.20-27.84] | 28.88 | 58.5 |
| P512 | 18.98 [17.45-20.61] | 29.46 [28.57-30.05] | 23.19 | 47.3 |

KL8's commit on this branch changes only the batched prompt (Q8_0-weight GEMMs on q8_0 activations); the decode
kernels and the work part's code are those of `ca1eb4f`. The gate is missed by 4.4 ms. It is not loosened.

### Where the 26.4 ms goes, and the levers by evidence

- **GPU busy ~19.3 ms/token** (wp2's v9 rocprofv3 profile, same GPU): the rest of the work part is dispatch gaps
  (8.6 ms of gaps under 10 us over 1,829 launches) and host time, including the RAM-tier expert uploads
  (S1: 51-63 RAM experts and 108-124 MB H2D per token at the gate).
- **IQ4_XS q8_1 GEMV, 3.78 ms/token, the largest kernel.** The ISTA file holds 179 IQ4_XS dense tensors,
  1,241 MB per token (attn_qkv 35 x 10240 rows, ssm_out 29 x 2560, attn_q/gate, attn_output, shared gate/up;
  GGUF header), which matches the profile's 180 launches. 1,241 MB in 3.781 ms is 328 GB/s, 51 % of the
  9070 XT's 640 GB/s. Up to ~1.5 ms/token is there if this kernel reached ~85 % of peak. Its `U = 1, R = 1` were
  picked at 10240 x 2560 only (S3b). The small shapes (2560 and 640 rows, 10 blocks per row, 3 serial lane
  iterations) are latency-bound. U, R and rows per CTA change speed, not bits (gemv.cu header). Next step: per-shape
  U/R/CTA tuning on the GPU. Not done here because it needs measurements.
- **Router top-k, 16.1 -> 25.6 us (rve minor).** Root cause from the ISA (`q4x_moe.s`, v9 tree): the mailbox
  words were written by one thread, and each volatile host store compiles to `flat_store_b32 ... scope:SCOPE_SYS`
  with `s_wait_storecnt 0x0` on both sides. That is n_used = 10 serialized PCIe write completions per launch,
  48 launches per token, on the path the host waits on. Fix (this lane): lane k of warp 0 owns round k's pick,
  the 10 words go out as one wave-wide store (one wait), and the weight division and the ids/weights stores run
  in parallel. The double sum stays in k order (every lane runs it over the shuffled weights), so ids, weights
  and words are bit-for-bit the same. The new ISA shows one `flat_store_b32 scope:SCOPE_SYS` per launch.
- **S4 down with the in-LDS h quantize, 6.9 -> 11.4 us (rve minor).** The ISA of
  `k_down_q8_1<FmtQ2_0,1,1,4,true>` shows the prologue issuing one `global_load` and waiting on it immediately,
  once per block round (ff 640 = 20 blocks over 8 warps = 3 serial L2 round trips per CTA). Fix: each warp issues
  up to 4 rounds of loads together, then quantizes. Same arithmetic per block, so the same bytes. The new ISA shows
  4 loads, then one wait.
- The kernel-time before/after for these two, and the work part with both, are queued (`finish-gpu.sh prof gate`).

## Q7c acceptance comparator (main's ruling)

Recorded in `docs/QWEN4EXP_MTP.md` section 7. Teacher-forced acceptance on Strata's own ids is the gated
comparison and is within the band on all three prompts. Free-running acceptance is reported with its spread,
n = 6 per prompt on Box A2 from Q11's sessions. Ours: S1 0.924, S2 0.949, P512 0.731. Strata (a): 0.733 /
0.908 / 0.844. Ours on six different S1 texts ranges over 0.58-1.00. Re-measuring on this branch's head is queued
as the `v2-oa` arm of the gate cycles (n = 6).

## Review minors

| finding | resolution |
|---|---|
| rve: `launch_verify_attn` has no engine caller | Resolved by Q7d: `q4x_forward.cpp:2977` (batched verify window) and `q4x_prefill.h:624` (batched prompt) call it. |
| rve: MTP depth 3 is a pessimization in R2 | Superseded by Q7d's batched windows: depth 3 beats plain on IQ2_XS at Q11's gate (1.30x / 1.39x / 1.24x), loses on Q8_0. The planner still keeps MTP off in R2. Recorded in `QWEN4EXP_MTP.md` section 7 and the Q7c README. |
| rve: IQ4_XS GEMV not named as a lever | Named above with its measured share of peak (51 %) and the next step. |
| rve: raw dumps deleted after hashing | One gzip copy per surviving exactness class kept in `qwen38-engine/dumps/retained/` with `MANIFEST.sha256` (below). Classes without a surviving dump get regenerated by `finish-gpu.sh shas`, which keeps its dumps. |
| rve: router/down regressions kept without a kernel-level before/after | Root causes from the ISA and fixes above; the before/after profile is queued (`finish-gpu.sh prof`). |
| rv3: README "2 of 6 cycles" | Fixed to 3 of 6 (gate.json `[3,-1,3,-1,-1,3]`). |
| rv3: P512 prefill range max 99.8 | Fixed to 99.7 (raw max 99.747). |
| rv3: device estimate misses post-tier buffers | Owned by lane det (agreed by lane message): its branch subtracts a 0.2 GB post-tier margin from the `Q4X_DEVICE_MAX_GB` cut. Not changed here, to avoid conflicting edits to the planner. |

## Retained raw dumps (`qwen38-engine/dumps/retained/`, S1, 32 tokens, every position's logits)

| file | sha256 (16) | class |
|---|---|---|
| `q8-s1-gpu-act8.logits.f32.gz` | 12429824f2e34af5 | Q8_0 parity (`Q4X_ACT_Q8=1`), from `dumps/q9/v1-q8-gpu-act` |
| `iq2-s1-gpu-act8.logits.f32.gz` | 6016aeec93501ea8 | IQ2_XS parity, from `dumps/q9/v1-iq2-gpu-act` |
| `iq2-s1-gpu-def-tokenpath.logits.f32.gz` | 53cb28b3d00dbe34 | IQ2_XS default, token-by-token prompt (= `Q4X_PREFILL=0`), from `dumps/q4/c2-iq2-gpu` |
| `q8-s1-gpu-def-tokenpath.logits.f32.gz` | fdba451de88364a0 | Q8_0 default before the batched prompt, from `dumps/s1-q4x-defr1` |

Missing and queued: the batched-prompt default (`41473df51153cd29` on `ca1eb4f`; KL8 changes it), MTP and
forced-wrong runs (equal to the parity shas above by their recorded hashes), and A1's KL dumps.

## Files

The lane outputs hold `scripts/finish-gpu.sh` (the GPU queue: ctest, mutant, shas, prof, gate), `run.sh`,
`prof.sh`, `gate.sh` and `gate_sum.py`, plus frozen binaries `bin/v2` and `bin/mut`.
