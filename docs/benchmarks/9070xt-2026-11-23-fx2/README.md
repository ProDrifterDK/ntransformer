# qwen4exp work part after the BF16 GEMV rewrite (fx2, RX 9070 XT, 2026-11-23)

Phase 3B wave-1 fixes: the work-part lever Q3 measured (the BF16 hc_mix dense GEMV), the next item
(the f32 router/indexer GEMV), and an idle-box re-gate. Engine at 914a3b6 (`feature/qwen4exp`), HIP,
gfx1201, ROCm 10.2.

## Kernels and bits

- `q4x_dense.cu` BF16 GEMV: the warp-per-row kernel issued one 2-byte load per lane step (Q3's
  profile: 320 x 10240 at 78.6 us, the 4-row inject in one CTA at 79.8 us). The staged kernel loads
  chunks of 2 or 4 rows and of x into LDS with 16-byte loads, prefetching the next chunk, and keeps the
  32 per-lane fma chains in increasing column order plus the xor butterfly, so every row has the old
  kernel's bits. Misaligned W/x fall back to the old kernel.
- `q4x_moe.cu` `launch_f32_gemv` (router widened to f32, indexer, shared-expert gate): the same
  staging with `k_dense_gemv<float>`'s chain and shfl_down tree.
- `tests/test_q4x_dense.cu`: host references of both old orders at the model shapes, chunk edges,
  partial blocks, NaN guards after W and x, canaries after y, and the fallbacks. Mutant "columns of a
  chunk in reverse" fails 13 of 28 checks (fx2 outputs `mutant-bf16-reverse-chunk.txt`).
- Logits sha256 of every position, S1, 32 tokens (fx2 `correct.sh`), all unchanged:
  Q8_0 gpu `Q4X_ACT_Q8=1` 12429824f2e34af5, IQ2_XS gpu `Q4X_ACT_Q8=1` 6016aeec93501ea8, IQ2_XS gpu
  default 53cb28b3d00dbe34, Q8_0 gpu default fdba451de88364a0, IQ2_XS hybrid 9404310c29cd4934 (RAM 5 GiB
  and RAM 2.5 GiB + 2 readers). 0 non-finite logits.

## GPU time per decode token (rocprofv3, IQ2_XS S1, gpu split, 32 tokens, `prof_sum.py`)

| | before (Q3's trace) | after (914a3b6) |
|---|---|---|
| GPU busy | 38.64 ms | 20.62 ms |
| BF16 GEMV | 20.47 ms (364 launches) | 4.61 ms: 10240 x 320 18.9 us, 320 x 10240 15.4 us, 4 x 10240 9.7 us, 48 rows 4.2 us |
| f32 GEMV (router, indexer) | 2.89 ms | 1.72 ms |
| IQ4_XS dense GEMV (q8_1, S3) | 3.99 ms | 3.83 ms (180 x 21.3 us) |
| routed experts (S4) | 3.82 ms | 3.62 ms |
| q8_1 activation quantize | 1.51 ms | 1.34 ms (503 launches) |

Full lists: `gpu-profile-before-q3.txt`, `gpu-profile-after.txt` (the rows column there assumes the old
block shapes; the shapes above are the real ones).

## Gate: IQ2_XS, idle box, Strata's budgets

`gate.sh`: Strata's prompts (S1, S2, P512), 128 generated tokens, `Q4X_VRAM_GB=9.95` (= 9.27 GiB, the
tier placed 5,891-5,904 slots), `Q4X_DEVICE_MAX_GB=14.45` (device peak 14.52 GB incl. the desktop),
`Q4X_RAM_GB=10` (pinned 10.06 GiB), 16 GiB cgroup, Strata's expert profile, normal I/O priority. Six
cycles, one bench process per mode per cycle (warm-up pass discarded, one measured pass), modes
interleaved with the order flipped each cycle; medians over the six. Strata: strata-data RESULTS.md
config (b), no MTP.

| mode | prompt | tok/s median (range) | Strata | ratio | work ms/token | SSD wait ms/token |
|---|---|---|---|---|---|---|
| gpu | S1 | **24.03** (16.81-24.15) | 19.99 | 1.20x | 30.9 | 10.6 |
| gpu | S2 | **16.92** (13.44-17.12) | 10.16 | 1.67x | 35.5 | 23.5 |
| gpu | P512 | **29.32** (21.17-30.02) | 13.85 | 2.12x | 27.8 | 6.2 |
| hybrid | S1 | **18.61** (15.81-21.26) | 19.99 | 0.93x | 43.6 | 10.0 |
| hybrid | S2 | **14.17** (12.87-15.76) | 10.16 | 1.39x | 45.5 | 22.3 |
| hybrid | P512 | **19.13** (17.10-24.24) | 13.85 | 1.38x | 42.5 | 8.9 |

Before (Q4, loaded box, not interleaved): gpu 19.25 / 14.68 / 22.76, hybrid 13.20 / 11.66 / 14.60;
work 40.7 / 44.0 / 37.7 (gpu).

**Work part gate (<= 22 ms, IQ2_XS S1): not met.** gpu 30.9 ms, hybrid 43.6 ms (bench medians).

Where the gpu-mode work part goes (S1 step log, 128 tokens, `steps.py`; work = step - SSD wait =
router_sync + CPU lane + rest, exact on the host timeline): work 34.3 ms = router_sync 27.0 + rest 6.8
(steps 41-127: 36.0 = 28.5 + 6.8); host gap (router readback to first expert launch + last expert to
ordered sum) 2.3 ms; dense-segment issue 0.41 ms with 61 graph launches.
- GPU busy 20.6 ms of router_sync's 27.0: IQ4_XS GEMV 3.8, BF16 GEMV 4.6, routed experts 3.6 (the S4
  decode ceiling), f32 GEMV 1.7, q8_1 quantize 1.3 (503 launches), hc_rmsnorm 0.8, router top-k 0.8
  (one CTA per layer), IQ3_S 0.7, rest 3.3.
- About 6.4 ms of router_sync is the GPU waiting on the host inside the per-layer loop (48 router
  readbacks, classify, expert launches; the host gap alone is 2.3 ms).
- rest 6.8 ms: host time outside the GPU waits (bookkeeping, PLE fetch, the final sync).
To reach 22 ms the next items are the IQ4_XS q8_1 GEMV (3.8 ms at about 21 us per 2560-col call), the
remaining BF16 time (4.6 ms; the inject and 48-row shapes are latency-bound at 4-10 us), the 503 q8_1
quantize launches, the single-CTA router top-k, and the host side (6.8 ms rest + about 6.4 ms of GPU idle
inside the layer loop, which C1's doorbell would remove; C1's trigger, host gap > 10 % of the token,
is not met at 2.3 ms of 34 ms).

A game (process `GameThread`) started on the desktop at about 22:58, after the six bench cycles
(22:33-22:56); the hybrid step-log run (22:58) may overlap it, so the hybrid decomposition is not quoted.
The bench medians are unaffected.

## Split-mode choice

With `Q4X_MISS_SPLIT` unset the plan now picks the mode (docs/QWEN4EXP.md, "Split-mode choice").
`test_moe_planner` (`test_split_choice`), predicted MoE critical path per decode token:

| box, file | gpu | hybrid | cpu | pick | measured faster |
|---|---|---|---|---|---|
| A, Q8_0, 10 GiB | 6.78 | 17.45 | 20.23 | gpu | gpu (work part, Q4) |
| A, IQ2_XS, 10 GiB | 1.87 | 5.56 | 8.20 | gpu | gpu (this gate) |
| B, Q8_0 (R2) | 6.78 | 16.45 | 19.05 | gpu | not measured |
| B, IQ2_XS (R1) | 6.59 | 3.95 | 5.66 | hybrid fixed | not measured |

On Box B the IQ2_XS plan is R1 (no SSD on the decode path), so the uploads are not hidden under SSD
reads and the CPU lane takes 55 % of about one miss per layer: the model predicts hybrid. Mutant "uploads
not hidden under the SSD wait" makes the plan pick hybrid on Box A for both files and fails the test
(fx2 outputs `mutant-planner-pcie-not-hidden.txt`).

## S4 bench cell

S4's MTP fused Q2_0 "window T=4 distinct" cell (both_us 298.8) is dropped. fx2's re-runs of
`test_moe_kernels --bench` (fx2 outputs `s4-bench-rerun.*`) ran while the game held the GPU (busy 26 %,
load 15) and every row came out 30-50 % below S4's, so they are not a value of record either; the cell
stays empty until an idle-box re-run.
