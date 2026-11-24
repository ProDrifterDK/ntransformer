# qwen4exp work part, second pass (wp2, RX 9070 XT, 2026-11-24)

Phase 3B wave 2. Continues fx2 (`../9070xt-2026-11-23-fx2/`) on the 22 ms work-part gate (IQ2_XS S1,
gpu split, Strata's budgets). Every change keeps every logit bitwise; no tolerance was used. HIP, gfx1201,
ROCm 10.2. The box was shared with two other lanes (load average 7-14, GPU jobs serialized by the shared
lock): timed numbers are interleaved A/B, not the idle-box gate (Q11).

## Where the work part went (fx2's trace, `gaps.py`)

GPU busy was 20.6 ms per decode token but 2,432 kernels/token left ~10.7 ms of dispatch gaps under 10 us
each, and the router readback (D2H copy + stream sync, then the host routing) left the GPU idle ~80-100 us
per layer. So the levers are fewer launches and keeping the GPU busy while the host routes, more than
faster kernels.

## Changes (all bitwise)

| lever | change | evidence |
|---|---|---|
| router readback | `k_router_topk` writes the ids into host-mapped coherent memory, each word tagged with the launch's sequence number; the host spins on the words (5 ms stream-sync fallback) instead of copy + sync. The shared expert and the routed experts' x prepare move behind the router (captured segment), so the GPU runs them while the host routes. CPU lane, dumps and the trace keep copy + sync; the trace run checks the mailbox against the copy at every layer. | trace run sha = default run sha |
| fences | `ExpertStore::end_layer` records one consumer event per batch (ring of 16) instead of one per slot; each record cost ~4 us of GPU time (`apicost.hip`: tiny kernel 3.7 us back-to-back, 7.7 us with one record between, 49 us with ten). | test_moe_store, all shas |
| router top-k | one warp runs the n_used argmax rounds from LDS instead of a block with 2 n_used barriers (same winners: `better` is a strict total order). A first version holding the entries in a `float v[32]` register array ran 50 us. | test_q4x_moe 64/64 (ties, all-tied, NaN, clamp); `us_router_gemv_topk` 176 -> 47 us |
| q8_1 quantize | one activation prepare per run of same-form GEMVs (GDN qkv/z/beta/alpha, attention q/k/v, shared gate/up reuse the routed x); S4's down quantizes h in LDS (`expert_down_f32h`). 503 -> 186 launches/token. | test_moe_kernels E11 (mutant "every column reads column 0": 8 failures) |
| hc_mix | BF16 down + inject as one launch (`launch_dense_gemv2`); the K11 combine and the shared expert's gated add folded into the next mixer's K9 (`launch_hc_combine_mix`). Folding the K6 ordered sum in too was slower (4 CTAs re-read the 10 expert rows): it stays its own launch. | test_q4x_dense pair cases, test_q4x_hc_ple combine_mix bitwise |

Kernels per decode token 2,432 -> 1,829; dispatch gaps under 10 us 10.7 -> 8.3 ms/token.

## Interleaved A/B: 404501c (A) vs wp2 v7 (B), Strata's budgets

`ab.sh`: IQ2_XS, Strata's prompts, 128 generated tokens, `Q4X_VRAM_GB=9.95`, `Q4X_DEVICE_MAX_GB=14.45`,
`Q4X_RAM_GB=10`, 16 GiB cgroup, Strata's expert profile, normal I/O priority, gpu split; six cycles, one
bench process per binary per cycle (warm-up pass discarded), order flipped each cycle; load average logged
per run (7.4-13.6). v7 = the committed levers minus the final router fixes (v7's top-k ran 50 us, the final
one is faster; see below). Cycle 2 B and cycle 6 A each hit an external slowdown mid-run (work 173 ms and 64-98 ms,
other prompts normal); medians absorb them. Ranges: `ab-v7-summary.json` in the lane outputs.

| prompt | tok/s A | tok/s B | Strata | B/Strata | work ms A | work ms B |
|---|---|---|---|---|---|---|
| S1 | 21.48 | **25.03** | 19.99 | 1.25x | 32.9 | **28.6** |
| S2 | 14.77 | **16.31** | 10.16 | 1.61x | 38.6 | 33.7 |
| P512 | 29.17 | **31.87** | 13.85 | 2.30x | 28.0 | 25.0 |

**Work part gate (<= 22 ms, IQ2_XS S1): not met** (B work 28.6 ms; A 32.9).

## Final tree (a6a5ae7 = v9) against v7, same correctness config

Step log, IQ2_XS S1 32 tokens, `Q4X_VRAM_GB=8 Q4X_RAM_GB=5`, ionice idle (fx2 `correct.sh`), work part
median: fx2 (404501c) 36.2 ms, v2 32.9, v5 30.6, v7 26.6, v8 25.7, v9 24.9. These runs are sequential, not
interleaved, on the loaded box; the final tree was not re-gated (the 12-run A/B takes ~1.7 h on the shared
GPU lock).

GPU time per decode token (rocprofv3, the same config, `prof_sum.py`):

| | fx2 (404501c) | v9 |
|---|---|---|
| GPU busy | 20.62 ms | 19.29 ms |
| kernels / token | 2,432 | 1,829 |
| gaps < 10 us | 10.67 ms (1,826) | 8.58 ms (1,406) |
| q8_1 quantize | 1.34 ms (503 launches) | 0.41 ms (186) |
| routed experts (gate_up + down incl. in-LDS h quantize) | 3.62 ms | 4.30 ms (down 6.9 -> 11.4 us mean) |
| hc_rmsnorm + combine + shared gated add | 0.81 + 0.22 + 0.11 ms | 1.05 ms (fused) |
| router top-k | 0.77 ms (16.1 us) | 1.23 ms (25.6 us) |
| IQ4_XS q8_1 GEMV | 3.83 ms | 3.78 ms (unchanged kernel) |

The router kernel itself is slower than before (one warp scans 16 entries per lane per round, plus the
tagged host stores); the readback it enables no longer stalls the GPU, which is where the time came from.
A block-parallel top-k is the next router item. Likewise S4's down got slower per call with the h quantize
in its prologue (it removed 161 launches and their gaps; the net was not isolated): a down kernel that
reads the f32 h with fewer CTAs repeating the quantize is the next expert item. Remaining work part: IQ4_XS GEMV 3.8 ms, BF16 3.7 ms,
dispatch gaps ~8.6 ms over 1,829 launches, host rest ~5.8 ms.

## Logits (sha256 of every position, S1, 32 tokens, fx2 `correct.sh`)

All equal to fx2's: Q8_0 gpu `Q4X_ACT_Q8=1` 12429824f2e34af5 (v8, v9), IQ2_XS gpu `Q4X_ACT_Q8=1`
6016aeec93501ea8 (v8, v9), IQ2_XS gpu default 53cb28b3d00dbe34 (v2-v9), with `Q4X_TRACE` (mailbox checked
against the copy at every layer) and with `Q4X_GRAPHS=0` 53cb28b3d00dbe34, Q8_0 gpu default fdba451de88364a0,
IQ2_XS hybrid 9404310c29cd4934 at RAM 5 GiB and at RAM 2.5 GiB + 2 readers. 0 non-finite logits.

## Files

`ab.sh`, `ab_sum.py` (gate), `gaps.py` (gap attribution over a rocprofv3 kernel trace). Profiles, logs, shas
and the mutation outputs are in the wp2 lane outputs.
