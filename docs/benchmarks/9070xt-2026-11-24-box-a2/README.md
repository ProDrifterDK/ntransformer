# Q11: DESIGN-v2b section 10 speed gates, Box A2, 2026-11-24

Lane q11 of Phase 3B wave 3. Tree: `feature/qwen4exp` with `feature/q4x-p3w3-fxw2` (6b1efd6) and
`feature/q4x-p3w3-q7d` (afc1d5b) merged, plus this lane's harness (9e8eda8: a `logits_hash` per request in the
`--bench` JSON, `tools/qwen4exp_bench.py --gate`). Binary `build-hip/ntransformer`, sha256 `14032151252767fa`.

Box A2: Ryzen 9 9950X, RX 9070 XT on PCIe 5.0 x16, 2 x 16 GB DDR5-4800, models on the SK hynix PC801
(`nvme2n1`). The desktop held 1.61 GB of VRAM before the warm-up cycle and 1.785-1.797 GB (sysfs, before every
session) during the gated cycles. No other lane ran (fanout list: q11 only); the box's own desktop, browser and
the Hermes gateway kept running. Load average 6-18, mostly the engine under test (Strata's 15 pool workers spin at
~1,200 % CPU). MemAvailable before sessions 15-20 GiB.

**Result: Gate 1 is missed** on three rows: IQ2_XS prefill P512 (0.49x), determinism (not 6 of 6) and Q8_0
quality (KL above Vulkan's). The decode rows, the Q8_0 prefill row and MTP exactness in parity mode pass.

## Gate table (Gate 1, end of 3B)

Medians over 6 measured cycles, [min-max], n = 6 per cell. Ratios are ours / Strata (prefill Q8_0: time ours / time
Strata). No cycle was flagged for an SSD slowdown.

| gate | metric | ours | Strata | ratio | Gate 1 | Gate 2 |
|---|---|---|---|---|---|---|
| Decode IQ2_XS, no MTP | S1 tok/s | 24.34 [24.20-24.48] | (b) 23.46 [22.18-23.77] | 1.04 | >= 1.0: pass | |
| | S2 | 17.54 [16.90-18.21] | 14.33 [12.80-14.59] | 1.22 | pass | |
| | P512 | 18.98 [17.45-20.61] | 17.22 [16.30-20.48] | 1.10 | pass | geomean 1.12 < 1.3: miss |
| Decode IQ2_XS, MTP: planner's choice (MTP off in R2; = the no-MTP sessions, see below) | S1 | 24.34 | (a) 24.22 [19.48-34.38] | 1.005 | pass | |
| | S2 | 17.54 | 10.91 [9.31-12.13] | 1.61 | pass | |
| | P512 | 18.98 | 17.92 [15.53-23.66] | 1.06 | pass | geomean 1.20: miss |
| Decode IQ2_XS, MTP forced depth 3 (Strata's `--spec 4`, min-p 0.5) | S1 | 31.58 [31.42-31.77] | (a) 24.22 | 1.30 | pass | |
| | S2 | 24.41 [24.37-24.75] | 10.91 | 2.24 | pass | |
| | P512 | 23.50 [20.98-24.94] | 17.92 | 1.31 | pass | geomean 1.56: pass |
| Decode Q8_0 (cycles 2-7, see deviations) | P1 (76-token chat) | 4.29 [4.22-4.31] | (c) 3.23 [3.11-3.40] | 1.33 | >= 1.2: pass | |
| | S1 | 4.15 [4.11-4.18] | 2.87 [2.72-2.94] | 1.45 | pass | |
| | S2 | 3.55 [3.52-3.56] | 2.49 [2.46-2.54] | 1.43 | pass | |
| | P512 | 3.62 [3.59-3.76] | 2.57 [2.46-2.80] | 1.41 | pass | min 1.33 < 1.5: miss |
| Prefill IQ2_XS | P512 prompt tok/s vs (b) | 99.5 [99.1-99.8] | 202.6 [193.4-213.7] | **0.49** | >= 1.0: **MISS** | |
| | vs (a) (MTP sessions) | 92.8 [92.5-93.0] | 205.7 [199.9-223.3] | **0.45** | **MISS** | |
| Prefill Q8_0 | P1 prompt s | 7.50 [7.49-7.57] | 9.53 [9.44-9.60] | 0.79 | <= 1.0: pass | <= 0.8: pass |
| Determinism | exact default, both files, MTP on and off | see below | Strata: 1-6 distinct outputs of 6 per prompt | | 6 of 6: **MISS** | |
| MTP exactness | parity-gpu (`Q4X_ACT_Q8=1`) | IQ2_XS MTP = plain `6016aeec93501ea8` (this tree); Q8_0 plain `12429824f2e34af5` (this tree), Q8_0 MTP = plain (q7d's E2E on its final code, not re-run here) | | | pass | |
| | default mode | sessions: first divergence at token 3 (S1, 2 of 6 cycles), 35 (S2, 1 of 6), 11-29 (P512, 5 of 6); one request alone: none | | | reported | |
| Quality | KL(ours ‖ llama.cpp CPU) on Q5's KL set, exact default at the gate budgets | IQ2_XS 0.008193 / 0.008298; Q8_0 0.021912 / 0.022929 | Vulkan: IQ2_XS 0.009530 / 0.009869; Q8_0 0.011606 / 0.011952 | | IQ2_XS pass; Q8_0 **MISS** (parity mode 0.012489 / 0.012784: also above) | |

A missed gate is reported as missed. Nothing in this table was re-run selectively or re-scored after a miss.

### Why each miss happens

- **IQ2_XS prefill P512.** Our 512-token prompt takes 5.14 s, and 3.67 s of it waits for the SSD
  (`prefill chunk 512 tokens ... SSD wait 3.672 s, next-layer prefetch 0 experts`). The chunk routes 261 of 512
  experts per layer (51 %), below the next-layer stream's 90 % gate (`q4x_prefill.h:701`), so no read overlaps
  compute. fxw2's 253-268 tok/s on P512 came from a bench that repeated the same P512 (its earlier pass had made
  the experts resident). Here P512 follows S1 and S2 and 128 decode tokens each, as in Strata's protocol. With
  `Q4X_HC_Q8=1` (approximate, more VRAM slots) ours reads it at 177 tok/s, still 0.87x.
- **Determinism.** Every group of our sessions with the same VRAM tier size was byte-identical: ids and last-row
  logits per prompt: 50 sessions in 34 groups by tier size, 9 groups with 2 or more sessions, 0 exceptions,
  the planner-choice session included. Every difference
  coincides with a different tier size. The tier is cut to the device memory left at load
  (`q4x_forward.cpp:1503-1540`: free minus reserve, and `Q4X_DEVICE_MAX_GB` minus used). The desktop's VRAM drifts
  by a few MB between sessions (1.785-1.797 GB), which moves the tier by 1 slot (5174 / 5175 / 5176 for IQ2_XS). Q8b's default prompt
  CPU share computes the non-VRAM experts of short chunks on the CPU, so the prompt's bits follow residency; swaps
  then evolve from that. I7 allows this ("bits depend on the VRAM residency at window start"). But the gate needs
  repeatable sessions on a desktop box, and the live device cap makes the residency itself non-repeatable.
  Supplementary runs with `Q4X_VRAM_GB=8.5`, meant to fix the tier below the cap, did not fix it: the desktop grew
  to 2.2-2.5 GB during them and the cap bound again. Same-size pairs there were identical too (4722 x 2, 4908 x 2).
- **Q8_0 KL.** The same as fxw2 found: the logits shas of the 8 gate-mode runs equal fxw2's, so the merged tree
  does not change this. The gap follows the activation arithmetic: parity mode (`Q4X_ACT_Q8=1`, llama.cpp's
  Q8_0 activation rounding) reaches 0.012489, still 8 % above Vulkan's 0.011606. IQ2_XS passes in both
  directions.

## Determinism detail (gated sessions, cycles 1-6; Q8_0 2-7)

| arm | prompt | distinct outputs / last-row logits of 6 | VRAM tier slots per session |
|---|---|---|---|
| IQ2_XS plain | S1 / S2 / P512 | 2/3, 1/3, 2/2 | 5175, 5174, 5175, 5174, 5174, 5176 |
| IQ2_XS MTP depth 3 | S1 / S2 / P512 | 1/2, 2/2, 3/3 | 4536, 4535, 4535, 4534, 4536, 4537 |
| Q8_0 plain | P1 / S1 / S2 / P512 | 1/2, 2/2, 1/2, 2/2 | 1200, 1199 x 5 (the five at 1199 are identical) |
| IQ2_XS plain `Q4X_HC_Q8=1` | S1 / S2 / P512 | 1/1, 2/2, 3/3 | 5733, 5734, 5734, 5732, 5727, 5734 |
| Strata (b) / (a) / (c) | per prompt | (b) 3, 2, 4; (a) 6, 2, 5; (c) 5, 6, 1, 6 (P1, S1, S2, P512) | |

Q8_0 with MTP depth 3 (`post.sh od`, 6 sessions, after the gated cycles, desktop at 1.99-2.38 GB): tiers 984,
909, 910, 909, 911, 912 slots; distinct ids per prompt P1 3, S1 3, S2 1, P512 4; the two 909-slot sessions are
identical. Its first session peaked at 14.78 GB (the desktop grew from 1.99 to 2.38 GB during it), over the
14.5 GB budget. Its last session decoded at 0.8-1.8 tok/s (a disturbance on the box; these sessions are not
timed gates). Q8_0 MTP decodes at 3.1-3.7 tok/s, below plain's 4.2.

## MTP in the default mode

- One P512 request in a fresh process, 128 tokens, the gate budgets (`post.sh mtpdiv`): plain and MTP depth 3
  give byte-identical logits for all 639 positions (`6ad46b009e35f79e`, VRAM tiers 4852 vs 4213 slots). The same
  holds with the prompt CPU share 0 (`3d9557b73bdb816c`). So there is no first divergence, and no margin, to
  report for a single request.
- In the gated sessions, MTP and plain diverge on later requests of a session. The cause is the one above: the two
  arms hold different tier sizes, swaps differ, and the prompt CPU share follows residency. The bench JSON keeps the
  ids, not per-position logits, so the margin at those divergences is not measured.
- Acceptance (forced depth 3): S1 0.924, S2 0.949, P512 0.731 (Strata (a): 0.733 / 0.908 / 0.844).

## Like for like with Strata's approximate HC read (`Q4X_HC_Q8=1`, labelled approximate)

| prompt | ours `Q4X_HC_Q8=1`, no MTP | Strata (b) | ratio |
|---|---|---|---|
| S1 | 32.44 [31.93-32.73] | 23.46 | 1.38 |
| S2 | 23.50 [23.34-37.64] | 14.33 | 1.64 |
| P512 | 24.50 [24.23-31.26] | 17.22 | 1.42 |
| P512 prompt tok/s | 177.3 [176.7-178.5] | 202.6 | 0.87 |

The BF16-to-Q8_0 hyper-connection projections free VRAM: the tier grows from 5,175 to 5,734 slots.

## Where the time goes (medians per token, gated cycles)

| arm | prompt | work ms | SSD wait ms | file MB/token | VRAM hit | SSD GB/s while waiting |
|---|---|---|---|---|---|---|
| IQ2_XS plain | S1 / S2 / P512 | 26.4 / 27.5 / 29.5 | 14.3 / 28.9 / 23.2 | 27.8 / 58.5 / 47.3 | 0.84 / 0.74 / 0.77 | 1.96 / 2.01 / 2.04 |
| IQ2_XS MTP depth 3 | S1 / S2 / P512 | 14.5 / 13.4 / 19.0 | 15.3 / 25.8 / 21.0 | 33.3 / 60.7 / 47.7 | 0.75 / 0.61 / 0.73 | 2.17 / 2.35 / 2.28 |
| Q8_0 plain | P1 / S1 / S2 / P512 | 64.6 / 68.4 / 56.3 / 64.0 | 168 / 172 / 225 / 212 | 711 / 736 / 987 / 925 | 0.26 / 0.19 / 0.22 / 0.14 | 4.22 / 4.27 / 4.39 / 4.37 |
| Strata (b) | S1 / S2 / P512 | | | 43.5 / 88.0 / 65.8 | 0.82 / 0.71 / 0.68 | storage 1.08 / 1.34 / 1.50 (OS reads / request wall) |
| Strata (c) | P1 / S1 / S2 / P512 | | | 983 / 1127 / 1332 / 1273 | 0.50 / 0.43 / 0.42 / 0.38 | 3.26 / 3.16 / 3.21 / 3.41 |

Ours reads 28-36 % fewer file MB per token than Strata on IQ2_XS and 26-35 % fewer on Q8_0, at a higher rate.
Ours has a lower Q8_0 VRAM hit rate (1,199 slots vs Strata's 1,540: ours holds the 14.5 GB device total, and
Strata does not).

## Secondary, non-gating: each engine at its best inside the 16 GiB cap, and our split modes

Run after the gated cycles (`post.sh best split`, `gate.sh 104 ob oc`). The desktop then held 2.0-2.4 GB of VRAM,
so our tiers are smaller than in the gated cycles. n = 2 (best, interleaved) or 1 (splits).

| engine, configuration | S1 | S2 | P512 | P512 prompt tok/s |
|---|---|---|---|---|
| ours, MTP depth 3 + `Q4X_HC_Q8=1` (approximate) | 45.07 / 43.87 | 49.54 / 58.94 | 42.51 / 44.80 | 157.4 / 159.9 |
| Strata (a) + `--prefill 512` (its #669 warning's advice) | 29.68 / 34.08 | 11.25 / 10.49 | 15.84 / 23.50 | 205.9 / 221.1 |

`--prefill 512` does not change Strata's P512 prompt rate here (default (a): 205.7).

| our split | IQ2_XS S1 / S2 / P512 tok/s | IQ2_XS P512 prompt s | Q8_0 P1 / S1 / S2 / P512 tok/s | CPU pool GB/s |
|---|---|---|---|---|
| gpu (the planner's pick) | 24.87 / 16.09 / 14.44 (4,801 slots) | 6.89 | 4.20 / 4.11 / 3.52 / 3.60 (1,096 slots) | - |
| hybrid fixed | 23.01 / 15.29 / 17.49 (4,904) | 4.74 | 4.38 / 4.04 / 3.56 / 3.71 (1,125) | 34.5 / 37.4 |
| cpu | 20.71 / 14.56 / 15.85 (4,905) | 4.64 | 4.11 / 3.93 / 3.39 / 3.65 (1,144) | 39.6 / 41.0 |

With one session each, the splits are within this box's session-to-session spread on Q8_0. On IQ2_XS, gpu leads
on S1 and S2 decode.

## Budgets and configuration

- Files: ISTA IQ2_XS (2 shards), Unsloth Q8_0 (6 shards). Prompts: `strata-data/prompts/prompts.json` (S1 8 ids,
  S2 15, P512 512) and `p1_ours.json` (76-token chat); the Q8_0 sessions read P1, S1, S2, P512 in one session
  (`q8set.json`). Greedy, 128 generated tokens, EOS off, prompt and conversation caches off, context 4096.
- Session: a fresh process, one warm-up pass over the prompts (discarded), one measured pass. Cycle 0 is the
  warm-up cycle (discarded). Cycles 1-6 are measured. Order: even cycles Strata first in each pair
  (`sb ob | oa sa | sc oc | oh`), odd cycles ours first.
- Strata v0.2.19 (engine 0.1.65), rebuilt with `qwen38-bench/strata-build.sh`: the binary is byte-identical to the
  old box's (sha256 `0f92da3a21f7deda`). Its CPU kernels get fixed per-file ISA flags and dispatch at run time
  (`engine/cmake/backends/cpu.cmake:221-230`), so there is nothing CPU-specific to rebuild. The old build dir is
  kept as `build-hip-boxa-8600g`. Configs (a), (b), (c) via `strata-data/scripts/run_qwen.sh`, unchanged:
  `--vram-reserve-mib 3072 --resident-budget-gib 10`, hipBLASLt table, 16G cgroup. On this box its log shows a
  28.5 GB/s PCIe probe, 15 pool workers, VRAM expert caches of 6,918 slots = 9.27 GiB ((b)), 6,221-6,226 = 8.34 GiB
  ((a), the draft head takes the rest) and 1,540 = 7.49 GiB ((c)), and a 10.00 GiB RAM copy (IQ2_XS). For Q8_0 its
  memory guard cut the copy to 8.85 GiB (warm-up cycle) and 8.94 GiB (cycles 1-7). Its sysfs device peak was 15.52 / 15.54 / 16.05 GB
  ((b) / (a) / (c)), above the 14.5 GB that ours is held to.
- Ours: exact default (`Q4X_MISS_SPLIT` from the planner = gpu, prefetch and swaps default, prompt CPU share 1),
  `Q4X_VRAM_GB=9.95` (expert tier <= 9.27 GiB), `Q4X_DEVICE_MAX_GB=14.34` (IQ2_XS) / `14.20` (Q8_0),
  `Q4X_RAM_GB=9.87` (IQ2_XS: 9.99 GiB pinned in total) / `8.85` (Q8_0: Strata's cut copy in the warm-up cycle; 8.97 GiB pinned in total), Strata's
  expert profile on both files, `Q4X_PROFILE_OUT=none`, STAGE_MEM=16G, normal I/O priority. Device peaks: 14.42 /
  14.46 / 14.29 GB (plain / MTP / Q8_0). Tiers 5,174-5,176, 4,534-4,537 and 1,199-1,200 slots.
- SSD slowdown flag: ours, the SSD rate while waiting below 60 % of the engine reader's rate at 6 readers
  (box-a2 sweep: IQ2_XS 2.59, Q8_0 5.29 GB/s). Strata 0.1.65 prints no decode wait on these runs. Its storage reads
  over the request wall time were compared with 60 % of its own median per arm and prompt. No cycle was flagged.
  PC801 temperature peaked at 51.9 C.

## Deviations

1. Q8_0 decode and prefill are gated on cycles 2-7, not 1-6. In the warm-up cycle the desktop grew by 0.16 GB
   during our Q8_0 session, and the device total peaked at 14.60 GB with `Q4X_DEVICE_MAX_GB=14.34`. Cycles 2+ use
   14.20 for Q8_0. Cycle 1's Q8_0 pair still ran at 14.34 (it peaked at 14.41 GB, within budget) and is excluded.
   Extra cycle 7 (ours first) replaces it. With cycle 1 instead of 7 the ratios move by at most 0.012 (P1 1.339, prefill 0.784).
2. Q8_0 sessions read P1 and S1/S2/P512 in one session. The baseline ran them as two Strata sessions.
3. Strata's SSD-slowdown reference is its own median, not the probe (it prints no wait here, and its demand reads
   never reach the probe rate).
4. "MTP, planner's choice": the planner keeps MTP off in R2 with the head given. Its warm-up-cycle session
   (`c0-op`, 5,175 slots) is byte-identical to the plain sessions at 5,175 slots (`c1-ob`, `c3-ob`), so the row
   uses the plain sessions' numbers. The forced depth-3 row is reported next to it.
5. The determinism gate is judged on the last-row logits hash (FNV-1a of the final logits row of each request)
   plus all 128 ids, not on every position's logits. A deliberate mutation (one session's S1 logits hash changed,
   ids unchanged) moves `distinct_logits` from 1 to 2 in the summarizer. In the data, S2 plain shows 1 distinct id
   sequence but 3 distinct logits.

## Files

- `gate.sh` (one session per arm, box snapshot before/after), `gate-cycles.sh` (the interleaved cycles), `post.sh`
  (q8x, mtpdiv, detfix, split, best, od), `kl.sh` (quality gate runs and scoring), `margin.py` (first divergence and
  margin of two logits dumps).
- `gate.json`: the summarizer's output (`tools/qwen4exp_bench.py --gate sessions.jsonl --op-equals-ob --exclude
  c1-oc,c1-sc --extra extra.json`) with per-arm medians, ranges, n, flags, the KL and exactness results, and the
  secondary sessions' per-arm summary. `extra.json`: what was merged in.
- `kl-{q8,iq2}.{txt,json}`: KL scores (per-position arrays dropped).
- Raw data (not in the repo): our bench JSONs and logs under `qwen38-engine/dumps/q11/`, Strata's JSONL and engine
  logs as `strata-data/runs/q11-*`.
