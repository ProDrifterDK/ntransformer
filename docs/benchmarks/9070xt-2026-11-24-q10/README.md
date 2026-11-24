# Q10: next-layer prefetch and adaptive read chunking on the RX 9070 XT (2026-11-24)

Row Q10 of DESIGN-v2b: predict layer l+1's experts during layer l, read them into the RAM arena with
`ExpertStore::prefetch`, log the prediction precision, split reads when a miss finds idle readers; keep
it only if decode improves by at least 5 % on both files. **Result: kept opt-in, off by default.**
IQ2_XS gains (S2 +27 %, S1 +3 %), Q8_0 loses 20-22 % (geomean; its SSD is the bottleneck and about
half of the prefetched bytes are wrong guesses). Adaptive chunking alone is within noise on IQ2_XS
(+2 %) and loses on Q8_0 (-14 %).

## What runs

- `Q4X_PREFETCH=1` (only when the plan has an SSD tier): right after layer l's router, the GPU applies
  layer l+1's router to layer l's FFN input m2 (`launch_f32_gemv` + `launch_router_topk` with the
  logits taken as scores, so no softmax), and the top-k kernel writes the ids to a second tagged host
  mailbox (wp2's format, its own device counter). `NextLayerPrefetch` (`src/model/qwen4exp/
  q4x_prefetch.{h,cpp}`) reads it without blocking and hands the ids to `ExpertStore::prefetch`
  (PREFETCH priority, never evicts a busy or claimed slot, never touches VRAM membership).
  When it is read (v3, the committed code): right after `begin_layer` when every expert of the batch
  is already usable; otherwise once the layer's last miss has landed (a prefetch read in flight is
  never preempted, so issuing it earlier delays the layer's own misses); and, if still pending, at the
  next layer's readback and while the host spins for that router. At layer l+1 the prediction is
  scored against the routed ids.
- Stats line (and so the bench JSON's `stats_line_last`): `prefetch: <taken> of <expected> predictions
  in time, precision <p> (outside VRAM <q> of <n> ids), reads issued, skipped, dropped, demand waits on
  a prefetch`. Precision = share of predicted ids routed at the predicted layer; "outside VRAM" = the
  same over the ids not in VRAM when the prediction was taken (the ones the store may read).
- `Q4X_READ_CHUNK_KB=0`: adaptive chunking in `ExpertStore` (`ExpertStoreConfig::chunk_min`, 128 KiB
  here): a demand miss submitted while the store has fewer reads in flight than reader threads has each
  part split into about idle / parts pieces. Unset: one request per matrix (as before); N > 0: fixed
  N KiB pieces (as before).
- Both change only which tier holds an expert when and how it is read; the lanes and the bits do not
  depend on that (I7 rule 1).

## Correctness (S1, 32 tokens, every position's logits, `Q4X_VRAM_GB=8 Q4X_RAM_GB=5`, ionice idle)

`correct.sh` + `prefetch_check.py` (K1 prefetch+chunking run = run without, K2 the fx2/wp2/q9 shas,
K3 precision > 3 x chance (10/512), K4 0 non-finite):

| run | sha256 (16) | prediction (decode phase) |
|---|---|---|
| Q8_0 gpu `Q4X_ACT_Q8=1` | `12429824f2e34af5` | - |
| same + `Q4X_PREFETCH=1 Q4X_READ_CHUNK_KB=0` | `12429824f2e34af5` | 1457/1457 in time, precision 0.682, outside VRAM 0.539 |
| IQ2_XS gpu `Q4X_ACT_Q8=1` | `6016aeec93501ea8` | - |
| same + prefetch + chunking | `6016aeec93501ea8` | 1457/1457, 0.700, outside VRAM 0.493 |
| IQ2_XS hybrid (CPU lane) | `a14dcb52dc5a79e6` | - |
| same + prefetch + chunking | `a14dcb52dc5a79e6` | 1457/1457, 0.671, outside VRAM 0.523 |

The hybrid sha equals q9's (I7 with swaps), now also with prefetch changing RAM-vs-SSD membership.
Every A/B request below generated the same ids in every config (ab_sum.py C1).

## A/B protocol

Strata's budgets: `gpu-test-mem.sh STAGE_MEM=16G`, `Q4X_VRAM_GB=9.95` (VRAM tier 1,394 Q8_0 /
~5,780 IQ2_XS slots), `Q4X_DEVICE_MAX_GB=14.45`, `Q4X_RAM_GB=10` (pinned 10.06 GiB), gpu split, swaps
16/96, `Q4X_PROFILE_OUT=none`; IQ2_XS with Strata's `expert-profile.bin`, Q8_0 with no profile.
Normal I/O priority. One process per run: warm-up pass (discarded) + 1 measured pass. IQ2_XS: S1/S2/
P512, 128 tokens; Q8_0: S1/S2, 48 tokens. Configs from env on frozen binaries: OFF (default), CH
(`Q4X_READ_CHUNK_KB=0`), P1C / P2C / P3C (prefetch + chunking: v1 issues the prediction as soon as
it is read, v2 defers it past the layer's demand reads, v3 = v2 + pending predictions taken at the next
readback; v3 is the committed code). Order rotated per cycle; IQ2_XS 6 cycles of OFF, 3 of each other
config; Q8_0 4 cycles of OFF, 2 of each other config. Load average 6.4-12 (one other lane, q8c, ran Q8_0 jobs on the same GPU lock
between my runs); my own builds overlapped IQ2_XS cycles 1-2 (logged in the queue logs).

## Results (medians of the measured pass; tok/s, work ms/token, SSD wait ms/token, file MB/token)

See `ab-summary.json` for every run. Ratios are medians vs OFF.

IQ2_XS:

| config | S1 | S2 | P512 | geomean vs OFF |
|---|---|---|---|---|
| OFF (n=6) | 25.68 / 27.2 / 11.2 / 27.6 | 14.96 / 32.9 / 33.1 / 61.9 | 23.90 / 28.3 / 12.6 / 14.5 | 1 |
| CH | 25.59 (0.997) | 14.55 (0.972) | 26.11 (1.093) | 1.019 |
| P1C | 26.54 (1.034) | 16.44 (1.098) | 33.63 (1.407) | 1.169 |
| P2C | 26.39 (1.028) / 28.4 / 8.8 / 38.3 | 18.96 (1.267) / 31.4 / 20.8 / 85.0 | 23.96 (1.002) | 1.093 |
| P3C | 26.47 (1.031) / 28.4 / 8.9 / 39.6 | 18.99 (1.269) / 31.4 / 20.5 / 87.4 | 33.53 (1.403) | 1.224 |

P512 is bimodal on this box in every config (runs at either ~23 or ~33 tok/s: OFF 21.2, 32.3, 23.2,
23.0, 33.4, 24.6), so its medians over 3 runs decide nothing; S1 and S2 are stable. S2 (the most
SSD-bound prompt) is the clear signal: SSD wait 33.1 -> 20.5 ms/token, +27 % tok/s, at the price of
+40 % file bytes. The prediction costs about 1.2 ms/token of work (two launches per layer).

Q8_0:

| config | S1 | S2 | geomean vs OFF |
|---|---|---|---|
| OFF (n=4) | 3.743 / 69.2 / 196.5 / 621.8 | 2.514 / 90.0 / 306.6 / 903.5 | 1 |
| CH (n=2) | 2.814 (0.752) | 2.457 (0.977) | 0.857 |
| P2C (n=2) | 3.066 (0.819) / 96.2 / 229.8 / 890.6 | 1.845 (0.734) / 98.0 / 443.0 / 1519.0 | 0.775 |
| P3C (n=2) | 3.143 (0.840) / 94.0 / 224.7 / 892.4 | 1.928 (0.767) / 120.6 / 396.8 / 1519.0 | 0.803 |

Q8_0 decode waits on the SSD for 70-80 % of the token already; precision outside VRAM is 0.51, so
half of the prefetched bytes (file MB/token 904 -> 1,519 on S2) compete with demand reads for the
same bandwidth.

Precision (decode, the P512 request for IQ2_XS, S2 for Q8_0, from the stats line): IQ2_XS 0.695-0.708
overall, 0.34-0.39 outside VRAM; Q8_0 0.552, 0.514 outside VRAM. v1/v2 took 42-50 % of the IQ2_XS
predictions in time (the host often finished a layer before the prediction landed); v3 takes 100 %.

## Decision

The row's bar (>= 5 % on both files) is missed on Q8_0 (prefetch -20 to -22 %, chunking -14 %, geomeans), so
both stay off by default: `Q4X_PREFETCH` must be `1` explicitly, and `Q4X_READ_CHUNK_KB` unset reads
one request per matrix. For IQ2_XS at Strata's budgets `Q4X_PREFETCH=1` is the faster setting on S2
(+27 %) and S1 (+3 %); Q11 should measure it on the idle box.

Next steps (not done here): gate prefetch by SSD headroom (off when the demand reads alone keep the
SSD busy, as on Q8_0), prefetch only the higher-ranked predictions (precision per rank is not logged
yet), and revisit P512 once its bimodality is understood.

## Files

`bench1.sh` (one run), `correct.sh` + `prefetch_check.py` (shas and precision checks), `queue.sh`
(correctness, ctest, OFF/CH/P1C/P2C A/B) and `queue3.sh` (v3: correctness, OFF/P3C A/B), `ab_sum.py`
(medians, ratios, checks C1 identical ids across configs and C2 precision > 3 x chance in every
prefetch run), `ab-summary.json`.
