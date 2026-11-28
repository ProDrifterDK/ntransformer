# x7: IQ2_XS P512 prefill on the fast drive, Strata's expert reads vs ours (Phase 3B wave 3)

Box A2 (RX 9070 XT, Ryzen 9 9950X, PC801 on the rewritten model files). Gate budgets as gate 5: `Q4X_VRAM_GB=9.95`,
`Q4X_DEVICE_MAX_GB=14.34`, `Q4X_RAM_GB=9.87` (9.94 GiB pinned), Strata's expert profile, `Q4X_PROFILE_OUT=none`,
`STAGE_MEM=16G`, prompts.json (S1, S2, P512), warm-up + 1 measured pass, 128 tokens (`prof.sh`).
**Every number here is untimed** (`ionice -c 3`, n = 1-2 per arm, other lanes' engines between sessions, load 6-15).
CLEAN_BOX did not appear during the lane; `timed.sh` (+ `ab.sh`, `abscore.py`) is the ready-to-run acceptance.

Drive probes (`drive-probe.sh`, random 520 KiB O_DIRECT reads at 8 / 16 / 32 / 64 / 128 threads, GB/s):
x7-start 08:52 3.27 / 3.44 / 3.32 / 4.01 / 3.91, 2068 KiB 5.93; x7-p1end 08:55 3.27 / 3.44 / 4.21 / 3.11 / 3.07,
2068 KiB 5.93 (gate 5: 3.26 / 3.44 / 3.31 / 3.11 / 3.07). The fast state held.

## Where our P512 chunk goes (gated binary 2e21ae50, `gaps.py`, `timeline.py`)

| | base1 | base2 |
|---|---|---|
| chunk | 2.395 s | 2.367 s |
| read | 9.45 GB (16,107 requests) | 9.44 GB |
| drive busy / GB/s while busy | 91.9 % / 4.29 | 92.0 % / 4.33 |
| reads in flight (16 readers) | 16 for 2,097 of 2,367 ms | same |
| drive idle | 193 ms | 189 ms: 34 ms at the chunk start, the rest in the router waits of layers 1-8 |
| host router wait / expert loop | 1,047 / 1,254 ms | 1,060 / 1,230 ms |
| GPU dense / expert phase | 869 / 1,517 ms | 867 / 1,497 ms |
| demand / stream bytes | 2.13 / 7.31 GB | |

The chunk is drive-bound in layers 9-47 (the queue is always full) and GPU-bound in layers 0-8 (dense 22-57 ms per
layer, the drive has only 80-140 experts per layer to read there). Host inputs (PLE rows, embeddings) take < 1 ms in
the measured pass (24.7 ms in the warm-up pass: PLE LRU misses).

## Strata's prompt path vs ours (Strata v0.2.19 source + its g7 engine logs on the same prompt)

| | Strata (b) | ours | cost to us (measured) |
|---|---|---|---|
| prompt file bytes (P512) | 6.07-6.45 GB (engine log 'expert reads' minus decode `file_mb`, g7 c1-c6) | 9.44-9.61 GB | ~3.2 GB = ~0.75 s of drive at 4.3 GB/s: the whole gap and more |
| why: tier contents at the prompt | VRAM and RAM copy are profile-ranked and static (`PROFILE ... no eviction`, RAM copy by profile rank; adaptive swaps only exchange the two), minus 2,910 VRAM slots lent to the prompt ring | VRAM SLRU + arena SLRU (profile part 0 %) hold the decode working set: they cover 6,383 of the prompt's 12,539 routed experts (VRAM 2,351, arena 4,032) | a profile-ranked set of our 13,030 slots would cover 9,085 (`coverage.py`); x6 measured that holding them costs S2 decode one for one (VRAM rank window 256: P512 -4 %, S2 -3.5 %) |
| request size / merge | per stager claim up to 8 blobs, every role slice one window, sorted, merged only where windows touch (`read_direct`, Linux; Windows merges 1 MiB gaps) | the same rule (`submit_batch`, touching spans, 4 MiB cap) | none; filling 1-expert gaps would read +14 % bytes for a 592 -> 809 KiB mean (`gapsim.py`), not tried |
| queue depth | from the source (not logged): 32 stager threads when the source copies blobs out of the GGUF, a ring of 4 x 32 pinned blobs, each claim of up to 8 blobs one `io_submit` of its windows (kernel AIO) | 16 reader threads, one synchronous `pread` each | 16 vs 32 readers: 4.29-4.33 vs 4.50-4.52 GB/s while busy, chunk -3.5 % (closed: kReadersDefault 32) |
| next-layer reads | a 512-token chunk is below `stream_all_min()` (2,304 with the CPU share on: 'shorter chunks run ... on the staged fused entry'), so it takes the per-layer staged walk: a layer's non-resident experts go to the stager after its routing, in id order; the cross-layer warmer is opt-in (`STRATA_PREFILL_WARM`) | layer l + 1's router on layer l's rows, 88-90 % of the stream routed, cancel of the rest | ours is ahead here |
| CPU share | on by default for chunks <= 2304 tokens (approximate) | opt-in (exact default); x6: no gain when drive-bound | none on time |

## Levers measured (same binary per comparison, tier 5,670 slots unless noted)

| arm | P512 chunk | read | idle | decode S1 / S2 / P512 tok/s |
|---|---|---|---|---|
| 16 readers (gated binary b16a / b16b; v1 Q4X_READERS=16 v1r16b) | 2.391 / 2.411 / 2.411 s | 9.58 GB | 176-193 ms | 24.56 / 19.00 / 19.03 |
| **32 readers (v1da, v2d, v3da, v3db)** | **2.304 / 2.310 / 2.308 / 2.305 s** | 9.61 GB | 184-190 ms | 24.72 / 19.10 / 19.21 |
| 48 readers (r48a / r48b, gated binary) | 2.401 / 2.396 s | 9.62-9.70 GB | 167-171 ms | 24.49 / 18.92 / 19.05 |
| `Q4X_PREFILL_RING_MB=2048` (ring2a / b) | 2.399 / 2.433 s | 9.57-9.59 GB | | equal |
| far stream, rows >= 2 (v2fara, v1fara/b) | 2.312 / 2.307 / 2.313 s | 9.87-9.88 GB | 109-124 ms | equal |
| far stream, rows >= 8 (v3f8a / v3f8b) | 2.308 / 2.305 s | 9.67-9.68 GB | 129-147 ms | equal |
| `Q4X_PREFILL_PREDICT_MIN=4` (v3pm4b, x7pm4a vs v3db, x7pm2a; v3pm4a at 5,372 slots) | 2.280 / 2.299 s vs 2.306 / 2.313 (2.318) | 9.29 vs 9.61 GB | 195-206 ms | equal; but S1 / S2 prompts 0.296-0.300 / 0.505-0.512 s vs 0.280-0.281 / 0.465-0.469 |
| Q8_0 P1chat76 + S1, `PREDICT_MIN` 4 vs 2 (q8pm4a vs q8pm2a / q8pm2b, 1,403 slots) | P1 prompt 5.445 vs 5.559 / 5.679 s | | | decode equal |

Far stream (rejected, removed; diff in `dumps/x7/far-rejected.diff`): layer l also ran layer l + 2's router on its
rows and submitted those experts at layer l + 1's router wait once the reader queue was empty. Precision by predicted
rows: 72 % at 2-3, 83 % at 4-7, 92 % at 8-15, 95 % at 16+. It filled 40-80 ms of the early idle but saved nothing:
the early layers are GPU-bound and the experts it reads early would have been read in those same unsaturated layers;
the saturated layers 9-47 are 8+ layers away from any idle time.

`PREDICT_MIN=4` reads 3.3 % fewer bytes and is 0.6-1.1 % faster on P512 (2-4 % on Q8_0 P1), but it slows the short
S1 / S2 prompts by 7-9 % (their 8-15 rows rarely give an expert 4 predictions). Not flipped: within noise on the row,
and a chunk-size-dependent threshold is more logic than ~1 % buys. It stays a one-variable arm for the timed run.

## Correctness (`acc.sh`, binary 19f8b7bef929269a = e47be0d, `dumps/x7/acc.out`)

All pass: parity Q8_0 `12429824f2e34af5`, IQ2_XS `6016aeec93501ea8`; default IQ2_XS S1 `6a48508206a61cdc`, P512
`f76e267c85963417`; Q8_0 default `04c6fe8e573c34db`; Q4X_READERS=16 and the traces give the same S1 / P512 bytes;
`ctest -R "test_q4x|test_moe|test_quant"` on HIP 20/20. HIP and CUDA builds rc 0, no warnings in the touched files.

## Result

kReadersDefault 16 -> 32 (`moe/planner.h`, e47be0d): P512 chunk ~2.39-2.41 -> ~2.30-2.31 s at equal tier, ~222 tok/s
untimed vs Strata (b)'s gate-5 median 225.85 and (a)'s 238.60. Expected timed ratios ~0.98 (b) and ~0.88-0.90 for
the MTP arm vs (a) (oa read 10.23 GB at 5,132 slots in gate 5). The remaining gap is bytes: Strata's static
profile-ranked tiers cover ~3,000 more of the prompt's experts than our recency tiers, which are what our S2 decode
(1.35x Strata) lives on.

## Files

- `prof.sh` profile session; `summ.py` one line per session; `gaps.py` drive idle gaps, in-flight histogram, request
  service times; `gapsim.py` gap-merge simulation on the union trace; x6's `timeline.py` / `coverage.py` reused.
- `acc.sh` correctness (parity shas, default shas, reader count bit-invariance, ctest).
- `timed.sh` + `ab.sh` + `abscore.py`: the timed interleaved A/B against Strata (b) / (a) / (c) and the gated binary.
