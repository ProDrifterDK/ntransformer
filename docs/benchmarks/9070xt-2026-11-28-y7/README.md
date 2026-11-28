# y7: IQ2_XS decode without MTP (S1, P512) on the fast drive, Box A2, 2026-11-28

Lane y7 (Phase 3B wave 7). Branch `feature/q4x-p3w7-y` from dd36ac8, x7's e47be0d (32 readers) merged at 93d0343.
Final code bcf4cb0. Binary `dumps/y7/ntransformer-y7`, sha256 in `BINARY`. Its rebuild at bcf4cb0 is byte-identical.

**No timed number exists.** CLEAN_BOX never appeared during the lane. Every number below comes from an untimed
`prof.sh` session: gate budgets, `ionice -c 3`, one warm-up pass and one measured pass. `timed.sh` (below) is the
ready-to-run acceptance.

## What Strata (b) does, and what we did (measured)

Strata v0.2.19 with the gate-5 engine log `strata-data/runs/g7-c1-sb.engine.log` and source
`engine/src/core/expert_source.cpp`:
- **VRAM.** A static profile cache of 6,918 slots ("ranked by routing frequency, no eviction"), plus adaptive swaps
  with the RAM copy.
- **RAM.** A static 10 GiB copy, ranked by profile ("7448 of the 23.75 GiB the GPU cache does not hold").
- **Misses.** The CPU pool (15 workers) computes them. Only 0.5-2.8 % of routed experts go over PCIe.
- **File tier.** Unbuffered O_DIRECT reads through Linux AIO (`read_direct`). All of a layer's windows (three per
  expert) go out in one `io_submit`. Windows merge only where they touch. 
- **No read-ahead.** The routing-aware look-ahead and the io prefetch are off when reads are unbuffered ("not with
  unbuffered reads"), so (b) reads only on demand.

**Per-token cost from gate 5's medians.**
- Strata (b) S1 / S2 / P512: 39.5 / 70.0 / 45.2 ms per token, at 41.6 / 110 / 51.8 file MB per token.
- A linear fit gives t = 20.9 ms + 0.446 ms/MB. It reproduces P512 within 1.2 ms.
- Ours: t = work + wait, with a wait of 0.45-0.47 ms/MB (16.15 ms for 34.2 MB on S1, 25.5 for 56.0 on P512).

The drive therefore costs both engines the same per MB. Strata's fixed part is smaller (S1: 23.6 ms of work against
about 20.9), and on P512 it reads fewer MB per token (51.8 against 56.0). That is why the faster drive helped Strata
more: a larger share of its token was reading.

**Our read trace** (`Q4X_READ_TRACE`, `reads.py`, `busy.py`; p-def, q8*-g: the gated behaviour).
- A decode demand batch is a median of 3 requests and 1.52 MB. It takes 758-818 us, about 2.0 GB/s.
- During P512 decode the drive is busy 50 % of the time, at 2.18 GB/s with 2.3 reads in flight. It sits idle while
  the GPU computes.

**Why `Q4X_PREFETCH=1` (Q10) helped only a little.** `contend.py` on p-pf / q2a-c0 shows two problems:
- Its next-layer reads compete with the next layer's demand reads. A one-expert demand batch takes 773 us with no
  prefetch read in flight, but 1,401-1,736 us with 5-6 or more in flight. Reads are never preempted, and the drive
  shares its bandwidth among them.
- Its wrong guesses (precision outside VRAM 0.408; by rank 0.72 0.65 0.59 0.52 0.46 0.41 0.34 0.29 0.26 0.21) stay
  in the arena's admission part. After a prefetching decode, the next P512 prompt read 9.58 -> 9.84 GB.

**`Q4X_READ_CHUNK_KB=0` (adaptive chunks) cut the demand latency** (one 1.52 MB batch: 758 -> 609 us). But it also
turned off merged reads for the prompt's stream batches and prefetches, so the P512 prompt took 3.03 s instead of
2.40 s.

## Changes (lean: the existing reader, store and prefetch, read differently)

| commit | what |
|---|---|
| 9a8d006 | `Reader::set_prefetch_cap` (PREFETCH requests in flight; DEMAND/PLE still take any idle reader). A normal demand batch that routes an expert whose prefetch reads are still queued moves them to DEMAND (`promote_prefetches`). Single-slot prefetch requests are now tagged like merged ones. Adaptive chunks apply to normal batches only: stream batches and prefetches merge as without chunking. |
| 35bde10 | `Q4X_PREFETCH_INFLIGHT` (default 2, set only inside `Engine::step()`, 0 outside it, so prefill keeps every reader). `Q4X_PREFETCH_K` (diagnostic; the default 10 measured best). Precision by rank in the stats line. |
| b1b404e | The planner turns next-layer prefetch on by default when the plan has an SSD tier, experts of at most 3 MB and MTP off (`Q4X_PREFETCH=0/1` override). The prediction is read transient, in rank order. At the layer's readback, `ExpertStore::drop_predicted` drops the predicted experts the layer did not route: landed ones are freed, queued ones are never read. `cancel_prefetch`'s body is shared (`drop_transient`). |
| bcf4cb0 | `Q4X_READ_CHUNK_KB` unset: adaptive decode chunks in the same regime, else -1 (one request per matrix, the old default). -1 can be given explicitly. |

All of it is timing only (I7): no lane, no VRAM decision and no bit depends on the RAM-vs-SSD state or on read
timing. Q8_0 (experts over 3 MB) and every MTP plan keep the old read behaviour.

## Untimed results (`summary.py` -> `untimed.json`; medians, n sessions)

| arm | S1 tok/s (work / wait ms, MB/t) | S2 | P512 | P512 prompt s |
|---|---|---|---|---|
| gated d46fb77 (n = 3) | 24.61 (23.8 / 16.4, 35.1) | 18.95 (25.3 / 27.0, 60.7) | 19.08 (26.1 / 25.8, 57.0) | 2.397 |
| **y7 bcf4cb0 (n = 7)** | **26.97** (25.0 / 11.6, 56.2) | **20.76** (26.5 / 21.2, 91.9) | **21.29** (27.6 / 18.8, 86.4) | **2.277** |
| y7 with the old read defaults (n = 3) | 24.63 | 18.97 | 19.13 | 2.313 (x7's 32 readers) |
| MTP depth 3: y7 / gated (n = 2) | 32.12 / 32.16 | 25.20 / 25.20 | 25.26 / 25.14 | 2.434 / 2.545 |
| Q8_0 S1 / S2: y7 / gated (n = 2) | 4.96 / 4.90 | 3.63 / 3.75 (one y7 run had a 74.8 ms work spike; the other 3.78) | - | - |

- y7 against gated: S1 +9.6 %, S2 +9.5 %, P512 +11.6 %.
- Projected onto gate 5 (gate-5 ob medians times these ratios, against Strata (b)'s gate-5 medians):
  - S1 1.079x, S2 1.479x, P512 **0.975x**;
  - geomean 1.159 (row 1.3x);
  - P512 prompt about 1.006x.
- The P512 decode row would still miss by about 2.5 %.
- Outputs: every arm gave one distinct output per prompt across its sessions.
- The P512 prompt counters went back to the gated level (read 9.60 GB; VRAM 2,305 / RAM 8,754 / SSD 1,480 experts).

**Drive in P512 decode** (q8a-y): busy 79 % (gated 50 %), 4.5 reads in flight, still 2.31 GB/s while busy.
A one-expert demand batch with no prefetch read in flight now takes 578 us (chunked); with 2 in flight it takes
852 us.

## Levers measured and not kept

- Prefetch cap 1: SSD wait went up (15.0 -> 17.2 ms on S1) because demand waited on capped queued prefetches. That
  is what led to the promotion. Cap 3 measured no better than cap 2.
- `Q4X_PREFETCH_K` 3 or 5: the misses' bytes fell, but so did tok/s (S1 25.2-25.6 against 26.1-26.3 at 10).
- Taking the prediction right after `begin_layer` (temporary `Q4X_PREFETCH_EARLY`): no gain, removed.
- Deferring `drop_predicted` to the router spin (v9): queued wrong guesses got read (S2 102 vs 92 MB/t, -4 to -6 %).
  Reverted.
- Tier knobs (q9: `Q4X_SWAP_EVERY=8`, `SWAP_MAX=192`, `VRAM_PROT` 50/90, `RAM_PROT` 25/75): within noise, except
  `Q4X_VRAM_PROT=90`. That gave S1 28.04 / 28.32 (+4-5 %), S2 -2 to -3 %, and P512 20.41 / 21.66 (noisy). It is a
  global VRAM-policy default (MTP and Q8_0 rows too), so it is left as the next lever and not changed here.
- Adaptive chunk floor 64 KiB instead of 128 (scratch build, q11): worse. SSD wait went 11.4 -> 13.4 ms on S1 and
  18.5 -> 21.9 ms on P512 (S1 25.46 / 26.31 against 27.04 tok/s). Kept at 128 KiB.

## Correctness

- `acc.sh` on the final binary (`dumps/y7/acc8/acc-v8.out`), every check passing:
  - C1 parity: Q8_0 `12429824f2e34af5`, IQ2_XS `6016aeec93501ea8`, the latter with prefetch on (2,054 requests
    promoted);
  - C2 IQ2_XS default S1 `6a48508206a61cdc`, P512 `f76e267c85963417`;
  - C4 Q8_0 default `04c6fe8e573c34db`;
  - C5 prefetch off / cap off / chunks on all give the default's S1 sha.
- `ctest -R "test_q4x|test_moe|test_quant"` on HIP: 20/20 (`dumps/y7/ctest-v8.out`).
- New test phases:
  - `[reader]` cap block (test_q4x_streamer): the cap is held, DEMAND is not held behind it, no lost wakeup, the
    destructor drains, cap 0 is unlimited;
  - `[promote]` and `[drop_predicted]` (test_moe_store);
  - the prefetch default and overrides (test_moe_planner).
- Mutants, caught, then reverted (`dumps/y7/mutants/`):
  - the cap ignored: 2 FAILs;
  - decode prefetch in offset order and merged: 6 FAILs;
  - a stream-batch call, which is equivalent to no promotion: 3 FAILs.
- Builds: HIP and CUDA (compile-only) rc 0, no warnings in the touched files.

## Ready-to-run timed acceptance

`systemd-run --user --unit y7-timed --collect -p MemoryMax=14G bash timed.sh`
1. Checks both binaries' sha.
2. Waits for CLEAN_BOX.
3. Runs `drive-probe.sh y7-start`.
4. Runs `cycles.sh 0..6` (cycle 0 discarded). Each cycle runs `sb ob yb | sa oa ya | sc oc yc`, reversed every
   cycle. Strata runs first in each triple. Ours are pinned per session to the partner's RAM copy (gate 5's
   `gate.sh` as `ab.sh`).
5. Runs `drive-probe.sh y7-end`.
6. Runs `score.py`, which gives:
   - yb/sb (S1, S2, P512, geomean), ob/sb, ya/sa, oa/sa, yc/sc, oc/sc;
   - y7 against gated per row;
   - P512 prompt yb/sb.

`score.py` on gate 5's data reproduces its rows (0.985 / 1.350 / 0.874, geomean 1.051, prompt 0.955). About
2 h 20 min of GPU.

## Files

- `prof.sh`: one untimed session.
- Queues: `queues/` (copies of `dumps/y7/q*.sh`, `final-corr.sh`).
- `reads.py`, `contend.py`, `busy.py`: read-trace analysis.
- `table.py`, `summary.py` (-> `untimed.json`).
- `acc.sh`: correctness.
- `ab.sh`, `cycles.sh`, `timed.sh`, `score.py`, `memwait.sh`: the timed A/B.
- Raw data: `qwen38-engine/dumps/y7/` (session JSONs, `.err` logs, step logs, read traces, `sessions.txt`).
