# x6: IQ2_XS P512 prefill on d9228f3, where the time goes (Phase 3B wave 6)

Box A2 (RX 9070 XT, Ryzen 9 9950X, PC801). Gate budgets: `Q4X_VRAM_GB=9.95`, `Q4X_DEVICE_MAX_GB=14.34`,
`Q4X_RAM_GB=9.87` (9.94 GiB pinned), Strata's expert profile, `Q4X_PROFILE_OUT=none`, `STAGE_MEM=16G`, prompts.json
(S1, S2, P512), warm-up + 1 measured pass, 128 tokens. **Every number here is an untimed profile session:**
`ionice -c 3`, n = 1-2, with other lanes' jobs on the box between sessions. CLEAN_BOX never appeared during the lane,
so no timed acceptance ran. `ab.sh` + `abscore.py` are ready for it.

## Profile of d9228f3 (`prof.sh`, `timeline.py`, sessions p1 and p3)

| | p1 (tier 5,126 slots) | p3 (tier 5,416) |
|---|---|---|
| P512 chunk | 2.83 s | 2.78 s |
| read | 10.79 GB | 10.43 GB |
| drive busy (>= 1 read in flight) | 95.6 % | 94.2 % |
| mean reads in flight (16 readers) | 15.2 | 15.0 |
| GB/s while busy | 3.99 | 3.98 |
| host: router wait / expert loop | 1,109 / 1,639 ms | 1,116 / 1,589 ms |
| GPU stream: dense + shared / expert phase | 1,002 / 1,825 ms | 987 / 1,793 ms |

The chunk is drive-bound. The GPU's dense work (about 1.0 s) is hidden under the reads. Expert dequantization is
no longer on the path: the grouped kernels read the experts in place.

- **Queue depth is not the lever** (`drive.sh`, run under the GPU lock so no engine reads at the same time). Random
  520 KiB reads give 2.85-3.47 GB/s at 8-128 threads. In-situ reads already reach 4.0 GB/s, thanks to merged
  requests and locality.
- **Bytes are the lever.** Strata's own counters for the same prompt: request total 12,690 MB, minus decode 6,629 MB
  (jsonl `file_mb`), leaves about 6.1 GB for the prompt (6.3 GB in the warm-up). We read 10.0-10.8 GB.
- **Coverage** (`coverage.py`, p3 union trace). The prompt routes 12,539 experts:
  - VRAM holds 2,171 (of 5,416 slots), the arena 3,684 (of 7,239). 5,066 come from the predicted stream and 1,618
    on demand, plus 518 mispredicted reads.
  - A profile-ranked resident set of the same 12,655 slots would leave 3,656 to read.
  - The measured VRAM plus a profile-ranked arena would leave 3,210-5,181.
- **The predicted stream** (`queued.py`). 9.3 % of it is not routed, and 42 % of its bytes (3.43 GB) are still
  queued when the layer's router ids arrive.
- **MTP arm** (pa-base). The per-token MTP catch-up after the layers takes 101 ms of the 3.18 s chunk.

## Levers tried (same binary per comparison, n = 1-2)

| arm | P512 prompt | read | decode S1 / S2 / P512 tok/s (file MB/token) |
|---|---|---|---|
| d9228f3 behaviour (p3) | 2.783 s | 10.43 GB | 21.76 / 16.86 / 16.77 (37.2 / 63.1 / 60.8) |
| `Q4X_PREFILL_CANCEL=0` (cx0) | 2.772 s | 10.46 GB | 22.29 / 17.16 / 17.10 (37.3 / 63.3 / 60.9) |
| **`Q4X_PREFILL_CANCEL=1`, default (cx1, cx1b)** | **2.631 / 2.641 s** | **9.89 GB** | 22.32 / 17.14 / 17.29 (37.2 / 63.4 / 59.3) |
| + `Q4X_PREFILL_PREDICT_MIN=1` (pm1) | 2.705 s | 10.48 GB | 22.14 / 16.95 / 17.06 |
| arena rank window 32 / 256 / all | 2.759 / 2.718 / 2.682 s | 10.42 / 10.19 / 8.50 GB | all: S2 9.88 (114 MB/t) |
| VRAM rank window 64 / 256 / 1024 / all | 2.745 / 2.665 / 2.419 / 2.410 s | 10.41 / 10.10 / 9.24 / 9.23 GB | 256: S2 16.27 (VRAM share 0.659 vs 0.743); 1024: S2 13.57 |
| both windows all (rv-both) | 2.462 s | 6.73 GB | S2 4.71 (302 MB/t) |
| `Q4X_PREFILL_CPU_SHARE=0.5` (cs50, approximate) | 2.764 s | 10.55 GB | (other texts) |
| cancel on, stream in two submissions by predicted rows >= 3 (r-ps3 / r-ps3b vs r-ps0 / r-ps0b) | 2.691 / 2.614 s vs 2.662 / 2.577 s | 9.67 / 9.32 vs 9.82 / 9.47 GB | equal; reverted (fewer bytes, but slower) |

Q8_0 P1chat76 + S1 (q8c*, `MODEL`=Q8_0, `DEVMAX=14.20`, `RAMGB=8.81` = g5's equal-RAM value, tier 1,405-1,408):
- Cancel on: P1 prompt 6.523 / 6.515 s, 34.55 GB read (1.57 GB never read). Decode P1 4.96 / 4.95, S1 4.81 / 4.81
  tok/s.
- Cancel off: 6.970 / 7.094 s, 36.96 GB. Decode 4.91 / 4.98 and 4.79 / 4.83 tok/s.
- So -7 % on the Q8_0 prompt, with decode equal.

Gate-like tier: r-ps0b had the desktop at 0.95 GB, so the tier was 5,761 slots (g5's ob had 5,745-5,746). There
P512 took 2.577 s = 198.7 tok/s, against g5's 2.68 s at the same tier (n = 1, untimed).

Contaminated and discarded: pm3, ps3, ps0. A Bonsai 27B llama-server (port 18120) woke at about 12:55 and took up
to 8.7 GB of VRAM; the device peaked at 17.04-17.06 GB, and ps0 got a 30-slot tier. `prof.sh` and `ab.sh` now start
a session only while Bonsai is asleep (`/health` not answering), record its state afterwards (`sessions.txt`,
`bonsai_after`), and abscore.py drops the sessions it overlapped.

- **Rank windows** (`Q4X_RAM_RANK_WINDOW`, `Q4X_VRAM_RANK_WINDOW`, default 0). They move prompt bytes only by
  taking slots from the decode working set. The prompt gain and the decode loss grow together. Kept opt-in.
- **CPU share.** It moves GPU and PCIe work, not drive bytes, so it does not help a drive-bound prompt. An exact
  CPU lane would not be the lever on this box either.
- **Cancellation** (`Q4X_PREFILL_CANCEL=1`, the default). It saves 0.19 GB of reads that are never issued. Freeing
  the mispredicted entries also avoids arena evictions inside the prompt. Total: -0.57 GB, -5 % P512, decode
  unchanged. On Q8_0 P1 it gives -7 % (-2.4 GB).

Expected gate effect (an estimate, not measured): g5's ob 2.68 s at -5 % gives about 2.55 s, about 201 tok/s,
against Strata (b) 202.7, so about 0.99x. oa 2.86 s gives about 2.72 s, about 188 tok/s, against Strata (a) 214,
so about 0.88x. **Both rows likely stay short.**

## Correctness (`acc.sh`, ionice, `Q4X_RAM_GB=5`)

acc2 ran on the cancel-on binary `60de1756b781935f` (= 60c5be1). Every check passes:
- **C1** parity: Q8_0 `12429824f2e34af5`, IQ2_XS `6016aeec93501ea8`.
- **C2** default IQ2_XS: S1 `6a48508206a61cdc`, P512 `f76e267c85963417`.
- **C3** with Strata's profile and both windows at 100000 plus both traces: the same S1 and P512 shas.
- **C4** Q8_0 default S1 at `Q4X_VRAM_GB=6`: `04c6fe8e573c34db` (g5 A3).

acc3 re-ran C1-C4 on the final binary `60de1756b781935f`: all pass.

`ctest -R "test_q4x|test_moe|test_quant"` passes 20/20, at 94efd38 and again on the final build (60c5be1 code). test_moe_store passes 10/10 phases at
60c5be1, including [rank] and [cancel].

Mutants, each in a scratch build, reverted:
- rank order inverted: 3 failures.
- window one entry too long: 1 failure.
- cancel ignoring kept experts: 6 failures.
- The missing tag marker (a real bug found on the way) crashed the [cancel] phase.

## Files

- `prof.sh`: one profile session.
- `timeline.py`: per-layer and drive timeline.
- `coverage.py`: tier coverage vs a profile-ranked set.
- `queued.py`: stream reads still queued at router time.
- `drive.sh`: drive probe, with x5's rdprobe.
- `q1.sh`: rank-window arms.
- `acc.sh`: correctness checks.
- `ab.sh` / `abscore.py`: the timed acceptance A/B. Run it with `systemd-run --user --unit x6-ab --collect
  -p MemoryMax=4G bash -c 'for c in 0 1 2 3 4 5 6; do bash ab.sh $c; done'`, then `abscore.py dumps/x6/ab
  --out gate.json`. NEW = `dumps/x6/ntransformer-x6`, BASE = `dumps/x6/ntransformer-base` (d9228f3).
- Raw data: `qwen38-engine/dumps/x6/` (session JSONs, logs, read traces).
