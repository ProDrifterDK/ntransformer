# qwen4exp decode on the RX 9070 XT, 2026-11-22 (T2.3)

Decode throughput of the ntransformer `qwen4exp` engine (Qwen3.8-Flash-Next, Q8_0, 188 GB)
against llama.cpp Vulkan on the same file, same prompt and same box.

- Box: Ryzen 5 8600G (6C/12T), 30 GiB RAM shared with a live desktop, RX 9070 XT 16 GB (also
  drives the display), Kingston NV3 NVMe (DRAM-less; it is also the boot drive).
- Model: `Qwen3.8-Flash-Next-Q8_0` (unsloth, 6 splits, sha256-verified).
- Ours: `feature/qwen4exp` at `15b20a4`, HIP build (ROCm 10.2, gfx1201). Expert tiers:
  VRAM 8 GB (1531 slots, SLRU protected 75 %), pinned RAM 7 GiB (1435 slots, protected 50 %),
  6 reader threads, one O_DIRECT request per expert matrix (`Q4X_READERS=6 Q4X_READ_CHUNK_KB=0`).
  Default f32 activations, greedy.
- llama.cpp: `llama-inkling2-opt-vulkan` (b12628-1d0ead0a5), `llama-cli -dev Vulkan0 -ngl 99
  -ncmoe 48 -fa 1 --temp 0 --ignore-eos -c 4096 -t 6 --no-warmup`.
- Prompt: one 76-token chat prompt (system + "Explain how a hash table works, including
  collision handling and resizing, and then write a complete Python implementation with
  comments." + `<think>`). llama-cli renders it with the model's template. Ours gets the same
  76 ids from the oracle's `llama-tokenize`; the count and the rendered tail match.

## Files

| File | Content |
|---|---|
| `bench.json` | every run (tok/s, prompt time, tier hit rates, NVMe GB/s, VRAM and RAM peaks, NVMe temperature) and the per-group medians, written by `tools/qwen4exp_bench.py` |
| `sweep-steps.tsv` | reader / request-size sweep and the pipelining A/B: per run decode tok/s, s/step, router-sync s/step, expert-wait s/step, NVMe GB per token, NVMe GB/s while waiting |
| `cache-replay.json` | the engine's routing trace (128 decode tokens) replayed through the T0.4 simulator at the same tier sizes |
| `t04-at-our-tiers.json` | the T0.4 2,749-token trace replayed at the design tiers and at these tiers, at 4.3 and 3.34 GB/s |
| `parity-after.json` | sha256 of the S1-S5 `Q4X_ACT_Q8=1` logits after this change against T2.2's |
| `scripts/` | the bench driver, run wrappers and sampler used here |

## Headline

Medians of 6 interleaved runs per configuration (ours, then llama.cpp, alternating), the
warm-up pair discarded:

| | ours | llama.cpp | ratio |
|---|---|---|---|
| steady, 128 decode tokens | **3.02 tok/s** | **1.37 tok/s** | **2.21 x** |
| steady, ours' tail after decode step 32 | 3.13 tok/s | | 2.29 x |
| cold start, first 32 decode tokens | **2.56 tok/s** | **1.31 tok/s** | **1.96 x** |

Per run: ours steady [3.0585, 2.6359, 3.0948, 2.9823, 3.0933, 2.6767], llama.cpp steady [1.3522, 1.3529, 1.3808, 1.4569, 0.756, 1.4406]; ours cold [2.3827, 2.4427, 2.6711, 2.9277, 2.2906, 2.8269], llama.cpp cold [1.2667, 1.271, 1.2767, 1.3352, 1.4179, 1.4853] tok/s.

The 76-token prompt took a median 29.5 s for ours, fed token by token (batched prefill is
Phase 3), against 65.5 s for llama.cpp's batched prompt pass.

## 1. Reader count and queue depth

Each reader thread runs one synchronous `pread` at a time, so the device queue depth equals
the reader count. The request size is the other knob: `Q4X_READ_CHUNK_KB` splits each 1.74 MB
expert matrix into smaller requests. All runs: the bench prompt plus 32 decode tokens. Pass 1
used the 9 GB tier request (capped to 8.33 GB by the 14 GB device rule), pass 2 the final 8 GB
tier, two interleaved repetitions. "GB/s in wait" is the NVMe bytes of the decode steps over
the time the host spent waiting for experts.

| readers (QD) | request | pass 1 tok/s (GB/s in wait) | pass 2 rep 1 | pass 2 rep 2 |
|---|---|---|---|---|
| 4 | 1.74 MB | 2.64 (3.10) | 2.79 (2.91) | 2.84 (2.97) |
| **6** | **1.74 MB** | **2.85 (3.10)** | **2.87 (3.00)** | **2.90 (3.04)** |
| 8 | 1.74 MB | 2.31 (2.53) | 2.45 (3.03) | 1.73 (1.70) |
| 12 | 1.74 MB | 2.30 (2.41) | | |
| 4 | 256 KiB | 2.61 (2.84) | | |
| 6 | 256 KiB | 2.70 (2.91) | | |
| 6 | 512 KiB | | 1.58 (2.30) | 1.04 (0.99) |
| 8 | 128 KiB | 2.20 (2.47) | | |
| 8 | 256 KiB | 2.24 (2.33) | | |
| 8 | 512 KiB | 2.80 (3.03) | 2.42 (2.46) | 1.12 (1.08) |
| 12 | 256 KiB | 2.76 (2.98) | 2.29 (2.32) | 1.02 (1.01) |

Result: 6 readers with one request per expert matrix (QD 6, 1.74 MB) is the fastest setting
and the only one that held up in both passes: 2.85-2.90 tok/s, 3.0-3.1 GB/s in wait. More
readers or smaller requests do not raise throughput on this DRAM-less drive, and they make it
less stable. The 1.0-1.7 GB/s runs of pass 2 are the drive slowdown described in section 6.

Repack gate (DESIGN 2.3): 1.74 MB reads at QD 6 deliver 3.0 GB/s inside the engine against
3.34 GB/s raw (the Phase 0 O_DIRECT measurement on real expert slices). The gate's 3.8 GB/s is
above what this drive delivers at any request size, so a repack (one 5.2 MB read per expert)
could gain at most the 3.0 -> 3.34 GB/s gap, about 10 %. It also needs 128 GB of free space,
and the drive has 62 GB. **Decision: no repack.** The cheaper lever is the idle time between
layers (section 5).

## 2. Pipelined arrival

Once the router's ids for a layer are known, `begin_layer` reserves a VRAM slot for every
expert, so the whole pointer table is uploaded before any miss lands. Then:

1. Experts resident in VRAM are computed at once (runs of consecutive slots share one launch).
2. The shared expert runs next (it needs only the layer input).
3. Then the experts whose RAM-tier H2D is already queued.
4. Then each NVMe miss, as soon as its last matrix is copied.

The streamer copies each matrix (gate, up, down) to VRAM as soon as its own reads land, not
when the whole expert is in. Each expert writes only its own slot rows, and the weighted sum
runs in top-k order. The logits are therefore bitwise identical to the all-at-once order:
S1-S5 `Q4X_ACT_Q8=1` sha256 equal T2.2's (`parity-after.json`, three builds and read
configurations).

A/B (6 readers, 1.74 MB requests, 3 interleaved repetitions of 32 decode tokens; these ran
during the drive slowdown, so tok/s is noise-bound):

| variant | exposed GPU tail per token (router sync) | spread | tok/s median |
|---|---|---|---|
| pipelined + per-matrix H2D (default) | **41.4 ms** | 41.0-41.7 | 1.79 |
| per-matrix H2D only (`Q4X_PIPELINE=0`) | 48.7 ms | 48.6-48.9 | 1.84 |
| pipelined only (`Q4X_PART_H2D=0`) | 56.1 ms | 55.8-56.3 | 1.70 |
| neither (the T2.2 order) | 56.1 ms | 55.2-56.6 | 1.78 |

The router sync is the time the host waits at each layer's router readback. It covers the
compute queued after the layer's last read (the drive is idle then), so it is the part
pipelining can remove. The two changes together cut it by 14.7 ms per token (-26 %). That is
4-5 % of a 0.33 s step at equal drive speed. The drive's run-to-run noise (+-50 ms per token
in these runs) hides it in tok/s. The steady runs below show the same tail: 47.5 ms per token,
with 128-token runs and warmer tiers.

## 3. Decode benchmark

Sequence (`scripts/bench.sh cycle 6 0 48`): one discarded warm-up pair, then 6 cycles of:

- evict, ours cold (32 decode steps)
- evict, llama.cpp cold (32 tokens)
- ours steady (128 decode steps)
- llama.cpp steady (128 tokens)

Every run goes through `gpu-test.sh`; the two engines never overlap.

**Cold approximation.** Without root the page cache cannot be dropped. Each cold run instead
follows `dd` of 20 GiB of an unrelated 68 GB GGUF (`Qwen3.8 IQ2_XS` split 2), which is more
than the 15-19 GiB of page cache this box can hold beside the desktop. For ours this changes
almost nothing:

- experts and PLE rows are read with O_DIRECT;
- every process starts with empty tiers, so ours is tier-cold at every start;
- only the `token_embd` rows go through mmap.

"Cold" for ours means the first 32 decode tokens after a 76-token prompt warm-up of the tiers.
For llama.cpp the eviction matters little too, as its own disk counters show (every run, with
`--no-warmup`):

- it reads about 135 GB through the page cache before its GPU buffers fill;
- its 76-token prompt pass then touches most experts again: about 114 GB for prompt plus
  32 tokens, about 207 GB for prompt plus 128;
- each extra decode token costs about 0.98 GB (median over the 6 cycles of steady minus cold
  bytes, over 96 tokens).

Both passes are far larger than the page cache, so they, not the eviction, set the cache state
at decode start. Its "steady" run follows its own cold run on the same prompt.

| configuration | n | decode tok/s (median) | range | prompt 76 tok (s) | NVMe GB/s, decode window | device VRAM peak GB (sysfs, all processes) | pinned GiB | RSS peak GiB |
|---|---|---|---|---|---|---|---|---|
| ours, steady (128) | 6 | 3.02 | 2.64-3.09 | 29.5 | 2.41 | 14.94 | 7.06 | 7.37 |
| llama.cpp, steady (128) | 6 | 1.37 | 0.76-1.46 | 65.5 | 1.41 | 7.40 | - | 11.86 |
| ours, cold (32) | 6 | 2.56 | 2.29-2.93 | 27.3 | 2.12 | 14.94 | 7.06 | 7.37 |
| llama.cpp, cold (32) | 6 | 1.31 | 1.27-1.49 | 63.3 | 1.50 | 7.40 | - | 11.85 |

Tier hit rates (ours, decode steps): steady V/R/N = 56.0 / 11.6 / 32.4 % (tail after step 32:
56.4 / 12.3 / 31.3 %); cold 54.8 / 9.4 / 35.7 %. NVMe per token: 0.815 GB steady
(tail 0.787 GB).

Memory:
- Ours, device VRAM: HIP-visible peak 13.69 GB, inside the 14 GB device rule. Engine
  allocations are 13.05 GB: resident weights 4.83, expert tier 8.00, KV, states and scratch.
  The sysfs total, which includes the desktop's ~1.3 GB, peaked at 14.94 GB.
- Ours, pinned RAM: 7.06 GiB (expert tier 7.00 GiB); process RSS 7.37 GiB.
- llama.cpp: device total 7.40 GB (sysfs, incl. desktop); RSS 11.86 GiB, mostly mapped file
  pages.

## 4. llama.cpp configuration

`-ncmoe` 48 / 45 / 42 (32 tokens, one run each, default warm-up):

| -ncmoe | decode tok/s | prompt (76 tok) | device VRAM peak (sysfs, incl. desktop) |
|---|---|---|---|
| **48** | **1.19** | 63.4 s | 7.42 GB |
| 45 | 0.67 | 80.4 s | 15.45 GB |
| 42 | 1.24 | 55.3 s | 16.99 GB (device full; llama.cpp warns "failed to fit params") |

`-ncmoe 42` was 4 % faster than 48 in a single run, which is inside the run-to-run spread
seen below (1.27-1.46). It also fills the whole 16 GB device the desktop shares. 45 was much
slower. **Kept 48.** The benchmark runs add `--no-warmup`, which only shortens each run: with
the default warm-up a 32-token run read 255-268 GB in about 220 s, without it 249-250 GB in
192-204 s. The page-cache state at decode start comes from the load and prompt passes either
way (section 3).

## 5. Against the design ceiling and the T0.4 simulation

| Model | tok/s |
|---|---|
| DESIGN 3.2 table, 9070 / Q8_0 (uniform / skewed h = 0.25) | 1.9 / 2.1 |
| T0.4 headline: design tiers (8.7 GB VRAM + 12.9 GB RAM), 4.3 GB/s | 5.23 |
| T0.4 trace, design tiers, **3.34 GB/s** | 4.29 |
| T0.4 trace, **these tiers** (8.0 GB VRAM + 7.0 GiB RAM), 3.34 GB/s | 3.43 (miss 32.9 %) |
| DESIGN 3.2 formula with the engine's measured steady-tail hit rates, 3.34 GB/s, t_fixed 45 ms | 3.56 |
| same, I/O only (t_fixed = 0) | 4.25 |
| **measured, steady tail** (median of the 6 runs' tail rates) | **3.13** |
| measured, 128 decode tokens | 3.02 |

- The engine's cache behaves exactly as simulated. Its routing trace, replayed through the
  T0.4 simulator at the same tier sizes, gives the same tier for every one of 61,440 decode
  accesses (`cache-replay.json`, agreement 1.0). The T0.4 trace and the bench prompt give
  nearly the same miss rate at these tiers (32.9 % vs 32.4 %).
- These tiers are smaller than the design's. The 7 GiB pinned cap is a box rule, against the
  design's 12.9 GB. Miss rate rises from 25 % to 32 %, which costs 3.43 vs 4.29 tok/s at
  3.34 GB/s. The rest of the T0.4 headline's 5.23 is its 4.3 GB/s assumption.
- Gap from the formula ceiling to the measured steady tail. The step breakdown below is the
  mean over the 6 steady runs of the per-step times after decode step 32 (0.333 s per token,
  3.00 tok/s), not the median of the per-run tail rates that gives the 3.13 above (0.319 s);
  both are taken from the same `st-ours-*.steps.tsv` files:
  - Expert wait 0.279 s against 0.236 s at 3.34 GB/s. During a layer's misses the
    drive delivers 2.82 GB/s, not 3.34. A layer has about 3 misses = 9-10 matrix
    reads on 6 readers, two waves with the second half empty, and the queue drains at every
    layer boundary.
  - Router sync 0.047 s: the drive sits idle while the GPU finishes the layer and
    computes the next router. The design's t_fixed (45 ms) predicted this. The cross-layer
    proxy prefetch (DESIGN 2.5, T4.2) is the mechanism that overlaps it; T0.4 measured 36.5 %
    consecutive-token expert overlap, so the signal exists.
  - Host and other: 0.007 s.
- llama.cpp beats the design's estimate (0.7 tok/s): 1.37 tok/s steady. Its decode window
  reads about 1.33 GB/s, close to the 1.5 GB/s fault-bound rate the design assumed. But
  that is only about 0.98 GB per token, not 2.21. Its page cache (~12 GB) catches far
  more than the 11.7 % the design assumed, for the same routing-skew reason that lifts our
  tiers. So the ratio is 2.21 x, not ~3 x. Against llama.cpp's own byte rate, ours moves
  2.46 GB/s over the decode wall (2.82 while waiting) and reads 0.815 GB per
  token.

## 6. Drive slowdown episode

Around 00:08-00:50 the NV3 slowed down with no foreign I/O. The disk counters match the
engine's own reads plus the resident load, writes were 0.7 MB/s, and the composite
temperature stayed at 44-53 °C:

- ours fell from 3.0 to 1.0-1.9 GB/s in wait;
- a llama.cpp load ran at 0.26 GB/s instead of 1.0-1.5.

The A/B above and pass 2 of the sweep ran in that window. A llama.cpp warm-up load that crawled
at 0.26 GB/s was stopped by hand, and its pair was discarded (`runs-aborted/`). After 8 idle
minutes a probe was back to 2.64 GB/s, and the decode benchmark ran after that. Every one of
its runs logged the NVMe temperature: max 54.9 °C. One benchmark run caught a
shorter dip: llama.cpp steady run 5 decoded at 0.76 tok/s, with its decode window at
0.73 GB/s against 1.41-1.61 GB/s in its other runs, for the same bytes. It stays in the data;
the median of 6 barely moves (1.37 with it, 1.38 without). Ours had two slower steady runs
too: 2.64 and 2.68 vs 2.98-3.09. On a DRAM-less drive serving a 188 GB random-read working
set this variance is part of the platform. The benchmark interleaves the
engines run by run so that both see the same drive state.

## Regenerate

`B=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/bench-t23` (run data; never in the
repo). Scripts are copies of `scripts/`:

```
bash scripts/bench.sh sweep;  bash scripts/bench.sh sweep2      # reader / request sweep
bash scripts/bench.sh pipeab 6 0                               # pipelining A/B
bash scripts/bench.sh llsel                                    # llama.cpp -ncmoe 48/45/42 (default warm-up)
bash scripts/bench.sh cycle 6 0 48                             # cold + steady, interleaved
python3 tools/qwen4exp_bench.py --runs $B/runs --meta $B/meta.json --out bench.json
~/.hermes/venvs/gguf-convert/bin/python tools/q4x_trace_replay.py <Q4X_TRACE file> \
    --vram-slots 1531 --ram-slots 1435 --from-pos 76 --json cache-replay.json
bash scripts/parity-after.sh <tag> Q4X_READERS=6               # S1-S5 sha256 vs T2.2
```

The engine flags added here: `Q4X_READ_CHUNK_KB`, `Q4X_STEP_LOG` (per-step timing and tier
counters), `Q4X_PIPELINE=0` and `Q4X_PART_H2D=0` (A/B only; same bits). The CLI prints prompt
and decode stats separately.
