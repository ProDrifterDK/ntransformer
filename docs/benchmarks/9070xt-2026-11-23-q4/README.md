# qwen4exp decode on the RX 9070 XT box, next to Strata (task Q4, 2026-11-23)

First IQ2_XS speed measurement of the qwen4exp engine. These are the engine's three miss-split modes, each placed by
`plan_moe()`, on Strata's prompts, under the budgets Strata had on this box. Strata's numbers come from
`strata-data/RESULTS.md` (v0.2.19, measured on 2026-11-23, configs (b) and (c), no MTP). The two engines were not
run interleaved.

## How it was run

- Binary: `feature/q4x-p3b-q3` at 04401a0 (HIP, gfx1201, ROCm 10.2), sha256 `0bc09855e2f048a8`.
- `ntransformer -m <file> --bench prompts.json --bench-reps 6 -n 128 -c 4096 -t 0`. The JSONs in this directory are
  the outputs. One engine process per (file, split). It runs a warm-up pass over the prompts (discarded) and then
  6 measured passes. Each request starts from an empty context (`Engine::reset()`: KV, GDN, QSA and PLE states); the
  expert tiers stay warm across requests, as Strata's cache does. The prompt is fed token by token, then 128 tokens
  are generated greedily past EOS. Decode tok/s = fed-back steps / decode seconds. Medians are taken over the 6
  measured passes.
- Prompts: `strata-data/prompts/prompts.json`, the same token ids Strata used: S1 (8 ids), S2 code (15), P512 (512).
- Budgets (Strata's on this box): `gpu-test-mem.sh STAGE_MEM=16G` (16 GiB cgroup); `Q4X_RAM_GB=10` (pinned arena
  10.00 GiB, pinned peak 10.06 GiB with staging); `Q4X_VRAM_GB=9.95` (= Strata's 9.27 GiB, an upper bound);
  `Q4X_DEVICE_MAX_GB=14.45` (total device use including the desktop, sysfs). Under that device cap the planner placed
  a VRAM tier of 8.36-8.53 GB for IQ2_XS (5,795-5,916 slots) and 7.06-7.54 GB for Q8_0. Strata had 9.95 GB / 6,918
  slots at 15.0 GB of device use.
- `Q4X_PROFILE` = Strata's `terminal/data/expert-profile.bin`, the profile its runs used. With the default
  `Q4X_RAM_PROFILE_PCT=0` it seeds the arena's SLRU admission part. Normal I/O priority. Context 4096.
- Slot bytes (erratum, fx2): the planner and the arena budget one expert as the store's arena slot, each part's
  worst-case O_DIRECT span (`dio_span_max`: the part rounded up to 4 KiB plus one 4 KiB page for an unaligned start,
  so up to 8 KiB above each part). For IQ2_S that is 2 x 532,480 + 466,944 = 1,531,904 B per expert against the
  file's 1,510,400 B: +21,504 B, about 1.4 % (the lane report said 4 KiB per part and 0.8 %, which is wrong). The
  arena therefore never outgrows `Q4X_RAM_GB` (7,334 experts = 10.00 GiB); `--plan`'s routed total is that much
  larger than the file's.
- Q8_0 gpu and cpu ran S1+S2 and P512 in separate processes (`*-s1s2.json`, `*-p512.json`), each with a warm-up
  pass and 6 measured passes, to fit the time box. Q8_0 hybrid (the default) ran all three prompts in one process.
- The box was not idle. Other agents' work held the load average at 6.5-19.5 throughout, which slows the CPU lane
  most (pool rate 9-10 GB/s for IQ2_XS in hybrid, against 13-21 GB/s in the idle probe).

## Results

### ISTA IQ2_XS: decode tok/s, median over n measured passes (warm-up pass discarded)

| engine / split | prompt | n | decode tok/s median | range | vs Strata | work ms/token | SSD wait ms/token | VRAM hit | RAM-CPU | RAM-PCIe | SSD-CPU | SSD-GPU | pool GB/s | file MB/token | distinct outputs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Strata (b) no MTP | S1 | 6 | **19.99** | 17.74-27.81 | 1.00x | 19.6 | 30.8 | 0.831 | - | - | - | - | - | 36.7 | 6/2/4 (S1/S2/P512) |
| ours hybrid | S1 | 6 | **13.20** | 11.27-14.19 | 0.66x | 60.9 | 14.5 | 0.765 | 0.157 | 0.035 | 0.023 | 0.019 | 9.2 | 29.0 | 4 |
| ours gpu | S1 | 6 | **19.25** | 18.96-19.46 | 0.96x | 40.7 | 11.0 | 0.846 | 0.000 | 0.114 | 0.000 | 0.039 | 0.0 | 27.3 | 1 |
| ours cpu | S1 | 6 | **8.90** | 8.43-10.78 | 0.45x | 89.7 | 23.0 | 0.000 | 0.931 | 0.000 | 0.069 | 0.000 | 14.8 | 47.9 | 1 |
| Strata (b) no MTP | S2 | 6 | **10.16** | 9.83-12.09 | 1.00x | 24.8 | 74.1 | 0.672 | - | - | - | - | - | 101.6 | 6/2/4 (S1/S2/P512) |
| ours hybrid | S2 | 6 | **11.66** | 8.98-12.41 | 1.15x | 67.0 | 19.2 | 0.684 | 0.188 | 0.051 | 0.040 | 0.037 | 9.1 | 53.4 | 2 |
| ours gpu | S2 | 6 | **14.68** | 9.42-14.96 | 1.44x | 44.0 | 24.1 | 0.774 | 0.000 | 0.137 | 0.000 | 0.089 | 0.0 | 61.6 | 1 |
| ours cpu | S2 | 6 | **8.40** | 5.98-9.40 | 0.83x | 88.9 | 28.3 | 0.000 | 0.844 | 0.000 | 0.156 | 0.000 | 16.4 | 108.7 | 1 |
| Strata (b) no MTP | P512 | 6 | **13.85** | 12.21-16.77 | 1.00x | 26.3 | 46.8 | 0.709 | - | - | - | - | - | 70.3 | 6/2/4 (S1/S2/P512) |
| ours hybrid | P512 | 6 | **14.60** | 12.90-15.63 | 1.05x | 58.7 | 9.4 | 0.798 | 0.143 | 0.035 | 0.013 | 0.011 | 9.6 | 16.6 | 5 |
| ours gpu | P512 | 6 | **22.76** | 21.62-23.02 | 1.64x | 37.7 | 6.1 | 0.919 | 0.000 | 0.060 | 0.000 | 0.021 | 0.0 | 14.5 | 1 |
| ours cpu | P512 | 6 | **9.36** | 7.85-9.63 | 0.68x | 86.5 | 20.4 | 0.000 | 0.861 | 0.000 | 0.140 | 0.000 | 16.5 | 97.1 | 1 |

- ours hybrid: R2 VRAM + RAM + SSD; VRAM tier 5916 slots (plan 9.21 GB), arena 7334 slots (plan 10.00 GiB), pinned peak 10.06 GiB, device used peak (sysfs, all processes) 14.68 GB, pool 5 workers + caller, profile expert-profile.bin, env {'Q4X_VRAM_GB': '9.95', 'Q4X_RAM_GB': '10', 'Q4X_DEVICE_MAX_GB': '14.45', 'Q4X_MISS_SPLIT': 'hybrid', 'Q4X_PROFILE': '/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin'}
- ours gpu: R2 VRAM + RAM + SSD; VRAM tier 5800 slots (plan 9.04 GB), arena 7334 slots (plan 10.00 GiB), pinned peak 10.06 GiB, device used peak (sysfs, all processes) 14.50 GB, pool 0 workers + caller, profile expert-profile.bin, env {'Q4X_VRAM_GB': '9.95', 'Q4X_RAM_GB': '10', 'Q4X_DEVICE_MAX_GB': '14.45', 'Q4X_MISS_SPLIT': 'gpu', 'Q4X_PROFILE': '/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin'}
- ours cpu: R2 VRAM + RAM + SSD; VRAM tier 5795 slots (plan 9.03 GB), arena 7334 slots (plan 10.00 GiB), pinned peak 10.06 GiB, device used peak (sysfs, all processes) 14.93 GB, pool 5 workers + caller, profile expert-profile.bin, env {'Q4X_VRAM_GB': '9.95', 'Q4X_RAM_GB': '10', 'Q4X_DEVICE_MAX_GB': '14.45', 'Q4X_MISS_SPLIT': 'cpu', 'Q4X_PROFILE': '/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin'}

### Unsloth Q8_0: decode tok/s, median over n measured passes (warm-up pass discarded)

| engine / split | prompt | n | decode tok/s median | range | vs Strata | work ms/token | SSD wait ms/token | VRAM hit | RAM-CPU | RAM-PCIe | SSD-CPU | SSD-GPU | pool GB/s | file MB/token | distinct outputs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Strata (c) no MTP | S1 | 6 | **1.92** | 1.83-2.10 | 1.00x | - | - | 0.437 | - | - | - | - | - | 1126.0 | - |
| ours hybrid | S1 | 6 | **3.24** | 2.80-3.64 | 1.69x | 138.0 | 177.7 | 0.319 | 0.402 | 0.023 | 0.218 | 0.035 | 18.9 | 636.0 | 6 |
| ours gpu-s1s2 | S1 | 6 | **3.41** | 2.59-3.94 | 1.78x | 77.8 | 217.8 | 0.572 | 0.000 | 0.209 | 0.000 | 0.219 | 0.0 | 551.2 | 1 |
| ours cpu-s1s2 | S1 | 6 | **2.74** | 2.46-2.84 | 1.43x | 139.8 | 228.0 | 0.000 | 0.657 | 0.000 | 0.343 | 0.000 | 27.8 | 860.7 | 1 |
| Strata (c) no MTP | S2 | 6 | **1.69** | 1.63-1.75 | 1.00x | - | - | 0.413 | - | - | - | - | - | 1316.4 | - |
| ours hybrid | S2 | 6 | **2.69** | 2.47-2.85 | 1.59x | 137.7 | 235.6 | 0.290 | 0.364 | 0.020 | 0.281 | 0.044 | 19.7 | 817.0 | 1 |
| ours gpu-s1s2 | S2 | 6 | **2.13** | 1.95-2.32 | 1.26x | 122.1 | 342.6 | 0.036 | 0.000 | 0.580 | 0.000 | 0.384 | 0.0 | 964.1 | 1 |
| ours cpu-s1s2 | S2 | 6 | **2.32** | 2.09-2.42 | 1.38x | 146.2 | 284.8 | 0.000 | 0.576 | 0.000 | 0.424 | 0.000 | 26.1 | 1065.1 | 1 |
| Strata (c) no MTP | P512 | 6 | **1.62** | 1.49-1.73 | 1.00x | - | - | 0.368 | - | - | - | - | - | 1322.6 | - |
| ours hybrid | P512 | 6 | **3.00** | 2.71-3.16 | 1.85x | 139.2 | 195.0 | 0.310 | 0.388 | 0.022 | 0.244 | 0.037 | 18.5 | 709.1 | 6 |
| ours gpu-p512 | P512 | 6 | **3.40** | 3.13-3.56 | 2.09x | 90.9 | 201.6 | 0.511 | 0.000 | 0.276 | 0.000 | 0.213 | 0.0 | 535.4 | 1 |
| ours cpu-p512 | P512 | 6 | **2.35** | 1.89-2.71 | 1.45x | 161.5 | 241.4 | 0.000 | 0.632 | 0.000 | 0.368 | 0.000 | 22.8 | 923.6 | 1 |

- ours hybrid: R2 VRAM + RAM + SSD; VRAM tier 1351 slots (plan 7.41 GB), arena 2051 slots (plan 10.00 GiB), pinned peak 10.06 GiB, device used peak (sysfs, all processes) 14.49 GB, pool 5 workers + caller, profile expert-profile.bin, env {'Q4X_VRAM_GB': '9.95', 'Q4X_RAM_GB': '10', 'Q4X_DEVICE_MAX_GB': '14.45', 'Q4X_MISS_SPLIT': 'hybrid', 'Q4X_PROFILE': '/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin'}
- ours gpu-s1s2: R2 VRAM + RAM + SSD; VRAM tier 1442 slots (plan 7.89 GB), arena 2051 slots (plan 10.00 GiB), pinned peak 10.06 GiB, device used peak (sysfs, all processes) 14.48 GB, pool 0 workers + caller, profile expert-profile.bin, env {'Q4X_VRAM_GB': '9.95', 'Q4X_RAM_GB': '10', 'Q4X_DEVICE_MAX_GB': '14.45', 'Q4X_MISS_SPLIT': 'gpu', 'Q4X_PROFILE': '/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin'}
- ours gpu-p512: R2 VRAM + RAM + SSD; VRAM tier 1443 slots (plan 7.89 GB), arena 2051 slots (plan 10.00 GiB), pinned peak 10.06 GiB, device used peak (sysfs, all processes) 14.51 GB, pool 0 workers + caller, profile expert-profile.bin, env {'Q4X_VRAM_GB': '9.95', 'Q4X_RAM_GB': '10', 'Q4X_DEVICE_MAX_GB': '14.45', 'Q4X_MISS_SPLIT': 'gpu', 'Q4X_PROFILE': '/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin'}
- ours cpu-s1s2: R2 VRAM + RAM + SSD; VRAM tier 1443 slots (plan 7.89 GB), arena 2051 slots (plan 10.00 GiB), pinned peak 10.06 GiB, device used peak (sysfs, all processes) 14.49 GB, pool 5 workers + caller, profile expert-profile.bin, env {'Q4X_VRAM_GB': '9.95', 'Q4X_RAM_GB': '10', 'Q4X_DEVICE_MAX_GB': '14.45', 'Q4X_MISS_SPLIT': 'cpu', 'Q4X_PROFILE': '/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin'}
- ours cpu-p512: R2 VRAM + RAM + SSD; VRAM tier 1440 slots (plan 7.88 GB), arena 2051 slots (plan 10.00 GiB), pinned peak 10.06 GiB, device used peak (sysfs, all processes) 15.37 GB, pool 5 workers + caller, profile expert-profile.bin, env {'Q4X_VRAM_GB': '9.95', 'Q4X_RAM_GB': '10', 'Q4X_DEVICE_MAX_GB': '14.45', 'Q4X_MISS_SPLIT': 'cpu', 'Q4X_PROFILE': '/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin'}

Lane columns give each tier/lane's share of the routed experts in decode, by where the expert was when its layer
ran and which lane computed it. Work = step time minus SSD wait (blocked in the store waiting for reads). Strata's
work and wait come from its own counters (DESIGN-v2b 1.3). Distinct outputs = different 128-token continuations
over the 6 passes.

## What the numbers say

IQ2_XS (Strata (b): 20.0 / 10.2 / 13.9 tok/s, no MTP):
- **gpu split: 19.25 / 14.68 / 22.76 tok/s = 0.96x / 1.44x / 1.64x Strata.** It wins on the SSD side. The SSD wait is
  11.0 / 24.1 / 6.1 ms/token against Strata's 30.8 / 74.1 / 46.8, file reads are 27 / 62 / 14 MB/token against
  37 / 102 / 70, and the VRAM hit rate is 0.85 / 0.77 / 0.92 against 0.83 / 0.67 / 0.71, despite a VRAM tier 1.4 GB
  smaller. Admission into the arena and the store's reads do what DESIGN-v2b 1.5 (L1, L2) expected. It loses on
  work, 37.7-44.0 ms/token against Strata's 19.6-26.3. That is Q3's finding: the GPU is busy ~38 ms/token on the
  dense trunk, 20 ms of it the BF16 hc_mix GEMV, plus ~2,500 launches.
- **hybrid fixed (the planner's default): 13.20 / 11.66 / 14.60 tok/s = 0.66x / 1.15x / 1.05x.** Slower than gpu
  on every prompt here. The CPU lane sits on the critical path: 9.1-9.6 GB/s pool rate on this loaded box, and
  14-19 % of the routed experts go through it. Experts computed on the CPU never enter VRAM (swaps are not wired
  yet), so the VRAM hit drops to 0.68-0.80.
- cpu split: 8.90 / 8.40 / 9.36 tok/s. Every routed expert runs on the pool (14.8-16.5 GB/s) and none use VRAM.

Q8_0 (Strata (c): 1.92 / 1.69 / 1.62 tok/s on these prompts):
- **hybrid fixed: 3.24 / 2.69 / 3.00 tok/s = 1.69x / 1.59x / 1.85x Strata.**
- gpu: 3.41 / 2.13 / 3.40 tok/s = 1.78x / 1.26x / 2.09x. On S2 the VRAM tier thrashes: hit 0.036, 2.4 GB of H2D per token. With
  1,442 slots (30 per layer) and ~460 uploads per token against ~360 probation slots (SLRU 75 % protected), an
  uploaded expert is evicted before its next use, so nothing is promoted. The protected part keeps the experts S1
  promoted. Hybrid uploads only ~30 experts per token and keeps 0.29.
- cpu: 2.74 / 2.32 / 2.35 tok/s = 1.43x / 1.38x / 1.45x (pool 23-28 GB/s).
- Q8_0 work is 78-161 ms/token and SSD wait 178-343 ms/token; 535-1065 MB/token come from the file, against Strata's
  1126-1323.

Determinism: gpu and cpu give one output per prompt over 6 passes, and from pass 1 on every request repeats the
same lane counts: the tier state reaches a repeatable cycle. Hybrid gives 4 / 2 / 5 (IQ2_XS) and 6 / 1 / 6 (Q8_0)
distinct outputs. This is expected under I7: the lane of a miss depends on VRAM residency at the start of the
request, and that differs from pass to pass. Fresh processes are Q11's determinism gate. Strata gave 6 / 2 / 4.

## Greedy outputs (so a broken setup cannot pass as fast)

Default mode (hybrid fixed), same budgets, one request after load (`quality-*.json`). Special tokens such as
`<think>` and `<|im_end|>` decode to empty text in our tokenizer:
- IQ2_XS S1: " dog.\n\n# 1. Introduction\n\n## 1.1. Background\n\nThe Internet is a global network of interconnected
  computers that communicate using standardized protocols. ..."
- IQ2_XS chat ("What is the capital of France? Answer in one sentence."): "\nThe user asks for the capital of France in
  one sentence. This is straightforward factual knowledge.\n\n\nThe capital of France is Paris."
- Q8_0 S1: " dog.\n\n\n\n\nuser\n\nassistant\n\nThe user has sent a message that contains the pangram \"The quick brown
  fox jumps over the lazy dog.\" ..."
- Q8_0 chat: "\nThe user asks a simple factual question: the capital of France. The answer is Paris. They want a
  one-sentence response.\n\n\nThe capital of France is Paris." (Strata's Q8_0 chat: "The user asks a simple factual
  question: the capital of France. The answer is Paris. They want a one-sentence response. ... The capital of France
  is Paris.")
- IQ2_XS gpu S1, every pass: " dog.\n\n# 1000+ Free AI Prompts for Business, Marketing & Creative Work\n\nLast updated:
  January 2026 ..." (Strata (b) rep 1: " dog.\n\n# 1000+ Free AI Tools Directory ..."). The S2 outputs in every mode
  are a correct iterative or recursive `fibonacci` body followed by `factorial`. 0 non-finite logits in every
  request.

## Device memory

The engine's own allocations are fixed after load: 12.18-12.35 GB by its own count (IQ2_XS), 12.83 GB with the HIP
runtime's (drm fdinfo). The sysfs total, which counts every process including the desktop, peaked at 14.48-14.50 GB
in IQ2_XS gpu and in every Q8_0 run, 14.68 GB in IQ2_XS hybrid and 14.93 GB in IQ2_XS cpu. A follow-up IQ2_XS cpu
run sampled our process every 3 s (`vram-mon-iq2-cpu.tsv` in the lane outputs). Our process stayed at
12.828-12.830 GB from load to exit while the sysfs total moved between 14.32 and 15.00 GB, so the excess over the
14.45 GB cap applied at load is the desktop's own allocations, not the engine's. The plan's VRAM tier is 0.3-0.55 GB
larger than what fits at load: the KV/state/scratch estimate leaves out about 0.5 GB of runtime overhead, and the
engine cuts the tier at load (logged).

## Files

`iq2-{hybrid,gpu,cpu}.json`, `q8-hybrid.json`, `q8-{gpu,cpu}-{s1s2,p512}.json`: the `--bench` outputs (every request's
ids, text and counters). `quality-{iq2,q8}.json`: default-mode S1 and chat. `plan-{iq2,q8}.txt`: `--plan` at these
budgets. `bench.sh`: the command. `tables.py`: these tables. `vram_mon.py`: the per-process VRAM sampler.
