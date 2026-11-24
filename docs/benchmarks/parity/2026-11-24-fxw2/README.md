# fxw2: wave-2 review findings on Box A2 (Phase 3B wave 3, 2026-11-24)

This lane addresses the wave-2 review (rvf: 5 majors, 6 minors). It covers:
- main's two prefill rulings, re-measured;
- the S-set floors over S1-S5;
- Q5's KL yardstick like for like, with our batched prefill;
- the six minors.

The rulings, the floors and the rescore are recorded in `docs/QWEN4EXP.md`:
- "S-set floors over S1-S5 (fxw2, 2026-11-24)";
- "Batched prefill: main's rulings (provisional, pending upstream)".

This README holds the KL numbers, the measurement setup and the minors.

- Engine: this branch at 5a22bdb, `build-hip/ntransformer`, binary sha256 `87b8c8ae0388a07e`.
  Its only engine-side change against m0's merge (5b8bee6) is the removal of `Plan::ring_bytes`, which has
  no reader.
- Box A2: Ryzen 9 9950X, RX 9070 XT on PCIe 5.0 x16, models on the PC801.
  - The desktop held 1.19-1.55 GB of VRAM before the runs (sysfs `mem_info_vram_used`, in the logs).
  - Other lanes' jobs shared the GPU lock, and the load average was 7-15.
- Correctness runs: `ionice -c 3`, STAGE_MEM=16G, `Q4X_VRAM_GB=6 Q4X_RAM_GB=5 Q4X_DEVICE_MAX_GB=14.45`
  (Q5's budgets), `Q4X_PROFILE=none Q4X_PROFILE_OUT=none` unless stated.
- Timed runs: `scripts/bench.sh`, which is Q8b's bench at Strata's budgets.
  - Expert tier <= 9.27 GiB (`Q4X_VRAM_GB=9.95`), device <= 14.45 GB, pinned <= 10 GiB.
  - Strata's expert profile on IQ2_XS; no learned profile written.
  - Normal I/O priority, warm-up pass discarded.
- Oracle: llama.cpp e6d624b9a, P1's dump builds. The CPU runs `--device none -t 12`; Vulkan runs
  `-ngl 99 -ncmoe 48`. Both use the default `-ub 512` unless stated.

## Oracle reproducibility on Box A2

Every old oracle dump reused here was re-run once on Box A2, and each came out byte-identical.
That covers the CPU at `-t 12` against Box A's `-t 6`, and Vulkan on the new PCIe link.

| run | Box A sha256 (Q5 / P1) | Box A2 |
|---|---|---|
| IQ2_XS S2 CPU `-ub 512` | `604b4c905166ccab` | `604b4c905166ccab` |
| IQ2_XS S4 Vulkan | `9a18475280538ca8` | `9a18475280538ca8` |
| IQ2_XS KL prose CPU | `7501d5fa22bbe1e8` | `7501d5fa22bbe1e8` |
| Q8_0 KL prose CPU | `5c9cf71bb4119285` | `5c9cf71bb4119285` |
| Q8_0 KL prose Vulkan | `b836ae217a0942a1` | `b836ae217a0942a1` |

So Q5's KL references (CPU and Vulkan) and P1's Q8_0 S-set dumps stand as Box A2 references.

## Q8_0 / IQ2_XS KL like for like (`kl-q8.json`, `kl-iq2.json`)

Setup:
- Prompts: Q5's KL set (`../2026-11-24-q5/kl-set.json`): 4 prompts, 1,989 positions.
- Reference: llama.cpp CPU at its defaults (`-ub 512`).
- Ours: the default path, i.e. Q8a/Q8b's batched prefill in the default arithmetic, with `-n 0`. The prompt is
  a single chunk of up to 512 tokens.
- Modes: Q5's parity-cpu, parity-gpu and mixed-fixed (`Q4X_MISS_SPLIT=cpu|gpu|hybrid`, share 1), plus share 0
  in gpu mode ("pg0").
- Yardstick: llama.cpp Vulkan, also at its defaults.
- Numbers are set means over all positions, KL(test ‖ cpu) / KL(cpu ‖ test).

| file | ours, parity-cpu | ours, parity-gpu | ours, mixed-fixed | ours, share 0 | Vulkan | gate (ours <= Vulkan, both directions) |
|---|---|---|---|---|---|---|
| Q8_0 | 0.021912 / 0.022929 | 0.021912 / 0.022929 | 0.021912 / 0.022929 | 0.022516 / 0.022981 | 0.011606 / 0.011952 | FAIL, every mode |
| IQ2_XS | 0.008193 / 0.008298 | 0.008193 / 0.008298 | 0.008193 / 0.008298 | 0.008291 / 0.008196 | 0.009530 / 0.009869 | PASS, every mode |

Per file and prompt, KL(ours ‖ cpu) with parity-gpu / Vulkan:

| file | prose | code | chat | spanish |
|---|---|---|---|---|
| Q8_0 | 0.020745 / 0.009498 | 0.038781 / 0.023624 | 0.020369 / 0.009216 | 0.006403 / 0.003316 |
| IQ2_XS | 0.005669 / 0.007231 | 0.011594 / 0.012370 | 0.010874 / 0.013603 | 0.004402 / 0.004630 |

- The three modes are byte-identical on every prompt; see the shas in `logs/kl-runs.txt`. The batched prompt
  does not read the miss split. Its CPU share is `Q4X_PREFILL_CPU_SHARE`, whatever `Q4X_MISS_SPLIT` says.
- Q8_0 diagnostic (`kl-q8-tok.json`): the same KL set token by token.
  - In the default arithmetic (`Q4X_PREFILL=0`, f32 activations): 0.023081. That is as far from the oracle
    as the batched path.
  - Q5's parity-mode run (`Q4X_ACT_Q8=1`, which quantizes activations to Q8_0 as llama.cpp's CPU does):
    0.012489.
  - So the Q8_0 gap to Vulkan comes from the activation arithmetic, not from batching. Like for like on the
    prompt path does not close it. The batched prefill has no Q8-activation variant: `Q4X_ACT_Q8=1` keeps the
    token path. On Q8_0, KL to llama.cpp CPU therefore measures how closely we copy llama.cpp's Q8_0
    activation rounding.
- IQ2_XS diagnostic (`kl-iq2-tok.json`): token path, default arithmetic 0.009305, Q5's parity mode 0.008318.
  The Vulkan numbers are those above.
- Paired block bootstrap (`scripts/kl_pair.py`, blocks of 32, 4,000 resamples), ours minus Vulkan:
  - Q8_0 parity-gpu: +0.010306 (95 % CI +0.007384 .. +0.013603);
  - IQ2_XS parity-gpu: -0.001336 (95 % CI -0.002399 .. -0.000401).

## Q8b ruling: share 1 against share 0

See `docs/QWEN4EXP.md`, R1. Inputs:
- the KL-set runs above (share 1 in gpu mode against pg0);
- `s1-share-{q8,iq2}.json` (`scripts/s1_share.py`): S1's 8 prompt positions against the CPU oracle at `-ub 1`
  and at `-ub 512`, KL both ways, mean and max, worst-position rel-L2, argmax.

Share 1 is better or tied on the means and on top-1. Its max KL is higher on both files, so the acceptance as
written is not met on the max.

## Exact-mode cost

See `docs/QWEN4EXP.md`, R2. The raw `--bench` JSONs and logs are in the lane's outputs.

| run | prompt tok/s, cycle a / b |
|---|---|
| IQ2_XS P512 default | 253.6 / 267.5 |
| IQ2_XS P512 share 0 | 135.2 / 133.5 |
| IQ2_XS P512 exact | 126.5 / 126.9 |
| Q8_0 P1chat76 default | 10.36 / 10.19 (7.40 s for the 76 tokens) |
| Q8_0 P1chat76 share 0 | 9.86 / 9.85 |
| Q8_0 P1chat76 exact | 9.83 / 9.81 |

Strata's references on this box (`strata-data/RESULTS.md`, Box A) are P512 137.6 / 159.8 tok/s and P76 14.4 s.
They have not been re-measured on Box A2, so these ratios are only indicative. Q11 owns the gates.

## Minors (rvf)

1. Q8b README ratios. The README now quotes the two-cycle median: 192 tok/s gives 1.40x / 1.20x. Cycle a
   alone gave 1.48x / 1.28x.
2. Next-layer stream (`Q4X_PREFILL_RING_MB`). It is measured on hardware at a long chunk:
   - IQ2_XS L1, 2,333 tokens, at `Q4X_PREFILL_CHUNK=8192`;
   - ring 1024 MB against `Q4X_PREFILL_RING_MB=0`, two interleaved cycles; results under "Ring" below.
   - It fires at this chunk: 4,268-4,464 experts prefetched per pass. The union covers more than 90 % of the
     experts.
   - It stays gated off below that coverage. At chunk 512 it never fires (union 51-74 %).
3. `Plan::ring_bytes` is removed (5a22bdb). It was a dead field.
4. I7 with RAM hits. Two runs of IQ2_XS S1, share 1, differ only in the RAM tier:
   - one seeded with Strata's expert profile: 86.5 % NVMe misses, 13.5 % RAM hits;
   - one with `Q4X_PROFILE=none`: 100 % NVMe misses.
   - Both give byte-identical logits, `e9a68944915f67ad`. RAM-vs-SSD membership does not move the CPU-share
     lanes. `load_profile` leaves VRAM membership unchanged; the store asserts I7.
5. The C-set L1 hashes on HEAD. Exact mode at chunk 8192 and chunk 64 both give `2c5a707838ad1202`, over
   2,333 positions with 0 non-finite values. That is P3's value from before Q8c's rope fix, so the artifact
   is current.
6. Two same-build runs for Q5's determinism protocol: Q8_0 parity-gpu S1-S5, `Q4X_ACT_Q8=1`, two processes
   each on this build, all byte-identical.

   | prompt | sha256 |
   |---|---|
   | S1 | `12429824f2e34af5` |
   | S2 | `d2f746c1b90d039e` |
   | S3 | `9e934555e254d1bd` |
   | S4 | `61a67ea62f36dc32` |
   | S5 | `eb6cb50ec53688e9` |

   These equal T2.2's and Q5's. IQ2_XS S1 gives `6016aeec93501ea8`.

### Ring

IQ2_XS L1 (2,333 ids) as one chunk (`Q4X_PREFILL_CHUNK=8192`), `--bench` at Strata's budgets. Order: on, off,
off, on. Each cell gives the median prompt tok/s and the two measured passes' seconds:

| ring | cycle a | cycle b | next-layer prefetch per pass |
|---|---|---|---|
| on (1024 MB, default) | 181.5 (12.84, 12.87 s) | 183.0 (12.75, 12.75 s) | 4,268-4,340 experts |
| off (`Q4X_PREFILL_RING_MB=0`) | 172.6 (13.49, 13.54 s) | 173.3 (13.47, 13.45 s) | 0 |

- The stream is worth +5.4 % at a single long chunk: 182.2 against 173.0 tok/s, on the mean of the cycles.
  That justifies keeping it, gated on union coverage.
- This pair did not check the bits. The stream changes only RAM membership, which I7 covers. The I7 pair in
  item 4 shows that RAM-vs-SSD membership leaves the bits unchanged.

## Reproduce

```bash
S=docs/benchmarks/parity/2026-11-24-fxw2/scripts
bash $S/oracle.sh ub512-iq2-s2 vk-iq2-s4 klcpu-iq2-prose ub1-iq2-s2 ub1-iq2-s3 ub1-iq2-s5 vk-iq2-s2 vk-iq2-s3 vk-iq2-s5 klcpu-q8-prose klvk-q8-prose
bash $S/floors.sh <repo> docs/benchmarks/parity/2026-11-24-fxw2          # floors-{q8,iq2}.json
bash docs/benchmarks/parity/2026-11-24-q5/scripts/analyze.sh <repo> docs/benchmarks/parity/2026-11-24-fxw2/rescore-q5 tokens
bash $S/plan-correct.sh <binary> parity q8b i7 kl kltok cset    # plan-rest.sh: the reordered tail of kl + cset
bash $S/plan-timed.sh <binary> exact ring
bash $S/analyze.sh <repo> docs/benchmarks/parity/2026-11-24-fxw2 kl s1 cset
python3 -I $S/kl_pair.py <kl-*.full.json> pg pg0
```
