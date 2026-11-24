# Q9: swap cadence, learned profile, hit rate and tok/s vs Strata's static profile (RX 9070 XT, 2026-11-24)

Engine: `feature/q4x-p3w2-fw` at fd50cd1 (binary sha256 529e0b0d...; a clean rebuild after the mutation
check is byte-identical). File: ISTA IQ2_XS (2 shards). Prompts: strata-data `prompts.json` (S1 8 ids, S2 15,
P512 512), greedy, 128 generated tokens, ctx 4096.

## What Q9 adds

- **Cadence.** Every `Engine::step` commits its token to the expert store after the forward's sync. S8b's
  count-based rounds therefore run between two tokens, at every multiple of `Q4X_SWAP_EVERY` committed
  tokens (default 16, at most `Q4X_SWAP_MAX` = 96 swaps per round; 0 = off). Prompt tokens count, because
  the prompt runs token by token in this tree.
- **Swap-boundary stats.** The stats line, the step log (trailing columns `swap_s swaps swap_reads`) and the
  bench JSON (`swap_ms`, `swap_rounds`, `swaps`, `swap_reads`, `vram_hit` per run) record the host time in
  `commit_tokens`, the swaps, and the swapped-in experts read from the file.
- **Learned profile on exit.** The CLI writes `ExpertStore::learned_profile` atomically to `Q4X_PROFILE_OUT`.
  The ranking is Strata's #477: VRAM experts first, then the session's routing counts, then the loaded
  `Q4X_PROFILE`, then the index. The default is the `Q4X_PROFILE` default path
  `~/.cache/ntransformer/profiles/<first shard>.strp`, so the next run loads it; `none` = not written.
- **`tools/q4x_make_profile.py`**:
  - `make` builds a profile from the engine's `Q4X_TRACE` or Strata's `--dump-routing` traces, with
    Strata's base / `--reorder` / `--no-base` rule;
  - `compare` gives the top-N overlap of two profiles and the trace coverage;
  - `--self-test` has 23 checks; a least-frequent-first ranking mutant fails 3 of them.

## Protocol

`bench1.sh` runs one bench process: a warm-up pass (the cold pass), then 1 measured pass. Budgets are
Strata's:
- `STAGE_MEM=16G` cgroup;
- `Q4X_VRAM_GB=9.95` (VRAM tier 5,781-5,784 slots; the sysfs device cap counts the desktop);
- `Q4X_DEVICE_MAX_GB=14.45`;
- `Q4X_RAM_GB=10` (arena 7,334 slots, pinned 10.06 GiB).

Normal I/O priority. Every run writes its learned profile to the dumps directory, never to the cache path.

Configurations:
- **S**: Strata's `expert-profile.bin`, `Q4X_SWAP_EVERY=0`. This is the engine before Q9: no rounds ran,
  because nothing called `commit_tokens`.
- **A**: Strata's profile, swaps 16/96 (the Q9 default).
- **L**: the learned profile of a training session on other prompts (`chat.json` + `p1_ours.json`, warm-up
  + 2 passes, 1,050 steps), swaps 16/96.

The cycles are interleaved, with the order flipped every cycle: gpu split 4 cycles (`queue.sh`, `queue3.sh`),
hybrid split 2 cycles (`queue2.sh`). The box was shared with two other lanes (load average 6-17, logged in
the queue logs). Medians over cycles; `ab_sum.py` writes the tables and the checks below.

## Checks (all hold)

- **C1.** In the gpu split the generated ids are identical across S, A and L for every prompt, pass and
  cycle. Lane bits there do not depend on VRAM residency, so a swap that copied wrong bytes would show up.
- **C2.** Each request's decode phase runs exactly the rounds of the multiples of `Q4X_SWAP_EVERY` its steps
  cross (20 bench files: 12 gpu, 6 hybrid, 2 sweep).
  A mutant committing 2 tokens per step fails it: 15-16 rounds instead of 8.
- **C3 (I7).** The profile only seeds the RAM arena, so A and L give identical ids, in the gpu and the hybrid
  split, wherever the VRAM tier size matches: 18/18 gpu, 6/6 hybrid.
- **Hybrid I7 with swaps.** S1, 32 tokens: RAM 5 GiB and RAM 2.5 GiB + 2 readers give the same logits,
  sha256 `a14dcb52dc5a79e6`, with 192 swaps, 0 read from the file. 404501c's `9404310c` differs only through
  the swaps' VRAM residency.
- **Unchanged parity.** Q8_0 S1 `Q4X_ACT_Q8=1`: `12429824f2e34af5`. IQ2_XS: `6016aeec93501ea8`.
- **Valid profiles.** Every learned profile written (27 files) reads and rewrites byte-identically through
  Strata's own `make_profile.py`, with all 24,576 pairs distinct. The same config at the same tier size
  writes the same bytes (L, 4 cycles: `508e4b41...`).

## gpu split (the planner's choice on this box), 4 cycles

Measured pass (tiers warm):

| prompt | config | tok/s median [cycles] | VRAM hit | file MB/token | swap boundary host ms/token | swaps/request |
|---|---|---|---|---|---|---|
| S1 | S | 26.05 [21.09, 26.43, 26.67, 25.68] | 0.8460 | 27.45 | 0 | 0 |
| S1 | A | 24.15 [22.93, 23.36, 26.02, 24.95] | 0.8460 | 27.55 | 0.170 | 471 |
| S1 | L | 21.93 [24.76, 17.00, 26.05, 19.10] | 0.8460 | 27.55 | 0.166 | 471 |
| S2 | S | 17.31 [14.86, 17.78, 17.07, 17.56] | 0.7740 | 61.72 | 0 | 0 |
| S2 | A | 15.33 [15.87, 14.80, 18.00, 12.34] | 0.7730 | 61.89 | 0.205 | 616 |
| S2 | L | 14.62 [12.01, 14.02, 18.05, 15.21] | 0.7730 | 61.89 | 0.207 | 616 |
| P512 | S | 34.09 [34.26, 32.56, 34.17, 34.01] | 0.9180 | 14.54 | 0 | 0 |
| P512 | A | 33.51 [33.49, 33.56, 33.52, 33.16] | 0.9170 | 14.52 | 0.124 | 352 |
| P512 | L | 28.18 [31.79, 17.78, 33.52, 24.56] | 0.9170 | 14.52 | 0.128 | 352 |

Cold pass (the first requests after load, where the profile decides the arena):

| prompt | S / A (Strata's profile) VRAM hit, file MB | L (learned) VRAM hit, file MB |
|---|---|---|
| S1 | 0.829, 43.87 | 0.829, 49.00 |
| S2 | 0.774 / 0.773, 62.15 / 62.19 | 0.773, 61.48 |
| P512 | 0.918 / 0.917, 14.55 / 14.54 | 0.917, 14.54 |

Reading:
- In the gpu split every routed miss is uploaded to VRAM on demand. Swaps can then only reorder what the
  VRAM SLRU already holds, so the VRAM hit and file bytes are unchanged to 0.1 %.
- A and L have bit-identical tier counters in every measured pass: one warm-up pass erases the profile's
  effect. Their tok/s still differ by up to 16 % (L's cycle 2 hit a slow-drive episode). That spread is the
  noise floor of this loaded box, so tok/s cannot resolve S vs A here.
- The one consistent signal is P512, the prompt with the smallest SSD wait: A is ~1.7 % below S in 3 of 4
  cycles (~0.5 ms/token). That is the round's copies: 96 x 1.5 MB H2D plus the victims' D2H on the copy
  stream.
- The learned profile from a short chat session is worse than Strata's for cold S1 (+12 % file bytes),
  slightly better for S2 (-1 %), and equal for P512.

## Swap-boundary cost (rvc's S8b note: commit_tokens blocking on SSD reads)

- **No SSD reads at the boundary.** Swapped-in experts read from the file: 0 in every run (gpu, hybrid,
  hybrid at RAM 2.5 GiB + 2 readers, the sweep). A swap candidate needs usage >= 2 and VRAM victims are
  demoted to the arena, so every source is already in RAM. `commit_tokens` never blocked on the SSD, and the
  file-tier prefetch one window ahead was not needed.
- **Direct cost** (`boundary.py`: host time in `commit_tokens` plus the step after a round vs the others):
  - gpu: 1.4-1.7 ms per round, 0.15-0.34 ms/step;
  - hybrid 16/96: 3.4-3.6 ms per round, 0.71-0.86 ms/step;
  - hybrid 16/24: 0.40 ms/step;
  - hybrid 64/96: 0.19 ms/step.
- **P512 prompt pass** (`prompt_steps.py`): 32 rounds, ~0.2 s of a ~20 s prompt. Prompt tier counters are
  identical across S, A and L.

## hybrid split, 2 cycles (Q4: re-judge hybrid with swaps)

Measured pass:

| prompt | config | tok/s median | VRAM hit | file MB/token |
|---|---|---|---|---|
| S1 | S | 18.97 | 0.745 | 29.41 |
| S1 | A | 20.44 | 0.831 | 25.62 |
| S1 | L | 18.67 | 0.829 | 26.06 |
| S2 | S | 13.87 | 0.671 | 59.23 |
| S2 | A | 15.55 | 0.730 | 51.36 |
| S2 | L | 15.80 | 0.730 | 51.63 |
| P512 | S | 22.81 | 0.804 | 17.52 |
| P512 | A | 17.04 | 0.751 | 32.98 |
| P512 | L | 17.50 | 0.751 | 33.40 |

Sweep, 1 cycle, Strata's profile (VRAM hit S1 / S2 / P512, then file MB/token):
- 16/24: 0.789 / 0.706 / 0.822; 29.7 / 54.4 / 17.8.
- 64/96: 0.766 / 0.674 / 0.733; 27.9 / 57.2 / 30.5.

Reading:
- In the hybrid split CPU-lane misses never enter VRAM unless a swap brings them in. Swaps raise the S1
  and S2 VRAM hit by 6-9 points and cut their file bytes by 13 %.
- On P512, rounds saturate at 96 swaps and churn the arena: file bytes nearly double and decode drops 25 %.
- A 24-per-round cap keeps P512 at the static level (17.8 MB/token) with half the S1/S2 gain. The loss
  follows the per-round cap, not the cadence.
- The gpu split stays faster than every hybrid configuration on this box.

## Not decided here (for Q11 on an idle box)

- The defaults stay the design's (16/96, learned profile written on exit).
- Two one-variable options follow from the data:
  - `Q4X_SWAP_EVERY=0` when the split is gpu: no hit change, ~0.5 ms/token saved on P512;
  - `Q4X_SWAP_MAX` around 24 for the hybrid and cpu splits.
- The VRAM tier starts empty and fills by demand. Seeding it from the profile at load, as Strata does, would
  be the place where a profile changes cold hit rates.

## Files

- Scripts: `bench1.sh`, `correct.sh`, `queue.sh`, `queue2.sh`, `queue3.sh`, `ab_sum.py`, `boundary.py`,
  `prompt_steps.py`, `strp_check.py`.
- Run data (bench JSONs, step logs, learned profiles): `qwen38-engine/dumps/q9/`, outside the repo.
