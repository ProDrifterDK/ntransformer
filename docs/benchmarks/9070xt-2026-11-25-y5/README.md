# y5 (Phase 3B wave 5): tier without the step, MTP by the planner's cost model, router top-k

Box A2, 2026-11-25, tree `feature/q4x-p3w5-y` from d0616d2. Commits 3995a28 (tier, margin, own-VRAM reading,
planner MTP), 1dbf26b (docs, router tests R8/R9), da91217 (router top-k, R10). Frozen binaries in
`qwen38-engine/dumps/y5/bin`: Q11 `ntransformer-q11` 14032151252767fa (ca1eb4f), `ntransformer-d0616d2`
dfb06aa02777882d, this lane `ntransformer-y5v6` 42e417f2f0790e8f (`y5v1` e8ba6d3c86ac5582 = 3995a28, before the
top-k change). Raw data: `dumps/y5/` (s/, det/, acc-*.out, prof-*/).

**No timed number in this directory.** The clean-box flag never appeared during the lane, so every number below is a
correctness or counter run (ionice idle for the correctness runs) or labelled "not timed". The timed A/B is
`run-timed.sh` (t1 + t2, see its header), to be run in a clean window.

## 1. Decode vs Q11's binary: what the gap is

Fixed-tier counter runs (E1/E2, `e1.sh`, `e2.sh`; `Q4X_VRAM_GB=7.0` puts every binary at 4,782 slots; not timed):

| session | prefill bits | S1 text | S1 file MB/token | S2 text | S2 file MB/token | P512 text | P512 file MB/token |
|---|---|---|---|---|---|---|---|
| e1-q11s0 | Q11 binary, share 0 | 9317d413 | 28.72 | c2c860b0 | 57.33 | 9b814e43 | 60.54 |
| e1-mq11 | d0616d2, `MOE=f16 PREDICT=0 Q8=0` (A5) | 9317d413 | 28.72 | c2c860b0 | 57.33 | 9b814e43 | 60.54 |
| e1-q11 | Q11 binary, default (share 1) | 83026548 | 27.72 | c2c860b0 | 55.87 | 9b814e43 | 57.90 |
| e1-m | d0616d2 default | 1e50ae03 | 32.61 | c2c860b0 | 66.65 | 5ce77bef | 48.67 |
| e2-f16 | d0616d2 `MOE=f16` | 5a31000d | 29.75 | 19828644 | 56.74 | d9499596 | 48.69 |
| e2-gemv | d0616d2 `PREDICT=0 Q8=0` | 83026548 | 27.81 | 19828644 | 55.43 | 9b814e43 | 61.41 |

- With Q11's bits, d0616d2 reproduces Q11's binary exactly: same texts, same file MB, H2D, VRAM hit and swaps per
  token at the same tier. The decode code did not get slower in what it reads.
- The default's speed follows the text the prefill bits produce, and the history of the requests before it. d0616d2's
  default S1 text (1e50ae03) reads 32.6 MB/token against 27.7-29.7 for the other variants' texts. S2's text is the
  same for all c2c860b0 rows, but after the 1e50ae03 S1 decode it reads 66.6 MB/token instead of 55.9-57.3. P512's
  default text is cheaper (48.7 vs 57.9-61.4).
- So Q11's binary at its default (c134: 25.87 / 18.75 / 20.34) against the merged default (22.33 / 16.64 / 19.14)
  is mostly different outputs, not a slower engine. Q11's default itself is residency-dependent (share 1): its S1
  text changed between c134's warm-up and measured pass.
- The tier: det's step and margin cost on average 0.125 + 0.08 GB (about 125 IQ2_XS slots, ~2.5 % of the tier).
  Q12's own sessions (c4-ob 4,679 vs c1-ob 5,025 slots: -1.2 points of VRAM hit, -2.5 to -3 % decode) put that at
  about 1 % of decode.

What changed (3995a28):
- No rounding step. The default's bits never depend on the tier (A7, and the 27 sessions below), so the step only
  cost slots and made the tier jump by ~170 slots between sessions.
- `kPostTierBytes` 0.2 -> 0.12 GB, and the MTP verify-window buffers are allocated before the tier.
- The engine reads its own device memory from its drm fdinfo (`/proc/self/fdinfo`, `drm-memory-vram`, each client
  once). It reports `engine_own_at_tier_gb`, `engine_own_peak_gb` and `others_at_tier_gb` in the bench JSON and the
  stats line. The fdinfo value equals the external monitor's (`vram_mon.py`) for the same pid (e3: 12.032 GB both).

Measured post-tier growth of the engine itself: 0.054-0.063 GB (IQ2_XS, MTP off/on), 0.020-0.022 GB (Q8_0).

## 2. Device cap: the engine's vs the desktop's

27 hog sessions (below): the engine's own peak stayed within its cap (`Q4X_DEVICE_MAX_GB - others_at_tier`) in
27/27. The device total went over `Q4X_DEVICE_MAX_GB` in 6/27, each time by other processes' growth after the tier
was placed (others +0.045 to +0.06 GB in four, +0.21 GB in one Q8_0 session, +0.43 GB in one): peaks 14.349-14.358
(cap 14.34), 14.327 (cap 14.20), 14.732. With the smaller margin the engine now uses its cap, so ~50 MB of desktop
drift is enough to cross it; Q4X_DEVICE_MAX_GB 14.34 still leaves 0.14 GB under the box's 14.5 GB rule.

## 3. Determinism (det's hog method), on the final binaries

`det-acc.sh` / `det-session.sh` / `det-analyze.py`, `determinism.json`. A separate process holds 0 / 75 / 150 / 300 /
450 / 600 MB during each session; each session = warm-up + 2 measured passes (3 requests per prompt). Sessions on
y5v1 (cycles 0-2) and y5v6 (cycles 0, 3-5; q8-on c2) together, so the check also covers v1 = v6 bits.

| group | sessions | hogs | tier sizes | distinct (ids, logits) per prompt | within a session |
|---|---|---|---|---|---|
| IQ2_XS default | 7 | 0-600 | 7 (4,490-5,157) | 1 / 1 / 1 | 1 |
| IQ2_XS head given, planner's MTP (depth 3) | 7 | 0-600 | 7 (3,833-4,500) | 1 / 1 / 1 | 1 |
| Q8_0 default | 7 | 0-600 | 7 (1,026-1,170) | 1 / 1 / 1 | 1 |
| Q8_0 MTP depth 3 (forced; the planner keeps it off) | 6 | 0-600 | 6 (810-959) | 1 / 1 / 1 | 1 |

## 4. MTP: the planner's choice

`moe/planner.h`: in R2 the planner keeps the head when DESIGN-v2 3.3's window model predicts >= 1.05x plain. Box A2
at the gate budgets: IQ2_XS predicted 1.17-1.25x (on, depth 3), Q8_0 0.99x (off). `test_moe_planner` F7 checks
both; the mutant `pays = fast` (the old rule) fails 3 checks (`mutant-planner.out`).

Not timed (det sessions, ionice idle, 14 requests each): planner MTP vs plain IQ2_XS S1 27.13 vs 22.20, S2 20.92 vs
16.43, P512 19.11 vs 18.92 tok/s (1.22 / 1.27 / 1.01x). Q8_0 forced depth 3 is slower (3.15 vs 4.34 on S1), as the
planner predicts. Against Strata (a) the row needs `run-timed.sh`.

## 5. MTP exactness in parity-gpu (`Q4X_ACT_Q8=1`)

`acc.sh` (S1, 32 tokens, every position's logits): MTP depth 3 = plain byte for byte on both files, on y5v1 and
y5v6. Q8_0 `12429824f2e34af5` (drafts accepted 17 of 25), IQ2_XS `6016aeec93501ea8` (9 of 12). Default mode: the
planner's MTP S1 = plain `1ad33de3050e6c35` (22 of 22 accepted). Default P512 `2cffeb09ff8cbadd` and Q8_0 default
`8d9975f7ad2ca7e9` unchanged from d0616d2.

## 6. Work part

Profile (`prof.sh`, rocprofv3 kernel trace + `Q4X_STEP_LOG`, IQ2_XS S1, 32 tokens, `Q4X_VRAM_GB=8 Q4X_RAM_GB=5`):
of the step's non-SSD time, 21.4 ms/token is the host waiting for each layer's router readback (the dense chain up to
the router, then the top-k), 0.9 ms host gaps, 0.8 ms dense issue. GPU kernels per token on y5v1: IQ4_XS q8_1 GEMV
3.69 ms (180 calls), router top-k 2.20 ms (48 x 45.9 us), BF16 staged GEMVs 3.54 ms, Q2_0 down 1.64, IQ2_S gate_up
1.50, F32 router GEMV 1.26, HC combine+RMSNorm 1.02, the rest under 0.7 each.

Taken: the top-k (da91217). Its n_used rounds read the lane's 16 entries from LDS in a loop per round; the entries now
sit in registers (one unrolled copy, NaN past n). Same picks by construction (the order `better` is unchanged);
test_q4x_moe R2-R10 and the engine shas confirm. 46-52 -> 22.6-23.9 us per launch in the unit test; in the engine
profile 45.9 -> 15.0 us (2.20 -> 0.72 ms/token). In the untimed det sessions the work part moved 27.86 -> 27.44
(S1), 27.70 -> 27.12 (S2), 29.30 -> 28.54 (P512) ms. Tried and dropped: ranking every entry against all n (63.8 us,
slower), DPP/permlanex16 exchanges instead of ds_bpermute (no gain alone; not kept).

Remainder against Q3's 22 ms: about 27.4 ms (S1, untimed) - 22 = 5.4 ms, in the dense chain's latency-bound kernels
(1,691 launches per token). The timed work part comes from `run-timed.sh` (work_ms of the y5 arm).

## Files

`run-timed.sh` (t1.sh, t2.sh, t1sum.py), `sess.sh`, `show.py`, `acc.sh`, `det-acc.sh`, `det-session.sh`,
`det-analyze.py`, `prof.sh`, `prof_sum.py`, `e1.sh`, `e2.sh`, `determinism.json`.
