# QWEN4EXP: routing and expert cache

T0.4 of the qwen4exp design (DESIGN.md section 6): a measured routing trace of the
Qwen3.8-Flash-Next MoE router replayed over simulated expert caches, and the policy
recommendation that T4.2 applies. Produced by `tools/q4x_cache_sim.py`.

## Trace

- Model: Unsloth Q8_0 (huihui-ai abliterated v2), 6 splits, 188 GB, verified sha256.
- Oracle: llama.cpp `e6d624b9a`, CPU only (`--device none`, no Vulkan buffer), pinned
  build at `../llama.cpp-q4x-oracle`; dump tool `tools/qwen4exp_oracle/dump.cpp`.
- Prompt: 2,749 tokens of mixed text, tokenized by the oracle `llama-tokenize`
  (token ids in `prompt/prompt.ids`):

| Source | Tokens | Origin |
|---|---|---|
| English prose | 1,028 | `README.md` bytes 250-2850 of this repo |
| Spanish prose | 469 | Cervantes, Don Quijote (1605), part I ch. 1 opening, public domain |
| Code | 754 | `tools/qwen4exp_compare.py` bytes 0-2400 of this repo |
| Chat-template conversation | 496 | hand-written bilingual qwen-style `<|im_start|>` dialogue |
| Section separators | 2 | two `\n\n` joins |

- Captured as the prompt pass (`-ub 512`, 6 chunks, `--n-gen 0`), filtered to
  `ffn_moe_topk` and `ffn_moe_weights_norm` (10 normalized routing weights per
  token-layer; mean top-1 weight 0.217, top-3 share 0.484). Wall 960.5 s
  (load 106.3, prompt 854.2), peak RSS 13.8 GiB inside the 14G scope. 48 layers x
  10 experts x 2,749 tokens = 1,319,520 accesses. Routing is per-position math, so a
  prompt-pass trace is valid decode-order input; positions past 2,051 ran under
  QSA-selected attention, which does not change the router itself.
- Stored outside the repo at
  `~/.hermes/workspaces/qwen38-engine/dumps/routing-trace-2k/`
  (`trace_summary.json`, `dump/`, `prompt/`, plots, `hit_rates.csv`,
  `sim_summary.json`).

## Expert slice size, from the GGUF

Separate (not merged) Q8_0 tensors `blk.<l>.ffn_gate_exps` / `ffn_up_exps`
(`ne = [2560, 640, 512]`) and `ffn_down_exps` (`ne = [640, 2560, 512]`):
1,638,400 elements per expert slice at 34 B per 32 elements gives
**1,740,800 B per matrix, 5,222,400 B per routed expert** (4.98 MiB), and 3 reads per
expert. 24,576 experts total = 128.35 GB, matching DESIGN.md 1.1.

## Policies measured

Decode-order replay, one token at a time, layer by layer. Single tier: LRU, LFU
(LRU tie-break) and SLRU with protected percent 10/25/50/75/90, implemented with the
exact `nt::ds41::ExpertCacheIndex` semantics (probation + protected, promotion on
second reuse in a later batch, protected-overflow demotion, probation-LRU victims
first). Two tier (DESIGN.md 2.4, near-exclusive: VRAM hits do not touch the RAM
index): VRAM x RAM combinations with per-tier protected percent and the optional
demotion of VRAM-evicted protected entries into RAM. Capacities are expressed in
experts and in GB at 5,222,400 B per expert. A uniform-random routing control
(10 distinct experts per token-layer, fixed seed) makes skew measured, not assumed.

## Results (RX 9070 XT box, Q8_0)

Arithmetic of DESIGN.md 3.2 with the per-box link constants of its section
3.1: `t = max(E*m/Bnvme, E*(1-h_v)/Bpcie) + 45 ms`,
`E = 48 x 10 x 5,222,400 B = 2.507 GB`; h_v = VRAM hit fraction, m = both-tier miss
fraction. Bnvme/Bpcie are 4.3/14.4 GB/s on the 9070 box and 3.4/24 GB/s on
the 3090 box; every box-dependent number below uses its own box's constants
and DESIGN.md 2.1 capacities.

- The uniform control reproduces the design's uniform row: at the 9070 design tiers
  (VRAM 1,666 experts = 8.70 GB, RAM 2,466 = 12.88 GB) it gives h_v + h_r = 0.118,
  **1.79 tok/s**, against the design's estimated ~1.9. The design's conservative
  floor is confirmed.
- The real trace is strongly skewed: the same tiers give h_v + h_r = 0.73, **4.35x
  the 16.8 % capacity fraction** (the design's "skewed" guess was 1.5x). The top 32
  experts of a layer cover 37.1 % of its accesses (uniform: 6-8 %), top 64 cover
  53.3 %. Expected decode: **~5.0 tok/s at the 9070 tiers and ~9.2 tok/s at
  the 3090 tiers** (3,217 + 7,400 experts, at the 3090 box's own 3.4 GB/s
  NVMe / 24 GB/s PCIe), still NVMe-bound.
- Consecutive tokens share **36.5 %** of their expert sets (mean
  |set(t-1) ∩ set(t)| / 480; LRU at a one-token-footprint capacity of 492 slots
  reproduces it exactly, 0.3647 vs 0.3645). There is real prefetch signal for the
  DESIGN.md 2.5 proxy, and glm5's "no locality" finding does not transfer to this
  router.
- LFU is the wrong mechanism despite the skew: it is the worst policy below ~6,144
  slots (0.12 vs LRU 0.59 at 1,666) because the hot set drifts with the text; the
  frequency-pinned VRAM set of DESIGN.md 3.5 should not be pursued as stated.
  Recency plus protection (SLRU) is right.
- At the 9070 design tiers all SLRU configs land in 4.4-5.2 tok/s. Best:
  **SLRU protected 75 % on VRAM / 50 % on RAM, h_v = 0.482, h_r = 0.267, miss =
  0.251, 5.23 tok/s**. The design default 50/50 is within 5 % (4.96); plain LRU/LRU
  costs 16 % (4.41) and stays a valid fallback. Demotion is unnecessary at these
  tiers: none vs protected is identical (VRAM-resident keys almost always still
  have RAM copies under near-exclusive admission); demote-all adds only ~3 %.
- Marginal bytes on the 9070 box: RAM pays more than VRAM. At VRAM 1,666, RAM 1,230
  -> 3.88, 2,466 -> 4.96, 4,915 -> 7.25, 7,400 -> 8.90 tok/s. At RAM 2,466, VRAM
  819 -> 4.59, 2,048 -> 5.22, 3,217 -> 5.96 tok/s. `Q4X_RAM_GB` is the knob to grow
  first (within DESIGN.md risk R3's memory budget).

## Recommendation

Two-tier near-exclusive SLRU, `protected_percent` 75 (VRAM) / 50 (RAM), no
demotion, at the DESIGN.md 2.1 capacities: **~5.2 tok/s expected decode at Q8_0 on
the RX 9070 XT box** (uniform-routing floor 1.8, so the skew upside is real but
should not be planned on). DESIGN.md 3.5's "hot-set skew is upside" holds: measured
hit rates are 4.35x the capacity fraction, but the upside is structural to the SLRU
tier, not something LFU pinning can capture.

## Caveats

One trace, one mixed prompt, 2,749 tokens; the absolute hit rates are
trace-specific (text repetition in the chat and prose sections inflates temporal
locality somewhat). Routing skew across prompts may vary; re-measure with the
engine's `Q4X_TRACE` on real decode workloads in T2.3/T4.2 before freezing T4.2
parameters. `tools/q4x_cache_sim.py --self-test` checks the LRU/SLRU/LFU
implementations and the uniform-control identity (hit rate = capacity fraction).

## Parity tolerances (corrected DESIGN 5.3 table)

The per-tensor tolerances of `tools/qwen4exp_compare.py`, as corrected in DESIGN-v2b
section 7.2 (task P0) after the T2.2 review. **`Q4X_ACT_Q8=1` is the parity mode and the
gate for every task** (`--act-q8`); the default column (f32 activations) is diagnostic only.
"Forced" means the engine ran with `Q4X_FORCE` (every dumped tensor replaced by the oracle's,
so each tensor checks one op); "free-running" means no forcing (`--free`).

| Op class | Default (diagnostic only) | `Q4X_ACT_Q8=1` (gate) |
|---|---|---|
| Elementwise, norms, gates, softmax, rope, PLE hash rows | max-abs <= 1e-5 x max\|ref\|; hash rows identical | same |
| Single quantized GEMV (forced inputs) | rel-L2 <= 5e-2, cos >= 0.999 | rel-L2 <= 1e-4 (covers single Q8 rounding flips, measured <= 6.3e-5) |
| GDN o and state, one step | rel-L2 <= 1e-5 | same |
| Router top-10 set, forced inputs | >= 99 %, misses only where p10 - p11 < 1e-3 | 100 % |
| Router top-10 set, free-running | diagnostic | misses only where p10 - p11 < 1e-3 |
| `l_last`, logits, forced inputs | `l_last` rel-L2 <= 1e-2 (layer 0) to 5e-2 (layer 47), cos >= 0.999; logits argmax equal, rel-L2 <= 5e-2 | `l_last` rel-L2 <= 1e-3, cos >= 0.999; logits argmax equal, rel-L2 <= 5e-3 |
| `l_last`, logits, free-running | diagnostic | `l_last-47` and logits rel-L2 <= 1.25x the oracle's own `-ub 512` vs `-ub 1` drift (S1: 8.080e-2 / 6.058e-2; `--self-drift` takes it from a compare report of two oracle runs) |
| QSA top-512 pool set (positions >= 2051, from `indexer_score`) | reported | forced inputs: a differing set only where every pool that switched sides scores (in the oracle) within 1e-5 x max\|ref\| of the oracle's 512th-513th boundary; free-running: reported |
| S-set tokens (`tools/qwen4exp_parity.py`) | — | prompt argmax flips and a first generated divergence only where the oracle's top-2 margin is within the file's floor: the largest margin at which the oracle disagrees with itself on S1-S5 (`-ub 512` against `-ub 1` and against Vulkan). Q8_0: 0.6850844 (P1, S1 CPU vs Vulkan at token 4; re-derived by fxw2, see "Per-file floors") |

- Free-running, the per-op rows (elementwise, GEMV, GDN) do not apply: their inputs already
  differ. They are reported; non-finite values fail in every mode.
- The default-mode `indexer_q` x12 differences (the oracle's BF16 activation rounding) stay
  diagnostic; they are exact in the parity mode.
- Re-scored T2.2 S1 runs: `docs/benchmarks/parity/2026-11-22/README.md`, "Re-scored".

### Per-file floors (ruling of 2026-11-23)

The constants above were measured on the Q8_0 file. Main's ruling for the other supported file:
**IQ2_XS parity passes when our deviations stay within llama.cpp CPU's own disagreement on the same
file**, measured the way Phase 2 measured it on Q8_0: S1, 32 generated tokens, the oracle at
`-ub 512` against the oracle at `-ub 1`, both through `oracle-run.sh` (`--device none -t 6`), compared
with `tools/qwen4exp_compare.py --act-q8 --free --rechunk` and `tools/qwen4exp_parity.py`'s
`oracle_self` / `self_floor`. No tolerance code beyond this: the measured numbers are a per-file
profile in `tools/qwen4exp_compare.py` (`PROFILES`, keyed by the GGUF file name in the reference dump's
manifest; `--profile` picks one by name), and `qwen4exp_parity.py --profile` reads the S-set floor from
it. The Q8_0 profile is the table above, unchanged.

| Row | Q8_0 (table above) | IQ2_XS: the oracle's own disagreement on the file (measured) |
|---|---|---|
| Single GEMV, forced inputs, `Q4X_ACT_Q8=1` | rel-L2 <= 1e-4 | rel-L2 <= 5.457e-3: the oracle's largest GEMV-class rel-L2 against itself at layer 1, the first layer whose inputs differ (input `l_last-0` rel-L2 3.588e-7; `ffn_shexp_gated-1`) |
| Router top-10, forced | 100 % | 100 % (unchanged) |
| Router top-10, free-running | misses only where p10 - p11 < 1e-3 | at most 3 (token, layer) misses outside the 1e-3 escape and a set match >= 293/384, the oracle's own counts (their gaps 1.199e-3, 1.320e-3 and 1.602e-3) |
| `l_last-47` / logits, free-running | <= 1.25x 8.080e-2 / 6.058e-2 | <= 1.25x 5.134e-2 / 4.406e-2 (the oracle's own drift on this file) |
| S-set tokens (re-derived by fxw2, below) | prompt argmax flips and the first divergence only where the oracle's top-2 margin is at most 0.6850844 | the same rule at 0.2769775 |
| `l_last`, logits, forced | `l_last` <= 1e-3, logits argmax equal and <= 5e-3 | same |

Q2's S1 artifact rescored under this profile (engine commit 95bff22, the Q2 build that produced
`s1-iq2-q2-fq1` and `s1-iq2-q2-fr1`, logits sha256 6016aeec...): see "IQ2_XS rescore" in
`docs/benchmarks/parity/2026-11-23-iq2xs/README.md`.

Q5 (parity per quant, all three split modes, both files, and the KL yardstick
`tools/qwen4exp_parity.py --kl` on the fixed text set `kl-set.json`): `docs/benchmarks/parity/2026-11-24-q5/`.
Its README also records how far the single-pair oracle measurements behind the free-running S-set and
router rows of both profiles fall short of the oracle's own disagreement (IQ2_XS S1 Vulkan: 0.277 > 0.14778;
Q8_0: the oracle's `-ub 1` run itself flips S3 position 5).

### S-set floors over S1-S5 (fxw2, 2026-11-24)

Both S-set floors are now derived the way P1 derived Q8_0's: over S1-S5 (32 greedy tokens), the llama.cpp
CPU oracle at its default `-ub 512` (ref) against the same oracle at `-ub 1`, and against the Vulkan oracle.
The tool is `qwen4exp_parity.py --oracle-self` and `self_floor`. An event is either a first differing
generated token or a prompt position whose argmax differs. Each event is scored by the ref's top-2 margin
there, and the floor is the largest such margin. Raw per-event numbers are in
`docs/benchmarks/parity/2026-11-24-fxw2/floors-{q8,iq2}.json`.

| file | prompt | `-ub 1` vs `-ub 512` | Vulkan vs CPU `-ub 512` |
|---|---|---|---|
| Q8_0 | S1 | none | step 4 (0.6850844) |
| Q8_0 | S2, S4 | none | none |
| Q8_0 | S3 | step 15 (0.6100902); prompt pos 5 (0.12203) | none |
| Q8_0 | S5 | step 2 (0.2129955) | step 2 (0.2129955) |
| IQ2_XS | S1 | step 6 (0.0457182); prompt pos 0 (0.14778) | step 7 (0.2769775); prompt pos 0 (0.14778) |
| IQ2_XS | S2, S4 | none | none |
| IQ2_XS | S3 | none | prompt pos 2 (0.04021) |
| IQ2_XS | S5 | prompt pos 0 (0.091) | prompt pos 0 (0.091) |

- Q8_0 floor 0.6850844, the same value as before. Prompt flips are now allowed within it, because the oracle
  flips S3 position 5 against itself. Inclusive, as on IQ2_XS.
- IQ2_XS floor 0.2769775, up from 0.14778. The `-ub 1` pair alone gave 0.14778. Vulkan on S1 adds the larger
  event.
- The Q8_0 dumps are P1's (Box A). The IQ2_XS S1 dumps are Q2's and the S1/S4 Vulkan and S4 `-ub 1` dumps are
  Q5's. S2, S3 and S5 at `-ub 1` and on Vulkan are new, from Box A2, and so is the oracle CPU at `-t 12`. Box A2
  reproduces Box A's oracle byte for byte: IQ2_XS S2 CPU `604b4c905166ccab`, S4 Vulkan `9a18475280538ca8`, KL
  prose CPU IQ2_XS `7501d5fa22bbe1e8` and Q8_0 `5c9cf71bb4119285`, Q8_0 Vulkan `b836ae217a0942a1`.
- The rule is unchanged: one floor for both kinds of event, as `self_floor` computes it. A stricter reading
  would give prompt flips their own floor, the largest prompt-flip margin (Q8_0 0.12203, IQ2_XS 0.14778). It
  gives the same verdicts on Q5's artifacts.
- The free-running router row (IQ2_XS 293/384, 3 outside the escape) still comes from one S1 pair. The Vulkan
  graph cannot dump mid-graph tensors, so it has no S1-S5 counterpart.

Q5's S-set artifacts (engine 404501c, `Q4X_ACT_Q8=1`, logits unchanged on the HDD) rescored under these
floors (`docs/benchmarks/parity/2026-11-24-fxw2/rescore-q5/`):

| file | parity-cpu | parity-gpu | mixed-fixed |
|---|---|---|---|
| Q8_0 | ACCEPT 5/5 (S3's flip at pos 5, margin 0.12203, is the oracle's own) | ACCEPT 5/5 | REJECT: S1 step 12 at 3.152 (S3's flip at pos 3, 0.004, is within) |
| IQ2_XS | REJECT: S1 step 9 at 0.340; S4 prompt pos 3 at 0.437 | ACCEPT 5/5 | REJECT: S1 step 3 at 0.288 |

Q5's determinism column holds: every rerun is byte-identical.

### KL like for like: our batched prefill (fxw2, 2026-11-24)

Q5's KL set was re-run through the default path, Q8a/Q8b's batched prefill. Both sides now batch the prompt.
The reference is llama.cpp CPU and the yardstick llama.cpp Vulkan, both at their defaults (`-ub 512`), with
Q5's dumps reproduced byte for byte on Box A2. Each cell gives the set mean, KL(ours ‖ cpu) / KL(cpu ‖ ours):

| file | parity-cpu | parity-gpu | mixed-fixed | Vulkan |
|---|---|---|---|---|
| Q8_0 | 0.021912 / 0.022929 | same bits | same bits | 0.011606 / 0.011952: ours FAIL |
| IQ2_XS | 0.008193 / 0.008298 | same bits | same bits | 0.009530 / 0.009869: ours PASS |

- The three split modes give the same prompt bits, because the batched prompt does not read `Q4X_MISS_SPLIT`.
- On Q8_0, batching does not close the gap. The token path in the same default arithmetic is just as far from
  the oracle (0.023081). Q5's parity mode (`Q4X_ACT_Q8=1`, token path, Q8_0 activations like llama.cpp CPU's)
  is 0.012489.
- The Q8_0 KL distance therefore follows the activation rounding, and the batched prefill has no
  Q8-activation variant.
- Details and per-prompt numbers: `docs/benchmarks/parity/2026-11-24-fxw2/README.md`. Set maxima are in the
  `--kl` summary since fxw2.

## Reproduce

```bash
VENV=~/.hermes/venvs/gguf-convert/bin/python
D=~/.hermes/workspaces/qwen38-engine/dumps/routing-trace-2k
$VENV <repo>/tools/q4x_cache_sim.py --self-test
$VENV <repo>/tools/q4x_cache_sim.py --dump $D/dump --out $D   # ~2 min, writes CSV/PNGs/summary
# trace capture (CPU only, wrapped, serialized by oracle.lock):
qwen4exp_dump -m <model> --ids "$(cat $D/prompt/prompt.ids | tr -d '[] ')" \
    --out $D/dump --n-gen 0 --device none -t 6 -ub 512 \
    --filter '(ffn_moe_topk|ffn_moe_weights_norm)(-[0-9]+)?$'
```

## Runtime parameters: miss split (DESIGN-v2b 4.3, 4.4, 8)

A miss is a routed expert of a layer that is not in VRAM: it sits in the pinned RAM arena or on
the SSD. Each miss is computed either on the GPU (uploaded over PCIe into a slot, the PCIe lane)
or by the CPU pool in place (the CPU lane). The upstream author's round-2 decision 9 makes the
lane a runtime toggle with three modes. The rule and its parser are `src/moe/miss_split.h`
(task S7). The test is `tests/test_moe_split.cpp`. The Phase 3B consumer reads the variables.

In the terms of DESIGN-v2b section 8. "Exact" means no approximation and repeatable (I7):

| Variable | Values | Default (exact) | Breaks I7? |
|---|---|---|---|
| `Q4X_MISS_SPLIT` | `cpu`, `gpu`, `hybrid` | unset: the plan picks the mode (below); `gpu` on Box A for both files | no |
| `Q4X_MISS_SHARE` | `fixed`, `auto`, `<0..1>` (used by `hybrid` only) | `fixed` (probe share) | `auto` does |

- `cpu`: every miss is computed by the CPU pool, from the arena or from the read buffer once an
  SSD read lands. Nothing is uploaded for misses.
- `gpu`: every miss is uploaded and computed on the GPU. This is the Phase 2 behaviour.
- `hybrid`: the misses of a layer are ordered by (window routing count desc, expert id asc), and
  the leading `(n * round(256 share)) >> 8` go over PCIe. The rest go to the CPU. The share is
  chosen by `Q4X_MISS_SHARE`:
  - `fixed` (the default): `link / (link + k(R) R)`, rounded to 0.05 and kept in [0.10, 0.95].
    This is Strata's rule (`pcie_share_rule.hpp`, MIT). `link` is the probe's pinned H2D rate.
    `R` is the probe's CPU rate for the layer's expert type pair. `k` is 1.85 at R >= 30 GB/s,
    0.8 at R <= 12, and linear between. The inputs come from the hardware probe cache
    (`~/.cache/ntransformer/hwprobe.json`, `src/platform/hw_probe.h`). The share does not change
    during a run or between runs until the probe is re-run. Without a measured R, everything
    goes over PCIe.
  - `auto`: the same start, refined online from the pool's measured time per missed expert. It
    is Strata's PcieAuto: readings after 48, 96 and 96 windows, at least 300 jobs per reading, at
    most 3 updates, and a move only when the share changes by a 0.05 step. An SSD-landed miss
    may also switch to the lane projected to finish first. The bits then depend on timing, so
    this mode is opt-in.
  - `<0..1>`: that share, fixed.

Rules:
- The lane comes from the stable order, whatever tier holds the expert (I7 rule 1). RAM-vs-SSD
  membership, I/O completion order and thread timing never change it in `cpu`, `gpu`,
  `hybrid fixed` or `hybrid <x>`. Only `hybrid auto` is not repeatable. `--plan` and the stats
  line print the mode name: `cpu`, `gpu`, `hybrid fixed`, `hybrid auto` or `hybrid given`.
- All three modes are exact in the precision sense: no approximation. The CPU lane uses the
  exact CPU tier (S2, bit-equal to the llama.cpp CPU oracle). The GPU lane uses the expert
  kernels (S4). The modes round differently, so their outputs differ by GEMV-level noise. Each
  mode is repeatable on its own. For parity, the v2b 4.5 modes map to `Q4X_ACT_Q8=1` with:
  `parity-cpu` = `cpu`, `parity-gpu` = `gpu`, and `mixed-fixed` = `hybrid fixed`.
- An unknown value in either variable is refused. The engine does not guess a mode or a share.
  `Q4X_MISS_SHARE` is checked even when `cpu` or `gpu` ignores it. The v2b-only
  `Q4X_MISS_SPLIT=fixed|auto|<0..1>` spellings are refused. They are now `Q4X_MISS_SHARE`
  values under `hybrid`.

### Split-mode choice (fx2)

Measured on Box A, `gpu` beat `hybrid` (Q4: IQ2_XS S1 19.25 vs 13.20 tok/s) because the CPU lane sits on
the critical path: it runs on the host thread between the router readback and the ordered sum, and the
next layer's dense segment needs its output, while the PCIe lane's uploads are copy-engine DMA that
overlap the GPU's work and the SSD wait. With `Q4X_MISS_SPLIT` unset, `plan_moe()` now predicts each
mode's MoE critical path per decode token on its own placement (`predict_moe_step`, `src/moe/planner.h`)
and takes the shortest (ties: gpu, then hybrid). Per layer, with m expected non-VRAM experts of which
the share goes over PCIe:

- GPU own work: the experts the GPU computes, at S4's decode-shape bandwidth (370 GB/s).
- PCIe lane: n_pcie x bytes / H2D, minus the layer's SSD read time (R2), never below 0.
- CPU lane: 35 us fixed (pool dispatch and join, pinned output upload and its wait; Box A idle: 184 us
  per layer for 2.0 CPU experts, 150 us of it explained by the probe's rates) + n_cpu x bytes / R,
  counted where it exceeds the GPU's own expert work.
- Expected misses m = 10 (1 - c^0.15), c = the VRAM share of the layer's experts (SSD reads: the VRAM
  + RAM share). The exponent fits the measured VRAM hit rates (c^0.12-0.24 on Box A for both files).

`Q4X_MISS_SPLIT` stays the override and is taken as given. `--plan` prints the three predictions and
the reason line. Every mode is exact and repeatable (I7); only `hybrid` with `Q4X_MISS_SHARE=auto` is
not, and the plan picks hybrid's share mode only from `Q4X_MISS_SHARE`. Picks and evidence (table test
`test_moe_planner`, `test_split_choice`; fixtures are the real files' footprints):

| Box, file | predicted gpu / hybrid / cpu (ms per token) | pick | measured |
|---|---|---|---|
| A (9070 XT), IQ2_XS, 10 GiB | 1.87 / 5.56 / 8.20 | gpu | gpu faster: fx2 gate, idle box, 6 interleaved runs: 24.03 / 16.92 / 29.32 vs 18.61 / 14.17 / 19.13 tok/s, work 30.9 vs 43.6 ms (S1) |
| A, Q8_0, 10 GiB | 6.78 / 17.45 / 20.23 | gpu | gpu's work part smaller on all three prompts (Q4: 77.8 / 122.1 / 90.9 vs 138.0 / 137.7 / 139.2 ms); tok/s 3.41 / 2.13 / 3.40 vs 3.24 / 2.69 / 3.00 (loaded box, ranges overlap) |
| B (3090, upstream numbers: H2D 13.5, R 16 / 37.5 GB/s, SSD 3.4), IQ2_XS, R1 | 6.59 / 3.95 / 5.66 | hybrid fixed | not measured: R1 has no SSD wait to hide the uploads under, so the model expects the CPU lane to pay |
| B, Q8_0, R2 | 6.78 / 16.45 / 19.05 | gpu | not measured |

Since 2026-11-24 the box is Box A2: a Ryzen 9 9950X, the card on PCIe 5.0 x16 and the models on a PC801.
Its probe, the planner fixture, the shares (0.20 / 0.25 / 0.20 / 0.25) and the split pick (gpu on both
files) are in `docs/benchmarks/box-a2-2026-11-24/README.md`. The table below is Box A history.

Fixed shares on the RX 9070 XT box with the probe of 2026-11-23. The probe measures `R` for every
pair on the CPU lane itself (`moe::lane_rate`: S5's `CpuExperts` on the engine's default pool, one
token, 10 experts per layer, about 96 MB of synthetic experts so the weights come from DRAM, median
of 5 readings of 0.12 s), in the shipped HIP build. The artifact
`docs/benchmarks/hwprobe-9070xt-2026-11-23.json` is the median of three runs on the model drive
(H2D 14.42-14.43 GB/s in all three):

| Expert pair | R in the artifact (3 runs) | k | `hybrid fixed` share (3 runs) | before (placeholder) | Strata PcieAuto converged to |
|---|---|---|---|---|---|
| Q8_0 x Q8_0 | 45.6 (43.2-45.6, one 32.0 under load) | 1.85 | 0.15 (0.15, 0.15, 0.20) | 0.15 at 54.5 (probe-local kernel) | 0.15 |
| IQ2_S x Q2_0 | 21.3 (20.9-23.7) | 1.34 | 0.35 (0.35, 0.30, 0.35) | 0.35 at 19.55 | 0.35-0.45 (whole mix) |
| IQ2_XXS x Q2_0 | 14.6 (14.6-17.8) | 0.95 | 0.50 (0.50, 0.45, 0.40) | 0.35 at 19.55 | |
| IQ1_M x Q2_0 | 13.2 (12.7-13.9) | 0.87 | 0.55 (0.55, 0.55, 0.60) | 0.35 at 19.55 | |

So on the IQ2_XS file the 11 IQ2_XXS layers now send half their misses over PCIe and the 3 IQ1_M
layers 55 %, where the placeholder gave 35 % for all 48 layers; the 34 IQ2_S layers keep 0.35. The
Q8_0 rate moved from 54.5 (the old probe-local dot, next to the 0.15 -> 0.10 step at 54.6) to 45.6
(the lane), 16 % below that step and 24 % above the 0.15 -> 0.20 step at 36.8.

The table also shows the problem: a 0.05 step of the share is about +-8 % wide in `R`, and lane
readings swing more than that between probe runs under desktop load. A re-probe must not move the
share (and the hybrid output bits) on noise, so the probe has hysteresis (`keep_share_inputs` in
`src/platform/hw_probe.h`): a forced re-measure on a machine whose cache has the same key keeps the
cached H2D and each cached measured CPU rate unless the new reading differs by more than 35 % of it
(`kShareInputBand`). It is deterministic: the result depends only on the cached and the new
readings. Placeholder and zero rates are always replaced. Other hardware has another key and is
measured afresh. To take a new rate after a smaller real change, delete the cache. The first probe
on a machine still decides that machine's shares, so pin the share (for example
`Q4X_MISS_SHARE=0.15`) when two machines must match bit for bit, and record the probe artifact with
the outputs of a gated run.

## Expert formats and their bandwidth gates (DESIGN-v2b 2.2, 9)

Where each S3a/S3b GPU format occurs in the supported files, from the engine's `--inspect` of the
ISTA IQ2_XS file (bytes by class and type) and the Q8_0 file:

| Format | Occurs as | GPU kernel | Bandwidth gate |
|---|---|---|---|
| Q8_0 | Q8_0 file: dense and routed experts; IQ2_XS file: 7 small shared-expert tensors | `k_dense_gemv`, K4/K5 | existing |
| Q2_0 | IQ2_XS file: routed-expert down (48 layers), 5 shared-expert down; MTP pack experts | S3a GEMV, S4 | S3a: 2560 x 10240 >= 384 GB/s (met, 421-460) |
| IQ4_NL, IQ4_XS, Q6_K, IQ3_S | IQ2_XS file: dense projections, shared expert, embeddings, PLE table | S3a / S3b GEMV | dense GEMV at 2560 x 10240 >= 384 GB/s (IQ3_S 412 met) |
| IQ2_S, IQ2_XXS, IQ1_M | IQ2_XS file: routed-expert gate/up only (34 / 11 / 3 layers, [2560, 640] per expert); nothing dense | S3b GEMV (correctness), S4 expert kernels | moved to S4 (below) |

Operator decision on S3b's bandwidth finding (2026-11-23, recorded here, no kernel work):
IQ2_S, IQ2_XXS and IQ1_M appear in the supported files only as routed-expert gate/up matrices,
so their bandwidth gate is not the dense 10240 x 2560 GEMV gate. It moves to S4's expert kernels,
measured at the real expert shapes (gate and up [2560, 640] per expert, with the Q2_0 down
[640, 2560]) and at the decode and verify batch sizes those kernels run. S3b keeps its correctness
acceptance (rel <= 4.7e-8 vs f64, every column of ncols 1..8 bit-equal to ncols 1, oracle dequant
and grid hashes). S3b's measured numbers at 10240 rows x 2560 cols, ncols 1, gfx1201, more than
512 MB rotated (`stage-s3b-b2.out`; gate 384 GB/s = 60 % of 640):

| Format | GB/s | vs 384 |
|---|---|---|
| IQ3_S | 412.3 | met (stays a dense gate) |
| IQ2_S | 350.4 | -9 % |
| IQ2_XXS | 343.2 | -11 % |
| IQ1_M | 333.9 | -13 % |

At ncols 8 the same kernels give IQ3_S 228, IQ2_S 187, IQ2_XXS 121, IQ1_M 137 GB/s. S3b's
diagnosis: cache-resident times equal the DRAM ones, so the kernels are not DRAM-bound at this
shape. An empty kernel of the same grid takes about 4.9 us to launch, and the dependent weight-load
-> grid-gather chain over 3 short iterations per row (2560 cols = 10 blocks) sets the time. About
15 bit-preserving variants (LDS grids, rows per warp, persistent CTAs) stay within 5 %. llama.cpp's
own HIP `mul_mat_vec_q` is 1.9-2.5x slower at 4096 x 14336.

### S4's bar per window size (ruling of 2026-11-23)

S4 measured its expert kernels at the real shapes (10 routed experts per token, gate/up [2560 -> 640],
Q2_0 down [640 -> 2560], weights rotated over > 512 MB; `test_moe_kernels --bench`). At the
single-token decode shape (T = 1) IQ2_S, IQ2_XXS and IQ1_M reach 367.9 / 319.4 / 369.7 GB/s, below
the 384 GB/s bar (60 % of 640). The verify windows (T >= 2 distinct experts: 409-483 GB/s) and the MTP
fused Q2_0 instance (413.8 at T = 1) pass. The whole MoE section is about 4 ms of a decode token
(rocprofv3, IQ2_XS S1). **Ruling: the bar applies per window size. T = 1 decode is recorded as the
measured ceiling (the values above); T >= 2 windows and the MTP instance are gated at 384 GB/s.** The
fused single-launch gate_up + down is left as a later optimization, to be done only if a profile shows
the expert kernels dominating the token (they do not: 3.6 ms of 20.6 ms GPU busy after fx2, see
"Work part" in `docs/benchmarks/9070xt-2026-11-23-fx2/README.md`).

One S4 bench cell was corrupted: MTP fused Q2_0, "window T=4 distinct", both_us 298.845 (185 GB/s)
against its own gate_up 67.7 + down 36.3 us and chain 127.6 us. The cell is dropped; fx2's re-runs ran
while another process held the GPU and are not a value of record either (same README).

## CPU lane swiglu: `Q4X_CPU_SILU`

| Variable | Values | Default (exact) | Breaks I7? |
|---|---|---|---|
| `Q4X_CPU_SILU` | `native`, `avx2`, `avx512` | `native` | no |

The CPU lane's swiglu (`src/moe/cpu_experts.cpp`, S5) reproduces the oracle's
`ggml_vec_swiglu_f32`. Unlike the five dots, that function is not ISA-independent in ggml: it calls
`ggml_v_expf`, whose AVX-512 form (polynomial ending in + 1, then `scalef`) and AVX2 form
(exponent add) round differently on 8,195 of 84,256 test inputs. A `GGML_NATIVE` oracle build uses
the AVX-512 form on a CPU with AVX512F+DQ (Box A, Zen 4) and the AVX2 form otherwise (Box B, Zen 3).
`native`, the default, picks the form of a native oracle build on the CPU it runs on, so the CPU
lane stays bit-equal to ggml's native build on each box. S5's E4 check: the `avx512` emulation
hashes to the oracle binary's own `ggml_vec_swiglu_f32` (FNV d07bc4b3669a0430 over the 84,256
inputs) and the `avx2` emulation is bit-equal to ggml's AVX2 intrinsics.

This does not contradict "AVX2 first-class, AVX-512 opt-in" (DESIGN-v2b 2.4). That rule is about
the instructions and kernels the engine runs: the dot tier (`Q4X_CPU_ISA`) is AVX2 by default and
the AVX-512 kernels run only when asked. `Q4X_CPU_SILU` does not choose instructions. Both forms are
the same portable C++ (one lane at a time, `std::fma`, contraction off), so `avx512` runs on an
AVX2-only CPU too. It chooses which rounding to reproduce, and the exact default is the rounding of
the oracle the box is compared with. The dots need no such switch because the oracle's dots use the
AVX2 order on both boxes. The consequence is that CPU-lane bits on Box A and Box B differ in swiglu,
each matching its own oracle. To compare the two boxes bit for bit, set `Q4X_CPU_SILU=avx2` on
Box A. The GPU lane's `k_silu_glu` (`q4x_moe.cu`) matches neither form; that belongs to Q3/Q5.

## Approximate modes (task A1, DESIGN-v2b 8)

Three opt-in modes copy Strata v0.2.19's definitions. All are off by default. With any of them on, `--plan`,
the stats line and the bench JSON say "approximate: <list>". The measurements are in
`docs/benchmarks/9070xt-2026-11-24-a1/README.md` (loaded box, interleaved A/B, IQ2_XS at Strata's budgets).

| Variable | What it does | IQ2_XS KL vs exact (S1 / S2 / P512) | IQ2_XS decode vs exact (S1 / S2 / P512) |
|---|---|---|---|
| `Q4X_ROUTE_TAIL_SKIP=R` (1-9) | a routed expert outside VRAM at top-k rank >= R is neither read nor computed, its weight dropped (no renormalisation); off when VRAM holds >= 90 % of the experts | R = 7: 0.0125 / 0.0018 / 0.0103 | 1.13 / 1.09 / 0.90 (noisy) |
| `Q4X_ROUTE_PRIOR=L` | top-k picked on logit + L for experts in VRAM at the step's start; weights from the unbiased softmax, renormalised | L = 1.5: 0.141 / 0.010 / 0.100 | 1.91 / 2.89 / 1.55 |
| `Q4X_HC_Q8=1` | BF16 hyper-connection down/up projections quantized to Q8_0 at load (ggml reference rounding), f32 activations; inject and head mixer as stored; no-op on Q8_0 files | 0.0025 / 0.0006 / 0.0022 | 1.08 / 1.15 / 0.68 (noisy) |

`Q4X_HC_Q8` and the batched prompt (y6): from the batched prefill (Q8a) until y6, the prompt's hc_mix read the
separate BF16 inject rows as Q8_0 blocks (it ignored `HcMixWeights::inject_bf16`), so every prompt row's inject was
garbage and decode fell into a loop (S1 12 distinct ids of 128, S2 and P512 3). A1 measured the numbers above on a
tree without the batched prefill (the prompt ran token by token). Fixed in 420d79d; the mode's KL against the CPU
oracle on Q5's KL set is in
`docs/benchmarks/9070xt-2026-11-26-y6/README.md`.

KL is forced-token KL(exact || mode) over 128 continuation positions. For scale, the exact engine's own
parity mode (`Q4X_ACT_Q8=1`) differs from its default by 0.0034 / 0.0008 / 0.0028. `HC_Q8` is repeatable
like exact mode. The two routing modes depend on VRAM residency, so they repeat only at an equal VRAM tier
size (slot count), which moves by a few slots between processes on a box with a desktop. On Q8_0 the
routing modes change much more (S1: TAIL KL 0.136, PRIOR 0.488) and gain more (TAIL 1.62-1.84x, PRIOR
2.2-4.6x), because the Q8_0 VRAM tier holds only ~1,400 experts at these budgets.

## Verify windows and commit (tasks Q7a, Q7b; DESIGN-v2 5)

`Engine::window(tokens, T, ids)` runs the last accepted token and up to 4 drafts (T <= 5) at positions
n_past .. n_past + T - 1 and `Engine::commit(n_keep)` keeps the first n_keep rows. Afterwards every state
is bitwise that of n_keep `step()` calls; rejected rows leave nothing behind.

| State | In the window | At commit |
|---|---|---|
| GDN state + conv history | Q7a's kernels with `write_state = false` over rows 0..t from the persistent state; the window keeps each layer's qkv / beta / alpha / z rows | replay: the same two launches with `write_state = true` over rows 0..n_keep-1 (`verify_gdn_commit`) |
| KV cells, QSA ring, pooled keys, `n_tokens` | the decode step's appends (saved first by `verify_attn_save`) | rejected cells, the ring and the window's pool rows restored, accepted raw keys re-appended (`verify_attn_commit`) |
| PLE conv history | the decode step's update; the window keeps each row's conv input | last `hist` rows of [saved history, rows 0..n_keep-1] (`verify_ple_commit`, device copies) |
| PLE n-gram hasher (host) | advanced per row | restored, then fed the accepted tokens |

Batched rows (Q7d, `Q4X_VERIFY_BATCH=1`, the default). The T rows go through each layer together, each
kernel in its single-row arithmetic per row, so row t keeps plain decode's bits:

| Part | Batched form |
|---|---|
| dense GEMVs (projections, hc_mix, PLE key/value, shared expert, LM head) | `launch_dense_gemv_cols`: S3 formats on T q8_1 columns (S3's ncols path), BF16 through a staged kernel that runs every column's single-column fma chain on one staged weight chunk, Q8_0 per column; hc_mix's li rows through a strided output (ldy) |
| GDN | Q7a's window conv / delta over the T rows once (state read only), the window's rows written straight into the replay buffers |
| attention | `launch_verify_attn` (K18/K19 for T rows, QSA keys, per-row K23 lists, K20 per row) |
| F32 GEMVs (router, indexer, shared-expert gate) | `launch_f32_gemv_cols`: the staged K3 kernel with every column's chain and tree on one staged chunk |
| routed experts | one router readback per layer for all rows (`launch_router_topk_rows`); the union of the rows' experts goes through the store once (each expert read and uploaded once) and runs as S4 groups of the tokens routed to it, one launch per arrival class; K6 + K8 for all rows as Q8a's ordered reduce (`launch_prefill_moe_combine`: the same expressions in the same order) |
| PLE, HC, combine | the T-row forms of the decode kernels (`launch_ple_gate_norm` / `launch_ple_conv_add`, K9-K11) |

It runs when nothing per row would change the arithmetic: the default arithmetic (not `Q4X_ACT_Q8=1`),
every layer on S4 expert kernels (the IQ2_XS file; the Q8_0 file's K4/K5 experts keep the token-major
rows), the GPU lane only (no CPU-lane share), no dump / trace / tail skip / route prior. Otherwise, and with
`Q4X_VERIFY_BATCH=0`, rows are decode steps run token by token as before (uncaptured; the store commits
n_keep tokens at commit and `stats().tokens` counts only accepted rows in both forms). The CLI and the bench
run a round whose drafter offers nothing as a plain `step()` (row 0 alone, the same bits, with the
dense-segment graphs). Measured in `docs/benchmarks/9070xt-2026-11-24-q7d/`.

`Q4X_VERIFY_TEST=<depth>[:<ids file>]` (greedy CLI only) decodes through windows of 1 + depth rows with
forced drafts: with the ids of a plain run, window w keeps its first w % (depth + 1) drafts right, makes
the next one wrong and the rest right again. The logits written per position must equal plain decode's
byte for byte (Q8_0 `Q4X_ACT_Q8=1` S1 `12429824f2e34af5`, IQ2_XS `6016aeec93501ea8`, IQ2_XS default
`53cb28b3d00dbe34` at `Q4X_VRAM_GB=8 Q4X_RAM_GB=5 Q4X_MISS_SPLIT=gpu`). Single-lane modes only: in
hybrid / cpu splits the rejected rows' routing changes the VRAM tier, so the lanes and the bits may differ
(DESIGN-v2b 5).


## Batched prefill: main's rulings (provisional, pending upstream)

These two rulings answer the wave-2 review of Q8b and P3. R2 is provisional until the upstream author
confirms it. fxw2 re-measured both on Box A2; the numbers are in `docs/benchmarks/parity/2026-11-24-fxw2/`.

### R1. The CPU share is off by default (`Q4X_PREFILL_CPU_SHARE=0`); opt-in, approximate

Main's ruling (wave 4): R1 failed its own acceptance on Box A2 (the max KL to the CPU oracle is worse with the
share on both files, table below), so `Q4X_PREFILL_CPU_SHARE` defaults to 0. The share stays available as an
opt-in and is documented as approximate, for two reasons:
- quality: its max KL to the CPU oracle is above share 0's on both files (IQ2_XS 0.7957 vs 0.3688, Q8_0 1.1917
  vs 1.1046); the means tie;
- determinism: its CPU rows use the CPU lane's arithmetic, and which experts take that lane follows the VRAM
  residency at the layer's start. The tier size follows the desktop's VRAM use, and the swaps change residency
  between requests, so with the share on the prompt's bits vary across sessions and across repeated requests
  in one process (Q11: 3 distinct outputs in 3 passes; 1 with share 0). See "Determinism of the default mode"
  below.

The cost is prompt speed on IQ2_XS: P512 254-267 tok/s with the share against 134-135 without (R2's table).

The original acceptance and fxw2's measurement:
- KL to the llama.cpp CPU oracle, mean and max, no worse than the all-GPU batched path (`Q4X_PREFILL_CPU_SHARE=0`);
- argmax equality;
- the worst position's rel-L2 is reported next to them.

Re-measured on Box A2, against the oracle CPU at its default `-ub 512` (the KL set's reference). Budgets
`Q4X_VRAM_GB=6 Q4X_RAM_GB=5 Q4X_DEVICE_MAX_GB=14.45`, gpu split.

| file, sample | share 1: KL(ours ‖ cpu) mean / max | share 0: mean / max | KL(cpu ‖ ours) mean / max, share 1 vs 0 | top-1 agreement, share 1 vs 0 |
|---|---|---|---|---|
| Q8_0, KL set (1,989 positions) | 0.021912 / 1.1917 | 0.022516 / 1.1046 | 0.022929 / 2.4106 vs 0.022981 / 1.9292 | 0.9517 vs 0.9502 |
| IQ2_XS, KL set (1,989 positions) | 0.008193 / 0.7957 | 0.008291 / 0.3688 | 0.008298 / 0.9407 vs 0.008196 / 0.4083 | 0.9678 vs 0.9643 |
| Q8_0, S1 (8 positions), CPU `-ub 512` | KL(cpu ‖ ours) 1.460e-3 / 3.749e-3 | 1.430e-3 / 3.462e-3 | | argmax 8/8 both |
| Q8_0, S1, CPU `-ub 1` (Q8b's reference) | 1.623e-3 / 4.584e-3 | 1.639e-3 / 4.600e-3 | | argmax 8/8 both |
| IQ2_XS, S1, CPU `-ub 512` | 2.546e-3 / 7.821e-3 | 2.156e-3 / 7.208e-3 | | 7/8 both (the oracle's own flip at position 0) |
| IQ2_XS, S1, CPU `-ub 1` (Q8b's reference) | 1.764e-3 / 4.673e-3 | 1.906e-3 / 6.681e-3 | | argmax 8/8 both |

Worst-position rel-L2 against CPU `-ub 1` on S1 (Q8a's band is 1.25x the oracle's own `-ub 512` vs `-ub 1`):
- Q8_0: share 1 9.591e-2, share 0 8.849e-2; band 9.807e-2.
- IQ2_XS: share 1 7.332e-2, share 0 6.727e-2; band 7.262e-2. The share-1 value is the 1 % breach the review found.

Verdict against the acceptance as written: **not met on the max**.
- The means are a statistical tie. The paired block bootstrap of the KL-set difference, share 1 minus share 0,
  gives Q8_0 -0.000604 (95 % CI -0.002341 .. +0.000997) and IQ2_XS -0.000098 (95 % CI -0.000928 .. +0.000886).
  IQ2_XS's reverse-direction mean is 1 % higher with share 1.
- Share 1 has the higher maximum on both files. On IQ2_XS that is one position: chat position 17, where share 1
  gives 0.796, share 0 0.318 and Vulkan 0.443. Fewer positions exceed 0.1 with share 1: 14 against 19.
- On S1, share 1 wins against `-ub 1` and loses against `-ub 512`. Eight positions cannot separate the two
  paths.

Main ruled the flip (`PrefillOptions::cpu_share = 0.0`). At one VRAM residency both paths repeat: share 1's S1
runs repeat byte for byte, `58ee7653131595d4` on Q8_0 and `e9a68944915f67ad` on IQ2_XS, at fixed
`Q4X_VRAM_GB=6`. Across residencies only share 0 does.

### R2. I6 (chunked equals single-shot, bitwise) holds in `Q4X_PREFILL_EXACT=1`; the default path guarantees determinism

- In the opt-in exact mode, chunked and single-shot prefills give the same bits. On HEAD the IQ2_XS L1
  prompt (2,333 ids, past the QSA threshold) gives `2c5a707838ad1202` at chunk 8192 (one chunk) and at
  chunk 64 (37 chunks), with 0 non-finite values. That is P3's value, so Q8c's rope fix did not change
  these bits.
- The default batched path guarantees that the same prompt with the same chunk settings gives the same bits.
  Measured: the two S1 processes per file are byte-identical. On the KL set, the pg, pc and mx runs are
  three processes per prompt with identical bits, because the batched prompt does not read the miss split.
  The first 8 rows of Q8b's Box A S1 runs equal ours for both share 1 and share 0, at another VRAM budget.
- `Q4X_PREFILL=0` remains the token-by-token escape.

Cost of the exact mode on Box A2. Timed `--bench` at Strata's budgets (expert tier <= 9.27 GiB, device <=
14.45 GB, pinned <= 10 GiB), normal I/O priority, warm-up pass discarded. Two cycles were run, A/B/C then
C/B/A. Each cell gives cycle a / cycle b, and each value is the median prompt tok/s of 2 measured passes:

| prompt | default (share 1) | `Q4X_PREFILL_CPU_SHARE=0` | `Q4X_PREFILL_EXACT=1` | exact vs default | exact vs share 0 |
|---|---|---|---|---|---|
| IQ2_XS P512 | 253.6 / 267.5 | 135.2 / 133.5 | 126.5 / 126.9 | -51 % | -5.7 % |
| Q8_0 P1chat76 | 10.36 / 10.19 | 9.86 / 9.85 | 9.83 / 9.81 | -4.4 % | -0.4 % |

The exact mode forces share 0. Most of its cost is the lost CPU share; the 32-token GEMM tiles cost 5-6 %
on IQ2_XS and nothing measurable on Q8_0, which is SSD-bound. The box carried other lanes' jobs between
runs (load average 7-15); the shared GPU lock keeps engine runs from overlapping.


## Determinism of the default mode (wave 4, lane det)

Contract: with the same prompt and settings, the default mode gives byte-identical logits and tokens across
sessions on the same box, whatever the desktop's VRAM use within the reserve, and across repeated requests in
one process. Residency may change speed, never bits.

How it holds:
- Every routed expert is computed on the GPU with the same kernels, whether it was a VRAM hit or an upload, and
  each writes only its own rows; the reduce runs in k order (I4). So the bits do not depend on which experts are
  resident, on the swaps, or on I/O timing. This covers the token path, the batched prefill and verify windows.
- The two defaults that broke this are now opt-in: `Q4X_PREFILL_CPU_SHARE` defaults to 0 (R1 above), and an
  unset `Q4X_MISS_SPLIT` picks `gpu`. The planner still predicts `hybrid` and `cpu` and names the faster one as
  an opt-in in `--plan` (on Box A2 it predicts gpu fastest on both files, so nothing changes there). With
  `hybrid` or `cpu` the lane of a miss follows residency, and the bits are repeatable only at the same residency
  (I7).
- The VRAM tier, which sets the speed, is cut from live device memory as it is (wave 5, y5). det had rounded
  it down to 0.25 GB steps; since the bits never depend on the tier, the step only cost slots (avg 0.125 GB,
  ~75 IQ2_XS slots) and made the tier jump by ~170 slots between sessions. Now the desktop's few MB move it by
  a few slots.
- `Q4X_DEVICE_MAX_GB` holds for the engine's own use: the tier cut leaves 0.12 GB (`kPostTierBytes`) for what
  the engine allocates after the tier (runtime code objects, BLAS and graph buffers); the MTP verify-window
  buffers are now allocated before the tier. The engine reads its own device memory from its drm fdinfo
  (`engine_own_at_tier_gb`, `engine_own_peak_gb`, `others_at_tier_gb` in the bench JSON and the stats line),
  so a session can tell the engine's growth from the desktop's: the engine holds the cap when
  `engine_own_peak <= Q4X_DEVICE_MAX_GB - others_at_tier`. Growth of other processes during a session (Q12: the
  desktop +0.43 GB in 3 sessions) is outside the engine's control and shows as `device_used_peak` above the cap.

## Batched prefill: grouped experts and the predicted next-layer stream (wave 4, lane pfx)

Q11 measured IQ2_XS P512 at 0.49x Strata (b). The logs show two limits. With the CPU share at 0 (the default
since R1), a warm P512 takes 3.8 s, and 1.5 s of that is the router sync waiting on the GPU. A cold P512 takes
5.1 s, and 4.0 s of that is SSD wait. The GPU limit is per expert: about 12,500 experts per P512, each an FP16
dequant (9.8 MB written, then read back) plus two hipBLAS GEMMs at N of about 20 tokens, for about 200 us. The
SSD limit is that the next-layer stream never runs at 512 tokens (51 % union < the 90 % gate), so the drive
idles between a layer's last read and the next layer's routing.

What changed (`src/model/qwen4exp/q4x_prefill.h`):
- `Q4X_PREFILL_MOE=gemv` (default): the routed experts of a layer whose pair has GPU expert kernels (the
  i-quant / Q2_0 pairs of `moe/expert_kernels.h`; Q8_0 layers keep the FP16 path) run on those kernels, the same
  ones as decode and verify windows. The m2 rows are quantized to q8_1 once per layer. An expert with n tokens
  becomes ceil(n / 8) groups. Every expert usable at a moment goes into one launch per column bucket (1, 2, 4, 8)
  of gate_up and down: first the resident ones and the RAM uploads, then, while reads land, whatever landed
  since the last launch (`ExpertStore::next_ready(false)` polls without blocking). Each routed row is the
  default decode step's arithmetic on its m2 row, whatever the grouping, the waves or the residency. No FP16
  copy of an expert is made. `Q4X_PREFILL_MOE=f16` gives the earlier path and its bits.
- `Q4X_PREFILL_PREDICT=1` (default): right after layer l's router, layer l + 1's router runs on layer l's m2 rows.
  Once layer l's demand reads are queued, the store prefetches the predicted experts in neither tier (most
  predicted tokens first, within `Q4X_PREFILL_RING_MB`) at PREFETCH priority. A layer split into several demand
  batches also prefetches its later batches' misses. Prefetches never change VRAM membership (I7), and every
  expert runs on the GPU, so the bits do not depend on them. `Q4X_PREFILL_PREDICT=0` restores the 90 % rule.
- `Q4X_READERS` default 6 -> 16 (`moe/planner.h` kReadersDefault, the reader pool shared by decode and prefill).
  O_DIRECT reads of the IQ2_XS expert parts (516 / 516 / 456 KiB at random offsets, the drive's 128 KiB maximum
  request, kyber) on the PC801, three interleaved repetitions: 6 threads 2.60 GB/s, 8 2.70, 12 3.07, 16 3.22.
  Q8_0's 1.7 MB parts read 5.8 GB/s at both 6 and 16. Timing only.
- The verbose per-chunk line now reports the store's VRAM / RAM / SSD experts, the GB read, prefetches issued and
  dropped, demand waits on a prefetch, how many predicted experts were really routed, and the grouped launches.

Determinism (det's contract) holds: with the CPU share 0, no routed row's arithmetic depends on residency or
timing. The default IQ2_XS prefill logits change (the routed rows move from FP16 GEMMs to the q8_1 kernels). The
parity shas (`Q4X_ACT_Q8=1`, token path) and the token-path default do not change. Measurements: see the lane
report (wave 4, pfx). On the day of this change the GPU was blocked by a guard ABORT, so they were not taken.

## Prompt reads: readers, stream batches, merged reads (wave 5, lane x5)

Q12 measured IQ2_XS P512 at 0.44x Strata (b). The profile of one P512 (gate budgets) showed a drive-bound chunk:
5.4 of 5.9 s waiting on the SSD, 15.0 GB read, 6 readers. Three causes, three changes:
- The engine ran 6 readers. pfx's default of 16 fed only the printed plan. `plan_engine` now hands the plan's
  readers to the engine when it has an SSD tier (`Q4X_READERS` still overrides).
- The prompt evicted its own hits. A 512-token chunk routes about 261 of a layer's 512 experts, about 12,500
  over the model. VRAM and RAM hold about 12,300 together. Every miss was admitted like a decode step's: it took
  a VRAM slot, the victim went down to the arena, and that evicted an arena entry. Prefetches went into the
  admission part too. This is an LRU scan bigger than the cache, so the later layers found almost nothing.
  `Q4X_PREFILL_ADMIT=0` (default) makes the prefill's demand batches stream batches (`moe/expert_store.h`). A
  stream batch computes resident experts in place, stages the rest through slots that return free at end_layer,
  and leaves RAM hits in the arena. Its file reads and prefetches are transient. `Q4X_PREFILL_ADMIT=1` restores
  the old rule.
- Small requests read slowly. One 516 KiB part per request reads at about 2.3-3.2 GB/s on the PC801. Two to four
  touching parts in one request read 2.8-3.6 GB/s (scratch O_DIRECT probe on a busy box). The store now sorts
  the file reads of one batch or prefetch call by offset. It reads parts whose aligned spans touch (the same matrix
  of consecutive experts) in one request of at most `Q4X_READ_MERGE_KB` (default 4096, 0 = off). The request
  lands in the reader's bounce buffer and is copied out. This is Strata's merge rule (`expert_source.cpp`).
- `Q4X_PREFILL_PREDICT_MIN` (default 2): the predicted next-layer stream reads only experts that at least two of
  the chunk's rows predict. Each mispredicted read costs drive time (P512: 11.9 -> 10.7 GB read).
- `Q4X_PREFILL_KEEP_TOKENS` (default 2): a stream batch admits the experts that the chunk's last 2 rows route
  to, as a decode step would. Decode goes on from there. With 0, decode after a prompt ran 2-4 % below
  d0616d2's, which admitted the whole prompt. 8 recovers all of it but the P512 prompt then takes 5 % longer
  (the kept experts push VRAM residents out). Profile: `docs/benchmarks/9070xt-2026-11-25-x5`.

None of these changes the arithmetic. Every expert still runs on the GPU from a VRAM slot, so the default bits
and the parity shas stay as recorded (acceptance in `docs/benchmarks/9070xt-2026-11-25-x5`). Determinism holds:
VRAM membership is still a function of the demand sequence (I7). A stream batch's staged experts leave VRAM in
its end_layer, in a fixed order.

## Prompt reads: where P512 time goes, and dropped mispredictions (wave 6, lane x6)

The g5 gate left IQ2_XS P512 at 0.944x Strata (b) and 0.837x (a). A per-layer timeline of one P512 chunk at the
gate's budgets (`Q4X_PREFILL_TRACE=1`, `Q4X_READ_TRACE=<file>`, `docs/benchmarks/9070xt-2026-11-26-x6`) shows a
drive-bound chunk:
- The drive is busy 95 % of the 2.8 s chunk, with 15 of 16 reads in flight, at about 4.0 GB/s, for 10.4-10.8 GB.
  Dense and shared-expert GPU work (1.0 s) is hidden under it; expert dequantization is no longer on the path
  (the grouped kernels read the experts in place).
- Queue depth is not the lever. Under the GPU lock (no other engine reading), random 0.5 MiB reads give about
  3.0 GB/s at any depth from 8 to 128 threads; only multi-MB contiguous requests go faster.
- Bytes are the lever. Strata's counters put its P512 prompt at about 6.1-6.3 GB of file reads (request total
  minus its decode's). Of the prompt's 12,539 routed experts our tiers hold about 5,900. A resident set ranked by
  the profile, of the same size, would leave about 3,700 to read instead of about 6,700.
- Holding prompt-popular experts costs decode. `Q4X_RAM_RANK_WINDOW` / `Q4X_VRAM_RANK_WINDOW` (default 0 = the SLRU
  tail) evict the worst profile rank among the W oldest probation entries. VRAM W 256: P512 -4 %, S2 decode -3.5 %;
  W 1024: -13 % / -20 %. The arena window behaves the same way. Both stay opt-in.
- The prefill CPU share does not help here: `Q4X_PREFILL_CPU_SHARE=0.5` left P512 at 2.76 s, because the CPU lane
  moves GPU and PCIe work, not drive bytes.
- 9.3 % of the predicted next-layer stream is not routed, and 42 % of the stream is still queued when the layer's
  router ids arrive. `Q4X_PREFILL_CANCEL=1` (default) drops those reads at that point
  (`ExpertStore::cancel_prefetch`). Queued requests that fill only unrouted experts are never read. Landed ones
  leave the arena. One with a part in flight leaves the index and its slot returns free when the read lands. This
  took P512 from 2.77 to 2.63-2.64 s (9.89 vs 10.46 GB) and Q8_0 P1 from 6.97-7.09 to 6.52 s (34.6 vs 37.0 GB)
  on the same binary, with decode unchanged (untimed sessions). It is
  timing only: VRAM membership and every expert's lane are untouched.
- The MTP arm also spends about 0.1 s of its 3.2 s chunk on the per-token MTP catch-up after the layers.

## Decode reads: prefetch by default for small experts (wave 7, lane y7)

Gate 5 (fast drive): IQ2_XS no-MTP decode S1 0.985x and P512 0.874x Strata (b). Strata (b) reads only on demand.
It uses Linux AIO O_DIRECT, one `io_submit` per layer, a static VRAM profile cache and a static RAM copy, and the
CPU computes the misses. A fit of its gate-5 tokens gives 20.9 ms + 0.446 ms per file MB. Ours pays the same per MB
(0.45-0.47 ms), but has a larger fixed part, and on P512 more MB. The drive was idle half of our decode, waiting
on GPU work. The changes (docs/benchmarks/9070xt-2026-11-28-y7):
- Next-layer prefetch (Q10) is on by default when the plan has an SSD tier, experts of at most 3 MB
  (`moe::kReadersLargeExpertBytes`) and MTP off. `Q4X_PREFETCH=0/1` overrides this. Q8_0 and every MTP plan
  keep it off.
- A prefetch read never preempts a demand read: a 1.5 MB demand batch took 773 us with no prefetch read in flight
  and 1.4-1.7 ms with 5-6 or more. `Q4X_PREFETCH_INFLIGHT` (default 2) therefore caps the prefetch reads in flight
  during a decode step (`io::Reader::set_prefetch_cap`; 0 outside steps, so the prompt keeps every reader). A demand
  batch that routes an expert whose prefetch reads are still queued moves them to demand priority.
- The prediction is read transient and queued in rank order (precision outside VRAM by rank 0.72 down to 0.21).
  `ExpertStore::drop_predicted` drops the predicted experts the layer does not route at its readback. Without it, a
  prefetching decode raised the next P512 prompt's reads from 9.58 to 9.84 GB.
- `Q4X_READ_CHUNK_KB` unset now gives adaptive demand chunks in the same regime (else one request per matrix, -1
  explicitly). Chunks apply to normal batches only: stream batches and prefetches merge. Before this change,
  chunking had made the P512 prompt 2.40 -> 3.03 s.

Untimed at the gate budgets, against d46fb77: S1 +9.6 %, S2 +9.5 %, P512 +11.6 %. The MTP and Q8_0 rows are
unchanged. Projected onto gate 5, S1 is 1.079x, S2 1.479x and P512 0.975x (geomean 1.159). Every exact sha is
unchanged: all of it is timing only (I7).
