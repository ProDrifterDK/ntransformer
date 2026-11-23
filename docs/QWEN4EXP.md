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
| S-set tokens (`tools/qwen4exp_parity.py`) | — | prompt argmax equal at every position; a first divergence only at a step whose oracle margin is below the oracle's self-disagreement floor (0.610 today: the largest margin at which two oracle runs disagreed on the S set) |

- Free-running, the per-op rows (elementwise, GEMV, GDN) do not apply: their inputs already
  differ. They are reported; non-finite values fail in every mode.
- The default-mode `indexer_q` x12 differences (the oracle's BF16 activation rounding) stay
  diagnostic; they are exact in the parity mode.
- Re-scored T2.2 S1 runs: `docs/benchmarks/parity/2026-11-22/README.md`, "Re-scored".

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
| `Q4X_MISS_SPLIT` | `cpu`, `gpu`, `hybrid` | `hybrid` | no |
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

Fixed shares on the RX 9070 XT box with the probe of 2026-11-23. The artifact
`docs/benchmarks/hwprobe-9070xt-2026-11-23.json` gives H2D 14.44 GB/s and a Q8_0 CPU rate of
54.5 GB/s. Six probe runs on the model drive that day gave H2D 14.42-14.44 GB/s and Q8_0
49.1-55.8 GB/s:

| Expert pair | R (GB/s) | k | `hybrid fixed` share | Strata PcieAuto converged to |
|---|---|---|---|---|
| Q8_0 x Q8_0 | 49.1-55.8, measured; 54.5 in the artifact | 1.85 | 0.15 (0.10 at R >= 54.6) | 0.15 |
| IQ2_S / IQ2_XXS / IQ1_M x Q2_0 | 19.55, Strata's Box A pool rate until S2/S5 measure it | 1.24 | 0.35 | 0.35-0.45 |

The Q8_0 share sits next to a rounding edge. The raw share is 0.125 at R = 7 x link / 1.85,
which is 54.6 GB/s at this link. One of the six runs (55.8 GB/s) rounds down to 0.10. Within a
cached probe the share is fixed. Re-running the probe (`force`, or a new probe key) can move it
by one 0.05 step on this box, and therefore change the bits. When comparing runs, record the
probe artifact alongside the outputs. Pin the share with `Q4X_MISS_SHARE=0.15` when two
machines or two probe runs must match.
