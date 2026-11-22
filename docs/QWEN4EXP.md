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
