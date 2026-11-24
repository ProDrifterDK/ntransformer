# qwen4exp Q8c: the L set through the batched prefill, P2's three pools, 8K context (2026-11-24)

DESIGN-v2b row Q8c: P2's L-set acceptance through the batched prefill path, settle the three
`indexer_score` pools P2 left (layers 3/23/43), an 8K context without NaN.

- Engine: ntransformer `feature/q4x-p3w2-fp` at `363f3a9` (HIP build, RX 9070 XT). The binary that ran
  every check below is byte-identical to the final build.
- Oracle: P2's llama.cpp CPU dump `l1-oracle-cpu` (`e6d624b9a`, `-ub 512` for 0-2047, one token per call
  from 2048), `docs/benchmarks/parity/2026-11-23/`. No new oracle run was needed (see below).
- Model: Q8_0 (unsloth) for the L set; Q8_0 and ISTA IQ2_XS for the 8K context.
- Budgets (correctness runs): `Q4X_VRAM_GB=8 Q4X_RAM_GB=5 Q4X_MISS_SPLIT=gpu Q4X_DEVICE_MAX_GB=14.45`,
  `STAGE_MEM=16G`, `ionice -c 3`, loaded box (three fanout lanes, load 4-17).

## 1. P2's three `indexer_score` pools: settled at the oracle-source level

P2 found one pool per layer out of tolerance on its forced L1 run: layer 3 pool 139, layer 23 pool 352,
layer 43 pool 211 (max-abs 3e-4..1.35e-3), and suspected the oracle's batched pooling.

**The oracle is not the cause.** `scripts/pool_score_check.py` recomputes the pooled key in Python from the
oracle's own dumped raw keys with the arithmetic of llama.cpp's CPU graph (`qwen4exp.cpp`
`build_qsa_sel`, ggml-cpu `ops.cpp`): F16 cache rounding of the members, `((k0+k1)+k2)+k3`, `* 0.25`,
`rms_norm` (double sum of float squares), `* k_norm`, NEOX rope at the pool's first position with
`ggml_mrope_cache_init`'s angles and glibc `cosf`/`sinf`, the pair update exactly as `libggml-cpu.so`
executes it, F16 rounding when stored. Every op is per row, so a `-ub 1` run computes the same pooled
key from the same raw keys. Scored with the oracle's `indexer_q`, it reproduces the oracle's dumped
(batched) scores at pools 139/352/211 and their neighbours to <= 5.5e-7 at rows 2051/2100/2200/2332
(`pool-score-check.json`), while ours differed by 4e-5..9.5e-4. A targeted `-ub 1` oracle run was
therefore not needed.

**What our engine did.** `scripts/pool_delta_fit.py` fits the score error over all 282 QSA rows as a
change in one key element: each pool has exactly one element off by one F16 ulp (fit residual
5e-5..1.2e-4 of the error energy), elements 41/62/55, all in the rotated half, and the oracle's
pre-rounding f32 value of that element sits exactly on an F16 rounding midpoint (pools 139 and 211)
or one f32 ulp from it (352) (`pool-delta-fit.json`).

**Cause.** The rope pair update. `libggml-cpu.so` is gcc with contraction: `objdump` of
`ggml_compute_forward_rope_flt<float>` shows `vmulss` then `vfmsub231ss` / `vfmadd132ss`, i.e.
`d0 = fma(x0, c, -rn(x1 s))`, `d1 = fma(x0, s, rn(x1 c))`. Our `rope_row` wrote
`__fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s))`: nvcc fuses nothing there, and on HIP `__fmul_rn` is a
plain `a * b` with the contract flag, so clang fused the other operand pair. One f32 ulp in a value that
lies on an F16 midpoint is one F16 ulp in the stored key. The emulation of HIP's form
(`pool-emulate.json`, variant `swapped`) predicts all three pools; it also predicts pools that were
fine and misses others, because the device `cosf`/`sinf` move some angles too (see below), so the
emulation names the mechanism, not the exact set.

**Fix** (`q4x_qsa.cu`, `rope_row`, used by the pooled keys and the indexer query): the oracle's form,
written with `fmaf` and a product the compiler cannot fuse (`mul_rn`), so both compilers emit the same
operations (CUDA is compile-only on this box).

**Proof on the engine** (P2's forced L1 run repeated with the fixed binary, `Q4X_ACT_Q8=1`,
`Q4X_FORCE=l1-oracle-cpu`; `l1-compare-forced-v2.txt`):

| | P2 (`1cae483`) | Q8c (`363f3a9`) |
|---|---|---|
| `qwen4exp_compare.py --act-q8 --rechunk --allow-missing` (indexer_k_raw, indexer_q, indexer_score of the 12 QSA layers) | 3 failing (`indexer_score-3/23/43`) | **36/36 pass** |
| QSA top-512 sets, positions 2051-2332, forced inputs | 3384/3384 | **3384/3384** |
| Pools with any score error above f32 noise (1e-5), `pool-observed*.json` | 10 (max 1.3e-3) | 6 (max 1.2e-4) |

The three pools and one more (layer 47 pool 386) are gone. Six pools keep a one-F16-ulp offset in one
rotated element whose oracle pre-rounding value lies on an F16 midpoint (`pool-delta-fit-v2.json`):
layer 3/560, 7/294, 15/126, 23/237, 27/132, 43/579, max score error 1.2e-4, inside the tolerance. The
pair update is now the oracle's, so what is left is the angle: the device `cosf`/`sinf` are not glibc's.
glibc's `cosf`/`sinf` are not correctly rounded either: they differ from correctly rounded results at
1.9 % of the angles this model uses (positions 0-16383, measured on the host). With correctly rounded
cos/sin the emulation predicts no pool difference on L1. Bitwise equality would need a device port of
glibc's `sincosf` (its FMA build), which is left open (risk R-Q8c-1 in the lane report).

Decode bits below the QSA threshold are unchanged: pooled keys and the indexer query are only read past
2051 tokens (S1 hashes below).

## 2. The L set through the batched prefill

L1 (2,333 ids, `tests/data/q4x_lset_l1.ids`), Q8_0, batched prefill in the default arithmetic (chunks of
512, CPU share 1), 8 generated tokens. `Q4X_ACT_Q8=1` keeps the token-by-token prompt, so this run is
in the default (FP16 GEMM) arithmetic: free-running against the CPU oracle.

| Check (P2's acceptance) | Batched prefill (Q8c) | Token by token, `Q4X_ACT_Q8=1` (P2) |
|---|---|---|
| First 8 generated tokens equal to the oracle's | **yes** `[248068, 198, 760, 1156, 369, 9859, 3315, 781]` | yes |
| Non-finite logits | **0** over 2,340 positions | 0 |
| QSA selection vs the oracle's `indexer_score`, free-running (`sel-batched-v2.json`) | 422/3384 sets equal; mean 0.7 (layer 3) to 5.1 (layer 43) of 512 pools differ, max 3 at layer 3, 46 at layer 39; score rel-L2 8.4e-3 (layer 3) to 5.9e-2 | 763/3384; max 3 at layer 3, 34 at layer 39; rel-L2 3.6e-3 to 3.0e-2 |
| QSA selection with forced inputs | not measurable on the batched path (no Q4X_FORCE there); it runs the same K22/K23 kernels on T rows, which Q7a/P3 showed equal to single steps bitwise, and the forced token-path check is 3384/3384 (section 1) | 3384/3384 |
| Prompt argmax flips vs the oracle (`lset-check-batched-v2.json`) | 141 of 2,333 (120 in 0-2047, 21 in 2048-2332); 102 are the oracle's runner-up; median oracle margin 0.25, max 3.58 (position 730) | 105 (93 / 12); 80 runner-up; median 0.15, max 2.27 |
| Prompt time | 138.2 s (0.059 s/token; 0.416 s/token token by token in P2) | 970 s |

The batched path drifts further from the CPU oracle than the parity-mode token path: its GEMMs round
activations and weights to FP16 (Q8a's documented precision class; its S1 gate is the free-running
logits rule). The continuation is unchanged and no value is non-finite. The `-ub 256` oracle against
P2's oracle run had 9 flips in 2048-2332 with margins up to 2.23, so long-prompt flips at these margins
are within what llama.cpp's own schedules show; the extra flips in 0-2047 come from the arithmetic class,
not from QSA (QSA is dense there). `scripts/lset_check.py` reproduces P2's token-path numbers exactly
from P2's logits (`lset-check-p2-tokenpath.json`), which checks the checker.

## 3. 8K context

A prompt of 8,180 ids (`k8.ids`: the PP4096 ids, L1, then PP4096 again, cut at 8,180) in an 8,192
context, batched prefill (16 chunks), 8 generated tokens:

| File | Non-finite logits | Prompt | Device peak |
|---|---|---|---|
| IQ2_XS | **0** over 8,187 positions | 148.2 s (55 tok/s) | 14.54 GB |
| Q8_0 | **0** over 8,187 positions | 430.0 s (19.0 tok/s) | 14.52 GB |

## 4. Unchanged paths

S1, `Q4X_ACT_Q8=1`, 32 tokens, logits sha256: Q8_0 `12429824f2e34af5`, IQ2_XS `6016aeec93501ea8`
(39 positions each, 0 non-finite), equal to T2.2's / Q2's.
`ctest -R "test_q4x|test_moe|test_quant"` on HIP: 19/19 pass (`test_q4x_qsa`: pooled keys still within its
1-F16-ulp CPU bound, 38398/38400 exact). Builds: HIP and CUDA with no warnings.

## 5. Mutation check

Failure modes the forced-run check guards: (1) a rope form that is not the oracle's moves a stored
pooled key by one F16 ulp at midpoints; (2) the fix only hides the error on some layers; (3) the check
passes vacuously (nothing deviates in any build).

Mutant: `d1` back to the plain `__fadd_rn(__fmul_rn(x0, s), __fmul_rn(x1, c))` (HIP fuses it), `d0`
kept fixed; built from the committed tree, then reverted with `patch` (`grep -c MUTANT` = 0; the rebuilt
binary is byte-identical to the one that ran sections 1-4). The forced L1 run with the mutant:
`qwen4exp_compare.py` exits 1 with 3 failing tensors, `indexer_score-3/23/43` (first: layer 3, max_abs
3.605e-4 > 1.344e-4; `l1-compare-forced-mut.txt`), and the pools above noise are exactly P2's ten
(`pool-observed-mut.json`: 3/139, 23/352, 43/211, 47/386 plus the six residual pools). So the `d1` form
alone accounts for P2's three failures and the fourth (layer 47) pool.

## Files

| File | Content |
|---|---|
| `pool-score-check.json` | emulated vs oracle vs ours, the three pools and neighbours |
| `pool-delta-fit.json`, `pool-delta-fit-v2.json` | the one-element fit, before and after the fix |
| `pool-emulate.json` | per QSA layer, the pools whose stored key changes under each rope form / cos-sin variant |
| `pool-observed-p2.json`, `pool-observed-v2.json`, `pool-observed-mut.json` | per layer, the pools with score error above 1e-5: P2's run, the fix, the mutant |
| `l1-compare-forced-mut.txt` | compare.py on the mutant's forced run (exit 1) |
| `l1-compare-forced-v2.txt` | compare.py on the fixed forced run |
| `sel-batched-v2.json`, `lset-check-batched-v2.json`, `lset-check-p2-tokenpath.json` | section 2 |
| `scripts/` | the stdlib tools above, `chain1.sh` (every GPU run), `run.sh` + `poshash.py` (P3's, for the hashes) |

Regenerate: `B=<binary> TAG=v2 bash scripts/chain1.sh` (steps `forced lset k8iq2 k8q8 par`), then
`pool_observed.py`, `pool_delta_fit.py`, `sel_compare.py`, `lset_check.py` as in their usage lines.
Large outputs stay outside the repo (`/media/prodrifterdk/hdd4tb/Resyst/hermes-cold/qwen38-dumps/q8c/`).
The batched path's QSA scores come from the new diagnostic `Q4X_PREFILL_SCORES=<file>`.
