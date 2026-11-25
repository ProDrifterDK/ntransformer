# z5: Q8_0 batched prefill in the CPU oracle's exact arithmetic (Phase 3B wave 5)

Validated binary: commit d7be235 (`feature/q4x-p3w5-z`, from d0616d2: 5a1b164 + d7be235), HIP binary sha256
`aff53fb2461de20c` (frozen as the z5 lane's `outputs/bin/n`). The first KL run below used 5a1b164's binary
(`738afeac69ece10c`); d7be235 changes only the K18 table-form instantiation (decode bits restored, see Acceptance), and
the final KL and acceptance runs (`kl-n.txt`, `kl-n-iq2.txt`, `acc.txt`) are from `aff53fb2461de20c`. KL set: Q5's
four prompts (`../2026-11-24-q5/kl-set.json`, 1,989 prompt positions), references: Q5's llama.cpp CPU dumps
(`-ub 512`, e6d624b9a) and its Vulkan dumps. Correctness runs only (ionice idle), Q12 kl.sh budgets. The final
logits are in `hermes-cold/qwen38-dumps/z5/kl-n/` (`SHA256.txt`), the oracle chat per-op dump in
`hermes-cold/qwen38-dumps/z5/oracle-chat/`.
## Result

| | KL(ours ‖ cpu) | KL(cpu ‖ ours) | top-1 | logits vs the CPU oracle |
|---|---|---|---|---|
| llama.cpp Vulkan (baseline) | 0.011606 | 0.011952 | 0.9628 | |
| d0616d2 default (Q12 gate) | 0.013804 | 0.013986 | 0.9578 | |
| **5a1b164 default** | **0.000099** | **0.000102** | 0.9985 | prose, code, spanish: byte-identical (sha256 equal); chat: rows 0-457 byte-identical |
| **d7be235 default** (`kl-n.txt`) | **0.000099** | **0.000102** | 0.9985 | same as 5a1b164 |

Per prompt (5a1b164 and d7be235): prose 0 / 0, code 0 / 0, spanish 0 / 0, chat 0.000397 / 0.000408.

IQ2_XS on d7be235 (`kl-n-iq2.txt`): KL 0.009146 / 0.009263 against Vulkan's 0.009530 / 0.009869: still a pass, with a
thinner margin than d0616d2's 0.008193 / 0.008298 (Q12 gate: 0.008338 / 0.008295). IQ2_XS's own weight-type paths are
not oracle-exact, so the shared changes (exp, norms, router order, attention) reshuffle its noise rather than remove
it. Per prompt: prose 0.006884, code 0.011714, chat 0.010981, spanish 0.006869 (Vulkan 0.007231 / 0.012370 / 0.013603 /
0.004630).

## Acceptance (`acc.txt`, binary `aff53fb2461de20c`)

| check | sha (first 16) | expected |
|---|---|---|
| Q8_0 parity `Q4X_ACT_Q8=1` S1 | `12429824f2e34af5` | recorded, unchanged |
| IQ2_XS parity `Q4X_ACT_Q8=1` S1 | `6016aeec93501ea8` | recorded, unchanged |
| token path (`Q4X_PREFILL=0`) | `53cb28b3d00dbe34` | recorded, unchanged |
| Q8_0 `Q4X_PREFILL_Q8=0` | `c04eeb2ba8cee6e2` | Q8a's bits, unchanged |
| IQ2_XS `Q4X_PREFILL_Q8=0` S1 | `3845dad5029c7b04` | unchanged |
| Q8_0 default S1, VRAM 6 / 6 again / 4 | `04c6fe8e573c34db` x3 | new default, repeatable and tier-invariant |
| IQ2_XS default S1 VRAM 8 | `6a48508206a61cdc` | new default (d0616d2: `1ad33de3050e6c35`) |
| `Q4X_PREFILL_EXACT=1` P512 chunk 512 / 64 | `8953ad935b0dfcb7` both | chunk invariance holds |

5a1b164 alone moved the Q8_0 parity sha (par-q8 read `09a945ea`): the compiler folded a `sqrtf` / `__fsqrt_rn` select
inside a kernel shared with decode. Bisected with frozen intermediate binaries; d7be235 splits that kernel into two
instantiations and restores the recorded sha.

Unit test `test_q4x_prefill_q8` (78 checks): the GEMMs match bitwise, and the math ports match this host's glibc and
AVX-512 bitwise over 3.1M inputs each; a deliberate mutant (wrong GEMM sum order) failed 65 of 78. Both builds pass with
no warnings in touched files; `ctest -R "test_q4x|test_moe|test_quant"` on HIP 20/20.

## Open items

- **Chat row 458, layer 15**: one mismatch remains (`ffn_out-15` row 458, 403 of 2,560 values off by one ulp). Its
  inputs, expert ids and router weights are all bit-equal; the row's router weights hold an exact tie (experts 503 and
  65). Cause not found. It is the only source of the chat prompt's KL 0.000397 (rows 458-495).
- **Not mirrored**: chunks under 64 tokens (the oracle's one-chunk FA; K21 instead, except under
  `Q4X_PREFILL_EXACT`), the sparse QSA attention past 2,051 cells, and the BF16-weight indexer GEMMs.
- **Host-specific exactness**: the byte-identical match holds for this oracle host kind only (libggml-cpu at
  e6d624b9a built `-march=native` on an AVX-512 Zen host, glibc 2.39).
- **Speed cost not measured by z5** (no clean-box flag during the lane). Untimed, contended correctness logs suggest
  about +1 s of GPU time per 512-token Q8_0 chunk (router-sync 1.34 -> 2.40 s), roughly 5 % on SSD-bound Q8_0 prompts;
  IQ2_XS prefill is GPU-bound, so its cost could be larger. `scripts/qbench.sh` is the A/B against d0616d2; lane g5
  runs it in the clean window.

## Why d0616d2 sat above Vulkan

The KL set's KL is a chaotic statistic. Every op of the batched prefill that is not bit-equal to the oracle
perturbs its output by an ulp; the next Q8_0 GEMM quantizes its input to q8_0, and an ulp near a rounding
boundary flips an int8 value (a 1e-5..1e-4 perturbation). GDN and attention state carry it to every later row,
and router near-ties turn it into different experts. First-token logits already differ by 1-7 % rel-L2 for every
implementation, Vulkan included. Variants of d0616d2 with the same per-op arithmetic class read 0.0138-0.0152
(`Q4X_PREFILL_EXACT=1` 0.015213 / 0.014675, `Q4X_PREFILL_CHUNK=128` 0.015108 / 0.014895), and fixing ops one at a
time did not lower KL monotonically (A 0.0168, B 0.0142, C 0.0125, H 0.0131). Only full bit-exactness collapses it.

Per-op attribution (`Q4X_PREFILL_DUMP`, `scripts/opdiff.py` against an oracle dump of the chat prompt whose
`result_output` is byte-identical to the KL reference): the first op whose row 0 (no history) differed, in turn:

| step | first mismatch (row 0) | cause | oracle form now used |
|---|---|---|---|
| d0616d2 | every Q8_0 GEMM output | K2 Generic order | tinyBLAS_Q0_AVX / vec_dot AVX2 order (8 lane fma chains, hsum_float_8) |
| | router / shared gate logits | hipBLAS SGEMM | tinyBLAS<16, __m512> (rows % 4 == 0, n >= 2) / ggml_vec_dot_f32 (64 chains) |
| | router probs, SwiGLU | expf, per-entry double sum | ggml_v_expf AVX-512, 16-run float sums added in double |
| C | hc_mixed-0 (1.3e-7) | float tree sum in rms_norm, GPU expf in sigmoid, contraction | in-order double sums, glibc 2.39 expf (FMA variant, ported from its instructions), no FMA (dsv4_hc_pre/post have none) |
| E | final_output-0 | GDN gates, delta order | sigmoid / softplus with glibc expf / log1pf, ggml_vec_dot_f32 / vec_mad order, gated rms_norm |
| H, J | q_conv_predelta-0, conv_output_silu-0 row 1 | HIP `__fsqrt_rn` is the native sqrt; ssm_conv is an fma chain for d_conv 4 | `sqrtf` (correctly rounded), fma chain |
| | attention layers | RoPE cosf / sinf, rotation, FA | host libm cos / sin table, ggml's fused rotate_pairs, tiled FA (KV tile 64) |
| m (5a1b164) | none through layer 14; ffn_out-15 row 458 | open (403 of 2,560 values at 1 ulp; its inputs, top-k ids and weights are bit-equal; the row's router weights hold an exact tie, experts 503 and 65) | |

What llama.cpp Vulkan does on gfx1201 (`ggml-vulkan.cpp`, `vulkan-shaders-gen.cpp`): Q8_0 matmuls on q8_1
activations through coopmat int8 (`mul_mmq_cm1`), F32 matmuls such as the router through coopmat1 with
`FLOAT_TYPE = float16_t` (f16-rounded inputs), flash attention through coopmat, GPU-native exp. It is not
bit-exact either; its 0.0116 is one draw from the same chaotic regime.

## Scope and limits

- `Q4X_PREFILL_Q8=1` (the default) only. Decode, the verify windows, the parity mode (`Q4X_ACT_Q8=1`, token path)
  and `Q4X_PREFILL_Q8=0` keep their kernels and bits (see the acceptance shas in the z5 report).
- Exact against this oracle on this host kind: libggml-cpu at e6d624b9a built `-march=native` on an AVX-512 Zen
  host, glibc 2.39. `test_q4x_prefill_q8` checks the math ports against the host's libm and AVX-512 and SKIPs
  that phase elsewhere.
- Not mirrored: chunks under 64 tokens (the oracle's one-chunk FA; K21 instead, except under
  `Q4X_PREFILL_EXACT`), the sparse QSA attention past 2,051 cells, BF16-weight GEMMs (the indexer, which feeds
  only the sparse selection).

## Reproduce

`scripts/klrun.sh <tag> <binary> "<prompts>" [ENV=..]` then `scripts/klscore.sh <out.txt> q8 <tag>`;
`scripts/oracle-chat.sh` (CPU oracle per-op dump) and a `Q4X_PREFILL_DUMP=<empty dir>` run, then
`scripts/opdiff.py <oracle dir> <engine dir> 496`; `scripts/acc.sh <binary>` (shas); `scripts/qbench.sh` (timed
A/B, waits for the clean-box flag).
