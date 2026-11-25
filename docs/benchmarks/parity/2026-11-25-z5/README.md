# z5: Q8_0 batched prefill in the CPU oracle's exact arithmetic (Phase 3B wave 5)

Engine commit 5a1b164 (`feature/q4x-p3w5-z`, from d0616d2), HIP binary sha256 `738afeac69ece10c`. KL set: Q5's
four prompts (`../2026-11-24-q5/kl-set.json`, 1,989 prompt positions), references: Q5's llama.cpp CPU dumps
(`-ub 512`, e6d624b9a) and its Vulkan dumps. Correctness runs only (ionice idle), Q12 kl.sh budgets.

## Result

| | KL(ours ‖ cpu) | KL(cpu ‖ ours) | top-1 | logits vs the CPU oracle |
|---|---|---|---|---|
| llama.cpp Vulkan (baseline) | 0.011606 | 0.011952 | 0.9628 | |
| d0616d2 default (Q12 gate) | 0.013804 | 0.013986 | 0.9578 | |
| **5a1b164 default** | **0.000099** | **0.000102** | 0.9985 | prose, code, spanish: byte-identical (sha256 equal); chat: rows 0-457 byte-identical |

Per prompt (5a1b164): prose 0 / 0, code 0 / 0, spanish 0 / 0, chat 0.000397 / 0.000408.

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
