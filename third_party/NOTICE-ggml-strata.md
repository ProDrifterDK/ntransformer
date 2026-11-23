# Third-party notices: ggml and Strata

Engine-native ports in this repository that follow ggml-cpu (llama.cpp, MIT) or Strata (MIT) code.
Each ported file also carries the notice in its header (DESIGN-v2b 2.4). Owner: S2 (S2c adds its rows).

| File | Origin path | Pin |
|---|---|---|
| `src/quant/cpu/scalar.cpp` | ggml `ggml/src/ggml-common.h` (grids, sign masks); dot order of `ggml/src/ggml-cpu/arch/x86/quants.c` | llama.cpp `e6d624b9a` |
| `src/quant/cpu/act.cpp` | ggml `ggml/src/ggml-cpu/arch/x86/quants.c` (`quantize_row_q8_0`), `ggml/src/ggml-quants.c` (`quantize_row_q8_K_ref`) | llama.cpp `e6d624b9a` |
| `src/quant/cpu/x86_avx2.cpp` | ggml `ggml/src/ggml-cpu/arch/x86/quants.c` (AVX2 dots, `quantize_row_q8_0`); Strata `engine/src/quant/x86/q8k_avx2.inc` (`quantize_row_q8_K`) | llama.cpp `e6d624b9a`; Strata v0.2.19 `c6f6427d9de9` |
| `src/quant/cpu/x86_avx512.cpp` | Strata `engine/src/kernels/cpu/iq_avx512.cpp` (IQ2_XXS / IQ2_S decode, `row_dot_x`, IQ1_M `rows_m`), `engine/src/kernels/cpu/expert.cpp` (Q2_0 VPMULTISHIFTQB unpack, VNNI dot); dot order of ggml `ggml/src/ggml-cpu/arch/x86/quants.c` | Strata v0.2.19 `c6f6427d9de9`; llama.cpp `e6d624b9a` |
| `tests/test_quant_cpu.cpp`, `tools/qwen4exp_oracle/quant_golden.cpp` | none (fixtures call the oracle's own functions) | llama.cpp `e6d624b9a` |
| `src/moe/miss_split.h` | Strata `engine/include/strata/core/pcie_share_rule.hpp` + `engine/src/program/generate.cpp` (PcieAuto) | v0.2.19 `c6f6427d9de9` |
| `src/moe/cpu_experts.cpp`, `tests/test_cpu_pool.cpp` | ggml `ggml/src/ggml-cpu/vec.h` (`ggml_v_expf`, `ggml_v_silu`, AVX2 and AVX-512 branches), `ggml/src/ggml-cpu/vec.cpp` (`ggml_vec_swiglu_f32`) | llama.cpp `e6d624b9a` |
| `src/quant/gpu/vecdot_q.cuh` | ggml `ggml/src/ggml-cuda/vecdotq.cuh`, `ggml/src/ggml-common.h`, `ggml/src/ggml-quants.c` (`dequantize_row_*`) | llama.cpp `e6d624b9a` |
| `src/quant/gpu/vecdot_iq.cuh` | ggml `ggml/src/ggml-cuda/vecdotq.cuh` (`vec_dot_{iq2_xxs,iq2_s,iq3_s,iq1_m}_q8_1`, `unpack_ksigns`), `ggml/src/ggml-common.h` (block layouts, `iq2xxs_grid`, `iq2s_grid`, `iq3s_grid`, `iq1s_grid_gpu`), `ggml/src/ggml-quants.c` (`dequantize_row_*`) | llama.cpp `e6d624b9a` |
| `src/quant/gpu/gemv.cu` | ggml `ggml/src/ggml-cuda/mmvq.cu`, `ggml/src/ggml-cuda/quantize.cu` | llama.cpp `e6d624b9a` |
| `src/quant/gpu/dequant.cu` | ggml `ggml/src/ggml-quants.c` | llama.cpp `e6d624b9a` |

ggml: MIT License, Copyright (c) 2023-2026 The ggml authors.
Strata: MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
