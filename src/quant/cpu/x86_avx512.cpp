// CPU quant kernels, AVX-512 fast tier, opt-in with Q4X_CPU_ISA=avx512 (DESIGN-v2b 2.4). Owner: S2c.
// Built with the AVX-512 F/BW/VL/DQ/VNNI/VBMI flags (CMakeLists.txt) on every x86 host; any code in this
// file may use AVX-512, so call into it only after a run-time CPU check.

#include "quant_cpu.h"
