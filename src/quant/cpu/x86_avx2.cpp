// CPU quant kernels, AVX2 exact tier (DESIGN-v2b 2.4). Owner: S2.
// Built with -mavx2 -mfma -mf16c (CMakeLists.txt); called only when the CPU reports AVX2.

#include "quant_cpu.h"
