// qwen4exp full attention K18-K21, dense path (DESIGN 4, T1.3a). Owner: T1.3a.
//
// Failure modes this test must catch:
//   - q/k RMSNorm or NEOX rope on the wrong 64 dims, or wrong theta
//   - q / gate de-interleave swapped
//   - GQA 24/2 head mapping wrong
//   - decode or prefill differing from CPU softmax attention at ctx 1, 17
//     and 2051 (rel <= 1e-5)
//   - sigmoid output gate missing or applied before the value sum
//
// Stub: exits 77 (SKIP) until T1.3a lands the kernels.

#include <cstdio>

int main() {
    std::puts("SKIP: test_q4x_attn not implemented (T1.3a)");
    return 77;
}
