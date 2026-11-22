// qwen4exp router, experts and LM head K2-K8, K26 (DESIGN 5.4). Owner: T1.4.
//
// Failure modes this test must catch:
//   - router softmax / top-10 / renorm wrong on ties or at the 6.1e-5 clamp
//   - batched expert GEMV differing from CPU for n = 10 and n = 16
//   - weighted sum depending on expert completion order
//   - K2 differing from a CPU port of vec_dot_q8_0_q8_0 beyond rel 1e-6
//
// Stub: exits 77 (SKIP) until T1.4 lands the kernels.

#include <cstdio>

int main() {
    std::puts("SKIP: test_q4x_moe not implemented (T1.4)");
    return 77;
}
