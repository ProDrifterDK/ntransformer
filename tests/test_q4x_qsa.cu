// qwen4exp QSA indexer K22-K23 and pool bookkeeping (DESIGN 5.4). Owner: T1.3b.
//
// Failure modes this test must catch:
//   - selection not equal to all cells for r < 2051
//   - wrong tail size (0-3 cells)
//   - pooled key not rotated at position 4j
//   - radix top-512 differing from a CPU stable sort on 10K pools with ties
//   - attention over the selected cells differing from CPU softmax
//
// Stub: exits 77 (SKIP) until T1.3b lands the kernels.

#include <cstdio>

int main() {
    std::puts("SKIP: test_q4x_qsa not implemented (T1.3b)");
    return 77;
}
