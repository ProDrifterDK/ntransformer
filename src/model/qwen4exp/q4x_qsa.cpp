// qwen4exp QSA pool bookkeeping (host). Owner: T1.3b.

#include "q4x_qsa.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace nt::q4x {

int64_t qsa_visible_pools(int64_t r, int kpool) {
    return r < 0 ? 0 : (r + 1) / kpool;
}

int qsa_tail_len(int64_t r, int kpool) {
    return r < 0 ? 0 : int((r + 1) % kpool);
}

bool qsa_is_dense(int64_t r, const QsaShape& s) {
    return qsa_visible_pools(r, s.kpool) <= s.top_pools;
}

int64_t qsa_sel_count(int64_t r, const QsaShape& s) {
    return int64_t(s.kpool) * std::min<int64_t>(qsa_visible_pools(r, s.kpool), s.top_pools) +
           qsa_tail_len(r, s.kpool);
}

int qsa_max_sel(const QsaShape& s) {
    return s.kpool * s.top_pools + s.kpool - 1;
}

QsaPoolRange qsa_new_pools(int64_t p0, int64_t n_tokens, int kpool) {
    if (p0 < 0 || n_tokens < 0 || kpool <= 0) throw std::invalid_argument("qsa_new_pools");
    QsaPoolRange out;
    out.first = p0 / kpool;
    out.count = (p0 + n_tokens) / kpool - out.first;
    return out;
}

namespace {
// Same order as the device: descending score, -0 == +0, NaN below every number,
// equal scores by ascending pool index.
bool ranks_before(float a, int64_t ai, float b, int64_t bi) {
    const bool an = std::isnan(a), bn = std::isnan(b);
    if (an || bn) return an == bn ? ai < bi : bn;
    return a > b || (a == b && ai < bi);
}
} // namespace

void qsa_select_reference(const float* scores, int64_t r, const QsaShape& s,
                          std::vector<int32_t>& cells) {
    cells.clear();
    if (r < 0) return;
    const int64_t nv = qsa_visible_pools(r, s.kpool);
    const int nt = qsa_tail_len(r, s.kpool);
    std::vector<int64_t> pools(nv);
    std::iota(pools.begin(), pools.end(), 0);
    if (nv > s.top_pools) {
        std::nth_element(pools.begin(), pools.begin() + s.top_pools, pools.end(),
                         [&](int64_t a, int64_t b) { return ranks_before(scores[a], a, scores[b], b); });
        pools.resize(s.top_pools);
        std::sort(pools.begin(), pools.end());
    }
    cells.reserve(pools.size() * s.kpool + nt);
    for (int64_t j : pools)
        for (int m = 0; m < s.kpool; ++m) cells.push_back(int32_t(j * s.kpool + m));
    for (int64_t p = r - nt + 1; p <= r; ++p) cells.push_back(int32_t(p));
}

} // namespace nt::q4x
