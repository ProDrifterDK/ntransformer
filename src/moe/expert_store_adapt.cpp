// Expert store adaptive swaps every N committed tokens, up to K, admit at window boundary
// (DESIGN-v2b 4.4 rule 2, 9). Owner: S8b.
//
// The swap policy: Strata v0.2.19's adaptive VRAM tier (engine/src/program/generate.cpp adapt(),
// terminal/tools/replay_cache_policy.py adapt_round; MIT, Copyright (c) the Strata authors),
// with explicit tie-breaks so the choice is a function of its inputs. The mechanism (eviction,
// demotion, copies, admission) is ExpertStore::commit_tokens in expert_store.cpp.

#include "expert_store.h"

#include <algorithm>

namespace nt::moe {

std::vector<SwapPick> choose_swaps(int n_layers, int n_experts, const float* usage, const uint8_t* resident,
                                   const SwapConfig& cfg) {
    std::vector<SwapPick> swaps;
    if (cfg.every <= 0 || cfg.max <= 0) return swaps;
    std::vector<std::pair<float, int>> cand, vict;
    for (int l = 0; l < n_layers; ++l) {
        const float* u = usage + (size_t)l * (size_t)n_experts;
        const uint8_t* r = resident + (size_t)l * (size_t)n_experts;
        cand.clear();
        vict.clear();
        for (int e = 0; e < n_experts; ++e) {
            if (!r[e]) {
                if (u[e] >= cfg.min_count) cand.emplace_back(u[e], e);
            } else {
                vict.emplace_back(u[e], e);
            }
        }
        if (cand.empty() || vict.empty()) continue;
        const size_t nc = std::min(cand.size(), vict.size());
        // Most-used candidates against least-used residents; equal counts: lower id first.
        std::partial_sort(cand.begin(), cand.begin() + (std::ptrdiff_t)nc, cand.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        std::partial_sort(vict.begin(), vict.begin() + (std::ptrdiff_t)nc, vict.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first || (a.first == b.first && a.second < b.second); });
        for (size_t i = 0; i < nc; ++i) {
            if (cand[i].first < vict[i].first + cfg.min_gain) break;   // the engine stops at the first miss
            swaps.push_back({l, cand[i].second, vict[i].second, cand[i].first - vict[i].first});
        }
    }
    // Largest gains first; equal gains keep (layer, candidate rank) order.
    std::stable_sort(swaps.begin(), swaps.end(), [](const SwapPick& a, const SwapPick& b) { return a.gain > b.gain; });
    if (swaps.size() > (size_t)cfg.max) swaps.resize((size_t)cfg.max);
    return swaps;
}

} // namespace nt::moe
