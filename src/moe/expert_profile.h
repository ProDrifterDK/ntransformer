#pragma once

// Expert hotness profile in Strata's STRP format: read, learned ranking, atomic write
// (DESIGN-v2 M6, DESIGN-v2b 2.5, 8 `Q4X_PROFILE`, 9 row S8b). Owner: S8b.
//
// Format-compatible port of Strata v0.2.19 engine/src/core/expert_cache.cpp
// (read_expert_profile, rank_learned_profile, write_expert_profile) and
// terminal/tools/make_profile.py. Strata is MIT licensed, Copyright (c) the Strata authors.
//
// File layout (little-endian):
//   "STRP", uint32 version (= 1), n_layers, n_experts, slots, n_ranked,
//   n_ranked x (uint16 layer, uint16 expert), best first,
//   n_layers x n_experts int32: the rank of each pair, -1 when not ranked.
// The reader, like Strata's, uses only the header and the ranked pairs (the table is the
// writer's own working); the writer emits every byte, so Strata's shipped
// data/expert-profile.bin read and written again is byte-identical.

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace nt::moe {

// (layer, expert), best first.
using RankedExperts = std::vector<std::pair<int, int>>;

// Reads a version-1 profile for a model of n_layers x n_experts. On failure returns false with
// err set: unreadable or short file, wrong magic, another version, other dimensions, more
// ranked pairs than slots, a truncated pair list, or a pair out of range. Duplicate pairs are
// accepted (load_profile skips them), as in Strata.
bool read_expert_profile(const std::string& path, int n_layers, int n_experts, RankedExperts& ranked,
                         int64_t& slots, std::string& err);

// Strata's learned ranking (#477): every (layer, expert) pair, the experts resident in VRAM
// first, then by heat descending, then by rank in prior (an expert never routed keeps its old
// place), then by index layer * n_experts + expert. resident and heat are indexed by that
// index; missing entries count as not resident / heat 0.
RankedExperts rank_learned_profile(int n_layers, int n_experts, const std::vector<uint8_t>& resident,
                                   const std::vector<double>& heat, const RankedExperts& prior);

// Writes ranked (slots = n_ranked = ranked.size()) atomically: "<path>.tmp" is written, synced
// and renamed over path, so a reader never sees a partial file and a failed write leaves an
// existing path untouched. Returns false with err set (the temporary is removed).
bool write_expert_profile(const std::string& path, int n_layers, int n_experts, const RankedExperts& ranked,
                          std::string& err);

} // namespace nt::moe
