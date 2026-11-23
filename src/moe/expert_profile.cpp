// Expert hotness profile, STRP format (DESIGN-v2b 9). Owner: S8b.
// Port of Strata v0.2.19 engine/src/core/expert_cache.cpp (MIT, Copyright (c) the Strata authors).

#include "expert_profile.h"

#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace nt::moe {

namespace {

constexpr uint32_t kVersion = 1;

struct File {
    std::FILE* f = nullptr;
    ~File() { if (f) std::fclose(f); }
};

} // namespace

bool read_expert_profile(const std::string& path, int n_layers, int n_experts, RankedExperts& ranked,
                         int64_t& slots, std::string& err) {
    File fh;
    fh.f = std::fopen(path.c_str(), "rb");
    if (!fh.f) {
        err = "read_expert_profile: cannot open " + path;
        return false;
    }
    char magic[4] = {};
    uint32_t hdr[5] = {};
    if (std::fread(magic, 1, 4, fh.f) != 4 || std::fread(hdr, 4, 5, fh.f) != 5) {
        err = "read_expert_profile: " + path + " is too short to hold a header";
        return false;
    }
    if (std::memcmp(magic, "STRP", 4) != 0) {
        err = "read_expert_profile: " + path + " does not start with STRP";
        return false;
    }
    const uint32_t version = hdr[0], nl = hdr[1], ne = hdr[2], want = hdr[3], n_ranked = hdr[4];
    // The version first: the later fields are only known to mean this in a version 1 file.
    if (version != kVersion) {
        err = "read_expert_profile: " + path + " is a version " + std::to_string(version) +
              " profile; this engine reads version 1";
        return false;
    }
    if ((int64_t)nl != n_layers || (int64_t)ne != n_experts) {
        err = "read_expert_profile: " + path + " is " + std::to_string(nl) + "x" + std::to_string(ne) +
              " but the model is " + std::to_string(n_layers) + "x" + std::to_string(n_experts);
        return false;
    }
    if (n_ranked > want) {
        err = "read_expert_profile: the header claims more ranked pairs than slots";
        return false;
    }
    std::vector<uint16_t> raw((size_t)n_ranked * 2);
    if (n_ranked && std::fread(raw.data(), 2, raw.size(), fh.f) != raw.size()) {
        err = "read_expert_profile: the ranked list is truncated";
        return false;
    }
    RankedExperts out(n_ranked);
    for (uint32_t i = 0; i < n_ranked; ++i) {
        const int l = raw[(size_t)i * 2], e = raw[(size_t)i * 2 + 1];
        if (l >= n_layers || e >= n_experts) {
            err = "read_expert_profile: pair " + std::to_string(i) + " is (layer " + std::to_string(l) + ", expert " +
                  std::to_string(e) + "), out of range";
            return false;
        }
        out[i] = {l, e};
    }
    ranked = std::move(out);
    slots = (int64_t)want;
    return true;
}

RankedExperts rank_learned_profile(int n_layers, int n_experts, const std::vector<uint8_t>& resident,
                                   const std::vector<double>& heat, const RankedExperts& prior) {
    const size_t n = (size_t)n_layers * (size_t)n_experts;
    std::vector<int64_t> prior_rank(n, INT64_MAX);
    for (size_t r = 0; r < prior.size(); ++r) {
        const auto [l, e] = prior[r];
        if (l < 0 || l >= n_layers || e < 0 || e >= n_experts) continue;
        int64_t& pr = prior_rank[(size_t)l * (size_t)n_experts + (size_t)e];
        if (pr == INT64_MAX) pr = (int64_t)r;   // a duplicate keeps its first rank
    }
    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = i;
    auto res = [&](size_t i) { return i < resident.size() && resident[i] != 0; };
    auto ht = [&](size_t i) { return i < heat.size() ? heat[i] : 0.0; };
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (res(a) != res(b)) return res(a);
        if (ht(a) != ht(b)) return ht(a) > ht(b);
        if (prior_rank[a] != prior_rank[b]) return prior_rank[a] < prior_rank[b];
        return a < b;
    });
    RankedExperts ranked(n);
    for (size_t r = 0; r < n; ++r)
        ranked[r] = {(int)(order[r] / (size_t)n_experts), (int)(order[r] % (size_t)n_experts)};
    return ranked;
}

bool write_expert_profile(const std::string& path, int n_layers, int n_experts, const RankedExperts& ranked,
                          std::string& err) {
    if (n_layers <= 0 || n_experts <= 0 || n_layers > 65535 || n_experts > 65535) {
        err = "write_expert_profile: the model's layout does not fit the format";
        return false;
    }
    std::vector<int32_t> table((size_t)n_layers * (size_t)n_experts, -1);
    std::vector<uint16_t> pairs;
    pairs.reserve(ranked.size() * 2);
    for (size_t r = 0; r < ranked.size(); ++r) {
        const auto [l, e] = ranked[r];
        if (l < 0 || l >= n_layers || e < 0 || e >= n_experts) {
            err = "write_expert_profile: a ranked pair is out of range";
            return false;
        }
        table[(size_t)l * (size_t)n_experts + (size_t)e] = (int32_t)r;
        pairs.push_back((uint16_t)l);
        pairs.push_back((uint16_t)e);
    }
    const uint32_t hdr[5] = {kVersion, (uint32_t)n_layers, (uint32_t)n_experts, (uint32_t)ranked.size(),
                             (uint32_t)ranked.size()};
    const std::string tmp = path + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) {
        err = "write_expert_profile: cannot create " + tmp;
        return false;
    }
    // Little-endian, as make_profile.py's "<" (every target of this engine is little-endian).
    bool ok = std::fwrite("STRP", 1, 4, f) == 4 && std::fwrite(hdr, 4, 5, f) == 5 &&
              (pairs.empty() || std::fwrite(pairs.data(), 2, pairs.size(), f) == pairs.size()) &&
              std::fwrite(table.data(), 4, table.size(), f) == table.size();
    // Synced before the rename: after a crash path holds the old or the new file, never a torn one.
    ok = ok && std::fflush(f) == 0 && ::fsync(::fileno(f)) == 0;
    ok = (std::fclose(f) == 0) && ok;
    if (ok && std::rename(tmp.c_str(), path.c_str()) != 0) ok = false;
    if (!ok) {
        std::remove(tmp.c_str());
        err = "write_expert_profile: cannot write " + path;
        return false;
    }
    return true;
}

} // namespace nt::moe
