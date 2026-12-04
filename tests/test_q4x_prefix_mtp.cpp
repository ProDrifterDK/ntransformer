// Prefix cache with the MTP head, end to end (MTP over --serve). Owner: srv/Q7c.
//
// The server snapshots the context at a prefill-chunk multiple (Engine::save_prefix) and restores it
// for a later prompt that extends it (Engine::restore_prefix). With an MTP head loaded the snapshot
// must also carry the block's own K/V cells [0, n_past - 1) and the final residual at n_past - 1,
// otherwise the decode that resumes over it starts from a different block state (different drafts)
// and the snapshot is not the context it claims to be.
//
// This test drives the real model and head (paths from Q4X_MODEL / Q4X_MTP_HEAD; exit 77 when they
// or a GPU are absent) through the same sequence the server runs:
//   cold:    prefill [0, n)                 -> N greedy tokens
//   cached:  prefill [0, b), save, [b, n)   -> N greedy tokens (drafts from the live block state)
//   restore: after decoding, restore_prefix, prefill [b, n) -> N greedy tokens
//
// Failure modes this test must catch:
//   F1 a snapshot that drops the block's K/V or its residual: the restored drafts differ from the
//      cold run's. The emitted ids stay equal (the verify window decides them), so the draft ids and
//      their probabilities are asserted bitwise, not only the ids
//   F2 a restored cell count / residual row that is off by one, or a shifted/short K/V copy:
//      mtp_draft throws "not caught up" or the draft probabilities differ
//   F3 an over-budget snapshot restored anyway: restore_prefix() must be a miss, the request must
//      prefill fully, and its ids/drafts must equal the cold run's (never a partial state)
//   F4 the non-MTP prefix path changed by the new bookkeeping: its cached and restored ids/logits
//      must equal its cold run bitwise
//
// Checks are bitwise: generated ids, the FNV-1a of every logits row a token was decided from, the
// offered draft ids and their probabilities. Exit 0 pass, 1 fail, 77 skip (no GPU, no model, no head).

#include "model/loader.h"
#include "model/qwen4exp/q4x_config.h"
#include "model/qwen4exp/q4x_forward.h"
#include "model/qwen4exp/q4x_model.h"
#include "model/qwen4exp/q4x_mtp.h"
#include "moe/planner.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using nt::GGUFLoader;
using nt::q4x::Config;
using nt::q4x::Engine;
using nt::q4x::EngineOptions;
using nt::q4x::Inventory;

constexpr int kCtx = 2048;
constexpr int kGen = 24;
constexpr uint64_t kFnvOff = 1469598103934665603ull;

int g_failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_failures;
}

uint64_t fnv_rows(const float* v, size_t n, uint64_t h) {
    const unsigned char* p = reinterpret_cast<const unsigned char*>(v);
    for (size_t i = 0; i < n * sizeof(float); ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

struct Decode {
    std::vector<int> ids;
    std::vector<int> drafts;   // offered draft ids, in order
    std::vector<float> probs;  // each offered draft's probability, bitwise comparable
    uint64_t hash = kFnvOff;   // FNV-1a of every logits row a token was decided from
    long offered = 0, accepted = 0;
};

// Greedy decode as the server's plain path (q4x_serve.cpp): the row that decides a token is hashed
// when it is produced, then one step per fed-back token.
Decode decode_plain(Engine& eng, int g) {
    Decode d;
    std::vector<float> logits((size_t)eng.vocab());
    eng.logits(logits.data());
    d.hash = fnv_rows(logits.data(), logits.size(), d.hash);
    int next = eng.argmax();
    while ((int)d.ids.size() < g) {
        if (next < 0) throw std::runtime_error("argmax found no finite logit");
        d.ids.push_back(next);
        if ((int)d.ids.size() >= g) break;
        eng.step(next, false);
        eng.logits(logits.data());
        d.hash = fnv_rows(logits.data(), logits.size(), d.hash);
        next = eng.argmax();
    }
    return d;
}

// Greedy decode through MTP verify windows, as the server's MTP path: mtp_draft, window, the rows
// decide the accepted tokens, commit(keep). A window row is bitwise the step that would have fed
// that token, so the hash covers the same rows as decode_plain.
Decode decode_mtp(Engine& eng, int g, int ctx) {
    Decode d;
    std::vector<float> logits((size_t)eng.vocab());
    const int depth = std::min(eng.mtp_depth(), Engine::kMaxWindow - 1);
    if (depth < 1) throw std::runtime_error("decode_mtp without an MTP depth");
    eng.logits(logits.data());
    d.hash = fnv_rows(logits.data(), logits.size(), d.hash);
    int next = eng.argmax();
    while ((int)d.ids.size() < g) {
        if (next < 0) throw std::runtime_error("argmax found no finite logit");
        d.ids.push_back(next);
        if ((int)d.ids.size() >= g) break;
        int32_t toks[Engine::kMaxWindow], ids[Engine::kMaxWindow];
        float probs[Engine::kMaxWindow];
        int T = std::min(depth + 1, g - (int)d.ids.size() + 1);
        T = std::min(T, ctx - eng.n_past());
        const int nd = T >= 2 ? eng.mtp_draft(next, T - 1, toks + 1, probs) : 0;
        if (nd == 0) {   // no draft to verify: one plain step, the same bits
            eng.step(next, false);
            eng.logits(logits.data());
            d.hash = fnv_rows(logits.data(), logits.size(), d.hash);
            next = eng.argmax();
            continue;
        }
        toks[0] = next;
        T = 1 + nd;
        eng.window(toks, T, ids);
        int keep = 1;
        while (keep < T && toks[keep] == ids[keep - 1]) ++keep;
        eng.commit(keep);
        d.offered += nd;
        d.accepted += keep - 1;
        for (int i = 0; i < nd; ++i) {
            d.drafts.push_back(toks[1 + i]);
            d.probs.push_back(probs[i]);
        }
        for (int r = 1; r < keep; ++r) {
            eng.window_logits(r - 1, logits.data());   // the row that decided toks[r]
            d.hash = fnv_rows(logits.data(), logits.size(), d.hash);
            d.ids.push_back(toks[r]);
            if ((int)d.ids.size() >= g) break;
        }
        if ((int)d.ids.size() >= g) break;
        eng.window_logits(keep - 1, logits.data());   // the row that decides the next token
        d.hash = fnv_rows(logits.data(), logits.size(), d.hash);
        next = ids[keep - 1];
    }
    return d;
}

std::string first_diff(const std::vector<int>& a, const std::vector<int>& b) {
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i)
        if (a[i] != b[i]) return "at " + std::to_string(i) + ": " + std::to_string(a[i]) + " vs " + std::to_string(b[i]);
    if (a.size() != b.size()) return "size " + std::to_string(a.size()) + " vs " + std::to_string(b.size());
    return "";
}

// ids and the logits-row hash must be identical; the draft sequence must too when both runs have a
// head (it is the block state the snapshot promises).
void check_same(const Decode& a, const Decode& b, const std::string& what, bool drafts) {
    const std::string d = first_diff(a.ids, b.ids);
    check(d.empty(), (what + ": ids").c_str());
    if (!d.empty()) std::printf("      ids differ %s\n", d.c_str());
    check(a.hash == b.hash, (what + ": sampled-logits fnv").c_str());
    if (a.hash != b.hash) std::printf("      fnv %016llx vs %016llx\n", (unsigned long long)a.hash, (unsigned long long)b.hash);
    if (drafts) {
        const std::string dd = first_diff(a.drafts, b.drafts);
        check(dd.empty(), (what + ": offered draft ids").c_str());
        if (!dd.empty()) std::printf("      drafts differ %s\n", dd.c_str());
        const bool same_probs = a.probs.size() == b.probs.size() &&
                                (a.probs.empty() || std::memcmp(a.probs.data(), b.probs.data(),
                                                                a.probs.size() * sizeof(float)) == 0);
        check(same_probs, (what + ": offered draft probabilities (bitwise)").c_str());
        if (!same_probs && a.probs.size() == b.probs.size())
            for (size_t i = 0; i < a.probs.size(); ++i)
                if (std::memcmp(&a.probs[i], &b.probs[i], sizeof(float)) != 0) {
                    std::printf("      prob %zu: %.9g vs %.9g\n", i, a.probs[i], b.probs[i]);
                    break;
                }
        check(a.offered == b.offered && a.accepted == b.accepted, (what + ": offered/accepted counts").c_str());
    }
}

struct Model {
    GGUFLoader ld;
    Config cfg;
    Inventory inv;
    std::string path, head;
};

EngineOptions plan(Model& m, bool with_head, int max_mb) {
    EngineOptions eo;
    eo.ctx = kCtx;
    eo.from_env();
    eo.prefill_tokens = eo.ctx;   // the serve geometry (run_cli: serve sets it from -c)
    eo.mtp_head = with_head ? m.head : std::string();
    eo.mtp_prefix_max_mb = max_mb;
    std::string text, err;
    if (!nt::q4x::plan_engine(m.ld, m.cfg, m.inv, &eo, &text, &err)) throw std::runtime_error("plan: " + err);
    return eo;
}

} // namespace

int main() {
    const char* model = std::getenv("Q4X_MODEL");
    const char* head = std::getenv("Q4X_MTP_HEAD");
    int gpus = 0;
    if (!model || !*model || !head || !*head) {
        std::printf("SKIP: set Q4X_MODEL and Q4X_MTP_HEAD to the engine and the MTP head\n");
        return 77;
    }
    if (cudaGetDeviceCount(&gpus) != cudaSuccess || gpus < 1) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    try {
        // Force the depth the CLI/serve measurements use when the operator has not chosen one: a
        // three-tier plan may drop the head on its cost model, and this test is exactly the MTP path.
        if (!std::getenv("Q4X_MTP_DEPTH")) setenv("Q4X_MTP_DEPTH", "3", 1);
        Model m;
        m.path = model;
        m.head = head;
        if (!m.ld.load(m.path)) throw std::runtime_error("cannot read " + m.path);
        std::string err;
        if (!nt::q4x::load_config(m.ld, m.cfg, err)) throw std::runtime_error("config: " + err);
        if (!nt::q4x::build_inventory(m.ld, m.cfg, m.inv, err)) throw std::runtime_error("inventory: " + err);
        {
            GGUFLoader h;
            if (!h.load(m.head)) throw std::runtime_error("cannot read " + m.head);
            std::string herr;
            if (!nt::q4x::mtp_head_check(h, m.cfg, kCtx, &herr)) throw std::runtime_error("head refused: " + herr);
        }
        EngineOptions probe = plan(m, true, 256);
        const int chunk = nt::moe::prefill_chunk_for(probe.plan, kCtx, kCtx);
        const int n = chunk + 64;   // one snapshot at b = chunk, 64 tokens onto it
        const int b = ((n - 1) / chunk) * chunk;
        if (b <= 0 || b >= n) throw std::runtime_error("bad prompt geometry");
        const size_t per_pos = 2 * (size_t)m.cfg.n_head_kv * m.cfg.head_dim_k * sizeof(uint16_t);
        std::printf("model %s\n  geometry: hidden %d, hc %d, kv heads %d x head_dim %d, ctx %d, chunk %d, prompt %d, snapshot %d, %d gen\n",
                    m.path.c_str(), m.cfg.hidden, m.cfg.hc_mult, m.cfg.n_head_kv, m.cfg.head_dim_k, kCtx, chunk, n, b,
                    kGen);
        std::printf("  MTP snapshot: %zu B/position, %d positions -> %.1f MB\n", per_pos, b - 1,
                    (double)(per_pos * (size_t)(b - 1)) / 1e6);
        std::vector<int32_t> P((size_t)n);
        uint64_t x = 0x9e3779b97f4a7c15ull;
        for (int i = 0; i < n; ++i) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            P[i] = (int32_t)(x % (uint64_t)m.cfg.vocab_size);
        }

        // ---- no head: the plain prefix path must be untouched (F4) ----
        Decode ref_plain;
        {
            Engine eng(m.ld, m.cfg, m.inv, plan(m, false, 256));
            eng.reset();
            eng.prefill(P.data(), n, nullptr, false);
            ref_plain = decode_plain(eng, kGen);
            eng.reset();
            eng.prefill(P.data(), b, nullptr, false);
            eng.save_prefix();
            check(eng.prefix_n_past() == b, "no-MTP snapshot at b");
            eng.prefill(P.data() + b, n - b, nullptr, false);
            const Decode cached = decode_plain(eng, kGen);
            check_same(cached, ref_plain, "no-MTP cached", false);
            check(eng.restore_prefix(), "no-MTP restore_prefix");
            eng.prefill(P.data() + b, n - b, nullptr, false);
            const Decode restored = decode_plain(eng, kGen);
            check_same(restored, ref_plain, "no-MTP restored", false);
            std::printf("[no-MTP] cold/cached/restored ids: %zu\n", ref_plain.ids.size());
        }

        // ---- head, snapshot keeps the block state: restore must be bitwise (F1, F2) ----
        Decode ref_mtp;
        {
            Engine eng(m.ld, m.cfg, m.inv, plan(m, true, 256));
            check(eng.mtp_depth() > 0, "MTP head planned (depth > 0)");
            eng.reset();
            eng.prefill(P.data(), n, nullptr, false);
            ref_mtp = decode_mtp(eng, kGen, kCtx);
            std::printf("[MTP cold] offered %ld, accepted %ld, acceptance %.4f, drafts %zu, ids %zu\n", ref_mtp.offered,
                        ref_mtp.accepted, ref_mtp.offered ? (double)ref_mtp.accepted / ref_mtp.offered : 0.0,
                        ref_mtp.drafts.size(), ref_mtp.ids.size());
            check(ref_mtp.offered > 0, "the cold run offered drafts (not vacuous)");
            check_same(ref_mtp, ref_plain, "MTP cold vs no-MTP cold", false);

            eng.reset();
            eng.prefill(P.data(), b, nullptr, false);
            eng.save_prefix();
            check(eng.prefix_n_past() == b, "MTP snapshot at b");
            eng.prefill(P.data() + b, n - b, nullptr, false);
            const Decode hit = decode_mtp(eng, kGen, kCtx);
            check_same(hit, ref_mtp, "MTP cache hit", true);

            check(eng.restore_prefix(), "MTP restore_prefix over a saved snapshot");
            eng.prefill(P.data() + b, n - b, nullptr, false);
            const Decode restored = decode_mtp(eng, kGen, kCtx);
            check_same(restored, ref_mtp, "MTP restored", true);
        }

        // ---- over-budget snapshot: an honest miss, then a full prefill (F3) ----
        {
            Engine eng(m.ld, m.cfg, m.inv, plan(m, true, 0));
            eng.reset();
            eng.prefill(P.data(), b, nullptr, false);
            eng.save_prefix();
            check(eng.prefix_n_past() == b, "over-budget: the trunk snapshot is kept");
            check(!eng.restore_prefix(), "over-budget: restore_prefix is a miss (no MTP state)");
            eng.reset();
            eng.prefill(P.data(), n, nullptr, false);   // what the server does on a miss
            const Decode full = decode_mtp(eng, kGen, kCtx);
            check_same(full, ref_mtp, "over-budget: full prefill", true);
        }
        std::printf("%s: %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_failures);
        return g_failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
}
