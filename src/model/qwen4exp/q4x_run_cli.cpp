// qwen4exp CLI entry. Owner: T2.1.
//
// ntransformer -m <first split> --token-ids <ids> -n <N> [-t 0] [-c ctx] [--dump-logits <file>]
// The prompt goes through Engine::prefill (batched, q4x_prefill.h; token by token in the parity
// and dump modes or with Q4X_PREFILL=0). Generation is greedy when
// the temperature is <= 0 or top-k is 1 (device argmax, ties to the lower id); otherwise it
// samples on the host with temperature, top-k, top-p and the repeat penalty.
// --dump-logits writes raw little-endian f32 [positions][vocab]: every prompt position and
// every generated token that was fed back (N-1 of them), the same positions llama.cpp
// evaluates for -n N.
// --plan prints the placement plan (plan_moe, task Q4) and exits without loading.
// --bench <prompts.json> [--bench-reps N] [--bench-json <out>]: the decode benchmark of run_bench.

#include "q4x_config.h"
#include "q4x_forward.h"
#include "q4x_model.h"
#include "q4x_mtp.h"
#include "q4x_serve.h"
#include "q4x_validate.h"
#include "inference/tokenizer.h"
#include "model/loader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace nt::q4x {

int sample_host(std::vector<float>& logits, const GenOptions& opt, const std::vector<int>& history,
                std::mt19937_64& rng) {
    const int n = (int)logits.size();
    if (opt.repeat_penalty != 1.0f && opt.repeat_penalty > 0.0f) {
        const int start = std::max(0, (int)history.size() - opt.repeat_window);
        for (int i = start; i < (int)history.size(); ++i) {
            float& v = logits[history[i]];
            v = v > 0.0f ? v / opt.repeat_penalty : v * opt.repeat_penalty;
        }
    }
    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = i;
    const int k = opt.top_k > 0 ? std::min(opt.top_k, n) : n;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
        return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
    });
    idx.resize(k);
    const float mx = logits[idx[0]];
    std::vector<double> p(k);
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
        p[i] = std::exp((double)(logits[idx[i]] - mx) / (double)opt.temperature);
        sum += p[i];
    }
    int keep = k;
    if (opt.top_p > 0.0f && opt.top_p < 1.0f) {
        double c = 0.0;
        for (int i = 0; i < k; ++i) {
            c += p[i] / sum;
            if (c >= opt.top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    double tot = 0.0;
    for (int i = 0; i < keep; ++i) tot += p[i];
    std::uniform_real_distribution<double> u(0.0, tot);
    double r = u(rng);
    for (int i = 0; i < keep; ++i) {
        r -= p[i];
        if (r <= 0.0) return idx[i];
    }
    return idx[keep - 1];
}

namespace {

size_t count_nonfinite(const std::vector<float>& v) {
    size_t n = 0;
    for (float x : v)
        if (!std::isfinite(x)) n++;
    return n;
}

struct BenchPrompt {
    std::string name;
    std::vector<int> ids;
};

// Reads a prompts file in strata-data's form: a JSON array of objects with "name" (string) and
// "ids" (integer array); other keys are skipped. Not a general JSON parser: strings without
// escapes in "name", and no nested arrays inside "ids".
bool read_bench_prompts(const std::string& path, std::vector<BenchPrompt>* out, std::string* err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        *err = "cannot open " + path;
        return false;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string t = ss.str();
    size_t pos = 0;
    for (;;) {
        const size_t n = t.find("\"name\"", pos);
        if (n == std::string::npos) break;
        const size_t q0 = t.find('"', t.find(':', n) + 1);
        const size_t q1 = q0 == std::string::npos ? q0 : t.find('"', q0 + 1);
        const size_t ik = t.find("\"ids\"", n);
        const size_t a0 = ik == std::string::npos ? ik : t.find('[', ik);
        const size_t a1 = a0 == std::string::npos ? a0 : t.find(']', a0);
        if (q1 == std::string::npos || a1 == std::string::npos) {
            *err = path + ": expected \"name\" and \"ids\" in every prompt";
            return false;
        }
        BenchPrompt p;
        p.name = t.substr(q0 + 1, q1 - q0 - 1);
        std::stringstream is(t.substr(a0 + 1, a1 - a0 - 1));
        for (std::string tok; std::getline(is, tok, ',');) {
            if (tok.find_first_not_of(" \t\r\n") == std::string::npos) continue;
            p.ids.push_back(std::stoi(tok));
        }
        if (p.ids.empty()) {
            *err = path + ": prompt " + p.name + " has no ids";
            return false;
        }
        out->push_back(std::move(p));
        pos = a1 + 1;
    }
    if (out->empty()) *err = path + ": no prompts";
    return !out->empty();
}

// Length of the well-formed UTF-8 sequence (RFC 3629) that starts at s[i], or 0 when there is none.
size_t utf8_seq_len(const std::string& s, size_t i) {
    const auto at = [&](size_t j) { return j < s.size() ? (unsigned char)s[j] : 0u; };
    const unsigned c = at(i);
    unsigned len, lo = 0x80, hi = 0xBF;   // the bounds of the second byte
    if (c >= 0xC2 && c <= 0xDF) len = 2;
    else if (c >= 0xE0 && c <= 0xEF) len = 3, lo = c == 0xE0 ? 0xA0 : 0x80, hi = c == 0xED ? 0x9F : 0xBF;
    else if (c >= 0xF0 && c <= 0xF4) len = 4, lo = c == 0xF0 ? 0x90 : 0x80, hi = c == 0xF4 ? 0x8F : 0xBF;
    else return 0;
    if (at(i + 1) < lo || at(i + 1) > hi) return 0;
    for (unsigned k = 2; k < len; ++k)
        if (at(i + k) < 0x80 || at(i + k) > 0xBF) return 0;
    return len;
}

// A JSON string: well-formed UTF-8 passes through, each other byte becomes U+FFFD. The generated
// text can end inside a character (128 tokens cut an emoji), and a strict reader must load it; the
// exact bytes stay in gen_ids.
std::string json_str(const std::string& s) {
    std::string o = "\"";
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\') {
            o += '\\';
            o += (char)c;
        } else if (c < 0x20) {
            char b[8];
            snprintf(b, sizeof b, "\\u%04x", c);
            o += b;
        } else if (c >= 0x80) {
            const size_t n = utf8_seq_len(s, i);
            if (n == 0) {
                o += "\\ufffd";
                ++i;
            } else {
                o.append(s, i, n);
                i += n;
            }
            continue;
        } else {
            o += (char)c;
        }
        ++i;
    }
    return o + "\"";
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

uint64_t fnv1a(const std::vector<int>& ids) {
    uint64_t h = 1469598103934665603ull;
    for (int id : ids) {
        for (int b = 0; b < 4; ++b) {
            h ^= (uint64_t)((uint32_t)id >> (8 * b) & 0xff);
            h *= 1099511628211ull;
        }
    }
    return h;
}

// FNV-1a over the bytes of the request's last logits row (Q11: byte-identical logits across sessions).
uint64_t fnv1a_logits(const std::vector<float>& v) {
    uint64_t h = 1469598103934665603ull;
    const unsigned char* p = reinterpret_cast<const unsigned char*>(v.data());
    for (size_t i = 0; i < v.size() * sizeof(float); ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

// Greedy decode through verify windows (Engine::window / commit): Q7b's forced-draft hook
// (Q4X_VERIFY_TEST) and Q7c's MTP draft loop. Starts at gen[n] = eng.argmax() after the prompt (or a
// step) and generates n_gen tokens in all, stopping after EOS unless ignore_eos. Window rows are
// accepted while the draft equals the previous row's argmax (an accepted EOS ends generation, as
// plain greedy stops there), so the ids are plain greedy's; on_row(r) runs for each accepted row of
// the closed window (its logits are window_logits(r)), on_tok for each generated token.
//   forced (vt_depth > 0): with the ids of a plain run, window w keeps its first w % (depth + 1)
//     drafts right, makes the next one wrong and the rest right again; without them every draft is
//     a guess.
//   MTP (vt_depth == 0): eng.mtp_draft(); force_wrong (Q4X_MTP_TEST=wrong) replaces draft
//     w % n of window w by another token, so a rejection is forced in every window.
//   ref (MTP only, measurement): teacher forcing on a reference text, e.g. another engine's output:
//     the committed tokens are ref's and a draft is accepted while it equals ref, so the acceptance
//     is the block's on exactly that text (not greedy decoding: no exactness claim).
struct WindowDecode {
    int windows = 0, rows = 0, committed = 0;
    long offered = 0, accepted = 0, forced = 0;   // MTP drafts offered / accepted; forced-wrong ones
    int steps = 0;            // MTP rounds without a draft, run as a plain step() (counted in windows / rows)
    bool last_step = false;   // the last round was such a step: its logits are Engine::logits(), not row 0
};
WindowDecode window_decode(Engine& eng, int n_gen, int vt_depth, const std::vector<int>& vt_ref, bool force_wrong,
                           int eos, bool ignore_eos, std::vector<int>& gen, const std::function<void(int)>& on_row,
                           const std::function<void(int)>& on_tok, const std::vector<int>* ref = nullptr) {
    WindowDecode wd;
    const int V = eng.vocab();
    const int depth = vt_depth > 0 ? vt_depth : std::min(eng.mtp_depth(), Engine::kMaxWindow - 1);
    if (ref && (vt_depth > 0 || (int)ref->size() < n_gen)) throw std::runtime_error("qwen4exp: MTP reference shorter than n_gen");
    int next = ref ? (*ref)[0] : eng.argmax();
    for (int n = 0; n < n_gen;) {   // next is gen[n]
        if (next < 0) throw std::runtime_error("qwen4exp: argmax found no finite logit");
        gen.push_back(next);
        on_tok(next);
        if ((next == eos && !ignore_eos) || n + 1 == n_gen) break;
        int32_t toks[Engine::kMaxWindow], ids[Engine::kMaxWindow];
        toks[0] = next;
        int T = std::min(depth + 1, n_gen - 1 - n);
        if (vt_depth > 0) {
            const int good = wd.windows % (vt_depth + 1);
            for (int i = 1; i < T; ++i) {
                const int ref = n + i < (int)vt_ref.size() ? vt_ref[n + i] : -1;
                toks[i] = ref >= 0 && i != good + 1 ? ref : (int)(((ref >= 0 ? ref : toks[i - 1] * 31) + 7) % V);
            }
        } else {
            const int nd = T > 1 ? eng.mtp_draft(next, T - 1, toks + 1, nullptr) : 0;
            T = 1 + nd;
            wd.offered += nd;
            if (nd == 0) {   // nothing to verify: row 0 alone is a plain decode step (the same bits), which
                             // keeps the dense-segment graphs a one-row window cannot use (Q7d)
                eng.step(next, false);
                ++wd.windows;
                ++wd.steps;
                ++wd.rows;
                wd.last_step = true;
                on_row(-1);
                ++wd.committed;
                ++n;
                next = ref ? (*ref)[std::min(n, (int)ref->size() - 1)] : eng.argmax();
                continue;
            }
            if (force_wrong && nd > 0) {
                const int i = 1 + wd.windows % nd;
                toks[i] = (toks[i] + 1 + wd.windows % 97) % V;
                ++wd.forced;
            }
        }
        eng.window(toks, T, ids);
        wd.last_step = false;
        int keep = 1;
        while (keep < T && toks[keep] == (ref ? (*ref)[n + keep] : ids[keep - 1])) ++keep;
        for (int r = 1; r < keep; ++r)   // an accepted EOS ends generation: plain greedy stops there
            if (toks[r] == eos && !ignore_eos) {
                keep = r;
                break;
            }
        eng.commit(keep);
        ++wd.windows;
        wd.rows += T;
        if (vt_depth == 0) wd.accepted += keep - 1;
        for (int r = 0; r < keep; ++r) on_row(r);
        wd.committed += keep;
        for (int r = 1; r < keep; ++r) {
            gen.push_back(toks[r]);
            on_tok(toks[r]);
        }
        n += keep;
        next = ref ? (*ref)[std::min(n, (int)ref->size() - 1)] : ids[keep - 1];
    }
    return wd;
}

// One line of MTP acceptance telemetry (per request): drafts offered = drafted, accepted, and the
// rate over the offered ones. The generated ids never depend on it (the verify window decides
// every emitted token); it is the block's draft quality.
std::string mtp_accept_line(const WindowDecode& wd) {
    char b[128];
    snprintf(b, sizeof b, "drafts offered %ld, accepted %ld, acceptance %.4f", wd.offered, wd.accepted,
             wd.offered ? (double)wd.accepted / (double)wd.offered : 0.0);
    return b;
}

// One request: reset, the prompt token by token, then n_gen greedy tokens (past EOS).
struct BenchRun {
    std::string name;
    int pass = 0;   // 0 = warm-up
    double prompt_s = 0, decode_s = 0;
    int decode_steps = 0;
    std::vector<int> gen;
    EngineStats dec;   // decode-phase counters
    size_t nonfinite = 0;
    uint64_t logits_hash = 0;   // fnv1a_logits of the last logits row
    WindowDecode wd;   // MTP runs: windows and drafts
};

BenchRun bench_request(Engine& eng, const BenchPrompt& p, int n_gen, int pass, std::vector<float>& logits,
                       const std::vector<int>* ref) {
    BenchRun r;
    r.name = p.name;
    r.pass = pass;
    eng.reset();
    const auto t0 = std::chrono::steady_clock::now();
    eng.prefill(p.ids.data(), (int)p.ids.size(), nullptr, false);
    r.prompt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    eng.mark_stats();
    const auto t1 = std::chrono::steady_clock::now();
    if (eng.mtp_depth() > 0) {   // MTP (Q7c): the same ids through draft windows
        r.wd = window_decode(eng, n_gen, 0, {}, false, -1, true, r.gen, [](int) {}, [](int) {}, ref);
        r.decode_steps = r.wd.committed;
        r.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        r.dec = eng.stats();
        if (r.wd.last_step) eng.logits(logits.data());   // the last fed-back position
        else eng.window_logits(0, logits.data());
        r.nonfinite = count_nonfinite(logits);
        r.logits_hash = fnv1a_logits(logits);
        return r;
    }
    for (int n = 0; n < n_gen; ++n) {
        const int next = eng.argmax();
        if (next < 0) throw std::runtime_error("qwen4exp: argmax found no finite logit");
        r.gen.push_back(next);
        if (n + 1 == n_gen) break;
        eng.step(next, false);
        r.decode_steps++;
    }
    r.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    r.dec = eng.stats();
    eng.logits(logits.data());
    r.nonfinite = count_nonfinite(logits);
    r.logits_hash = fnv1a_logits(logits);
    return r;
}

// --bench: Strata-data's protocol on one engine (RESULTS.md "Measurement"): a warm-up pass over the
// prompts (discarded), then `reps` passes over them in turn. Decode tok/s = fed-back steps / decode
// seconds (one step per generated token after the first, which the prompt's last step gives).
int run_bench(Engine& eng, const Tokenizer& tok, const GenOptions& opt, const EngineOptions& eo, const std::string& model) {
    std::vector<BenchPrompt> prompts;
    std::string err;
    if (!read_bench_prompts(opt.bench_prompts, &prompts, &err)) {
        fprintf(stderr, "qwen4exp: --bench: %s\n", err.c_str());
        return 1;
    }
    for (const BenchPrompt& p : prompts) {
        if ((int)p.ids.size() + opt.max_tokens > opt.ctx) {
            fprintf(stderr, "qwen4exp: --bench: prompt %s + %d tokens exceeds the context %d\n", p.name.c_str(),
                    opt.max_tokens, opt.ctx);
            return 1;
        }
    }
    // Q4X_MTP_REF=<file> (MTP acceptance on given texts, Q7c): a prompts-format file whose entry
    // "<prompt>#<pass>" holds the reference continuation that pass is teacher-forced on.
    std::vector<BenchPrompt> refs;
    const char* mref = std::getenv("Q4X_MTP_REF");
    if (mref && *mref) {
        if (eng.mtp_depth() == 0 || !read_bench_prompts(mref, &refs, &err)) {
            fprintf(stderr, "qwen4exp: --bench: Q4X_MTP_REF needs an MTP head and a readable file (%s)\n", err.c_str());
            return 1;
        }
    }
    std::vector<float> logits((size_t)eng.vocab());
    std::vector<BenchRun> runs;
    for (int pass = 0; pass <= opt.bench_reps; ++pass) {
        for (const BenchPrompt& p : prompts) {
            const std::vector<int>* ref = nullptr;
            for (const BenchPrompt& r : refs)
                if (r.name == p.name + "#" + std::to_string(pass)) ref = &r.ids;
            if (!refs.empty() && !ref) {
                fprintf(stderr, "qwen4exp: --bench: Q4X_MTP_REF has no %s#%d\n", p.name.c_str(), pass);
                return 1;
            }
            runs.push_back(bench_request(eng, p, std::max(1, opt.max_tokens), pass, logits, ref));
            const BenchRun& r = runs.back();
            fprintf(stderr, "qwen4exp: bench %s pass %d: prompt %.2f s, decode %.2f tok/s (work %.1f ms, SSD wait %.1f ms)%s\n",
                    r.name.c_str(), pass, r.prompt_s, r.decode_s > 0 ? r.decode_steps / r.decode_s : 0.0,
                    r.dec.tokens ? (r.dec.step_seconds - r.dec.ssd_wait_seconds) / r.dec.tokens * 1e3 : 0.0,
                    r.dec.tokens ? r.dec.ssd_wait_seconds / r.dec.tokens * 1e3 : 0.0,
                    (r.wd.offered || r.wd.steps)
                        ? (", mtp " + mtp_accept_line(r.wd) + ", " + std::to_string(r.wd.steps) + " plain steps").c_str()
                        : "");
        }
    }
    const moe::Plan& pl = eo.plan;
    std::string j = "{\n";
    char b[1024];
    j += "  \"format\": \"qwen4exp-bench-v1\",\n  \"model\": " + json_str(model) + ",\n";
    j += "  \"prompts_file\": " + json_str(opt.bench_prompts) + ",\n";
    snprintf(b, sizeof b, "  \"reps\": %d, \"warmup_passes\": 1, \"n_gen\": %d, \"ctx\": %d,\n", opt.bench_reps,
             opt.max_tokens, opt.ctx);
    j += b;
    j += "  \"split\": " + json_str(moe::split_name(pl.split)) + ", \"regime\": " + json_str(moe::regime_name(pl.regime)) + ",\n";
    const EngineStats es = eng.stats();
    // The approximate modes in force (A1), as a list of "name=value" strings; [] in exact mode.
    std::string approx;
    for (std::string a = approximate_modes(eo); !a.empty();) {
        const size_t c = a.find(", ");
        approx += (approx.empty() ? "" : ", ") + json_str(a.substr(0, c));
        a = c == std::string::npos ? std::string() : a.substr(c + 2);
    }
    snprintf(b, sizeof b,
             "  \"plan_vram_cache_gb\": %.3f, \"plan_ram_arena_gib\": %.3f, \"vram_tier_slots\": %zu, "
             "\"ram_tier_slots\": %zu, \"engine_vram_gb\": %.3f, \"device_used_peak_gb\": %.3f, \"pinned_gib\": %.3f, "
             "\"ram_profile_pct\": %d, \"pool_workers\": %d, \"repeatable\": %s, \"approximate\": [%s], "
             "\"tail_skipped\": %llu, \"hc_q8_tensors\": %zu, \"mtp_depth\": %d, \"engine_own_at_tier_gb\": %.3f, "
             "\"engine_own_peak_gb\": %.3f, \"others_at_tier_gb\": %.3f,\n",
             pl.vram_cache_bytes / 1e9, pl.ram_arena_bytes / 1073741824.0, es.vram_tier_slots, es.ram_tier_slots,
             es.engine_vram_bytes / 1e9, es.device_used_peak / 1e9, es.pinned_bytes / 1073741824.0, pl.ram_profile_pct,
             pl.pool_workers, pl.repeatable ? "true" : "false", approx.c_str(), (unsigned long long)es.tail_skipped,
             es.hc_q8_tensors, eng.mtp_depth(), es.engine_own_at_tier / 1e9, es.engine_own_peak / 1e9,
             es.others_at_tier / 1e9);
    j += b;
    j += "  \"profile\": " + json_str(eo.profile) + ",\n";
    const char* env_keys[] = {"Q4X_VRAM_GB", "Q4X_RAM_GB", "Q4X_DEVICE_MAX_GB", "Q4X_DEVICE_RESERVE_GB", "Q4X_MISS_SPLIT",
                              "Q4X_MISS_SHARE", "Q4X_CPU_WORKERS", "Q4X_READERS", "Q4X_PROFILE", "Q4X_RAM_PROFILE_PCT",
                              "Q4X_ACT_Q8", "Q4X_PIPELINE", "Q4X_SWAP_EVERY", "Q4X_SWAP_MAX", "Q4X_PROFILE_OUT",
                              "Q4X_ROUTE_TAIL_SKIP", "Q4X_ROUTE_PRIOR", "Q4X_HC_Q8", "Q4X_MTP_HEAD", "Q4X_MTP_DEPTH",
                              "Q4X_MTP_MIN_P", "Q4X_MTP_REF", "Q4X_PREFILL_CPU_SHARE", "Q4X_PREFILL_ADMIT",
                              "Q4X_RAM_RANK_WINDOW", "Q4X_VRAM_RANK_WINDOW", "Q4X_PREFILL_CANCEL"};
    j += "  \"env\": {";
    bool first = true;
    for (const char* k : env_keys) {
        const char* v = std::getenv(k);
        if (!v) continue;
        j += std::string(first ? "" : ", ") + json_str(k) + ": " + json_str(v);
        first = false;
    }
    j += "},\n";
    // Per-prompt medians over the measured passes.
    j += "  \"summary\": [\n";
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        std::vector<double> tps, work, wait, pr, vram, ramc, ramp, ssdc, ssdg, poolg, rd;
        std::vector<uint64_t> hashes;
        std::vector<double> accept;
        for (const BenchRun& r : runs) {
            if (r.pass == 0 || r.name != prompts[pi].name) continue;
            if (r.wd.offered) accept.push_back((double)r.wd.accepted / (double)r.wd.offered);
            const double nt = r.dec.tokens ? (double)r.dec.tokens : 1.0;
            const double all = (double)(r.dec.lane_vram + r.dec.lane_ram_cpu + r.dec.lane_ram_pcie + r.dec.lane_ssd_cpu +
                                        r.dec.lane_ssd_gpu);
            const double a = all > 0 ? all : 1.0;
            tps.push_back(r.decode_s > 0 ? r.decode_steps / r.decode_s : 0.0);
            work.push_back((r.dec.step_seconds - r.dec.ssd_wait_seconds) / nt * 1e3);
            wait.push_back(r.dec.ssd_wait_seconds / nt * 1e3);
            pr.push_back(r.prompt_s > 0 ? prompts[pi].ids.size() / r.prompt_s : 0.0);
            vram.push_back(r.dec.lane_vram / a);
            ramc.push_back(r.dec.lane_ram_cpu / a);
            ramp.push_back(r.dec.lane_ram_pcie / a);
            ssdc.push_back(r.dec.lane_ssd_cpu / a);
            ssdg.push_back(r.dec.lane_ssd_gpu / a);
            poolg.push_back(r.dec.cpu_lane_seconds > 0 ? r.dec.cpu_lane_bytes / 1e9 / r.dec.cpu_lane_seconds : 0.0);
            rd.push_back(r.dec.read_bytes / 1e6 / nt);
            if (std::find(hashes.begin(), hashes.end(), fnv1a(r.gen)) == hashes.end()) hashes.push_back(fnv1a(r.gen));
        }
        const auto mm = std::minmax_element(tps.begin(), tps.end());
        snprintf(b, sizeof b,
                 "    {\"prompt\": %s, \"n\": %zu, \"decode_tok_s_median\": %.3f, \"decode_tok_s_min\": %.3f, "
                 "\"decode_tok_s_max\": %.3f, \"work_ms_median\": %.2f, \"ssd_wait_ms_median\": %.2f, "
                 "\"prompt_tok_s_median\": %.3f, ",
                 json_str(prompts[pi].name).c_str(), tps.size(), median(tps), tps.empty() ? 0.0 : *mm.first,
                 tps.empty() ? 0.0 : *mm.second, median(work), median(wait), median(pr));
        j += b;
        snprintf(b, sizeof b,
                 "\"lane_share_median\": {\"vram\": %.4f, \"ram_cpu\": %.4f, \"ram_pcie\": %.4f, \"ssd_cpu\": %.4f, "
                 "\"ssd_gpu\": %.4f}, \"pool_gbps_median\": %.2f, \"file_mb_per_token_median\": %.2f, "
                 "\"mtp_acceptance_median\": %.4f, \"distinct_outputs\": %zu}%s\n",
                 median(vram), median(ramc), median(ramp), median(ssdc), median(ssdg), median(poolg), median(rd),
                 accept.empty() ? 0.0 : median(accept), hashes.size(), pi + 1 < prompts.size() ? "," : "");
        j += b;
    }
    j += "  ],\n  \"runs\": [\n";
    for (size_t i = 0; i < runs.size(); ++i) {
        const BenchRun& r = runs[i];
        const EngineStats& d = r.dec;
        const double nt = d.tokens ? (double)d.tokens : 1.0;
        std::string ids;
        for (size_t k = 0; k < r.gen.size(); ++k) ids += (k ? "," : "") + std::to_string(r.gen[k]);
        snprintf(b, sizeof b,
                 "    {\"prompt\": %s, \"pass\": %d, \"warmup\": %s, \"prompt_s\": %.3f, \"decode_s\": %.3f, "
                 "\"decode_steps\": %d, \"decode_tok_s\": %.3f, \"work_ms\": %.2f, \"ssd_wait_ms\": %.2f, "
                 "\"cpu_lane_ms\": %.2f, \"host_gap_ms\": %.2f, \"swap_ms\": %.3f, \"swap_rounds\": %llu, "
                 "\"swaps\": %llu, \"swap_reads\": %llu, \"vram_hit\": %.4f, ",
                 json_str(r.name).c_str(), r.pass, r.pass == 0 ? "true" : "false", r.prompt_s, r.decode_s,
                 r.decode_steps, r.decode_s > 0 ? r.decode_steps / r.decode_s : 0.0,
                 (d.step_seconds - d.ssd_wait_seconds) / nt * 1e3, d.ssd_wait_seconds / nt * 1e3,
                 d.cpu_lane_seconds / nt * 1e3, d.host_gap_seconds / nt * 1e3, d.swap_seconds / nt * 1e3,
                 (unsigned long long)d.swap_rounds, (unsigned long long)d.swaps, (unsigned long long)d.swap_reads,
                 d.vram_hits + d.ram_hits + d.nvme_misses
                     ? (double)d.vram_hits / (double)(d.vram_hits + d.ram_hits + d.nvme_misses)
                     : 0.0);
        j += b;
        snprintf(b, sizeof b,
                 "\"lanes_per_token\": {\"vram\": %.2f, \"ram_cpu\": %.2f, \"ram_pcie\": %.2f, \"ssd_cpu\": %.2f, "
                 "\"ssd_gpu\": %.2f}, \"pool_gbps\": %.2f, \"file_mb_per_token\": %.2f, \"h2d_mb_per_token\": %.2f, "
                 "\"device_used_peak_gb\": %.3f, \"pinned_gib\": %.3f, \"nonfinite_last\": %zu, \"gen_hash\": \"%016llx\", \"logits_hash\": \"%016llx\", ",
                 d.lane_vram / nt, d.lane_ram_cpu / nt, d.lane_ram_pcie / nt, d.lane_ssd_cpu / nt, d.lane_ssd_gpu / nt,
                 d.cpu_lane_seconds > 0 ? d.cpu_lane_bytes / 1e9 / d.cpu_lane_seconds : 0.0, d.read_bytes / 1e6 / nt,
                 d.h2d_bytes / 1e6 / nt, d.device_used_peak / 1e9, d.pinned_bytes / 1073741824.0, r.nonfinite,
                 (unsigned long long)fnv1a(r.gen), (unsigned long long)r.logits_hash);
        j += b;
        if (r.wd.windows) {
            snprintf(b, sizeof b,
                     "\"mtp_windows\": %d, \"mtp_rows\": %d, \"mtp_offered\": %ld, \"mtp_accepted\": %ld, "
                     "\"mtp_acceptance\": %.4f, \"mtp_draft_ms_per_token\": %.3f, \"mtp_plain_steps\": %d, "
                     "\"mtp_batched_windows\": %llu, ",
                     r.wd.windows, r.wd.rows, r.wd.offered, r.wd.accepted,
                     r.wd.offered ? (double)r.wd.accepted / (double)r.wd.offered : 0.0, d.mtp_seconds / nt * 1e3,
                     r.wd.steps, (unsigned long long)d.win_batched);
            j += b;
        }
        j += "\"gen_ids\": [" + ids + "], \"gen_text\": " + json_str(tok.decode(r.gen)) + "}";
        j += i + 1 < runs.size() ? ",\n" : "\n";
    }
    j += "  ],\n";
    j += "  \"stats_line_last\": " + json_str(eng.stats_line()) + "\n}\n";
    if (opt.bench_json.empty()) {
        fputs(j.c_str(), stdout);
    } else {
        FILE* f = fopen(opt.bench_json.c_str(), "w");
        if (!f || fwrite(j.data(), 1, j.size(), f) != j.size()) {
            fprintf(stderr, "qwen4exp: cannot write %s\n", opt.bench_json.c_str());
            if (f) fclose(f);
            return 1;
        }
        fclose(f);
        fprintf(stderr, "qwen4exp: bench JSON written to %s\n", opt.bench_json.c_str());
    }
    size_t bad = 0;
    for (const BenchRun& r : runs) bad += r.nonfinite;
    return bad ? 2 : 0;
}

// On exit: the learned profile (Q4X_PROFILE_OUT, task Q9). A failed write is reported, not fatal.
void save_learned_profile(const Engine& eng, const EngineOptions& eo) {
    if (eo.profile_out.empty()) return;
    std::string err;
    if (eng.write_learned_profile(&err))
        fprintf(stderr, "qwen4exp: learned expert profile written to %s\n", eo.profile_out.c_str());
    else
        fprintf(stderr, "qwen4exp: warning: learned expert profile not written: %s\n", err.c_str());
}

} // namespace

int run_cli(const std::string& model_path, const GenOptions& opt) {
    if (opt.validate_gguf) return validate_gguf(model_path, opt.mtp_head, opt.json_out, stdout);
    GGUFLoader ld;
    if (!ld.load(model_path)) {
        return -1;
    }
    if (ld.kv_string("general.architecture", "") != "qwen4exp") {
        return -1;
    }
    std::string mtp_head = opt.mtp_head;
    if (mtp_head.empty())
        if (const char* p = std::getenv("Q4X_MTP_HEAD"); p && *p) mtp_head = p;
    if (opt.inspect) {
        const int rc = inspect(model_path);
        if (rc != 0 || mtp_head.empty()) return rc;
        Config hcfg;
        std::string herr;
        GGUFLoader hl;
        if (!load_config(ld, hcfg, herr) || !hl.load(mtp_head)) {
            fprintf(stderr, "qwen4exp: cannot read the MTP head %s (%s)\n", mtp_head.c_str(), herr.c_str());
            return 1;
        }
        mtp_head_print(hl, hcfg, stdout);
        return mtp_head_check(hl, hcfg, opt.ctx, &herr) ? 0 : 1;
    }

    Config cfg;
    std::string err;
    if (!load_config(ld, cfg, err)) {
        fprintf(stderr, "qwen4exp: config error: %s\n", err.c_str());
        return 1;
    }
    Inventory inv;
    if (!build_inventory(ld, cfg, inv, err)) {
        fprintf(stderr, "qwen4exp: inventory error: %s\n", err.c_str());
        return 1;
    }

    Tokenizer tok;
    tok.init(ld.vocab(), cfg.bos_id, cfg.eos_id);

    // Placement (task Q4): plan_moe() on this file and machine, with the Q4X_* overrides.
    EngineOptions eo;
    eo.ctx = opt.ctx;
    eo.verbose = opt.verbose;
    eo.from_env();
    eo.mtp_head = mtp_head;
    {
        std::string plan_text;
        if (!plan_engine(ld, cfg, inv, &eo, &plan_text, &err)) {
            fprintf(stderr, "qwen4exp: plan: %s\n", err.c_str());
            return 1;
        }
        if (opt.plan) {
            fputs(plan_text.c_str(), stdout);
            return 0;
        }
        if (opt.verbose) fprintf(stderr, "%s", plan_text.c_str());
    }
    if (opt.serve) {
        // Prefill chunk: the planner's largest (moe::prefill_chunk_for at a prompt of ctx tokens);
        // the prefix cache snapshots at its multiples (q4x_serve.h). An MTP head is served the same
        // way: the snapshot carries the block's cells when Q4X_MTP_PREFIX_MB allows it (q4x_forward.cpp
        // prefix_copy), and a request whose snapshot lacks them prefills fully.
        eo.prefill_tokens = opt.ctx;
        ServeOptions so;
        so.host = opt.serve_host;
        so.port = opt.serve_port;
        so.model_id = opt.serve_model_id;
        so.chunk = moe::prefill_chunk_for(eo.plan, eo.prefill_tokens, eo.ctx);
        try {
            Engine eng(ld, cfg, inv, eo);
            const int rc = run_serve(eng, tok, cfg, opt, so);
            save_learned_profile(eng, eo);
            return rc;
        } catch (const std::exception& e) {
            fprintf(stderr, "qwen4exp: error: %s\n", e.what());
            return 1;
        }
    }
    if (!opt.bench_prompts.empty()) {
        // the prefill chunk is sized to the longest prompt of the file (run_bench reports a bad file)
        std::vector<BenchPrompt> bp;
        if (read_bench_prompts(opt.bench_prompts, &bp, &err))
            for (const BenchPrompt& p : bp) eo.prefill_tokens = std::max(eo.prefill_tokens, (int)p.ids.size());
        try {
            Engine eng(ld, cfg, inv, eo);
            const int rc = run_bench(eng, tok, opt, eo, model_path);
            save_learned_profile(eng, eo);
            return rc;
        } catch (const std::exception& e) {
            fprintf(stderr, "qwen4exp: error: %s\n", e.what());
            return 1;
        }
    }

    std::vector<int> prompt = opt.token_ids;
    if (prompt.empty()) {
        if (opt.prompt.empty()) {
            fprintf(stderr, "qwen4exp: give the prompt as --token-ids (or -p)\n");
            return 1;
        }
        // The Tokenizer has no qwen35 pre-tokenizer (Phase 4): the text is one piece.
        fprintf(stderr, "qwen4exp: warning: no qwen35 pre-tokenizer; prefer --token-ids for exact prompts\n");
        prompt = tok.encode(opt.prompt, false);
    }
    for (int id : prompt) {
        if (id < 0 || id >= cfg.vocab_size) {
            fprintf(stderr, "qwen4exp: token id %d out of range [0, %d)\n", id, cfg.vocab_size);
            return 1;
        }
    }
    const int n_gen = std::max(0, opt.max_tokens);
    if ((int)prompt.size() + n_gen > opt.ctx) {
        fprintf(stderr, "qwen4exp: prompt %zu + %d tokens exceeds the context %d (-c)\n", prompt.size(), n_gen,
                opt.ctx);
        return 1;
    }
    const bool greedy = opt.temperature <= 0.0f || opt.top_k == 1;
    // Q4X_IGNORE_EOS=1 keeps generating past EOS, like the oracle dump tool's --n-gen.
    const char* ie = std::getenv("Q4X_IGNORE_EOS");
    const bool ignore_eos = ie && *ie && std::string(ie) != "0";
    eo.prefill_tokens = (int)prompt.size();

    try {
        Engine eng(ld, cfg, inv, eo);
        const int V = eng.vocab();
        std::vector<float> logits((size_t)V);
        FILE* dl = nullptr;
        if (!opt.dump_logits.empty()) {
            dl = fopen(opt.dump_logits.c_str(), "wb");
            if (!dl) {
                fprintf(stderr, "qwen4exp: cannot open %s\n", opt.dump_logits.c_str());
                return 1;
            }
        }
        size_t nonfinite = 0, positions = 0;
        auto after_step = [&]() {
            eng.logits(logits.data());
            nonfinite += count_nonfinite(logits);
            positions++;
            if (dl && fwrite(logits.data(), sizeof(float), logits.size(), dl) != logits.size())
                throw std::runtime_error("qwen4exp: short write to --dump-logits");
        };

        fprintf(stderr, "qwen4exp: prompt %zu tokens, generating %d (%s)\n", prompt.size(), n_gen,
                greedy ? "greedy" : "sampled");
        const auto t_prompt = std::chrono::steady_clock::now();
        // Engine::prefill: batched chunks, or token by token in the parity/dump modes. Every position's
        // logits only when --dump-logits wants them; otherwise the last one is checked.
        {
            std::vector<float> all(dl ? prompt.size() * (size_t)V : 0);
            eng.prefill(prompt.data(), (int)prompt.size(), dl ? all.data() : nullptr, true);
            for (size_t i = 0; dl && i < prompt.size(); ++i) {
                std::copy(all.begin() + (long)(i * V), all.begin() + (long)((i + 1) * V), logits.begin());
                nonfinite += count_nonfinite(logits);
                positions++;
                if (fwrite(logits.data(), sizeof(float), logits.size(), dl) != logits.size())
                    throw std::runtime_error("qwen4exp: short write to --dump-logits");
            }
            if (!dl && !prompt.empty()) after_step();
        }
        eng.dump_end_chunk();
        const double prompt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prompt).count();
        // Prompt and decode counters are reported apart (T2.3): the final stats line is decode only.
        fprintf(stderr, "qwen4exp: prompt phase: %s\n", eng.stats_line().c_str());
        eng.mark_stats();

        std::vector<int> history = prompt, gen;
        std::mt19937_64 rng(opt.seed);
        const auto t_gen = std::chrono::steady_clock::now();
        int gen_steps = 0;
        // Q4X_VERIFY_TEST=<depth>[:<ids file>] (Q7b test hook, greedy only): decode through verify
        // windows of 1 + depth (1..4) tokens with forced drafts. With the ids of a plain run (the
        // "generated ids" line), window w keeps its first w % (depth + 1) drafts right, makes the next
        // one wrong and the rest right again (a rejection must drop them); without a file every draft
        // is a guess. Rows are accepted while the draft equals the previous row's argmax, then
        // commit(n_keep). The logits written per position and the ids must be plain greedy's, bitwise.
        int vt_depth = 0;
        std::vector<int> vt_ref;
        if (const char* vt = std::getenv("Q4X_VERIFY_TEST"); vt && *vt) {
            const std::string s(vt);
            vt_depth = std::atoi(s.c_str());
            if (vt_depth < 1 || vt_depth > Engine::kMaxWindow - 1 || !greedy)
                throw std::runtime_error("qwen4exp: Q4X_VERIFY_TEST needs a depth 1..4 and greedy decoding");
            if (const size_t c = s.find(':'); c != std::string::npos) {
                std::FILE* f = std::fopen(s.substr(c + 1).c_str(), "r");
                if (!f) throw std::runtime_error("qwen4exp: cannot read the Q4X_VERIFY_TEST ids file");
                long v = 0;
                bool in = false;
                for (int ch; (ch = std::fgetc(f)) != EOF;) {
                    if (ch >= '0' && ch <= '9') {
                        v = (in ? v * 10 : 0) + (ch - '0');
                        in = true;
                    } else if (in) {
                        vt_ref.push_back((int)v);
                        in = false;
                    }
                }
                if (in) vt_ref.push_back((int)v);
                std::fclose(f);
            }
        }
        // MTP (Q7c): greedy decode drafts with the head when the plan keeps it. Q4X_MTP_TEST=wrong
        // forces one wrong draft per window (the ids and logits must stay plain greedy's).
        const char* mt = std::getenv("Q4X_MTP_TEST");
        const bool mtp_wrong = mt && std::string(mt) == "wrong";
        const bool mtp_on = vt_depth == 0 && greedy && eng.mtp_depth() > 0;
        if (mtp_wrong && !mtp_on) throw std::runtime_error("qwen4exp: Q4X_MTP_TEST=wrong needs a loaded MTP head and greedy decoding");
        bool windowed = vt_depth > 0 || mtp_on;
        if (windowed) {
            const WindowDecode wd = window_decode(
                eng, n_gen, vt_depth, vt_ref, mtp_wrong, cfg.eos_id, ignore_eos, gen,
                [&](int r) {   // r < 0: the plain step window_decode ran instead of a one-row window
                    if (r < 0) eng.logits(logits.data());
                    else eng.window_logits(r, logits.data());
                    nonfinite += count_nonfinite(logits);
                    positions++;
                    if (dl && fwrite(logits.data(), sizeof(float), logits.size(), dl) != logits.size())
                        throw std::runtime_error("qwen4exp: short write to --dump-logits");
                },
                [&](int t) {
                    fprintf(stdout, "%s", tok.decode_token(t).c_str());
                    fflush(stdout);
                });
            gen_steps = wd.committed;
            if (vt_depth > 0)
                fprintf(stderr, "qwen4exp: verify test: %d windows, %d rows, %d committed (depth %d, %zu reference ids)\n",
                        wd.windows, wd.rows, wd.committed, vt_depth, vt_ref.size());
            else
                fprintf(stderr,
                        "qwen4exp: mtp: %d windows, %d rows, %d committed, %s (depth %d, min-p %.2f%s), "
                        "%d rounds without a draft as plain steps\n",
                        wd.windows, wd.rows, wd.committed, mtp_accept_line(wd).c_str(), eng.mtp_depth(),
                        (double)eo.mtp_min_p,
                        mtp_wrong ? (", " + std::to_string(wd.forced) + " forced-wrong drafts").c_str() : "", wd.steps);
        }
        for (int n = 0; !windowed && n < n_gen; ++n) {
            const int next = greedy ? eng.argmax() : sample_host(logits, opt, history, rng);
            if (next < 0) throw std::runtime_error("qwen4exp: argmax found no finite logit");
            gen.push_back(next);
            history.push_back(next);
            fprintf(stdout, "%s", tok.decode_token(next).c_str());
            fflush(stdout);
            if ((next == cfg.eos_id && !ignore_eos) || n + 1 == n_gen) break;
            eng.step(next, eo.dump_gen);
            if (eo.dump_gen) eng.dump_end_chunk();
            after_step();
            gen_steps++;
        }
        const double gen_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_gen).count();
        fprintf(stdout, "\n");
        if (dl) {
            fclose(dl);
            fprintf(stderr, "qwen4exp: wrote %zu x %d logits to %s\n", positions, V, opt.dump_logits.c_str());
        }
        eng.dump_finish(prompt, gen);

        std::string ids, text;
        for (size_t i = 0; i < gen.size(); ++i) ids += (i ? "," : "") + std::to_string(gen[i]);
        text = tok.decode(gen);
        fprintf(stderr, "qwen4exp: prompt ids:");
        for (int id : prompt) fprintf(stderr, " %d", id);
        fprintf(stderr, "\nqwen4exp: generated ids: [%s]\n", ids.c_str());
        fprintf(stderr, "qwen4exp: generated text: \"%s\"\n", text.c_str());
        fprintf(stderr, "qwen4exp: non-finite logits: %zu over %zu positions\n", nonfinite, positions);
        fprintf(stderr, "qwen4exp: prompt %.2f s (%.3f s/token), decode %.2f s over %d fed-back tokens (%.3f s/token)\n",
                prompt_s, prompt.empty() ? 0.0 : prompt_s / (double)prompt.size(), gen_s, gen_steps,
                gen_steps ? gen_s / gen_steps : 0.0);
        fprintf(stderr, "qwen4exp: decode phase: %s\n", eng.stats_line().c_str());
        save_learned_profile(eng, eo);
        return nonfinite ? 2 : 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "qwen4exp: error: %s\n", e.what());
        return 1;
    }
}

} // namespace nt::q4x
