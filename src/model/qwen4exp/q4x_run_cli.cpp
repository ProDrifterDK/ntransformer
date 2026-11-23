// qwen4exp CLI entry. Owner: T2.1.
//
// ntransformer -m <first split> --token-ids <ids> -n <N> [-t 0] [-c ctx] [--dump-logits <file>]
// The prompt is fed token by token (batched prefill is Phase 3). Generation is greedy when
// the temperature is <= 0 or top-k is 1 (device argmax, ties to the lower id); otherwise it
// samples on the host with temperature, top-k, top-p and the repeat penalty.
// --dump-logits writes raw little-endian f32 [positions][vocab]: every prompt position and
// every generated token that was fed back (N-1 of them), the same positions llama.cpp
// evaluates for -n N.

#include "q4x_config.h"
#include "q4x_forward.h"
#include "q4x_model.h"
#include "inference/tokenizer.h"
#include "model/loader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <random>
#include <string>
#include <vector>

namespace nt::q4x {
namespace {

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

size_t count_nonfinite(const std::vector<float>& v) {
    size_t n = 0;
    for (float x : v)
        if (!std::isfinite(x)) n++;
    return n;
}

} // namespace

int run_cli(const std::string& model_path, const GenOptions& opt) {
    GGUFLoader ld;
    if (!ld.load(model_path)) {
        return -1;
    }
    if (ld.kv_string("general.architecture", "") != "qwen4exp") {
        return -1;
    }
    if (opt.inspect) {
        return inspect(model_path);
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

    EngineOptions eo;
    eo.ctx = opt.ctx;
    eo.verbose = opt.verbose;
    eo.from_env();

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
        for (size_t i = 0; i < prompt.size(); ++i) {
            eng.step(prompt[i], true);
            after_step();
            if (opt.verbose)
                fprintf(stderr, "qwen4exp: prompt token %zu/%zu done (%.2f s)\n", i + 1, prompt.size(),
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prompt).count());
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
        for (int n = 0; n < n_gen; ++n) {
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
        return nonfinite ? 2 : 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "qwen4exp: error: %s\n", e.what());
        return 1;
    }
}

} // namespace nt::q4x
