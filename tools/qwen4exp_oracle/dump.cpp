// qwen4exp oracle dump: run the pinned llama.cpp on a prompt given as token ids
// and write full f32 copies of the graph tensors named by cb() in
// src/models/qwen4exp.cpp (DESIGN.md section 5.3).
//
// Output directory:
//   <name>.bin         one file per graph tensor name as set by cb(), e.g. "l_last-3",
//                      "result_output"; raw little-endian f32, ggml order (ne0 fastest),
//                      one chunk per dumped llama_process call, appended in call order
//   <name>.dupN.bin    the N-th repeat of the same name inside one graph evaluation
//                      (cb() gives one name to several tensors, e.g. "Kcur-3")
//   manifest.json      per tensor: name, layer, occurrence, shape, source type, op, file
//   tokens.json        prompt ids, greedy generated ids and their pieces
//   logits_top5.json   top-5 (id, logit) for every evaluated position
//
// Only the prompt pass is dumped unless --dump-gen is given.

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <sys/resource.h>
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <clocale>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <regex>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef ORACLE_SHA
#define ORACLE_SHA "unknown"
#endif

// Section 5.3 tensor list. "attn_output" covers both the GDN o and the full attention output.
static const char * k_default_filter =
    "(ple_embd|hc_init|hc_norm|hc_inject|hc_mixed|linear_attn_qkv_mixed|z|beta_sigmoid|gate|"
    "conv_output_silu|q_conv_predelta|k_conv_predelta|attn_output|final_output|linear_attn_out|"
    "Qcur|Kcur|Vcur|indexer_q|indexer_k|indexer_score|attn_pregate|attn_gated|ple_gate|"
    "ple_gated_value|ple_conv_out|ffn_moe_argsort|ffn_moe_topk|ffn_moe_weights_norm|ffn_moe_out|"
    "ffn_shexp_gated|ffn_out|hc_combine|l_last|result_norm|result_output)(-[0-9]+)?$";

struct TensorRec {
    std::string key;      // file stem
    std::string name;     // ggml name without the "-<il>" suffix
    int layer = -1;
    int occurrence = 0;
    std::string type, op, src0, src1;
    std::vector<std::vector<int64_t>> chunks;  // ne of each appended chunk
    std::vector<int> chunk_step;
    uint64_t bytes = 0;
    int order = 0;
};

struct DumpState {
    std::string dir;
    std::vector<std::regex> filters;
    std::unordered_map<std::string, bool> match_cache;
    bool active = false;
    int step = -1;                                   // llama_process call index
    std::unordered_map<std::string, int> seen_in_step;
    std::map<std::string, TensorRec> recs;
    std::vector<uint8_t> scratch;
    std::vector<float> f32;
    uint64_t total_bytes = 0;
    int next_order = 0;
    std::string error;
};

static bool name_wanted(DumpState & st, const char * name) {
    auto it = st.match_cache.find(name);
    if (it != st.match_cache.end()) {
        return it->second;
    }
    bool m = false;
    for (const auto & re : st.filters) {
        if (std::regex_search(name, re)) {
            m = true;
            break;
        }
    }
    st.match_cache.emplace(name, m);
    return m;
}

static bool to_f32(const uint8_t * base, const ggml_tensor * t, std::vector<float> & out) {
    const int64_t n = ggml_nelements(t);
    out.resize(n);
    int64_t k = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++)
    for (int64_t i2 = 0; i2 < t->ne[2]; i2++)
    for (int64_t i1 = 0; i1 < t->ne[1]; i1++)
    for (int64_t i0 = 0; i0 < t->ne[0]; i0++) {
        const uint8_t * p = base + i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1] + i0 * t->nb[0];
        float v;
        switch (t->type) {
            case GGML_TYPE_F32:  v = *(const float *) p; break;
            case GGML_TYPE_F16:  v = ggml_fp16_to_fp32(*(const ggml_fp16_t *) p); break;
            case GGML_TYPE_BF16: v = ggml_bf16_to_fp32(*(const ggml_bf16_t *) p); break;
            case GGML_TYPE_I32:  v = (float) *(const int32_t *) p; break;
            case GGML_TYPE_I64:  v = (float) *(const int64_t *) p; break;
            case GGML_TYPE_I16:  v = (float) *(const int16_t *) p; break;
            case GGML_TYPE_I8:   v = (float) *(const int8_t *) p; break;
            default: return false;
        }
        out[k++] = v;
    }
    return true;
}

static bool dump_cb(ggml_tensor * t, bool ask, void * user_data) {
    auto & st = *(DumpState *) user_data;
    if (ask) {
        return st.active && name_wanted(st, t->name);
    }
    const std::string full = t->name;
    const int occ = st.seen_in_step[full]++;
    std::string key = full;
    if (occ > 0) {
        key += ".dup" + std::to_string(occ);
    }
    for (char & c : key) {
        if (c == '/' || c == ' ') c = '_';
    }

    const uint8_t * base = nullptr;
    if (t->buffer == nullptr || ggml_backend_buffer_is_host(t->buffer)) {
        base = (const uint8_t *) t->data;
    } else {
        st.scratch.resize(ggml_nbytes(t));
        ggml_backend_tensor_get(t, st.scratch.data(), 0, st.scratch.size());
        base = st.scratch.data();
    }
    if (base == nullptr || !to_f32(base, t, st.f32)) {
        fprintf(stderr, "dump: skip %s (type %s)\n", t->name, ggml_type_name(t->type));
        return true;
    }

    auto it = st.recs.find(key);
    if (it == st.recs.end()) {
        TensorRec r;
        r.key = key;
        r.name = full;
        const size_t dash = full.rfind('-');
        if (dash != std::string::npos && dash + 1 < full.size() &&
            full.find_first_not_of("0123456789", dash + 1) == std::string::npos) {
            r.name = full.substr(0, dash);
            r.layer = std::atoi(full.c_str() + dash + 1);
        }
        r.occurrence = occ;
        r.type = ggml_type_name(t->type);
        r.op = ggml_op_desc(t);
        r.src0 = t->src[0] ? t->src[0]->name : "";
        r.src1 = t->src[1] ? t->src[1]->name : "";
        r.order = st.next_order++;
        it = st.recs.emplace(key, std::move(r)).first;
    }
    const std::string path = st.dir + "/" + key + ".bin";
    FILE * f = fopen(path.c_str(), it->second.chunks.empty() ? "wb" : "ab");
    if (!f || fwrite(st.f32.data(), sizeof(float), st.f32.size(), f) != st.f32.size()) {
        st.error = "write failed: " + path;
        if (f) fclose(f);
        return false;
    }
    fclose(f);
    it->second.chunks.push_back({t->ne[0], t->ne[1], t->ne[2], t->ne[3]});
    it->second.chunk_step.push_back(st.step);
    it->second.bytes += st.f32.size() * sizeof(float);
    st.total_bytes += st.f32.size() * sizeof(float);
    return true;
}

static std::string json_str(const std::string & s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += (char) c; }
        else if (c < 0x20) { char b[8]; snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
        else o += (char) c;
    }
    return o + "\"";
}

static std::vector<std::pair<int, float>> top_k(const float * logits, int n_vocab, int k) {
    std::vector<int> idx(n_vocab);
    for (int i = 0; i < n_vocab; i++) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
        return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
    });
    std::vector<std::pair<int, float>> r;
    for (int i = 0; i < k; i++) r.emplace_back(idx[i], logits[idx[i]]);
    return r;
}

static void usage(const char * argv0) {
    fprintf(stderr,
        "usage: %s -m MODEL.gguf --ids 1,2,3 --out DIR [--n-gen 8] [--filter REGEX]... [--dump-gen]\n"
        "          [--device none|NAME [-ngl N] [-ncmoe N]] [-t N] [-c N_CTX] [-ub N] [--ub1-from POS]\n"
        "  --device NAME: offload to that ggml device (e.g. Vulkan0) with -ngl layers; -ncmoe keeps the\n"
        "    routed experts of the first N layers in host memory (llama.cpp's --n-cpu-moe)\n"
        "  --ub1-from: prompt positions >= POS are decoded one token per call (the -ub 1 path)\n"
        "  --filter: anchored at the start like --tensor-filter; default is the DESIGN.md 5.3 list\n", argv0);
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    std::string model_path, out_dir, ids_arg;
    std::vector<std::string> filter_patterns;
    int n_gen = 8, n_threads = 6, n_ctx = 4096, n_ub = 512;
    int ub1_from = INT_MAX;   // --ub1-from: prompt positions from here on go one token per call
    bool dump_gen = false;
    std::string device = "none";
    int n_gpu_layers = 0, n_cpu_moe = 0;

    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) { usage(argv[0]); exit(2); }
            return argv[++i];
        };
        if (a == "-m") model_path = next();
        else if (a == "--ids") ids_arg = next();
        else if (a == "--out") out_dir = next();
        else if (a == "--n-gen") n_gen = std::atoi(next());
        else if (a == "--filter") filter_patterns.push_back(next());
        else if (a == "--dump-gen") dump_gen = true;
        else if (a == "-t") n_threads = std::atoi(next());
        else if (a == "-c") n_ctx = std::atoi(next());
        else if (a == "-ub") n_ub = std::atoi(next());
        else if (a == "--ub1-from") ub1_from = std::atoi(next());
        else if (a == "--device") device = next();
        else if (a == "-ngl") n_gpu_layers = std::atoi(next());
        else if (a == "-ncmoe") n_cpu_moe = std::atoi(next());
        else { usage(argv[0]); return 2; }
    }
    if (model_path.empty() || out_dir.empty() || ids_arg.empty() || n_gen < 0 || n_ub < 1 || ub1_from < 0 ||
        n_gpu_layers < 0 || n_cpu_moe < 0 || (device == "none" && (n_gpu_layers || n_cpu_moe))) {
        usage(argv[0]);
        return 2;
    }

    std::vector<llama_token> prompt;
    for (size_t p = 0; p < ids_arg.size();) {
        size_t q = ids_arg.find(',', p);
        if (q == std::string::npos) q = ids_arg.size();
        prompt.push_back((llama_token) std::atoi(ids_arg.substr(p, q - p).c_str()));
        p = q + 1;
    }
    if (prompt.empty() || (int) prompt.size() + n_gen > n_ctx) {
        fprintf(stderr, "bad prompt length %zu for n_ctx %d\n", prompt.size(), n_ctx);
        return 2;
    }

    DumpState st;
    st.dir = out_dir;
    if (filter_patterns.empty()) filter_patterns.push_back(k_default_filter);
    for (const auto & p : filter_patterns) st.filters.emplace_back("^" + p, std::regex::optimize);
    mkdir(out_dir.c_str(), 0755);

    const auto t0 = std::chrono::steady_clock::now();
    auto secs = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };

    llama_backend_init();

    ggml_backend_dev_t devices[] = { nullptr, nullptr };  // { nullptr } is common's --device none
    if (device != "none") {
        devices[0] = ggml_backend_dev_by_name(device.c_str());
        if (!devices[0] || ggml_backend_dev_type(devices[0]) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            fprintf(stderr, "invalid device: %s\n", device.c_str());
            return 2;
        }
    }
    // -ncmoe: common's llm_add_n_cpu_ffn_overrides (LLM_FFN_EXPS_REGEX) without linking common.
    std::vector<std::string> moe_patterns;
    for (int il = 0; il < n_cpu_moe; il++) {
        moe_patterns.push_back("blk\\." + std::to_string(il) + "\\.ffn_(up|down|gate|gate_up)_(ch|)exps");
    }
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
    std::vector<llama_model_tensor_buft_override> overrides;
    for (const auto & p : moe_patterns) overrides.push_back({p.c_str(), cpu_buft});
    overrides.push_back({nullptr, nullptr});

    llama_model_params mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = n_gpu_layers;
    mp.tensor_buft_overrides = overrides.data();
    mp.use_extra_bufts = false;  // CPU repack would copy the 188 GB of weights out of the mmap

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const double t_load = secs();

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = n_ub;
    cp.n_ubatch = n_ub;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    cp.cb_eval = dump_cb;
    cp.cb_eval_user_data = &st;
    cp.no_perf = false;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context init failed\n"); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    llama_batch_ext * batch = llama_batch_ext_init(ctx);

    struct PosTop { int pos; llama_token input; std::vector<std::pair<int, float>> top; };
    std::vector<PosTop> tops;
    std::vector<llama_token> gen;
    std::vector<double> step_s;

    // Decode a run of tokens in chunks of n_ub (1-token chunks from position ub1_from on); every
    // position outputs logits.
    auto run_tokens = [&](const llama_token * toks, int n, int pos0, bool dump) -> int {
        for (int c0 = 0, nc = 0; c0 < n; c0 += nc) {
            const int ub = pos0 + c0 >= ub1_from ? 1 : n_ub;
            nc = std::min({ub, n - c0, std::max(1, ub1_from - pos0 - c0)});
            llama_batch_ext_clear(batch);
            for (int i = 0; i < nc; i++) {
                const int idx = llama_batch_ext_add_token(batch, 0, toks[c0 + i]);
                const llama_pos pos = pos0 + c0 + i;
                llama_batch_ext_set_pos(batch, idx, &pos);
                llama_batch_ext_set_output_logits(batch, idx, true);
            }
            st.active = dump;
            st.step++;
            st.seen_in_step.clear();
            const double ts = secs();
            const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
            step_s.push_back(secs() - ts);
            st.active = false;
            if (rc != 0 || !st.error.empty()) {
                fprintf(stderr, "llama_process rc=%d %s\n", rc, st.error.c_str());
                return 1;
            }
            for (int i = 0; i < nc; i++) {
                tops.push_back({pos0 + c0 + i, toks[c0 + i], top_k(llama_get_logits_ith(ctx, i), n_vocab, 5)});
            }
        }
        return 0;
    };

    if (run_tokens(prompt.data(), (int) prompt.size(), 0, true)) return 1;
    const double t_prompt = secs();
    int pos = (int) prompt.size();
    for (int g = 0; g < n_gen; g++) {
        const llama_token next = tops.back().top[0].first;  // greedy: argmax, lowest id on ties
        gen.push_back(next);
        if (g + 1 == n_gen) break;  // the last token needs no further decode
        if (run_tokens(&next, 1, pos, dump_gen)) return 1;
        pos++;
    }
    const double t_end = secs();

    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    const long peak_rss_kb = ru.ru_maxrss;

    // tokens.json
    {
        FILE * f = fopen((out_dir + "/tokens.json").c_str(), "w");
        fprintf(f, "{\n  \"prompt_ids\": [");
        for (size_t i = 0; i < prompt.size(); i++) fprintf(f, "%s%d", i ? ", " : "", prompt[i]);
        fprintf(f, "],\n  \"gen_ids\": [");
        for (size_t i = 0; i < gen.size(); i++) fprintf(f, "%s%d", i ? ", " : "", gen[i]);
        fprintf(f, "],\n  \"gen_pieces\": [");
        for (size_t i = 0; i < gen.size(); i++) {
            char buf[256];
            const int n = llama_token_to_piece(vocab, gen[i], buf, sizeof(buf), 0, true);
            fprintf(f, "%s%s", i ? ", " : "", json_str(std::string(buf, n > 0 ? n : 0)).c_str());
        }
        fprintf(f, "]\n}\n");
        fclose(f);
    }
    // logits_top5.json
    {
        FILE * f = fopen((out_dir + "/logits_top5.json").c_str(), "w");
        fprintf(f, "[\n");
        for (size_t i = 0; i < tops.size(); i++) {
            fprintf(f, "  {\"pos\": %d, \"input_id\": %d, \"top\": [", tops[i].pos, tops[i].input);
            for (size_t k = 0; k < tops[i].top.size(); k++) {
                fprintf(f, "%s[%d, %.9g]", k ? ", " : "", tops[i].top[k].first, tops[i].top[k].second);
            }
            fprintf(f, "]}%s\n", i + 1 < tops.size() ? "," : "");
        }
        fprintf(f, "]\n");
        fclose(f);
    }
    // manifest.json, tensors in graph order of first appearance
    {
        std::vector<const TensorRec *> v;
        for (auto & kv : st.recs) v.push_back(&kv.second);
        std::sort(v.begin(), v.end(), [](auto * a, auto * b) { return a->order < b->order; });
        FILE * f = fopen((out_dir + "/manifest.json").c_str(), "w");
        fprintf(f, "{\n  \"format\": \"qwen4exp-dump-v1\",\n  \"producer\": \"llama.cpp\",\n");
        fprintf(f, "  \"oracle_sha\": %s,\n  \"model\": %s,\n", json_str(ORACLE_SHA).c_str(), json_str(model_path).c_str());
        fprintf(f, "  \"system_info\": %s,\n", json_str(llama_print_system_info()).c_str());
        fprintf(f, "  \"n_ctx\": %d, \"n_ubatch\": %d, \"n_threads\": %d, \"n_gen\": %d, \"dump_gen\": %s,\n",
                n_ctx, n_ub, n_threads, n_gen, dump_gen ? "true" : "false");
        if (ub1_from != INT_MAX) fprintf(f, "  \"ub1_from\": %d,\n", ub1_from);
        fprintf(f, "  \"device\": %s, \"n_gpu_layers\": %d, \"n_cpu_moe\": %d,\n", json_str(device).c_str(), n_gpu_layers,
                n_cpu_moe);
        fprintf(f, "  \"filters\": [");
        for (size_t i = 0; i < filter_patterns.size(); i++) fprintf(f, "%s%s", i ? ", " : "", json_str(filter_patterns[i]).c_str());
        fprintf(f, "],\n  \"wall_s\": {\"load\": %.3f, \"prompt\": %.3f, \"gen\": %.3f, \"total\": %.3f},\n",
                t_load, t_prompt - t_load, t_end - t_prompt, t_end);
        fprintf(f, "  \"step_s\": [");
        for (size_t i = 0; i < step_s.size(); i++) fprintf(f, "%s%.3f", i ? ", " : "", step_s[i]);
        fprintf(f, "],\n  \"peak_rss_kb\": %ld,\n  \"bytes\": %llu,\n  \"tensors\": [\n",
                peak_rss_kb, (unsigned long long) st.total_bytes);
        for (size_t i = 0; i < v.size(); i++) {
            const TensorRec & r = *v[i];
            fprintf(f, "    {\"key\": %s, \"name\": %s, \"layer\": %d, \"occurrence\": %d, \"file\": %s, "
                       "\"type\": %s, \"op\": %s, \"src0\": %s, \"src1\": %s, \"shape\": [%lld, %lld, %lld, %lld], "
                       "\"chunks\": [",
                    json_str(r.key).c_str(), json_str(r.name).c_str(), r.layer, r.occurrence,
                    json_str(r.key + ".bin").c_str(), json_str(r.type).c_str(), json_str(r.op).c_str(),
                    json_str(r.src0).c_str(), json_str(r.src1).c_str(),
                    (long long) r.chunks[0][0], (long long) r.chunks[0][1], (long long) r.chunks[0][2], (long long) r.chunks[0][3]);
            for (size_t c = 0; c < r.chunks.size(); c++) {
                fprintf(f, "%s{\"step\": %d, \"ne\": [%lld, %lld, %lld, %lld]}", c ? ", " : "", r.chunk_step[c],
                        (long long) r.chunks[c][0], (long long) r.chunks[c][1], (long long) r.chunks[c][2], (long long) r.chunks[c][3]);
            }
            fprintf(f, "], \"bytes\": %llu}%s\n", (unsigned long long) r.bytes, i + 1 < v.size() ? "," : "");
        }
        fprintf(f, "  ]\n}\n");
        fclose(f);
    }

    fprintf(stderr, "dump: %zu tensors, %llu bytes, prompt %.1f s, gen %.1f s, total %.1f s, peak RSS %ld MB\n",
            st.recs.size(), (unsigned long long) st.total_bytes, t_prompt - t_load, t_end - t_prompt, t_end, peak_rss_kb / 1024);
    fprintf(stderr, "dump: gen_ids");
    for (auto id : gen) fprintf(stderr, " %d", id);
    fprintf(stderr, "\n");
    llama_perf_context_print(ctx);

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
