// qwen4exp device-resident decode forward. Owner: T2.1.
//
// Layer skeleton (DESIGN 1.3 (c), llama.cpp qwen4exp.cpp:499-555), one token per step:
//   X = hc_init(embd)
//   for l: if ple(l) X = PLE(X)
//          (m, inj) = hc_mix(X, hc_attn);  X = combine(X, recr ? GDN(m) : ATTN(m), inj)
//          (m, inj) = hc_mix(X, hc_ffn);   X = combine(X, MOE(m) + SHARED(m), inj)
//   logits = W_out . hc_mix_head(X)
// The only host round trip inside a step is the router's expert ids per layer, which the
// streamer needs to fetch the experts (plus the QSA selection length past 2051 tokens).

#include "q4x_forward.h"

#include "q4x_attn.h"
#include "q4x_config.h"
#include "q4x_contract.h"
#include "q4x_dense.h"
#include "q4x_gdn.h"
#include "q4x_hc.h"
#include "q4x_model.h"
#include "q4x_moe.h"
#include "q4x_mtp.h"
#include "q4x_ple.h"
#include "q4x_ple_store.h"
#include "q4x_prefetch.h"
#include "q4x_prefill.h"
#include "q4x_qsa.h"
#include "q4x_verify.h"
#include "model/loader.h"
#include "core/cpu_pool.h"
#include "io/direct_reader.h"
#include "moe/cpu_experts.h"
#include "moe/expert_kernels.h"
#include "moe/expert_profile.h"
#include "moe/expert_store.h"
#include "moe/miss_split.h"
#include "platform/hw_probe.h"
#include "quant/gpu/gemv.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#if defined(USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Stream-capture spellings the shared shim (core/cuda_to_hip.h) does not alias; only this file
// uses them (dense-segment graphs, Q3b).
#define cudaGraph_t                   hipGraph_t
#define cudaGraphExec_t               hipGraphExec_t
#define cudaStreamBeginCapture        hipStreamBeginCapture
#define cudaStreamEndCapture          hipStreamEndCapture
#define cudaStreamCaptureModeRelaxed  hipStreamCaptureModeRelaxed
#define cudaGraphInstantiateWithFlags hipGraphInstantiateWithFlags
#define cudaGraphLaunch               hipGraphLaunch
#define cudaGraphDestroy              hipGraphDestroy
#define cudaGraphExecDestroy          hipGraphExecDestroy
#endif

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace nt::q4x {

using io::DioSpan;
using io::ReadGroup;
using io::ReadPriority;
using io::ReadRequest;
using io::Reader;
using io::ReaderConfig;
using io::ReaderStats;
using io::dio_span;
using io::dio_span_max;
using io::reader_threads_from_env;
using io::round_up;
using moe::ExpertRef;
using moe::ExpertSource;
using moe::ExpertStore;
using moe::ExpertStoreConfig;
using moe::ExpertTensorPart;
using moe::StoreStats;

namespace {

using Clock = std::chrono::steady_clock;

double secs_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("qwen4exp: ") + what + ": " + cudaGetErrorString(e));
}

void ckb(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("qwen4exp: ") + what + " rejected its arguments");
}

double env_double(const char* name, double fallback) {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    char* end = nullptr;
    const double d = std::strtod(v, &end);
    if (end == v || !std::isfinite(d) || d < 0) {
        fprintf(stderr, "qwen4exp: ignoring %s=%s (not a non-negative number)\n", name, v);
        return fallback;
    }
    return d;
}

int env_int(const char* name, int fallback, int lo, int hi) {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    char* end = nullptr;
    const long d = std::strtol(v, &end, 10);
    if (end == v || d < lo || d > hi) {
        fprintf(stderr, "qwen4exp: ignoring %s=%s (want %d..%d)\n", name, v, lo, hi);
        return fallback;
    }
    return (int)d;
}

long proc_status_kb(const char* key) {
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long v = -1;
    const size_t n = strlen(key);
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, key, n) == 0 && line[n] == ':') {
            v = strtol(line + n + 1, nullptr, 10);
            break;
        }
    }
    fclose(f);
    return v;
}

// Expert (gate/up, down) types -> the probe's CPU rate pair and the CPU lane's types; -1 when the
// pair has no CPU kernel (DESIGN-v2b 2.2).
int cpu_expert_pair(GGMLType gu, GGMLType down) {
    if (gu == GGMLType::Q8_0 && down == GGMLType::Q8_0) return platform::kPairQ8_0;
    if (down != GGMLType::Q2_0) return -1;
    if (gu == GGMLType::IQ2_S) return platform::kPairIQ2_S;
    if (gu == GGMLType::IQ2_XXS) return platform::kPairIQ2_XXS;
    if (gu == GGMLType::IQ1_M) return platform::kPairIQ1_M;
    return -1;
}

constexpr size_t kLoadChunk = size_t(64) << 20;   // staging chunk of the resident upload
constexpr size_t kLoadSubRead = size_t(4) << 20;  // one reader request

// ---------------------------------------------------------------------------------------------
// Q4X_DUMP writer (qwen4exp-dump-v1, tools/qwen4exp_oracle/README.md).
// Per-token tensors are appended token by token; tok_dim is the ggml dim that counts tokens,
// so a chunk of n tokens has ne[tok_dim] = n, the same shapes the oracle writes for one
// llama_process call of n tokens.
// ---------------------------------------------------------------------------------------------
struct DumpTensor {
    std::string key, name;
    int layer = -1, occ = 0;
    std::array<int64_t, 4> ne{1, 1, 1, 1};   // per-token shape (ne[tok_dim] == 1)
    int tok_dim = 1;
    bool snapshot = false;                    // indexer_k: one copy per chunk, not per token
    std::vector<float> data;
    std::vector<float> snap;                  // latest snapshot of the current chunk
    std::vector<std::array<int64_t, 4>> chunks;
    int64_t pending = 0;
    std::array<int64_t, 4> snap_ne{1, 1, 1, 1};
};

class Dumper {
public:
    bool on = false;
    std::string dir;
    std::optional<std::regex> filter;   // Q4X_DUMP_FILTER: keep only keys it matches

    static std::string make_key(const std::string& name, int layer, int occ) {
        std::string k = name;
        if (layer >= 0) k += "-" + std::to_string(layer);
        if (occ > 0) k += ".dup" + std::to_string(occ);
        return k;
    }

    bool keep(const std::string& name, int layer, int occ) const {
        return !filter || std::regex_search(make_key(name, layer, occ), *filter);
    }

    DumpTensor& get(const std::string& name, int layer, int occ) {
        const std::string key = make_key(name, layer, occ);
        auto it = index_.find(key);
        if (it != index_.end()) return list_[it->second];
        index_[key] = list_.size();
        list_.emplace_back();
        DumpTensor& t = list_.back();
        t.key = key;
        t.name = name;
        t.layer = layer;
        t.occ = occ;
        return t;
    }

    // Appends one token's worth of a device f32 tensor (synchronizes the stream).
    void put(const std::string& name, int layer, int occ, std::array<int64_t, 4> ne, int tok_dim,
             const float* dev, cudaStream_t s) {
        if (!keep(name, layer, occ)) return;
        DumpTensor& t = get(name, layer, occ);
        if (t.pending && t.ne != ne) close_chunk(t);
        t.ne = ne;
        t.tok_dim = tok_dim;
        const size_t n = (size_t)(ne[0] * ne[1] * ne[2] * ne[3]);
        const size_t off = t.data.size();
        t.data.resize(off + n);
        ck(cudaMemcpyAsync(t.data.data() + off, dev, n * sizeof(float), cudaMemcpyDeviceToHost, s),
           "dump D2H");
        ck(cudaStreamSynchronize(s), "dump sync");
        t.pending++;
    }

    // Host values of one token (already converted to f32).
    void put_host(const std::string& name, int layer, int occ, std::array<int64_t, 4> ne,
                  int tok_dim, const float* host) {
        if (!keep(name, layer, occ)) return;
        DumpTensor& t = get(name, layer, occ);
        if (t.pending && t.ne != ne) close_chunk(t);
        t.ne = ne;
        t.tok_dim = tok_dim;
        const size_t n = (size_t)(ne[0] * ne[1] * ne[2] * ne[3]);
        t.data.insert(t.data.end(), host, host + n);
        t.pending++;
    }

    // Replaces the chunk's snapshot of a whole-cache tensor (indexer_k).
    void snapshot(const std::string& name, int layer, std::array<int64_t, 4> ne, const float* dev,
                  cudaStream_t s) {
        if (!keep(name, layer, 0)) return;
        DumpTensor& t = get(name, layer, 0);
        t.snapshot = true;
        t.snap_ne = ne;
        const size_t n = (size_t)(ne[0] * ne[1] * ne[2] * ne[3]);
        t.snap.resize(n);
        ck(cudaMemcpyAsync(t.snap.data(), dev, n * sizeof(float), cudaMemcpyDeviceToHost, s),
           "dump D2H");
        ck(cudaStreamSynchronize(s), "dump sync");
        t.pending = 1;
    }

    void end_chunk() {
        for (DumpTensor& t : list_) {
            if (t.pending == 0) continue;
            if (t.snapshot) {
                t.data.insert(t.data.end(), t.snap.begin(), t.snap.end());
                t.chunks.push_back(t.snap_ne);
                t.pending = 0;
            } else {
                close_chunk(t);
            }
        }
    }

    void finish(const std::string& model, int n_ctx, const std::vector<int>& prompt_ids,
                const std::vector<int>& gen_ids, const char* act_mode) {
        namespace fs = std::filesystem;
        fs::create_directories(dir);
        size_t total = 0;
        for (const DumpTensor& t : list_) {
            const std::string path = dir + "/" + t.key + ".bin";
            FILE* f = fopen(path.c_str(), "wb");
            if (!f) throw std::runtime_error("qwen4exp: cannot write " + path);
            if (!t.data.empty() && fwrite(t.data.data(), sizeof(float), t.data.size(), f) != t.data.size()) {
                fclose(f);
                throw std::runtime_error("qwen4exp: short write " + path);
            }
            fclose(f);
            total += t.data.size() * sizeof(float);
        }
        const std::string mpath = dir + "/manifest.json";
        FILE* m = fopen(mpath.c_str(), "w");
        if (!m) throw std::runtime_error("qwen4exp: cannot write " + mpath);
        fprintf(m, "{\n \"format\": \"qwen4exp-dump-v1\",\n \"producer\": \"ntransformer qwen4exp (T2.1 decode, token by token)\",\n");
        fprintf(m, " \"oracle_sha\": null,\n \"model\": \"%s\",\n \"n_ctx\": %d,\n \"n_ubatch\": 1,\n", model.c_str(), n_ctx);
        fprintf(m, " \"act_q8\": \"%s\",\n \"bytes\": %zu,\n \"tensors\": [\n", act_mode, total);
        for (size_t i = 0; i < list_.size(); ++i) {
            const DumpTensor& t = list_[i];
            const std::array<int64_t, 4> shape = t.chunks.empty() ? t.ne : t.chunks[0];
            fprintf(m, "  {\"key\": \"%s\", \"name\": \"%s\", \"layer\": %d, \"occurrence\": %d, \"file\": \"%s.bin\", "
                       "\"type\": \"f32\", \"op\": \"\", \"src0\": \"\", \"src1\": \"\", "
                       "\"shape\": [%lld, %lld, %lld, %lld], \"chunks\": [",
                    t.key.c_str(), t.name.c_str(), t.layer, t.occ, t.key.c_str(), (long long)shape[0],
                    (long long)shape[1], (long long)shape[2], (long long)shape[3]);
            for (size_t c = 0; c < t.chunks.size(); ++c) {
                const auto& ne = t.chunks[c];
                fprintf(m, "%s{\"step\": %zu, \"ne\": [%lld, %lld, %lld, %lld]}", c ? ", " : "", c,
                        (long long)ne[0], (long long)ne[1], (long long)ne[2], (long long)ne[3]);
            }
            fprintf(m, "], \"bytes\": %zu}%s\n", t.data.size() * sizeof(float), i + 1 < list_.size() ? "," : "");
        }
        fprintf(m, " ]\n}\n");
        fclose(m);
        const std::string tpath = dir + "/tokens.json";
        FILE* tf = fopen(tpath.c_str(), "w");
        if (!tf) throw std::runtime_error("qwen4exp: cannot write " + tpath);
        auto arr = [&](const std::vector<int>& v) {
            fprintf(tf, "[");
            for (size_t i = 0; i < v.size(); ++i) fprintf(tf, "%s%d", i ? ", " : "", v[i]);
            fprintf(tf, "]");
        };
        fprintf(tf, "{\n  \"prompt_ids\": ");
        arr(prompt_ids);
        fprintf(tf, ",\n  \"gen_ids\": ");
        arr(gen_ids);
        fprintf(tf, "\n}\n");
        fclose(tf);
        fprintf(stderr, "qwen4exp: wrote %zu tensors (%zu B) to %s\n", list_.size(), total, dir.c_str());
    }

private:
    // Records the pending tokens as one chunk. put() also closes a chunk when the per-token
    // shape changes (indexer_score's pool columns grow with the position), so every chunk in
    // the manifest has a single shape.
    static void close_chunk(DumpTensor& t) {
        std::array<int64_t, 4> ne = t.ne;
        ne[t.tok_dim] *= t.pending;
        t.chunks.push_back(ne);
        t.pending = 0;
    }

    std::vector<DumpTensor> list_;
    std::unordered_map<std::string, size_t> index_;
};

// ---------------------------------------------------------------------------------------------
// Q4X_FORCE=<oracle dump dir> (T2.2): during the dumped prompt pass, right after a tensor is
// dumped, its device buffer is overwritten with the oracle's value for the same token. Every
// op downstream then starts from the reference, so each dumped tensor measures one op (or one
// op group) in isolation: DESIGN 5.3, "inputs taken from the oracle where needed". The oracle
// dump's first chunk must be the prompt (one llama_process call), token-major per tensor.
// ---------------------------------------------------------------------------------------------
class Forcer {
public:
    bool on = false;
    std::string dir;
    size_t forced = 0;

    // Copies floats [off, off + len) of token t's row (row_n floats per token) of <key>.bin to
    // dev. Returns false (and remembers the key) when the file is absent or too short.
    // Rows are read from the file on demand (pread), so a long prompt's oracle dump is never
    // held in memory; a key's file stays open until the engine ends.
    bool row(const std::string& key, int t, size_t row_n, size_t off, size_t len, float* dev,
             cudaStream_t s) {
        auto it = files_.find(key);
        if (it == files_.end()) {
            OracleFile of;
            of.fd = open((dir + "/" + key + ".bin").c_str(), O_RDONLY | O_CLOEXEC);
            if (of.fd >= 0) {
                const off_t sz = lseek(of.fd, 0, SEEK_END);
                of.n = sz > 0 ? (size_t)sz / sizeof(float) : 0;
            }
            it = files_.emplace(key, of).first;
        }
        const OracleFile& of = it->second;
        const size_t bytes = len * sizeof(float);
        const off_t pos = (off_t)(((size_t)t * row_n + off) * sizeof(float));
        bool ok = of.fd >= 0 && (size_t)(t + 1) * row_n <= of.n && off + len <= row_n;
        if (ok) {
            buf_.resize(len);
            ok = pread(of.fd, buf_.data(), bytes, pos) == (ssize_t)bytes;
        }
        if (!ok) {
            if (missing_.insert(key).second)
                fprintf(stderr, "qwen4exp: Q4X_FORCE: no oracle row for %s (token %d), not forced\n",
                        key.c_str(), t);
            return false;
        }
        ck(cudaMemcpyAsync(dev, buf_.data(), bytes, cudaMemcpyHostToDevice, s), "force H2D");
        ck(cudaStreamSynchronize(s), "force sync");
        forced++;
        return true;
    }

    Forcer() = default;
    Forcer(const Forcer&) = delete;
    Forcer& operator=(const Forcer&) = delete;
    ~Forcer() {
        for (auto& kv : files_)
            if (kv.second.fd >= 0) close(kv.second.fd);
    }

private:
    struct OracleFile {
        int fd = -1;
        size_t n = 0;   // floats in the file
    };
    std::unordered_map<std::string, OracleFile> files_;
    std::vector<float> buf_;
    std::set<std::string> missing_;
};

} // namespace

void EngineOptions::from_env() {
    device_max_gb = env_double("Q4X_DEVICE_MAX_GB", device_max_gb);
    if (const char* p = std::getenv("Q4X_PROFILE"); p && *p) profile = p;
    swap_every = env_int("Q4X_SWAP_EVERY", swap_every, 0, 1 << 20);
    swap_max = env_int("Q4X_SWAP_MAX", swap_max, 0, 1 << 20);
    if (const char* p = std::getenv("Q4X_PROFILE_OUT"); p && *p) profile_out = p;
    vram_protected_percent = env_int("Q4X_VRAM_PROT", vram_protected_percent, 0, 100);
    ram_protected_percent = env_int("Q4X_RAM_PROT", ram_protected_percent, 0, 100);
    readers = reader_threads_from_env(readers);
    read_chunk_kb = env_int("Q4X_READ_CHUNK_KB", read_chunk_kb, -1, 1 << 20);
    if (read_chunk_kb > 0 && read_chunk_kb % 4) {
        fprintf(stderr, "qwen4exp: ignoring Q4X_READ_CHUNK_KB=%d (not a multiple of 4)\n", read_chunk_kb);
        read_chunk_kb = -1;
    }
    read_merge_kb = env_int("Q4X_READ_MERGE_KB", read_merge_kb, 0, 1 << 20);
    ram_rank_window = env_int("Q4X_RAM_RANK_WINDOW", ram_rank_window, 0, 1 << 24);
    vram_rank_window = env_int("Q4X_VRAM_RANK_WINDOW", vram_rank_window, 0, 1 << 24);
    if (const char* p = std::getenv("Q4X_STEP_LOG"); p && *p) step_log = p;
    pipeline = env_int("Q4X_PIPELINE", pipeline ? 1 : 0, 0, 1) != 0;
    part_h2d = env_int("Q4X_PART_H2D", part_h2d ? 1 : 0, 0, 1) != 0;
    graphs = env_int("Q4X_GRAPHS", graphs ? 1 : 0, 0, 1) != 0;
    verify_batch = env_int("Q4X_VERIFY_BATCH", verify_batch ? 1 : 0, 0, 1) != 0;
    if (const char* d = std::getenv("Q4X_DUMP"); d && *d) dump_dir = d;
    if (const char* g = std::getenv("Q4X_DUMP_GEN"); g && *g && strcmp(g, "0") != 0) dump_gen = true;
    if (const char* x = std::getenv("Q4X_DUMP_FILTER"); x && *x) dump_filter = x;
    if (const char* t = std::getenv("Q4X_TRACE"); t && *t) trace_path = t;
    if (const char* f = std::getenv("Q4X_FAULT_FILE"); f && *f) fault_file = f;
    if (const char* f = std::getenv("Q4X_FORCE"); f && *f) force_dir = f;
    route_tail_skip = env_int("Q4X_ROUTE_TAIL_SKIP", route_tail_skip, 0, 9);
    route_prior = (float)env_double("Q4X_ROUTE_PRIOR", route_prior);
    hc_q8 = env_int("Q4X_HC_Q8", hc_q8 ? 1 : 0, 0, 1) != 0;
    if (const char* p = std::getenv("Q4X_MTP_HEAD"); p && *p) mtp_head = p;
    mtp_min_p = (float)std::min(1.0, std::max(0.0, env_double("Q4X_MTP_MIN_P", mtp_min_p)));
    mtp_prefix_max_mb = env_int("Q4X_MTP_PREFIX_MB", mtp_prefix_max_mb, 0, 1 << 20);
}

std::string approximate_modes(const EngineOptions& opt) {
    std::string s;
    char b[64];
    if (opt.route_tail_skip > 0) {
        std::snprintf(b, sizeof b, "route_tail_skip=%d", opt.route_tail_skip);
        s += b;
    }
    if (opt.route_prior > 0.0f) {
        std::snprintf(b, sizeof b, "%sroute_prior=%g", s.empty() ? "" : ", ", (double)opt.route_prior);
        s += b;
    }
    if (opt.hc_q8) s += s.empty() ? "hc_q8" : ", hc_q8";
    return s;
}

namespace {

// Decode scratch, the router/shared-gate F32 widening and runtime allocations on top of the KV,
// QSA and GDN states (the engine prints the planned and the allocated sizes at load).
constexpr uint64_t kScratchBytes = 256ull << 20;
// Q4X_READ_CHUNK_KB=0 (adaptive, Q10): smallest piece a demand read is split into.
constexpr size_t kAdaptiveChunkMin = size_t(128) << 10;
// Device memory the engine takes after the tier is placed (runtime code objects, BLAS and graph
// allocations on the first requests; the MTP window buffers are allocated before the tier): the
// engine's own growth past the tier, measured from its drm fdinfo on Box A2 (y5); the
// Q4X_DEVICE_MAX_GB cut leaves this much so the engine's own use holds the cap. The tier is cut from
// live device memory as it is: the default's bits do not depend on the tier size (docs/QWEN4EXP.md,
// determinism), so no rounding step is needed to keep them.
constexpr double kPostTierBytes = 0.12e9;

// This process's device memory on the GPU at `pci`: the amdgpu drm fdinfo `drm-memory-vram` of its
// clients, each client counted once (the sysfs total adds the desktop's). The fds are found once,
// after the runtime opened them; none on other drivers (read() then returns 0).
struct OwnVram {
    std::vector<int> fds;
    void init(const std::string& pci) {
        fds.clear();
        if (pci.empty()) return;
        std::set<std::string> clients;
        std::error_code ec;
        for (const auto& e : std::filesystem::directory_iterator("/proc/self/fdinfo", ec)) {
            std::ifstream f(e.path());
            std::string line, id;
            bool dev = false, vram = false;
            while (std::getline(f, line)) {
                if (line.rfind("drm-pdev:", 0) == 0) dev = line.find(pci) != std::string::npos;
                else if (line.rfind("drm-client-id:", 0) == 0) id = line.substr(14);
                else if (line.rfind("drm-memory-vram:", 0) == 0) vram = true;
            }
            if (dev && vram && clients.insert(id).second) fds.push_back(std::atoi(e.path().filename().c_str()));
        }
    }
    size_t read() const {
        size_t b = 0;
        for (int fd : fds) {
            std::ifstream f("/proc/self/fdinfo/" + std::to_string(fd));
            std::string line;
            while (std::getline(f, line))
                if (line.rfind("drm-memory-vram:", 0) == 0) b += (size_t)std::strtoull(line.c_str() + 16, nullptr, 10) << 10;
        }
        return b;
    }
};

// Q4X_PREFETCH_INFLIGHT default (y7, docs/benchmarks/9070xt-2026-11-28-y7).
constexpr int kPrefetchInflightDefault = 2;

// Next-layer prefetch (Q10): the plan has an SSD tier and prefetches (moe/planner.h: on by default for experts of
// at most 3 MB without MTP, y7; Q4X_PREFETCH=0/1 decides otherwise).
bool prefetch_enabled(const moe::Plan& p) { return p.prefetch && p.ssd_bytes > 0; }

// Appends a reason to a plan (the planner's fixed array; dropped when full).
void plan_reason(moe::Plan* p, const std::string& s) {
    if (p->n_reasons >= moe::kMaxReasons) return;
    std::snprintf(p->reasons[p->n_reasons++], moe::kReasonLen, "%s", s.c_str());
}

std::string default_profile_path(const GGUFLoader& ld) {
    const std::filesystem::path probe = platform::default_cache_path();
    return (probe.parent_path() / "profiles" / (std::filesystem::path(ld.shard_path(0)).filename().string() + ".strp"))
        .string();
}

} // namespace

moe::MoeFootprint engine_footprint(const Config& cfg, const Inventory& inv, int ctx, bool hc_q8) {
    moe::MoeFootprint fp;
    fp.n_layers = cfg.n_layers;
    fp.n_expert = cfg.n_expert;
    fp.n_used = cfg.n_expert_used;
    using TC = TensorClass;
    fp.dense_gpu = inv.class_bytes[(int)TC::DenseOther] + inv.class_bytes[(int)TC::SharedExpert] +
                   (inv.output ? inv.class_bytes[(int)TC::Output] : inv.class_bytes[(int)TC::TokenEmbd]);
    // Q4X_HC_Q8: each BF16 hyper-connection down/up projection is uploaded as Q8_0 (34 B per 32
    // values instead of 64), the bytes Engine::Impl::hc_q8_weight allocates.
    for (int l = 0; hc_q8 && l < cfg.n_layers && l < (int)inv.layers.size(); ++l)
        for (const char* suf : {"hc_attn_down.weight", "hc_attn_up.weight", "hc_ffn_down.weight", "hc_ffn_up.weight"})
            if (const GGUFTensorInfo* ti = inv.layers[l].get(suf); ti && ti->ggml_type == GGMLType::BF16)
                fp.dense_gpu -= ti->nbytes - ti->nbytes / 64 * 34;
    fp.ple_table = inv.class_bytes[(int)TC::PleTable];
    uint64_t state = kScratchBytes;
    const GdnDims gd = gdn_dims_from(cfg);
    const uint64_t pools = (uint64_t)ctx / (uint64_t)std::max(1, cfg.indexer_kpool) + 1;
    for (int l = 0; l < cfg.n_layers && l < moe::kMaxLayers; ++l) {
        if (cfg.is_recr.at(l)) {
            state += (gdn_conv_state_floats(gd) + gdn_state_floats(gd)) * sizeof(float);
        } else {
            state += 2ull * cfg.n_head_kv * (uint64_t)ctx * cfg.head_dim_k * 2;   // K and V, f16
            state += (pools + (uint64_t)cfg.indexer_kpool) * cfg.indexer_head_dim * sizeof(float);
        }
        // One expert = the pinned arena slot the store allocates for it: each part's DIO superset
        // (>= the 256 B-rounded VRAM slot), so neither tier outgrows its budget.
        const ExpertLayer& el = inv.experts.at(l);
        fp.expert_bytes[l] = dio_span_max(el.gate.bytes, 4096) + dio_span_max(el.up.bytes, 4096) +
                             dio_span_max(el.down.bytes, 4096);
        fp.pair[l] = cpu_expert_pair(el.gate.type, el.down.type);
    }
    fp.kv_state_scratch = state;
    return fp;
}

bool plan_engine(const GGUFLoader& ld, const Config& cfg, const Inventory& inv, EngineOptions* opt,
                 std::string* text, std::string* err) {
    moe::Overrides ov;
    if (!moe::overrides_from_env(&ov, err)) return false;
    if (ov.ram_profile_pct > 99) {
        *err = "Q4X_RAM_PROFILE_PCT=100 leaves no admission part for SSD reads (0-99)";
        return false;
    }
    if (cfg.n_layers > moe::kMaxLayers || (int)inv.experts.size() < cfg.n_layers) {
        *err = "more layers than the planner holds";
        return false;
    }
    moe::MoeFootprint fp = engine_footprint(cfg, inv, opt->ctx, opt->hc_q8);
    // Q4X_MTP_HEAD (Q7c): the head is checked against the model here and its device bytes are the
    // planner's MTP reservation; a refused head is an error, not a silent MTP off.
    if (!opt->mtp_head.empty()) {
        GGUFLoader hl;
        if (!hl.load(opt->mtp_head)) {
            *err = "cannot read the MTP head " + opt->mtp_head;
            return false;
        }
        std::string herr;
        fp.mtp_head = mtp_head_check(hl, cfg, opt->ctx, &herr);
        if (!fp.mtp_head) {
            *err = "MTP head " + opt->mtp_head + " refused: " + herr;
            return false;
        }
    }
    // Expert types with GPU kernels but no CPU lane (srv: the UD-Q4_K_XL file's Q4_K / Q5_K / Q5_1 pairs)
    // run the gpu split: every miss over PCIe, so the CPU rate the planner reads for them is never used;
    // the Q8_0 pair stands in for the planner's per-pair tables. A cpu or hybrid split is refused.
    int gpu_only = 0;
    for (int l = 0; l < fp.n_layers; ++l) {
        if (fp.pair[l] >= 0) continue;
        const ExpertLayer& el = inv.experts[l];
        if (!moe::expert_kernels(el.gate.type, el.down.type, false, moe::ExpertAct::Q8_1).ok() ||
            (!ov.split_auto && ov.split.mode != moe::SplitMode::Gpu)) {
            *err = "blk." + std::to_string(l) + " expert types have no CPU kernel (no planner type pair)" +
                   (ov.split_auto ? "" : "; only Q4X_MISS_SPLIT=gpu serves them");
            return false;
        }
        fp.pair[l] = platform::kPairQ8_0;
        ++gpu_only;
    }
    if (gpu_only) {
        ov.split_auto = false;
        ov.split.mode = moe::SplitMode::Gpu;
    }
    // The probe (cache; measured and saved when absent): the share needs the link and CPU rates, and
    // the VRAM free value needs the GPU's PCI address for the sysfs view, which counts the desktop.
    platform::ProbeOptions po;
    po.nvme_file = ld.shard_path(0);
    bool cached = true;
    const platform::HwProbe hw = platform::probe_hw(po, &cached);
    // Q4X_DEVICE_MAX_GB caps total device use: free counts at most max - used - post-tier + reserve.
    const double reserve = ov.reserve_gb >= 0.0 ? ov.reserve_gb : (double)moe::kVramReserveDefault / 1e9;
    const uint64_t used = hw.vram_total > hw.vram_free ? hw.vram_total - hw.vram_free : 0;
    const double cap = opt->device_max_gb * 1e9 - (double)used - kPostTierBytes + reserve * 1e9;
    platform::HwProbe hp = hw;
    const bool capped = cap < (double)hw.vram_free;
    if (capped) hp.vram_free = cap > 0 ? (uint64_t)cap : 0;
    moe::Plan p = moe::plan_moe(fp, hp, ov);
    if (!p.ok) {
        *err = "plan_moe refused the footprint:";
        for (int i = 0; i < p.n_reasons; ++i) *err += std::string(" ") + p.reasons[i];
        return false;
    }
    char b[moe::kReasonLen];
    if (capped) {
        std::snprintf(b, sizeof b, "Q4X_DEVICE_MAX_GB %.2f: VRAM free counted as %.2f GB (device used %.2f GB)",
                      opt->device_max_gb, hp.vram_free / 1e9, used / 1e9);
        plan_reason(&p, b);
    }
    if (gpu_only) {
        // R3 (no VRAM expert slots in the plan) moves the split to cpu; these types cannot take it, so
        // every miss still goes over PCIe into the engine's upload slots.
        const bool moved = p.split.mode != moe::SplitMode::Gpu;
        p.split.mode = moe::SplitMode::Gpu;
        for (int k = 0; k < platform::kExpertPairs; ++k) p.share[k] = 1.0;
        p.pool_workers = 0;
        p.repeatable = true;
        std::snprintf(b, sizeof b, "%d layers have expert types without a CPU kernel: split gpu%s (q8_0_q8_0 row stands in)",
                      gpu_only, moved ? ", kept over the regime's cpu" : "");
        plan_reason(&p, b);
    }
    plan_reason(&p, cached ? "probe rates from the cache" : "probe measured now and cached");
    // Profile: Q4X_PROFILE, else the default path when present.
    if (opt->profile == "none") {
        opt->profile.clear();
    } else if (opt->profile.empty()) {
        const std::string d = default_profile_path(ld);
        if (std::filesystem::exists(d)) opt->profile = d;
    }
    plan_reason(&p, opt->profile.empty() ? std::string("no expert profile: the arena fills from reads")
                                         : "expert profile " + opt->profile);
    std::snprintf(b, sizeof b, "swaps every %d committed tokens (one per forward step), at most %d per round",
                  opt->swap_every, opt->swap_max);
    plan_reason(&p, b);
    if (opt->profile_out == "none") opt->profile_out.clear();
    else if (opt->profile_out.empty()) opt->profile_out = default_profile_path(ld);
    plan_reason(&p, opt->profile_out.empty() ? std::string("learned profile not written (Q4X_PROFILE_OUT=none)")
                                             : "learned profile written on exit to " + opt->profile_out);
    if (p.ssd_bytes > 0)
        plan_reason(&p, prefetch_enabled(p) ? "next-layer prefetch on (experts <= 3 MB, no MTP, or Q4X_PREFETCH=1; 0 turns it off)"
                                            : "next-layer prefetch off (experts > 3 MB or MTP; Q4X_PREFETCH=1 turns it on)");
    const std::string approx = approximate_modes(*opt);
    plan_reason(&p, approx.empty() ? std::string("exact: no approximate mode")
                                   : "approximate: " + approx + " (the output differs from exact mode)");
    opt->device_reserve_gb = reserve;
    // The plan's SSD readers (Q4X_READERS, else moe::kReadersDefault) run the store; without an SSD tier
    // the load keeps EngineOptions::readers.
    if (p.readers > 0) opt->readers = p.readers;
    // Q4X_READ_CHUNK_KB unset (y7): adaptive chunks for a normal decode batch's demand misses where the plan
    // prefetches by default (an SSD tier, experts <= 3 MB, MTP off); Q10 measured Q8_0 14 % slower with them.
    if (opt->read_chunk_kb == -2) {
        uint64_t eb = 0;
        for (int l = 0; l < fp.n_layers; ++l) eb = std::max(eb, fp.expert_bytes[l]);
        const bool small = p.ssd_bytes > 0 && eb <= moe::kReadersLargeExpertBytes && p.mtp_depth == 0;
        opt->read_chunk_kb = small ? 0 : -1;
        if (p.ssd_bytes > 0)
            plan_reason(&p, small ? "adaptive demand read chunks (decode, experts <= 3 MB, no MTP; Q4X_READ_CHUNK_KB=-1: off)"
                                  : "one demand read per expert matrix (Q4X_READ_CHUNK_KB=0: adaptive chunks)");
    }
    opt->plan = p;
    opt->hw = hp;
    if (text) *text = moe::format_plan(p, fp, hp);
    return true;
}

// ---------------------------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------------------------

struct LayerW {
    bool recr = false;
    HcMixWeights hc_attn, hc_ffn;
    // gated DeltaNet
    DenseW qkv, zgate, beta, alpha, ssm_out;
    const float *conv1d = nullptr, *dt_bias = nullptr, *ssm_a = nullptr, *ssm_norm = nullptr;
    // full attention + QSA indexer
    DenseW wq, wk, wv, wo;
    const float *q_norm = nullptr, *k_norm = nullptr;
    const float *idx_k = nullptr, *idx_q = nullptr, *idx_k_norm = nullptr, *idx_q_norm = nullptr;
    // MoE. The router and the shared-expert gate are widened to F32 at load; *_bf16 records a
    // BF16 source, whose activations the parity mode rounds to BF16 as ggml-cpu does.
    const float *router = nullptr, *sh_gate_inp = nullptr;
    bool router_bf16 = false, sh_gate_inp_bf16 = false;
    DenseW sh_gate, sh_up, sh_down;
    // PLE
    bool ple = false;
    PleWeights plew;
    // streamed expert tensors and their types (gate and up share one)
    const GGUFTensorInfo* exps[3] = {nullptr, nullptr, nullptr};   // gate, up, down
    GGMLType gu_type = GGMLType::Q8_0, down_type = GGMLType::Q8_0;
};

struct Engine::Impl {
    const GGUFLoader& ld;
    const Config& cfg;
    const Inventory& inv;
    EngineOptions opt;

    cudaStream_t s = nullptr;
    std::vector<void*> dev_allocs;
    std::vector<void*> host_allocs;
    size_t dev_bytes = 0, pinned_bytes = 0, resident_bytes = 0;

    std::unique_ptr<Reader> reader;
    std::vector<int> shard_file;       // GGUF shard index -> reader file id
    size_t io_align = 4096;
    std::unique_ptr<ExpertStore> streamer;
    OwnVram own_vram;   // this process's device memory (fdinfo), for the cap's engine/others split
    std::unique_ptr<PleRowStore> ple_store;
    std::unique_ptr<PleHasher> hasher;

    ActQ8Mode act;
    ActQ8Ctx actx;              // act + the aq/ad scratch, for hc_mix and the PLE block
    HcDims hd;
    PleDims pd;
    AttnShape ashape;
    QsaShape qshape;
    RouterParams rp;
    ExpertShape xs;

    std::vector<LayerW> L;
    HcMixWeights head_mix;
    DenseW w_out;
    const uint8_t* tok_embd_host = nullptr;   // mmap
    size_t tok_row_bytes = 0;
    GGMLType tok_type = GGMLType::Q8_0;
    uint8_t* h_tokrow = nullptr;   // non-Q8_0 token_embd: the row's bytes, dequantized on the device
    uint8_t* tokrow_d = nullptr;

    // states
    std::vector<float*> gdn_conv, gdn_state;   // per layer (null for full layers)
    std::vector<AttnKvCache> kv;               // per layer
    std::vector<QsaLayerState> qsa;            // per layer
    float* ple_conv = nullptr;

    // scratch (device)
    float *X = nullptr, *emb = nullptr, *m = nullptr, *inj = nullptr, *m2 = nullptr, *inj2 = nullptr;
    float *hcs_base = nullptr;
    HcMixScratch hcs;
    float *qkv = nullptr, *z = nullptr, *beta = nullptr, *alpha = nullptr, *conv_out = nullptr,
          *silu_out = nullptr, *gdn_out = nullptr, *o_raw = nullptr, *beta_out = nullptr, *g_out = nullptr;
    float *y = nullptr;
    float *qf = nullptr, *kr = nullptr, *vr = nullptr, *q_out = nullptr, *gate_out = nullptr,
          *k_out = nullptr, *attn_o = nullptr, *attn_pre = nullptr;
    float *kidx = nullptr, *qidx = nullptr, *scores = nullptr;
    float* m_bf16 = nullptr;   // Q4X_ACT_Q8: the indexer GEMV input rounded to BF16 like ggml-cpu
    int32_t *cells = nullptr, *n_sel = nullptr, *pos4 = nullptr;
    int64_t score_cap = 0;
    float *rlog = nullptr, *ew = nullptr, *probs = nullptr, *eg = nullptr, *eu = nullptr, *eh = nullptr,
          *yd = nullptr, *moe = nullptr, *sg = nullptr, *su = nullptr, *sh_h = nullptr, *sh = nullptr,
          *gl = nullptr, *ffn_out = nullptr, *shg = nullptr, *zeros = nullptr;
    int32_t* eids = nullptr;
    const uint8_t** tab = nullptr;   // device [n_layers][3 * n_used]
    int8_t* aq = nullptr;
    float* ad = nullptr;
    // Q4X_ACT_Q8: the routed experts' quantized input x. Kept apart from aq/ad, which the
    // pipelined experts reuse for their h, so that a late expert's gate/up still reads x.
    int8_t* aqx = nullptr;
    float* adx = nullptr;
    // Non-Q8_0 routed experts (q4x_dense.h): x prepared once per layer for gate/up (xqx / xfx),
    // and each slot's h prepared for down at slot k's offset (xqh / xfh).
    uint8_t *xqx = nullptr, *xqh = nullptr;
    float *xfx = nullptr, *xfh = nullptr;
    float *result_norm = nullptr, *logits_d = nullptr, *amax_scratch = nullptr;
    int32_t* amax_idx = nullptr;
    uint8_t* rows_d = nullptr;
    float* ple_scr_base = nullptr;
    PleScratch ples;

    // pinned host
    int32_t* h_ids = nullptr;
    float* h_w = nullptr;
    const uint8_t** h_tab = nullptr;   // [n_layers][3 * n_used]
    uint8_t* h_rows = nullptr;
    float* h_emb = nullptr;
    int32_t* h_pos4 = nullptr;
    int32_t* h_small = nullptr;
    // Router readback without a stream sync (k_router_topk's mailbox, q4x_moe.h): host-mapped
    // words the kernel fills with the ids, each tagged with the launch's sequence number.
    // router_seq counts the router launches the host expects.
    RouterMailbox mail;                   // device addresses, as the kernel takes them
    volatile int32_t* mail_h = nullptr;   // host address of mail.host
    uint64_t router_seq = 0;
    // Next-layer prefetch (Q10, q4x_prefetch.h): layer l+1's router on layer l's m2, launched
    // right after layer l's router (scores, no softmax), its ids in their own mailbox.
    bool prefetch_on = false;
    RouterParams rp_pred;
    float* rlog_p = nullptr;
    int32_t* eids_p = nullptr;
    float* ew_p = nullptr;
    RouterMailbox pmail;
    volatile int32_t* pmail_h = nullptr;
    NextLayerPrefetch pf;
    int pf_cap = 0;   // Q4X_PREFETCH_INFLIGHT: PREFETCH reads in flight during a decode step (0 = no cap)
    PrefetchStats pf_base;
    // Approximate modes (A1): the tail-skip rank in force (0 off), and Q4X_ROUTE_PRIOR's residency
    // table [n_layers][n_expert] (1 = in VRAM at the step's start), host copy and device copy.
    int tail_skip = 0;
    uint8_t* prior_res_h = nullptr;
    uint8_t* prior_res_d = nullptr;

    int n_past = 0;
    int n_used = 10;
    int dump_n_kv = 0;
    Dumper dumper;
    Forcer forcer;
    FILE* trace = nullptr;
    FILE* step_log = nullptr;
    double router_sync_s = 0, expert_wait_s = 0;   // per step, for Q4X_STEP_LOG
    int hit_launches = 0, miss_launches = 0;      // per step: expert groups launched before / after a wait
    // Per step: blocked in the store waiting for reads (the SSD wait), CPU pool time, host gap
    // (router readback -> first expert launch, plus last expert handled -> ordered sum enqueued),
    // experts computed by the CPU lane, misses computed by the GPU lane.
    double ssd_wait_s = 0, cpu_lane_s = 0, host_gap_s = 0;
    int cpu_experts = 0, gpu_misses = 0;
    // Per step: routed experts by lane and source tier (EngineStats::lane_*), CPU-lane expert bytes.
    int lane_n[5] = {};   // VRAM, RAM-CPU, RAM-PCIe, SSD-CPU, SSD-GPU
    double cpu_bytes = 0;
    // Dense-segment graphs (Q3b): gexec[(T - 1) * n_seg + id], segment id 2 l + part for layer l
    // (part 1: an attention layer's launches after its position-dependent kernels), 2 n_layers for
    // the head. gseen: the segment ran once uncaptured. Per step: host time issuing segments.
    static constexpr int kGraphMaxT = 8;
    static constexpr size_t kNoCapture = ~size_t(0);
    int n_seg = 0;
    std::vector<cudaGraphExec_t> gexec;
    std::vector<uint8_t> gseen;
    size_t capture_i = kNoCapture;
    Clock::time_point seg_t0;
    double dense_issue_s = 0;
    int graph_launches = 0;
    std::vector<double> expert_bytes;   // per layer: gate + up + down of one expert
    std::vector<float> h_probs;

    // ---- miss lanes (DESIGN-v2b 4.2-4.4) ----
    moe::SplitConfig split;
    std::vector<double> share;              // per layer: PCIe share of the misses (1 = GPU lane only)
    std::vector<moe::ExpertTypes> ctypes;   // per layer: the CPU lane's expert types
    moe::ShareRefiner refiner;              // Q4X_MISS_SHARE=auto only
    std::unique_ptr<CpuPool> pool;
    std::unique_ptr<moe::CpuExperts> cpux;
    float* h_x = nullptr;                   // pinned: the layer's MoE input m2, for the CPU lane
    float* h_y = nullptr;                   // pinned [n_used][H]: CPU-lane expert outputs, slot k
    // GPU lane, non-Q8_0 experts in default mode: S4's kernels per layer, one ExpertGroup per slot
    std::vector<moe::ExpertKernels> xk;     // !ok(): Q8_0 (K4/K5) or parity mode (q4x_dense per slot)
    moe::ExpertGroup* grp_h = nullptr;      // pinned [n_layers][n_used]
    moe::ExpertGroup* grp_d = nullptr;      // device [n_layers][n_used]

    moe::RankedExperts profile_prior;   // the Q4X_PROFILE ranking loaded at start (empty: none)
    double swap_s = 0;                  // per step: host time in commit_tokens (the swap boundary)

    // ---- verify window (Q7b, DESIGN-v2 5; Engine::window / commit) ----
    // Row t of a window is decode step t (token-major), with two changes: a GDN layer keeps the
    // window's qkv / beta / alpha / z rows and runs the window kernels over rows 0..t from the
    // persistent state without writing it (row t = t + 1 single steps, Q7a), and the tail of
    // step() does not commit the token to the store. Buffers are allocated at the first window.
    struct Window {
        bool alloc = false;
        int T = 0;    // > 0: a window is open (until commit)
        int t = -1;   // >= 0: running row t
        int p0 = 0;
        int32_t tokens[Engine::kMaxWindow] = {};
        std::vector<float*> qkv, beta, alpha, z;   // per GDN layer, [kMaxWindow] rows each
        float *conv = nullptr, *out = nullptr;     // [kMaxWindow][conv_dim], [kMaxWindow][value_dim]
        std::vector<VerifyAttnSave> save;          // per attention layer
        std::vector<float*> keys;                  // per attention layer: raw indexer keys [kMaxWindow][head_dim]
        float *ple_saved = nullptr, *ple_normed = nullptr;   // PLE history before the window, normed rows
        float* logits = nullptr;                   // [kMaxWindow][vocab]
        std::optional<PleHasher> hasher;           // the n-gram hasher before the window
    } win;
    // Batched window rows (Q7d, window_batched): [kMaxWindow] rows of every activation, the routed
    // experts' groups per layer (pinned + device), allocated at the first batched window.
    struct WinBatch {
        bool alloc = false;
        float *X = nullptr, *emb = nullptr, *m = nullptr, *m2 = nullptr, *y = nullptr, *inj = nullptr,
              *inj2 = nullptr, *hcs_base = nullptr, *ple_base = nullptr, *res = nullptr;
        HcMixScratch hcs;
        PleScratch ples;
        float *qf = nullptr, *kr = nullptr, *vr = nullptr, *q_out = nullptr, *gate_out = nullptr, *k_out = nullptr,
              *attn_o = nullptr, *qidx = nullptr, *scores = nullptr;
        int64_t score_cap = 0;
        int32_t *cells = nullptr, *n_sel = nullptr, *pos4 = nullptr, *amax = nullptr, *eids = nullptr;
        int32_t* pos_id = nullptr;   // [kMaxWindow * n_used]: i (row t's slot k is t * n_used + k)
        float *rlog = nullptr, *ew = nullptr, *sg = nullptr, *su = nullptr, *shh = nullptr, *sh = nullptr, *gl = nullptr,
              *eh = nullptr, *yd = nullptr, *ffn = nullptr;
        uint8_t *xq = nullptr, *xqx = nullptr, *xqh = nullptr, *rows_d = nullptr, *tok_d = nullptr;
        int32_t *h_ids = nullptr, *h_pos4 = nullptr, *h_amax = nullptr;
        uint8_t *h_rows = nullptr, *h_tok = nullptr;
        float* h_emb = nullptr;
        moe::ExpertGroup *grp_h = nullptr, *grp_d = nullptr;   // [n_layers][kMaxWindow * n_used]
        cudaEvent_t ids_ev = nullptr;                          // the router ids' D2H landed
    } wb;

    // ---- MTP draft block (Q7c, q4x_mtp.h) ------------------------------------------------------
    // mtp_rows[r]: the final residual X of the last plain step (r = 0) or of window row r. The
    // block's cell c pairs R_c with the token at c + 1, so cell c is caught up once that token is
    // known: at the next step(), or at commit() for the accepted rows. mtp_cells = cells with real
    // K/V (later cells may hold a draft chain's, overwritten before any read). mtp_last_row: the
    // row of mtp_rows holding R at n_past - 1, -1 when it is gone (n_keep 0, or a window opened
    // without a draft before it).
    std::unique_ptr<GGUFLoader> mtp_ld;
    std::unique_ptr<MtpBlock> mtp;
    MtpEnv menv;
    float* mtp_rows = nullptr;
    int mtp_cells = 0, mtp_last_row = -1, mtp_slot = 0;
    // Prefix snapshot (srv, save_prefix): pinned host copies of the states that are not indexed by
    // position, taken at n_past = at; at < 0: none.
    struct Prefix {
        int at = -1;
        std::vector<float*> conv, state, ring;   // per layer (null where the layer has none)
        std::vector<int64_t> qsa_tokens;
        float* ple = nullptr;
        std::optional<PleHasher> hasher;
        // MTP block (Q7c): K/V of cells [0, mtp_cells) and the final residual R at at - 1; pageable
        // host copies (one per position, not pinned: the snapshot is not in the request's hot path).
        // mtp_cells < 0: the snapshot has no MTP state (no head, no residual, or over budget) and
        // restore_prefix() reports a miss for an engine with a head.
        std::vector<__half> mtp_k, mtp_v;
        std::vector<float> mtp_r;
        int mtp_cells = -1;
    } prefix;
    static constexpr int kMtpEmbSlots = 8;   // embeddings staged between two syncs (<= kMaxWindow + 1)
    float *h_memb = nullptr, *memb_d = nullptr;
    uint8_t *h_mrow = nullptr, *mrow_d = nullptr;
    int32_t* h_mout = nullptr;   // pinned: the draft's id and its probability's bits

    std::unique_ptr<PrefillState> pfill;      // batched prefill (q4x_prefill.h); null with Q4X_PREFILL=0
    bool batched_note = false;                // the row-by-row verify window reason was printed

    // stats
    EngineStats st;
    StoreStats st_base;
    ReaderStats rd_base;

    Impl(const GGUFLoader& l, const Config& c, const Inventory& i, const EngineOptions& o)
        : ld(l), cfg(c), inv(i), opt(o) {}

    ~Impl() {
        if (s && capture_i != kNoCapture) {   // a launcher threw inside a capture
            cudaGraph_t g = nullptr;
            if (cudaStreamEndCapture(s, &g) == cudaSuccess && g) (void)cudaGraphDestroy(g);
        }
        if (s) (void)cudaStreamSynchronize(s);
        for (cudaGraphExec_t g : gexec)
            if (g) (void)cudaGraphExecDestroy(g);
        if (wb.ids_ev) (void)cudaEventDestroy(wb.ids_ev);
        pfill.reset();
        cpux.reset();
        pool.reset();
        streamer.reset();
        ple_store.reset();
        reader.reset();
        for (QsaLayerState& q : qsa)
            if (q.pooled) qsa_state_free(q);
        for (void* p : dev_allocs) (void)cudaFree(p);
        for (void* p : host_allocs) (void)cudaFreeHost(p);
        if (s) (void)cudaStreamDestroy(s);
        if (trace) fclose(trace);
        if (step_log) fclose(step_log);
    }

    template <typename T>
    T* dalloc(size_t n, bool zero = true) {
        void* p = nullptr;
        const size_t bytes = std::max<size_t>(n * sizeof(T), 16);
        ck(cudaMalloc(&p, bytes), "cudaMalloc");
        dev_allocs.push_back(p);
        dev_bytes += bytes;
        if (zero) ck(cudaMemset(p, 0, bytes), "cudaMemset");
        return static_cast<T*>(p);
    }
    template <typename T>
    T* halloc(size_t n) {
        void* p = nullptr;
        const size_t bytes = std::max<size_t>(n * sizeof(T), 16);
        ck(cudaHostAlloc(&p, bytes, cudaHostAllocDefault), "cudaHostAlloc");
        host_allocs.push_back(p);
        pinned_bytes += bytes;
        std::memset(p, 0, bytes);
        return static_cast<T*>(p);
    }
    // Host memory the device writes directly (coherent on amdgpu, so a device store with a
    // system-scope fence reaches the host without a copy). Returns the host pointer; *dev gets the
    // device's address of it.
    template <typename T>
    T* halloc_mapped(size_t n, T** dev) {
        void* p = nullptr;
        void* d = nullptr;
        const size_t bytes = std::max<size_t>(n * sizeof(T), 64);
#if defined(USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        ck(hipHostMalloc(&p, bytes, hipHostMallocMapped | hipHostMallocCoherent), "hipHostMalloc (mapped)");
        host_allocs.push_back(p);
        ck(hipHostGetDevicePointer(&d, p, 0), "hipHostGetDevicePointer");
#else
        ck(cudaHostAlloc(&p, bytes, cudaHostAllocMapped), "cudaHostAlloc (mapped)");
        host_allocs.push_back(p);
        ck(cudaHostGetDevicePointer(&d, p, 0), "cudaHostGetDevicePointer");
#endif
        pinned_bytes += bytes;
        std::memset(p, 0, bytes);
        *dev = static_cast<T*>(d);
        return static_cast<T*>(p);
    }

    uint64_t abs_offset(const GGUFTensorInfo* ti) const {
        return ld.shard_data_offset(ti->shard) + ti->offset;
    }

    // ---- resident upload -------------------------------------------------------------------
    uint8_t* staging = nullptr;
    size_t staging_bytes = 0;

    // Reads [off, off + len) of file into staging + in_off (returned) with O_DIRECT requests.
    // The aligned span of a tensor that ends in the file's last partial sector would cross
    // EOF, which the reader rejects; that tail is read with a buffered pread instead.
    size_t read_range(int shard, uint64_t off, size_t len) {
        const int file = shard_file.at(shard);
        const DioSpan sp = dio_span(off, len, io_align);
        if (sp.len > staging_bytes) throw std::logic_error("qwen4exp: staging too small");
        const uint64_t fsize = reader->file_size(file);
        const uint64_t direct_end = std::min<uint64_t>(sp.offset + sp.len, fsize / io_align * io_align);
        const size_t direct_len = direct_end > sp.offset ? (size_t)(direct_end - sp.offset) : 0;
        ReadGroup g;
        for (size_t p = 0; p < direct_len; p += kLoadSubRead) {
            ReadRequest r;
            r.file = file;
            r.offset = sp.offset + p;
            r.len = std::min(kLoadSubRead, direct_len - p);
            r.dst = staging + p;
            r.prio = ReadPriority::Demand;
            reader->submit(r, &g);
        }
        g.wait();
        const uint64_t want_end = off + len;
        if (sp.offset + direct_len < want_end) {
            const uint64_t t0 = sp.offset + direct_len;
            const size_t tlen = (size_t)(want_end - t0);
            const int fd = ::open(ld.shard_path(shard).c_str(), O_RDONLY | O_CLOEXEC);
            if (fd < 0) throw std::runtime_error("qwen4exp: cannot open " + ld.shard_path(shard));
            size_t done = 0;
            while (done < tlen) {
                const ssize_t r = ::pread(fd, staging + direct_len + done, tlen - done, (off_t)(t0 + done));
                if (r <= 0) {
                    ::close(fd);
                    throw std::runtime_error("qwen4exp: tail read failed in " + ld.shard_path(shard));
                }
                done += (size_t)r;
            }
            ::close(fd);
        }
        return sp.in_off;
    }

    const GGUFTensorInfo* need(const GGUFTensorInfo* ti, const std::string& what) {
        if (!ti) throw std::runtime_error("qwen4exp: missing tensor " + what);
        return ti;
    }

    // Uploads a tensor as stored (Q8_0 / F32), returning its device pointer.
    void* upload_raw(const GGUFTensorInfo* ti) {
        uint8_t* dev = dalloc<uint8_t>(ti->nbytes, false);
        const uint64_t off = abs_offset(ti);
        for (size_t pos = 0; pos < ti->nbytes; pos += kLoadChunk) {
            const size_t len = std::min(kLoadChunk, ti->nbytes - pos);
            const size_t in_off = read_range(ti->shard, off + pos, len);
            ck(cudaMemcpy(dev + pos, staging + in_off, len, cudaMemcpyHostToDevice), "upload H2D");
        }
        resident_bytes += ti->nbytes;
        return dev;
    }

    // A dense matrix of any type with a GEMV in q4x_dense.h, uploaded as stored.
    DenseW dense(const GGUFTensorInfo* ti, const std::string& what, int64_t cols, int64_t rows) {
        need(ti, what);
        if (!dense_gemv_supported(ti->ggml_type))
            throw std::runtime_error("qwen4exp: " + what + " has type " + std::to_string((int)ti->ggml_type) +
                                     ", which has no GEMV");
        if (ti->shape.size() < 2 || ti->shape[0] != cols || ti->shape[1] != rows)
            throw std::runtime_error("qwen4exp: " + what + " has an unexpected shape");
        if (dense_row_bytes(ti->ggml_type, cols) * (size_t)rows != ti->nbytes)
            throw std::runtime_error("qwen4exp: " + what + " size does not match its type and shape");
        return DenseW{upload_raw(ti), ti->ggml_type};
    }

    // Q4X_HC_Q8: a BF16 matrix uploaded as Q8_0 blocks with ggml's reference rounding
    // (quantize_row_q8_0_ref, as Strata's q8_0_of_bf16): d = amax / 127 stored as fp16 (round to
    // nearest even), q = roundf(x * (1 / d)) with the f32 d.
    DenseW hc_q8_weight(const GGUFTensorInfo* ti, const std::string& what, int64_t cols, int64_t rows) {
        need(ti, what);
        if (ti->ggml_type != GGMLType::BF16 || ti->shape.size() < 2 || ti->shape[0] != cols || ti->shape[1] != rows ||
            cols % 32 != 0 || (size_t)cols * (size_t)rows * 2 != ti->nbytes)
            throw std::runtime_error("qwen4exp: Q4X_HC_Q8: " + what + " is not a BF16 [" + std::to_string(cols) +
                                     ", " + std::to_string(rows) + "] matrix");
        const size_t n = (size_t)cols * (size_t)rows;
        std::vector<uint8_t> q(n / 32 * 34);
        const uint64_t off = abs_offset(ti);
        for (size_t pos = 0; pos < ti->nbytes; pos += kLoadChunk) {   // kLoadChunk: whole 32-value blocks
            const size_t len = std::min(kLoadChunk, ti->nbytes - pos);
            const size_t in_off = read_range(ti->shard, off + pos, len);
            const uint16_t* h = reinterpret_cast<const uint16_t*>(staging + in_off);
            for (size_t b = 0; b < len / 64; ++b) {
                float v[32], amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    v[j] = bf16_to_fp32_host(h[b * 32 + j]);
                    amax = std::max(amax, std::fabs(v[j]));
                }
                const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
                uint8_t* o = q.data() + (pos / 64 + b) * 34;
                const __half dh = __float2half_rn(d);
                std::memcpy(o, &dh, 2);
                for (int j = 0; j < 32; ++j) o[2 + j] = (uint8_t)(int8_t)std::lround(v[j] * id);
            }
        }
        uint8_t* dev = dalloc<uint8_t>(q.size(), false);
        ck(cudaMemcpy(dev, q.data(), q.size(), cudaMemcpyHostToDevice), "upload H2D");
        resident_bytes += q.size();
        st.hc_q8_tensors++;
        return DenseW{dev, GGMLType::Q8_0};
    }

    // F32 tensor; BF16 and F16 are converted to F32 on the host (exact).
    const float* f32(const GGUFTensorInfo* ti, const std::string& what, int64_t n) {
        need(ti, what);
        int64_t ne = 1;
        for (int64_t d : ti->shape) ne *= d;
        if (ne != n) throw std::runtime_error("qwen4exp: " + what + " has an unexpected size");
        if (ti->ggml_type == GGMLType::F32) return static_cast<const float*>(upload_raw(ti));
        if (ti->ggml_type != GGMLType::BF16 && ti->ggml_type != GGMLType::F16)
            throw std::runtime_error("qwen4exp: " + what + " has an unsupported type");
        std::vector<float> host((size_t)n);
        const uint64_t off = abs_offset(ti);
        for (size_t pos = 0; pos < ti->nbytes; pos += kLoadChunk) {
            const size_t len = std::min(kLoadChunk, ti->nbytes - pos);
            const size_t in_off = read_range(ti->shard, off + pos, len);
            const uint16_t* h = reinterpret_cast<const uint16_t*>(staging + in_off);
            for (size_t i = 0; i < len / 2; ++i)
                host[pos / 2 + i] = ti->ggml_type == GGMLType::BF16 ? bf16_to_fp32_host(h[i])
                                                                     : fp16_to_fp32_host(h[i]);
        }
        float* dev = dalloc<float>((size_t)n, false);
        ck(cudaMemcpy(dev, host.data(), (size_t)n * sizeof(float), cudaMemcpyHostToDevice), "upload H2D");
        resident_bytes += (size_t)n * sizeof(float);
        return dev;
    }

    // ---- the shared tensor contract (q4x_contract.h) ----
    // Every upload below asks the table for its name; the shape comes back from Config, never from
    // a literal at the call site, and check_dims() refuses a file the table does not match.
    std::vector<TensorWant> contract_;
    std::unordered_map<std::string, const TensorWant*> want_by_name_;

    void build_contract() {
        contract_ = model_contract(cfg, ld);
        want_by_name_.clear();
        want_by_name_.reserve(contract_.size() * 2);
        for (const TensorWant& w : contract_) want_by_name_[w.name] = &w;
    }

    const TensorWant& cw(const std::string& abs) const {
        auto it = want_by_name_.find(abs);
        if (it == want_by_name_.end())
            throw std::runtime_error("qwen4exp: " + abs + " is not in the tensor contract");
        return *it->second;
    }

    const GGUFTensorInfo* cti(const std::string& abs) const {
        const GGUFTensorInfo* ti = find_tensor(inv, abs);
        if (!ti) throw std::runtime_error("qwen4exp: missing tensor " + abs);
        return ti;
    }

    DenseW dload(const std::string& abs) {
        const TensorWant& w = cw(abs);
        return dense(cti(abs), abs, w.ne[0], w.ne.size() > 1 ? w.ne[1] : 1);
    }

    DenseW dload_q8(const std::string& abs) {
        const TensorWant& w = cw(abs);
        return hc_q8_weight(cti(abs), abs, w.ne[0], w.ne.size() > 1 ? w.ne[1] : 1);
    }

    const float* fload(const std::string& abs) {
        int64_t n = 1;
        for (int64_t d : cw(abs).ne) n *= d;
        return f32(cti(abs), abs, n);
    }

    void check_dims() {
        // Relations, not the previous model's values: hidden % 64, conv_dim = 2 * key + value,
        // head_dim 256, expert bounds, ff multiples. Shared with tests/test_q4x_geom.cpp.
        const std::string bad = check_config_dims(cfg);
        if (!bad.empty()) throw std::runtime_error("qwen4exp: unsupported hparam: " + bad);
        // The tensor table lives in q4x_contract.cpp: the same list (names, ne, accepted types and
        // the cross-tensor rules) drives every upload below and `--validate-gguf`, so the offline
        // check cannot drift from what this load reads. Tensors the forward does not read are not a
        // load failure (the old check_dims ignored them too); the validator still lists them.
        const std::vector<Issue> issues = check_model(cfg, ld, opt.hc_q8);
        for (const Issue& is : issues)
            if (is.kind != IssueKind::Unexpected)
                throw std::runtime_error("qwen4exp: " + issue_text(is));
    }

    void init() {
        const auto t0 = Clock::now();
        build_contract();
        check_dims();
        if (!opt.plan.ok) {
            std::string err;
            if (!plan_engine(ld, cfg, inv, &opt, nullptr, &err)) throw std::runtime_error("qwen4exp: " + err);
        }
        act = act_q8_mode_from_env();
        n_used = cfg.n_expert_used;
        hd = HcDims{cfg.hidden, cfg.hc_mult, cfg.hc_low_rank, cfg.norm_eps};
        pd.n_embd = cfg.hidden;
        pd.hc = cfg.hc_mult;
        pd.n_heads = cfg.ple_n_heads;
        pd.head_dim = cfg.ple_head_dim;
        pd.kernel = cfg.ple_conv_kernel;
        pd.dilation = cfg.ple_ngram_size;
        pd.eps = cfg.norm_eps;
        if (inv.ple_table) pd.row_type = inv.ple_table->ggml_type;
        if (pd.row_type != GGMLType::Q8_0 && pd.row_type != GGMLType::IQ4_NL)
            throw std::runtime_error("qwen4exp: per_layer_token_embd must be Q8_0 or IQ4_NL");
        ashape.n_head = cfg.n_head;
        ashape.n_head_kv = cfg.n_head_kv;
        ashape.head_dim = cfg.head_dim_k;
        ashape.n_rot = cfg.rope_dim;
        for (int i = 0; i < 4; ++i) ashape.rope_sections[i] = cfg.rope_sections[i];
        ashape.rope_theta = cfg.rope_theta;
        ashape.rms_eps = cfg.norm_eps;
        ashape.kq_scale = 1.0f / std::sqrt((float)cfg.head_dim_k);
        qshape.n_head = cfg.indexer_n_head;
        qshape.head_dim = cfg.indexer_head_dim;
        qshape.kpool = cfg.indexer_kpool;
        qshape.top_pools = cfg.indexer_top_k / std::max(1, cfg.indexer_kpool);
        qshape.n_rot = cfg.rope_dim;
        qshape.rope_theta = cfg.rope_theta;
        qshape.eps = cfg.norm_eps;
        rp.n_expert = cfg.n_expert;
        rp.n_used = cfg.n_expert_used;
        rp.w_scale = cfg.has_expert_weights_scale ? cfg.expert_weights_scale : 0.0f;
        xs.hidden = cfg.hidden;
        xs.ff = cfg.n_ff_exp;

        ck(cudaSetDevice(0), "cudaSetDevice");
        ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreate");

        ReaderConfig rc;
        rc.threads = opt.readers;
        reader = std::make_unique<Reader>(rc);
        shard_file.resize(ld.split_count());
        for (int i = 0; i < ld.split_count(); ++i) {
            shard_file[i] = reader->open_file(ld.shard_path(i));
            io_align = std::max(io_align, reader->dio_align(shard_file[i]));
            io_align = std::max(io_align, reader->dio_mem_align(shard_file[i]));
        }
        staging_bytes = kLoadChunk + 2 * io_align;
        staging = halloc<uint8_t>(staging_bytes);

        // ---- resident weights ----
        const int NL = cfg.n_layers;
        L.resize(NL);
        const int H = cfg.hidden, HD = cfg.hc_mult * cfg.hidden;
        const int nq = cfg.n_head * cfg.head_dim_k, nkv = cfg.n_head_kv * cfg.head_dim_k;
        for (int l = 0; l < NL; ++l) {
            LayerW& w = L[l];
            const LayerTensors& lt = inv.layers.at(l);
            const std::string p = "blk." + std::to_string(l) + ".";
            auto T = [&](const char* suf) { return lt.get(suf); };
            w.recr = cfg.is_recr.at(l) != 0;
            auto hc = [&](const char* side, HcMixWeights& hw) {
                const std::string sd = side;
                hw.norm = fload(p + "hc_" + sd + "_norm.weight");
                std::vector<DenseW> ws;
                bool q8 = false;
                if (T(("hc_" + sd + "_down_inject.weight").c_str())) {
                    ws.push_back(dload(p + "hc_" + sd + "_down_inject.weight"));
                    hw.down_inject = static_cast<const uint8_t*>(ws.back().w);
                } else {
                    // Q4X_HC_Q8 (approximate): BF16 down/up as Q8_0, the inject rows as stored (Strata).
                    const GGUFTensorInfo* dn = T(("hc_" + sd + "_down.weight").c_str());
                    const GGUFTensorInfo* upi = T(("hc_" + sd + "_up.weight").c_str());
                    q8 = opt.hc_q8 && dn && upi && dn->ggml_type == GGMLType::BF16 && upi->ggml_type == GGMLType::BF16;
                    ws.push_back(q8 ? dload_q8(p + "hc_" + sd + "_down.weight") : dload(p + "hc_" + sd + "_down.weight"));
                    hw.down = static_cast<const uint8_t*>(ws.back().w);
                    const DenseW ij = dload(p + "hc_" + sd + "_inject.weight");
                    hw.inject = static_cast<const uint8_t*>(ij.w);
                    if (!q8 && ij.type != ws[0].type) {   // srv: F32 inject rows beside Q8_0 down/up
                        hw.inject_own = true;
                        hw.inject_type = ij.type;
                    } else if (!q8) {
                        ws.push_back(ij);
                    }
                    else if (ij.type != GGMLType::BF16)
                        throw std::runtime_error("qwen4exp: " + p + "hc_" + sd + "_inject is not BF16 (Q4X_HC_Q8)");
                    hw.inject_bf16 = q8;
                }
                ws.push_back(q8 ? dload_q8(p + "hc_" + sd + "_up.weight") : dload(p + "hc_" + sd + "_up.weight"));
                hw.up = static_cast<const uint8_t*>(ws.back().w);
                hw.type = ws[0].type;
                for (const DenseW& d : ws)
                    if (d.type != hw.type) throw std::runtime_error("qwen4exp: " + p + "hc_" + sd + "_* mix weight types");
            };
            hc("attn", w.hc_attn);
            hc("ffn", w.hc_ffn);
            if (w.recr) {
                w.qkv = dload(p + "attn_qkv.weight");
                w.zgate = dload(p + "attn_gate.weight");
                w.beta = dload(p + "ssm_beta.weight");
                w.alpha = dload(p + "ssm_alpha.weight");
                w.ssm_out = dload(p + "ssm_out.weight");
                w.conv1d = fload(p + "ssm_conv1d.weight");
                w.dt_bias = fload(p + "ssm_dt.bias");
                w.ssm_a = fload(p + "ssm_a");
                w.ssm_norm = fload(p + "ssm_norm.weight");
            } else {
                w.wq = dload(p + "attn_q.weight");
                w.wk = dload(p + "attn_k.weight");
                w.wv = dload(p + "attn_v.weight");
                w.wo = dload(p + "attn_output.weight");
                w.q_norm = fload(p + "attn_q_norm.weight");
                w.k_norm = fload(p + "attn_k_norm.weight");
                w.idx_k = fload(p + "indexer.k_proj.weight");
                w.idx_q = fload(p + "indexer.q_proj.weight");
                w.idx_k_norm = fload(p + "indexer.k_norm.weight");
                w.idx_q_norm = fload(p + "indexer.q_norm.weight");
            }
            w.router = fload(p + "ffn_gate_inp.weight");
            w.router_bf16 = T("ffn_gate_inp.weight")->ggml_type == GGMLType::BF16;
            w.sh_gate_inp = fload(p + "ffn_gate_inp_shexp.weight");
            w.sh_gate_inp_bf16 = T("ffn_gate_inp_shexp.weight")->ggml_type == GGMLType::BF16;
            w.sh_gate = dload(p + "ffn_gate_shexp.weight");
            w.sh_up = dload(p + "ffn_up_shexp.weight");
            w.sh_down = dload(p + "ffn_down_shexp.weight");
            w.exps[0] = cti(p + "ffn_gate_exps.weight");
            w.exps[1] = cti(p + "ffn_up_exps.weight");
            w.exps[2] = cti(p + "ffn_down_exps.weight");
            w.gu_type = w.exps[0]->ggml_type;
            w.down_type = w.exps[2]->ggml_type;
            // gate/up type equality, the expert type set and the Q8_0-down rule are check_model's
            // (q4x_contract.cpp); the loop here only resolved the pointers.
            w.ple = cfg.is_ple(l);
            if (w.ple) {
                const DenseW pk = dload(p + "ple_key.weight");
                const DenseW pv = dload(p + "ple_value.weight");
                if (pk.type != pv.type) throw std::runtime_error("qwen4exp: " + p + "ple_key/ple_value types differ");
                w.plew.key = static_cast<const uint8_t*>(pk.w);
                w.plew.value = static_cast<const uint8_t*>(pv.w);
                w.plew.type = pk.type;
                w.plew.norm_key = fload(p + "ple_norm_key.weight");
                w.plew.norm_query = fload(p + "ple_norm_query.weight");
                w.plew.norm_conv = fload(p + "ple_norm_conv.weight");
                w.plew.conv1d = fload(p + "ple_conv1d.weight");
                w.plew.emb_scale = 1.0f;
            }
            if (opt.verbose && (l % 8 == 7 || l == NL - 1))
                fprintf(stderr, "qwen4exp: resident layers 0..%d uploaded (%.2f GB, %.1f s)\n", l,
                        resident_bytes / 1e9, secs_since(t0));
        }
        head_mix.norm = fload("output_hc_norm.weight");
        {
            const DenseW hdn = dload("output_hc_down.weight");
            const DenseW hup = dload("output_hc_up.weight");
            if (hdn.type != hup.type) throw std::runtime_error("qwen4exp: output_hc_* mix weight types");
            head_mix.down = static_cast<const uint8_t*>(hdn.w);
            head_mix.up = static_cast<const uint8_t*>(hup.w);
            head_mix.type = hdn.type;
        }
        w_out = dload("output.weight");
        tok_embd_host = static_cast<const uint8_t*>(ld.tensor_data(inv.token_embd->name));
        if (!tok_embd_host) throw std::runtime_error("qwen4exp: token_embd not mapped");
        tok_type = inv.token_embd->ggml_type;
        tok_row_bytes = dense_row_bytes(tok_type, H);
        if (tok_row_bytes == 0 || tok_row_bytes * (size_t)cfg.vocab_size != inv.token_embd->nbytes)
            throw std::runtime_error("qwen4exp: token_embd size does not match its type");
        ck(cudaDeviceSynchronize(), "upload sync");
        st.load_seconds = secs_since(t0);
        st.resident_bytes = resident_bytes;
        if (opt.verbose)
            fprintf(stderr, "qwen4exp: resident weights %.3f GB in %.1f s\n", resident_bytes / 1e9, st.load_seconds);

        // ---- states ----
        const GdnDims gd = gdn_dims_from(cfg);
        gdn_conv.assign(NL, nullptr);
        gdn_state.assign(NL, nullptr);
        kv.assign(NL, AttnKvCache{});
        qsa.assign(NL, QsaLayerState{});
        for (int l = 0; l < NL; ++l) {
            if (L[l].recr) {
                gdn_conv[l] = dalloc<float>(gdn_conv_state_floats(gd));
                gdn_state[l] = dalloc<float>(gdn_state_floats(gd));
            } else {
                const size_t n = (size_t)cfg.n_head_kv * opt.ctx * cfg.head_dim_k;
                kv[l].k = dalloc<__half>(n);
                kv[l].v = dalloc<__half>(n);
                kv[l].capacity = opt.ctx;
                qsa_state_alloc(qsa[l], qshape, opt.ctx);
                dev_bytes += (size_t)qsa[l].max_pools * qshape.head_dim * sizeof(float) +
                             (size_t)qshape.kpool * qshape.head_dim * sizeof(float);
            }
        }
        ple_conv = dalloc<float>(ple_conv_state_floats(pd));

        // ---- scratch ----
        X = dalloc<float>((size_t)HD);
        emb = dalloc<float>(H);
        m = dalloc<float>(H);
        m2 = dalloc<float>(H);
        inj = dalloc<float>(cfg.hc_mult);
        inj2 = dalloc<float>(cfg.hc_mult);
        hcs_base = dalloc<float>(hc_mix_scratch_floats(hd, 1));
        hcs = hc_mix_scratch_from(hcs_base, hd, 1);
        qkv = dalloc<float>(cfg.gdn_conv_dim);
        z = dalloc<float>(cfg.gdn_value_dim);
        beta = dalloc<float>(cfg.ssm_dt_rank);
        alpha = dalloc<float>(cfg.ssm_dt_rank);
        conv_out = dalloc<float>(cfg.gdn_conv_dim);
        silu_out = dalloc<float>(cfg.gdn_conv_dim);
        gdn_out = dalloc<float>(cfg.gdn_value_dim);
        o_raw = dalloc<float>(cfg.gdn_value_dim);
        beta_out = dalloc<float>(cfg.ssm_dt_rank);
        g_out = dalloc<float>(cfg.ssm_dt_rank);
        y = dalloc<float>(H);
        qf = dalloc<float>(2 * nq);
        kr = dalloc<float>(nkv);
        vr = dalloc<float>(nkv);
        q_out = dalloc<float>(nq);
        gate_out = dalloc<float>(nq);
        k_out = dalloc<float>(nkv);
        attn_o = dalloc<float>(nq);
        attn_pre = dalloc<float>(nq);
        kidx = dalloc<float>(cfg.indexer_head_dim);
        qidx = dalloc<float>((size_t)cfg.indexer_n_head * cfg.indexer_head_dim);
        score_cap = ((int64_t)opt.ctx + 255) / 256 * 256 / std::max(1, qshape.kpool) + 1;
        scores = dalloc<float>((size_t)score_cap);
        cells = dalloc<int32_t>((size_t)qsa_max_sel(qshape));
        n_sel = dalloc<int32_t>(1);
        pos4 = dalloc<int32_t>(4);
        rlog = dalloc<float>(cfg.n_expert);
        probs = dalloc<float>(cfg.n_expert);
        eids = dalloc<int32_t>(n_used);
        ew = dalloc<float>(n_used);
        eg = dalloc<float>((size_t)n_used * xs.ff);
        eu = dalloc<float>((size_t)n_used * xs.ff);
        eh = dalloc<float>((size_t)n_used * xs.ff);
        yd = dalloc<float>((size_t)n_used * H);
        moe = dalloc<float>(H);
        sg = dalloc<float>(cfg.n_ff_shexp);
        su = dalloc<float>(cfg.n_ff_shexp);
        sh_h = dalloc<float>(cfg.n_ff_shexp);
        sh = dalloc<float>(H);
        gl = dalloc<float>(1);
        ffn_out = dalloc<float>(H);
        shg = dalloc<float>(H);
        zeros = dalloc<float>(H);
        tab = dalloc<const uint8_t*>((size_t)NL * 3 * n_used);
        const size_t aq_n = std::max<size_t>({(size_t)2 * nq, (size_t)n_used * xs.ff, (size_t)HD, (size_t)cfg.gdn_value_dim});
        aq = dalloc<int8_t>(aq_n);
        ad = dalloc<float>(aq_n / 32 + 1);
        aqx = dalloc<int8_t>(H);
        adx = dalloc<float>(H / 32 + 1);
        actx.mode = act;
        actx.qs = aq;
        actx.d = ad;
        actx.xq = dalloc<uint8_t>(dense_xq_bytes(aq_n), false);
        actx.xf = dalloc<float>(aq_n, false);
        xqx = dalloc<uint8_t>(dense_xq_bytes(H), false);
        xfx = dalloc<float>(H, false);
        xqh = dalloc<uint8_t>(dense_xq_bytes((size_t)n_used * xs.ff), false);
        xfh = dalloc<float>((size_t)n_used * xs.ff, false);
        if (tok_type != GGMLType::Q8_0) {
            h_tokrow = halloc<uint8_t>(tok_row_bytes);
            tokrow_d = dalloc<uint8_t>(tok_row_bytes, false);
        }
        m_bf16 = dalloc<float>(H);
        result_norm = dalloc<float>(H);
        logits_d = dalloc<float>(cfg.vocab_size);
        amax_scratch = dalloc<float>(argmax_scratch_floats(cfg.vocab_size));
        amax_idx = dalloc<int32_t>(1);
        rows_d = dalloc<uint8_t>((size_t)pd.n_heads * pd.row_bytes());
        ple_scr_base = dalloc<float>(ple_scratch_floats(pd, 1));
        ples = ple_scratch_from(ple_scr_base, pd, 1);

        h_ids = halloc<int32_t>(n_used);
        h_w = halloc<float>(n_used);
        h_tab = halloc<const uint8_t*>((size_t)NL * 3 * n_used);
        h_rows = halloc<uint8_t>((size_t)pd.n_heads * pd.row_bytes() + 64);
        h_emb = halloc<float>(H);
        h_pos4 = halloc<int32_t>(4);
        h_small = halloc<int32_t>(4);
        h_probs.resize(cfg.n_expert);
        {
            int32_t* dev = nullptr;
            mail_h = halloc_mapped<int32_t>(kMaxExpertUsed, &dev);
            mail.host = dev;
            mail.counter = dalloc<int32_t>(1);
        }
        if (opt.route_prior > 0.0f) {   // Q4X_ROUTE_PRIOR: VRAM residency per (layer, expert), step start
            prior_res_h = halloc<uint8_t>((size_t)NL * cfg.n_expert);
            prior_res_d = dalloc<uint8_t>((size_t)NL * cfg.n_expert);
        }
        prefetch_on = prefetch_enabled(opt.plan) && NL > 1;
        if (prefetch_on) {
            rp_pred = rp;
            rp_pred.input_is_probs = true;   // ranking only: the scores order the experts as p does
            rlog_p = dalloc<float>(cfg.n_expert);
            eids_p = dalloc<int32_t>(n_used);
            ew_p = dalloc<float>(n_used);
            int32_t* dev = nullptr;
            pmail_h = halloc_mapped<int32_t>(kMaxExpertUsed, &dev);
            pmail.host = dev;
            pmail.counter = dalloc<int32_t>(1);
            pf.init(pmail_h, n_used, cfg.n_expert, env_int("Q4X_PREFETCH_K", n_used, 1, n_used));
            pf_cap = env_int("Q4X_PREFETCH_INFLIGHT", kPrefetchInflightDefault, 0, 64);
        }

        // ---- MTP head (Q7c): loaded only when the plan keeps MTP ----
        if (!opt.mtp_head.empty() && opt.plan.mtp_depth > 0) {
            mtp_ld = std::make_unique<GGUFLoader>();
            if (!mtp_ld->load(opt.mtp_head)) throw std::runtime_error("qwen4exp: cannot read the MTP head " + opt.mtp_head);
            mtp = std::make_unique<MtpBlock>(*mtp_ld, cfg, opt.ctx);
            dev_bytes += mtp->device_bytes();
            menv.s = s;
            menv.act = &actx;
            menv.hd = hd;
            menv.hcs = hcs;
            menv.ashape = ashape;
            menv.rp = rp;
            menv.w_out = w_out;
            menv.vocab = cfg.vocab_size;
            mtp_rows = dalloc<float>((size_t)Engine::kMaxWindow * HD, false);
            h_memb = halloc<float>((size_t)kMtpEmbSlots * H);
            memb_d = dalloc<float>((size_t)kMtpEmbSlots * H, false);
            if (tok_type != GGMLType::Q8_0) {
                h_mrow = halloc<uint8_t>((size_t)kMtpEmbSlots * tok_row_bytes);
                mrow_d = dalloc<uint8_t>((size_t)kMtpEmbSlots * tok_row_bytes, false);
            }
            h_mout = halloc<int32_t>(2);
            // The verify windows' buffers, before the VRAM tier is cut (kPostTierBytes excludes them).
            window_alloc();
            if (opt.verify_batch) window_batch_alloc();
            if (opt.verbose)
                fprintf(stderr, "qwen4exp: MTP head %s: %.3f GB in VRAM, depth %d, min-p %.2f\n", opt.mtp_head.c_str(),
                        mtp->device_bytes() / 1e9, opt.plan.mtp_depth, (double)opt.mtp_min_p);
        } else if (!opt.mtp_head.empty() && opt.verbose) {
            fprintf(stderr, "qwen4exp: MTP head given, MTP off by the plan (Q4X_MTP_DEPTH forces it)\n");
        }

        // ---- PLE store and hash ----
        {
            const GGUFTensorInfo* pt = need(inv.ple_table, "per_layer_token_embd");
            if (pt->ggml_type != pd.row_type || pd.row_bytes() != inv.ple_row_bytes)
                throw std::runtime_error("qwen4exp: PLE table type/row size mismatch");
            PleStoreConfig pc;
            pc.file = shard_file.at(pt->shard);
            pc.table_offset = abs_offset(pt);
            pc.n_rows = (uint64_t)inv.ple_rows;
            pc.row_bytes = inv.ple_row_bytes;
            ple_store = std::make_unique<PleRowStore>(*reader, pc);
            PleHashParams hp;
            std::string err;
            if (!ple_hash_params_from_config(cfg, hp, err)) throw std::runtime_error("qwen4exp: PLE hash: " + err);
            if (hp.n_heads() != pd.n_heads) throw std::runtime_error("qwen4exp: PLE head count mismatch");
            if (cfg.ple_rows_needed > ple_store->readable_rows())
                throw std::runtime_error("qwen4exp: PLE hash range exceeds the readable table rows");
            hasher = std::make_unique<PleHasher>(hp);
            hasher->reset();
        }

        pfill = prefill_alloc(*this);   // before the expert tier, which is sized with it in place

        // ---- expert streamer ----
        {
            ExpertStoreConfig sc;
            sc.n_layers = NL;
            sc.n_experts = cfg.n_expert;
            sc.layers.resize(NL);
            // Slot bytes per layer (the ISTA file has three expert sizes).
            std::vector<size_t> dev_slot(NL, 0);
            size_t dev_sum = 0;
            for (int l = 0; l < NL; ++l) {
                for (int pidx = 0; pidx < 3; ++pidx) {
                    const GGUFTensorInfo* ti = L[l].exps[pidx];
                    ExpertTensorPart part;
                    part.file = shard_file.at(ti->shard);
                    part.base = abs_offset(ti);
                    part.stride = ti->nbytes / (size_t)cfg.n_expert;
                    part.len = part.stride;
                    sc.layers[l].push_back(part);
                    dev_slot[l] += round_up(part.len, 256);
                }
                dev_sum += dev_slot[l];
                expert_bytes.push_back((double)L[l].exps[0]->nbytes / cfg.n_expert +
                                       (double)L[l].exps[1]->nbytes / cfg.n_expert +
                                       (double)L[l].exps[2]->nbytes / cfg.n_expert);
            }
            // The plan's slots (task Q4). The VRAM tier is capped again by the device memory left now
            // (after the dense upload and the states; sysfs-aware like the probe): free - reserve and
            // Q4X_DEVICE_MAX_GB - used - what the engine takes after the tier (kPostTierBytes). The
            // engine's own share of `used` (fdinfo) is recorded: the cap left to the engine is
            // Q4X_DEVICE_MAX_GB minus the other processes' use now.
            own_vram.init(opt.hw.gpu_pci);
            platform::HwProbe now;
            now.gpu_pci = opt.hw.gpu_pci;
            platform::read_dynamic(&now);
            const size_t own_before = own_vram.read();
            const double used_now = now.vram_total > now.vram_free ? (double)(now.vram_total - now.vram_free) : 0.0;
            st.others_at_tier = own_vram.fds.empty() ? 0 : (size_t)std::max(0.0, used_now - (double)own_before);
            const double vram_cap = std::min((double)now.vram_free - opt.device_reserve_gb * 1e9,
                                             opt.device_max_gb * 1e9 - used_now - kPostTierBytes);
            const moe::Plan& pl = opt.plan;
            // Budget in slots: the same count for every layer, then the bytes left over go one
            // slot per layer in layer order (the store sums the counts per slot class). With equal
            // layers this is total / NL slots each plus one for the first total % NL layers.
            auto spread = [&](double budget, const std::vector<size_t>& slot, size_t sum) {
                std::vector<size_t> n(NL, 0);
                if (budget <= 0) return n;
                const size_t base = (size_t)(budget / (double)sum);
                double left = budget - (double)base * (double)sum;
                for (int l = 0; l < NL; ++l) n[l] = base;
                for (int l = 0; l < NL && left >= (double)slot[l]; ++l) {
                    n[l]++;
                    left -= (double)slot[l];
                }
                return n;
            };
            sc.vram_slots.assign(NL, 0);
            sc.ram_slots.assign(NL, 0);
            double vram_bytes = 0;
            for (int l = 0; l < NL; ++l) {
                sc.vram_slots[l] = (size_t)pl.vram_slots[l];
                sc.ram_slots[l] = (size_t)pl.ram_slots[l];
                vram_bytes += (double)sc.vram_slots[l] * (double)dev_slot[l];
            }
            if (vram_bytes > vram_cap) {
                sc.vram_slots = spread(vram_cap, dev_slot, dev_sum);
                fprintf(stderr, "qwen4exp: VRAM tier cut from the plan's %.2f GB to %.2f GB (device memory left now)\n",
                        vram_bytes / 1e9, std::max(0.0, vram_cap) / 1e9);
            }
            // begin_layer reserves a slot of the layer's class for every routed expert: a class
            // with fewer (all experts in VRAM, R0; or none, R3) gets n_expert_used on its first layer.
            std::map<size_t, std::pair<size_t, size_t>> cls;   // slot bytes -> (vram, ram) slots
            std::map<size_t, int> first;                       // slot bytes -> first layer
            for (int l = 0; l < NL; ++l) {
                first.emplace(dev_slot[l], l);
                cls[dev_slot[l]].first += sc.vram_slots[l];
                cls[dev_slot[l]].second += sc.ram_slots[l];
            }
            for (auto& kv : cls) {
                const int l0 = first.at(kv.first);
                for (size_t* n : {&kv.second.first, &kv.second.second}) {
                    if (*n >= (size_t)n_used) continue;
                    std::vector<size_t>& v = n == &kv.second.first ? sc.vram_slots : sc.ram_slots;
                    v[l0] += (size_t)n_used - *n;
                    *n = (size_t)n_used;
                }
            }
            size_t vram_total = 0, ram_total = 0;
            for (const auto& kv : cls) {
                vram_total += kv.second.first;
                ram_total += kv.second.second;
                if (kv.second.first < (size_t)n_used || kv.second.second < (size_t)n_used)
                    throw std::runtime_error("qwen4exp: expert tiers too small (vram " + std::to_string(kv.second.first) +
                                             " slots, ram " + std::to_string(kv.second.second) + " slots of " +
                                             std::to_string(kv.first) + " B; need >= n_expert_used)");
            }
            sc.vram_protected_percent = opt.vram_protected_percent;
            sc.ram_protected_percent = opt.ram_protected_percent;
            sc.io_align = std::max<size_t>(4096, io_align);
            sc.read_chunk = opt.read_chunk_kb > 0 ? round_up((size_t)opt.read_chunk_kb * 1024, sc.io_align) : 0;
            sc.chunk_min = opt.read_chunk_kb == 0 ? round_up(kAdaptiveChunkMin, sc.io_align) : 0;   // Q10 adaptive
            sc.part_h2d = opt.part_h2d;
            sc.merge_max = round_up((size_t)opt.read_merge_kb * 1024, sc.io_align);   // Q4X_READ_MERGE_KB
            sc.ram_rank_window = (size_t)opt.ram_rank_window;                         // Q4X_RAM_RANK_WINDOW
            sc.vram_rank_window = (size_t)opt.vram_rank_window;                       // Q4X_VRAM_RANK_WINDOW
            sc.swaps.every = opt.swap_every;
            sc.swaps.max = opt.swap_max;
            const size_t engine_before = dev_bytes;
            streamer = std::make_unique<ExpertStore>(sc, *reader);
            dev_bytes += streamer->vram_bytes();
            pinned_bytes += streamer->pinned_bytes();
            st.engine_own_at_tier = own_vram.read();
            st.vram_tier_slots = vram_total;
            st.ram_tier_slots = ram_total;
            // Q4X_ROUTE_TAIL_SKIP is off when the VRAM tier holds 90 % or more of the experts (Strata).
            tail_skip = opt.route_tail_skip;
            if (tail_skip > 0 && (double)vram_total >= 0.9 * NL * cfg.n_expert) {
                tail_skip = 0;
                fprintf(stderr, "qwen4exp: Q4X_ROUTE_TAIL_SKIP=%d not applied: the VRAM tier holds %zu of %d experts\n",
                        opt.route_tail_skip, vram_total, NL * cfg.n_expert);
            }
            if (opt.verbose) {
                const moe::MoeFootprint fp = engine_footprint(cfg, inv, opt.ctx, opt.hc_q8);
                fprintf(stderr,
                        "qwen4exp: expert tiers (%s): VRAM %zu slots = %.2f GB (SLRU protected %d%%), pinned RAM %zu "
                        "slots = %.2f GiB (profile part %d%%, admission protected %d%%); device used before tier %.2f GB "
                        "(this process %.2f, others %.2f; after the tier this process %.2f); "
                        "engine allocated %.2f GB before the tier (planned dense + KV/state/scratch %.2f GB); "
                        "%d readers, read chunk %zu KiB (0 = whole matrix), adaptive chunks >= %zu KiB (0 = off), "
                        "merged reads <= %zu KiB (0 = off), next-layer prefetch %s (decode reads in flight <= %d, 0 = no cap)\n",
                        moe::regime_name(pl.regime), vram_total, streamer->vram_bytes() / 1e9,
                        sc.vram_protected_percent, ram_total, streamer->pinned_bytes() / 1073741824.0,
                        pl.ram_profile_pct, sc.ram_protected_percent, used_now / 1e9, own_before / 1e9,
                        st.others_at_tier / 1e9, st.engine_own_at_tier / 1e9, engine_before / 1e9,
                        (fp.dense_gpu + fp.kv_state_scratch) / 1e9, reader->threads(), sc.read_chunk / 1024,
                        sc.chunk_min / 1024, sc.merge_max / 1024, prefetch_on ? "on" : "off", pf_cap);
            }
            // Q4X_PROFILE: the profile part and the seeded admission part, read before the first token.
            if (!opt.profile.empty()) {
                const auto tp = Clock::now();
                moe::RankedExperts ranked;
                int64_t slots = 0;
                std::string err;
                if (!moe::read_expert_profile(opt.profile, NL, cfg.n_expert, ranked, slots, err))
                    throw std::runtime_error("qwen4exp: Q4X_PROFILE " + opt.profile + ": " + err);
                streamer->load_profile(ranked, pl.ram_profile_pct);
                profile_prior = ranked;   // the learned profile's tie-break (write_learned_profile)
                const StoreStats ps = streamer->stats();
                if (opt.verbose)
                    fprintf(stderr,
                            "qwen4exp: expert profile %s: %zu ranked pairs, %llu profile slots loaded, %llu admission "
                            "slots seeded (%.1f s)\n",
                            opt.profile.c_str(), ranked.size(), (unsigned long long)ps.profile_loaded,
                            (unsigned long long)ps.admission_seeded, secs_since(tp));
            }
        }
        init_lanes();
        // the staging buffer is only needed for the upload
        for (auto it = host_allocs.begin(); it != host_allocs.end(); ++it) {
            if (*it == staging) {
                (void)cudaFreeHost(staging);
                host_allocs.erase(it);
                break;
            }
        }
        st.pinned_bytes = pinned_bytes;   // peak includes the staging buffer
        pinned_bytes -= staging_bytes;
        staging = nullptr;

        dumper.on = !opt.dump_dir.empty();
        dumper.dir = opt.dump_dir;
        if (!opt.dump_filter.empty()) {
            try {
                dumper.filter.emplace(opt.dump_filter);
            } catch (const std::regex_error& e) {
                throw std::runtime_error("qwen4exp: bad Q4X_DUMP_FILTER regex: " + std::string(e.what()));
            }
        }
        forcer.on = dumper.on && !opt.force_dir.empty();
        forcer.dir = opt.force_dir;
        if (!opt.force_dir.empty() && !dumper.on)
            fprintf(stderr, "qwen4exp: Q4X_FORCE needs Q4X_DUMP; ignored\n");
        if (forcer.on && opt.dump_gen)
            throw std::runtime_error("qwen4exp: Q4X_FORCE covers the prompt pass only; unset Q4X_DUMP_GEN");
        if (!opt.trace_path.empty()) {
            trace = fopen(opt.trace_path.c_str(), "w");
            if (!trace) throw std::runtime_error("qwen4exp: cannot open Q4X_TRACE file " + opt.trace_path);
            fprintf(trace, "# qwen4exp routing trace, tab-separated: pos layer ids(top-k order) weights "
                           "sources(V=vram R=ram N=nvme)\n");
        }
        if (!opt.step_log.empty()) {
            step_log = fopen(opt.step_log.c_str(), "w");
            if (!step_log) throw std::runtime_error("qwen4exp: cannot open Q4X_STEP_LOG file " + opt.step_log);
            fprintf(step_log, "# pos\tstep_s\trouter_sync_s\texpert_wait_s\tvram_hits\tram_hits\tnvme_misses\t"
                              "read_bytes\th2d_bytes\thit_groups\tmiss_groups\tssd_wait_s\tcpu_lane_s\thost_gap_s\t"
                              "cpu_experts\tgpu_misses\tlane_vram\tlane_ram_cpu\tlane_ram_pcie\tlane_ssd_cpu\t"
                              "lane_ssd_gpu\tdense_issue_s\tgraphs\tswap_s\tswaps\tswap_reads\n");
        }
        n_seg = 2 * cfg.n_layers + 1;
        gexec.assign((size_t)kGraphMaxT * n_seg, nullptr);
        gseen.assign((size_t)kGraphMaxT * n_seg, 0);
        st.engine_vram_bytes = dev_bytes;
        st_base = streamer->stats();
        rd_base = reader->stats();
        poll_device();
    }

    // Miss lanes (DESIGN-v2b 4.2-4.4). The plan (Q4X_MISS_SPLIT / Q4X_MISS_SHARE, moe/miss_split.h)
    // gives each expert type pair the PCIe share of its misses; gpu = 1 everywhere (no pool, the
    // Phase 2 behaviour). The hybrid fixed/auto share comes from the hardware probe cache (measured
    // and saved when absent): link = H2D, R = the CPU lane's rate for the pair. No pool in the plan
    // (all experts in VRAM, or every share 1): every miss goes over PCIe.
    void init_lanes() {
        const int NL = cfg.n_layers;
        const moe::Plan& pl = opt.plan;
        split = pl.split;
        share.assign(NL, 1.0);
        ctypes.assign(NL, moe::ExpertTypes{});
        xk.assign(NL, moe::ExpertKernels{});
        for (int l = 0; l < NL; ++l) {
            if (L[l].gu_type == GGMLType::Q8_0 || act.enabled) continue;
            xk[l] = moe::expert_kernels(L[l].gu_type, L[l].down_type, false, moe::ExpertAct::Q8_1);
            if (!xk[l].ok())
                throw std::runtime_error("qwen4exp: blk." + std::to_string(l) + " expert types " +
                                         std::to_string((int)L[l].gu_type) + "/" + std::to_string((int)L[l].down_type) +
                                         " have no GPU expert kernels");
        }
        grp_h = halloc<moe::ExpertGroup>((size_t)NL * n_used);
        grp_d = dalloc<moe::ExpertGroup>((size_t)NL * n_used);
        bool cpu_lane = false;
        for (int p = 0; p < platform::kExpertPairs; ++p) cpu_lane = cpu_lane || (pl.pair_present[p] && pl.share[p] < 1.0);
        if (split.mode == moe::SplitMode::Gpu || pl.regime == moe::Regime::AllVram || !cpu_lane) return;

        const platform::HwProbe& hw = opt.hw;
        double eb_sum = 0;
        for (int l = 0; l < NL; ++l) {
            const int pair = cpu_expert_pair(L[l].gu_type, L[l].down_type);   // >= 0: plan_engine checked
            ctypes[l].gate_up = static_cast<quant::QType>((uint32_t)L[l].gu_type);
            ctypes[l].down = static_cast<quant::QType>((uint32_t)L[l].down_type);
            share[l] = pl.share[pair];
            eb_sum += expert_bytes[l];
        }
        refiner = moe::make_refiner(split, hw.h2d, eb_sum / NL);
        pool = std::make_unique<CpuPool>(moe::cpu_expert_pool_options(pl.pool_workers, false));
        cpux = std::make_unique<moe::CpuExperts>(*pool, cfg.hidden, xs.ff);
        h_x = halloc<float>(cfg.hidden);
        h_y = halloc<float>((size_t)n_used * cfg.hidden);
        if (opt.verbose) {
            std::string sh;
            for (int p = 0; p < platform::kExpertPairs; ++p) {
                for (int l = 0; l < NL; ++l) {
                    if (cpu_expert_pair(L[l].gu_type, L[l].down_type) != p) continue;
                    char b[96];
                    snprintf(b, sizeof b, " %s %.2f (R %.1f GB/s)", platform::expert_pair_name(p), share[l],
                             hw.cpu_rate[p]);
                    sh += b;
                    break;
                }
            }
            fprintf(stderr, "qwen4exp: miss split %s, PCIe share per pair:%s; link %.2f GB/s; CPU pool %d workers + caller\n",
                    moe::split_name(split), sh.c_str(), hw.h2d, pool->workers());
        }
    }

    // Device use by every process: the runtime's view, or sysfs's when larger (amdgpu: the runtime
    // does not count the desktop).
    void poll_device() {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess)
            st.device_used_peak = std::max(st.device_used_peak, total_b - free_b);
        if (!own_vram.fds.empty()) st.engine_own_peak = std::max(st.engine_own_peak, own_vram.read());
        if (opt.hw.gpu_pci.empty()) return;
        if (FILE* f = fopen(("/sys/bus/pci/devices/" + opt.hw.gpu_pci + "/mem_info_vram_used").c_str(), "r")) {
            unsigned long long v = 0;
            if (fscanf(f, "%llu", &v) == 1) st.device_used_peak = std::max(st.device_used_peak, (size_t)v);
            fclose(f);
        }
    }

    // ---- GEMV helpers ---------------------------------------------------------------------
    // Dense GEMV by weight type (q4x_dense.h). For Q8_0 it issues the calls this helper made
    // before (K2 on aq/ad in Q4X_ACT_Q8, else the ds41 projection), so Q8_0 bits are unchanged.
    void gemv(const DenseW& W, const float* x, float* out, int rows, int cols) {
        launch_dense_gemv(W, x, out, rows, cols, &actx, s);
    }
    // GEMVs of one x (cols floats). The activation form is prepared once per run of matrices whose
    // forms are equal (dense_prepare_shared), so each reads the bits its own gemv() would prepare,
    // with one quantize launch instead of one per matrix. `ready` (optional): x is already prepared
    // for that type in rq / rf.
    struct GemvTo {
        const DenseW& W;
        float* y;
        int rows;
    };
    void gemv_same_x(const float* x, int cols, std::initializer_list<GemvTo> outs, const GGMLType* ready = nullptr,
                     void* rq = nullptr, float* rf = nullptr) {
        bool have = ready != nullptr;
        GGMLType cur = have ? *ready : GGMLType::Q8_0;
        void* xq = have ? rq : actx.xq;
        float* xf = have ? rf : actx.xf;
        for (auto it = outs.begin(); it != outs.end(); ++it) {
            const GemvTo& o = *it;
            // Two BF16 outputs in a row in default arithmetic (BF16 needs no prepare there): one pair
            // launch, each row the same chain as alone (GDN beta + alpha: one launch fewer).
            if (!act.enabled && o.W.type == GGMLType::BF16 && it + 1 != outs.end() && it[1].W.type == GGMLType::BF16) {
                launch_dense_gemv2(o.W, o.y, o.rows, it[1].W, it[1].y, it[1].rows, x, cols, &actx, s);
                cur = GGMLType::BF16;
                have = true;
                ++it;
                continue;
            }
            if (!have || !dense_prepare_shared(cur, o.W.type, &actx)) {
                xq = actx.xq;
                xf = actx.xf;
                launch_dense_prepare(o.W.type, x, cols, &actx, xq, xf, s);
                cur = o.W.type;
                have = true;
            }
            launch_dense_gemv_prepared(o.W, x, xq, xf, o.y, o.rows, cols, &actx, s);
        }
    }

    // ---- dense-segment graphs (Q3b, DESIGN-v2b 4.2) -----------------------------------------
    // A dense segment is the run of launches between two MoE sections (and before the first, after
    // the last). It holds only launches whose arguments are the same at every step of a window size
    // T: device pointers, shapes and the model's fixed modes. What takes the position or the routing
    // as a host value (KV append, QSA keys, query and selection, attention, the MoE section) and
    // every host copy stays outside, so a replay issues the same kernels with the same arguments as
    // the uncaptured path, in the same stream order: the same bits. The first run of a segment is
    // uncaptured (launchers' one-time setup runs outside a capture), the second is captured and
    // launched, later ones replay. Dumping steps run uncaptured.
    //   if (seg_begin(id, T)) { ...launches... }  seg_end();
    // seg_begin returns false when it launched the segment's graph instead.
    bool seg_begin(int id, int T) {
        seg_t0 = Clock::now();
        // Window rows run uncaptured: their GDN launches differ from a decode step's (Q7b).
        if (!opt.graphs || dumping || win.t >= 0 || T < 1 || T > kGraphMaxT) return true;
        const size_t i = (size_t)(T - 1) * n_seg + id;
        if (gexec[i]) {
            ck(cudaGraphLaunch(gexec[i], s), "cudaGraphLaunch");
            ++graph_launches;
            return false;
        }
        if (!gseen[i]) {
            gseen[i] = 1;
            return true;
        }
        ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed), "cudaStreamBeginCapture");
        capture_i = i;
        return true;
    }
    void seg_end() {
        if (capture_i != kNoCapture) {
            const size_t i = capture_i;
            capture_i = kNoCapture;
            cudaGraph_t g = nullptr;
            ck(cudaStreamEndCapture(s, &g), "cudaStreamEndCapture");
            const cudaError_t e = cudaGraphInstantiateWithFlags(&gexec[i], g, 0);
            (void)cudaGraphDestroy(g);
            ck(e, "cudaGraphInstantiate");
            ck(cudaGraphLaunch(gexec[i], s), "cudaGraphLaunch");
            ++graph_launches;
        }
        dense_issue_s += secs_since(seg_t0);
    }

    // ---- dump helpers -----------------------------------------------------------------------
    bool dumping = false;
    void D(const char* name, int layer, int occ, std::array<int64_t, 4> ne, int tok_dim, const float* dev) {
        if (dumping) dumper.put(name, layer, occ, ne, tok_dim, dev, s);
    }
    // Q4X_FORCE: floats [off, off + len) of the oracle's row (row_n floats) of a tensor -> dev.
    void F(const char* name, int layer, int occ, size_t row_n, float* dev, size_t off = 0, size_t len = 0) {
        if (dumping && forcer.on)
            forcer.row(Dumper::make_key(name, layer, occ), n_past, row_n, off, len ? len : row_n - off, dev, s);
    }
    // Dump ours, then force the oracle's value into the same buffer.
    void DF(const char* name, int layer, int occ, std::array<int64_t, 4> ne, int tok_dim, float* dev) {
        D(name, layer, occ, ne, tok_dim, dev);
        F(name, layer, occ, (size_t)(ne[0] * ne[1] * ne[2] * ne[3]), dev);
    }

    // ---- blocks -----------------------------------------------------------------------------
    void gdn_layer(int l) {
        const LayerW& w = L[l];
        const int H = cfg.hidden;
        // Verify window row t (Q7b): the projections land in the window's row t of this layer, and
        // conv + delta run over rows 0..t from the persistent state without writing it.
        const int wt = win.t;
        float* qkv_ = wt >= 0 ? win.qkv[l] + (size_t)wt * cfg.gdn_conv_dim : qkv;
        float* z_ = wt >= 0 ? win.z[l] + (size_t)wt * cfg.gdn_value_dim : z;
        float* beta_ = wt >= 0 ? win.beta[l] + (size_t)wt * cfg.ssm_dt_rank : beta;
        float* alpha_ = wt >= 0 ? win.alpha[l] + (size_t)wt * cfg.ssm_dt_rank : alpha;
        gemv_same_x(m, H, {{w.qkv, qkv_, cfg.gdn_conv_dim}, {w.zgate, z_, cfg.gdn_value_dim},
                           {w.beta, beta_, cfg.ssm_dt_rank}, {w.alpha, alpha_, cfg.ssm_dt_rank}});
        const GdnDims gd = gdn_dims_from(cfg);
        if (wt >= 0) {
            GdnConvArgs ca;
            ca.dims = gd;
            ca.qkv = win.qkv[l];
            ca.qkv_stride = cfg.gdn_conv_dim;
            ca.conv_w = w.conv1d;
            ca.conv_state = gdn_conv[l];
            ca.out = win.conv;
            ca.T = wt + 1;
            ca.eps = cfg.norm_eps;
            ca.write_state = false;
            ck(launch_gdn_conv(ca, s), "launch_gdn_conv (window)");
            GdnDeltaArgs da;
            da.dims = gd;
            da.ba_stride = cfg.ssm_dt_rank;
            da.z_stride = cfg.gdn_value_dim;
            da.qkv_conv = win.conv;
            da.beta_raw = win.beta[l];
            da.alpha_raw = win.alpha[l];
            da.dt_bias = w.dt_bias;
            da.ssm_a = w.ssm_a;
            da.z = win.z[l];
            da.norm_w = w.ssm_norm;
            da.state = gdn_state[l];
            da.out = win.out;
            da.T = wt + 1;
            da.eps = cfg.norm_eps;
            da.write_state = false;
            ck(launch_gdn_delta(da, s), "launch_gdn_delta (window)");
            gemv(w.ssm_out, win.out + (size_t)wt * cfg.gdn_value_dim, y, H, cfg.gdn_value_dim);
            return;
        }
        // Dumps follow each stage so that Q4X_FORCE can hand the next stage the oracle's input.
        if (dumping) {
            DF("linear_attn_qkv_mixed", l, 0, {cfg.gdn_conv_dim, 1, 1, 1}, 1, qkv);
            DF("z", l, 0, {cfg.gdn_value_dim, 1, 1, 1}, 1, z);
            DF("beta", l, 0, {1, cfg.ssm_dt_rank, 1, 1}, 2, beta);     // raw ssm_beta / ssm_alpha outputs
            DF("alpha", l, 0, {cfg.ssm_dt_rank, 1, 1, 1}, 1, alpha);    // the oracle's shapes differ
        }
        GdnConvArgs ca;
        ca.dims = gd;
        ca.qkv = qkv;
        ca.qkv_stride = cfg.gdn_conv_dim;
        ca.conv_w = w.conv1d;
        ca.conv_state = gdn_conv[l];
        ca.out = conv_out;
        ca.silu_out = dumping ? silu_out : nullptr;
        ca.T = 1;
        ca.eps = cfg.norm_eps;
        ck(launch_gdn_conv(ca, s), "launch_gdn_conv");
        if (dumping) {
            D("conv_output_silu", l, 0, {cfg.gdn_conv_dim, 1, 1, 1}, 1, silu_out);
            D("q_conv_predelta", l, 0, {cfg.ssm_d_state, cfg.ssm_n_group, 1, 1}, 2, conv_out);
            D("k_conv_predelta", l, 0, {cfg.ssm_d_state, cfg.ssm_n_group, 1, 1}, 2, conv_out + cfg.gdn_key_dim);
            // delta input: l2(q) | l2(k) | v, v being the SiLU output past the q/k columns
            F("q_conv_predelta", l, 0, cfg.gdn_key_dim, conv_out);
            F("k_conv_predelta", l, 0, cfg.gdn_key_dim, conv_out + cfg.gdn_key_dim);
            F("conv_output_silu", l, 0, cfg.gdn_conv_dim, conv_out + 2 * cfg.gdn_key_dim, 2 * cfg.gdn_key_dim,
              cfg.gdn_value_dim);
        }
        GdnDeltaArgs da;
        da.dims = gd;
        da.ba_stride = cfg.ssm_dt_rank;
        da.z_stride = cfg.gdn_value_dim;
        da.qkv_conv = conv_out;
        da.beta_raw = beta;
        da.alpha_raw = alpha;
        da.dt_bias = w.dt_bias;
        da.ssm_a = w.ssm_a;
        da.z = z;
        da.norm_w = w.ssm_norm;
        da.state = gdn_state[l];
        da.out = gdn_out;
        if (dumping) {
            da.o_raw = o_raw;
            da.beta_out = beta_out;
            da.g_out = g_out;
        }
        da.T = 1;
        da.eps = cfg.norm_eps;
        ck(launch_gdn_delta(da, s), "launch_gdn_delta");
        if (dumping) {
            D("gate", l, 0, {cfg.ssm_dt_rank, 1, 1, 1}, 1, g_out);
            D("beta_sigmoid", l, 0, {1, cfg.ssm_dt_rank, 1, 1}, 2, beta_out);
            D("attn_output", l, 0, {cfg.ssm_d_state, cfg.ssm_dt_rank, 1, 1}, 2, o_raw);
            DF("final_output", l, 0, {cfg.gdn_value_dim, 1, 1, 1}, 1, gdn_out);
        }
        gemv(w.ssm_out, gdn_out, y, H, cfg.gdn_value_dim);
        if (dumping) DF("linear_attn_out", l, 0, {H, 1, 1, 1}, 1, y);
    }

    // The attention layer in three parts for the dense-segment graphs: attn_qkv and attn_wo take
    // no host value that changes per step; attn_pos holds every launch that takes the position
    // (KV append, QSA keys / query / selection, attention), launched directly.
    void attn_qkv(int l) {
        const LayerW& w = L[l];
        const int H = cfg.hidden, D_ = cfg.head_dim_k;
        const int nq = cfg.n_head * D_, nkv = cfg.n_head_kv * D_;
        gemv_same_x(m, H, {{w.wq, qf, 2 * nq}, {w.wk, kr, nkv}, {w.wv, vr, nkv}});
        // Dumps follow each stage so that Q4X_FORCE can hand the next stage the oracle's input.
        if (dumping) {
            DF("Qcur_full", l, 0, {2 * nq, 1, 1, 1}, 1, qf);   // raw Wq output: q | gate per head
            DF("Kcur", l, 0, {nkv, 1, 1, 1}, 1, kr);
            DF("Vcur", l, 0, {nkv, 1, 1, 1}, 1, vr);
            D("Vcur", l, 1, {D_, cfg.n_head_kv, 1, 1}, 2, vr);
        }
        ck(launch_attn_qk_norm_rope(ashape, qf, kr, w.q_norm, w.k_norm, pos4, 1, q_out, gate_out, k_out, s),
           "launch_attn_qk_norm_rope");
        if (dumping) {
            DF("Qcur", l, 0, {D_, cfg.n_head, 1, 1}, 2, q_out);
            DF("Kcur", l, 1, {D_, cfg.n_head_kv, 1, 1}, 2, k_out);
        }
        // QSA indexer: pooled keys are kept for every token; the selection is dense below 2052.
        // The file's indexer projections are BF16; ggml-cpu rounds their activations to BF16
        // (vec_dot_type BF16), so the parity mode does too. The weights are widened exactly.
        // Both projections read only m; they run here, before the KV append (which reads neither
        // kidx nor qidx), so that they belong to the captured part.
        const float* mi = m;
        if (act.enabled) {
            launch_round_bf16(m, m_bf16, H, s);
            mi = m_bf16;
        }
        launch_f32_gemv(w.idx_k, mi, kidx, cfg.indexer_head_dim, H, s);
        if (dumping) DF("indexer_k_raw", l, 0, {cfg.indexer_head_dim, 1, 1, 1}, 1, kidx);
        launch_f32_gemv(w.idx_q, mi, qidx, cfg.indexer_n_head * cfg.indexer_head_dim, H, s);
    }

    void attn_pos(int l) {
        const LayerW& w = L[l];
        const int D_ = cfg.head_dim_k;
        const int nq = cfg.n_head * D_;
        const int pos = n_past;
        ck(launch_attn_kv_append(ashape, k_out, vr, pos, 1, kv[l], s), "launch_attn_kv_append");
        launch_qsa_append_keys(qshape, qsa[l], kidx, 1, w.idx_k_norm, s);
        if (win.t >= 0)   // the window's raw keys, re-appended at commit for the accepted rows (Q7b)
            ck(cudaMemcpyAsync(win.keys[l] + (size_t)win.t * cfg.indexer_head_dim, kidx,
                               (size_t)cfg.indexer_head_dim * sizeof(float), cudaMemcpyDeviceToDevice, s),
               "window keys");
        launch_qsa_query(qshape, qidx, pos, 1, w.idx_q_norm, s);
        if (dumping) DF("indexer_q", l, 0, {cfg.indexer_head_dim, cfg.indexer_n_head, 1, 1}, 2, qidx);
        const bool dense = qsa_is_dense(pos, qshape);
        const int64_t dump_pools = ((int64_t)std::max(dump_n_kv, pos + 1) + 255) / 256 * 256 / qshape.kpool;
        int64_t stride = dumping ? dump_pools : std::max<int64_t>(1, qsa_visible_pools(pos, qshape.kpool));
        stride = std::max<int64_t>(stride, qsa_visible_pools(pos, qshape.kpool));
        if (stride > score_cap) throw std::runtime_error("qwen4exp: QSA score buffer too small");
        if (dumping || !dense) launch_qsa_scores(qshape, qidx, qsa[l].pooled, pos, 1, stride, scores, s);
        int n_cells = pos + 1;
        const int32_t* cell_list = nullptr;
        if (!dense) {
            launch_qsa_select(qshape, scores, stride, pos, 1, cells, qsa_max_sel(qshape), n_sel, s);
            ck(cudaMemcpyAsync(h_small, n_sel, sizeof(int32_t), cudaMemcpyDeviceToHost, s), "n_sel D2H");
            ck(cudaStreamSynchronize(s), "n_sel sync");
            n_cells = h_small[0];
            cell_list = cells;
        }
        ck(launch_attn_decode(ashape, q_out, gate_out, kv[l], cell_list, n_cells, attn_o, s), "launch_attn_decode");
        if (dumping)
            ck(launch_attn_decode(ashape, q_out, nullptr, kv[l], cell_list, n_cells, attn_pre, s),
               "launch_attn_decode (pregate)");
        if (dumping) {
            dumper.snapshot("indexer_k", l, {cfg.indexer_head_dim, 1, std::min<int64_t>(dump_pools, qsa[l].max_pools), 1},
                            qsa[l].pooled, s);
            D("indexer_score", l, 0, {stride, 1, 1, 1}, 1, scores);
            D("attn_pregate", l, 0, {nq, 1, 1, 1}, 1, attn_pre);
            DF("attn_gated", l, 0, {nq, 1, 1, 1}, 1, attn_o);
        }
    }

    void attn_wo(int l) {
        const int H = cfg.hidden, nq = cfg.n_head * cfg.head_dim_k;
        gemv(L[l].wo, attn_o, y, H, nq);
        if (dumping) DF("attn_output", l, 0, {H, 1, 1, 1}, 1, y);
    }

    // The router's launches: the end of a dense segment.
    void moe_router(int l) {
        const LayerW& w = L[l];
        const int H = cfg.hidden;
        // BF16 router / shared-expert gate (ISTA file): ggml-cpu rounds their activations to BF16.
        const float* m2r = m2;
        if (act.enabled && (w.router_bf16 || w.sh_gate_inp_bf16)) launch_round_bf16(m2, m_bf16, H, s);
        if (act.enabled && w.router_bf16) m2r = m_bf16;
        launch_f32_gemv(w.router, m2r, rlog, cfg.n_expert, H, s);
        RouterParams rl = rp;
        if (prior_res_d) {   // Q4X_ROUTE_PRIOR: this layer's step-start residency (fixed address: captured)
            rl.prior_res = prior_res_d + (size_t)l * cfg.n_expert;
            rl.prior = opt.route_prior;
        }
        launch_router_topk(rlog, rl, eids, ew, dumping ? probs : nullptr, s, &mail);
        if (prefetch_on && l + 1 < cfg.n_layers) {   // Q10: the next layer's router on this m2
            launch_f32_gemv(L[l + 1].router, m2r, rlog_p, cfg.n_expert, H, s);
            launch_router_topk(rlog_p, rp_pred, eids_p, ew_p, nullptr, s, &pmail);
        }
    }

    // Shared expert with its sigmoid gate. It needs only m2 and takes no per-step host value, so
    // it closes the dense segment right after the router: the GPU runs it while the host reads
    // the routing back and sets the experts up. Its scratch (actx's xq / qs / d) is reused by the
    // routed experts' h only after it in stream order, as before. The routed experts' x is prepared
    // here too (fixed arguments); when its form equals the shared gate's / up's, they read it.
    void moe_shared(int l) {
        const LayerW& w = L[l];
        const int H = cfg.hidden, ffs = cfg.n_ff_shexp;
        const GGMLType gu = w.gu_type;
        if (gu == GGMLType::Q8_0) {
            if (act.enabled) launch_q8_act_quantize(m2, H, aqx, adx, act.round, s);
            gemv_same_x(m2, H, {{w.sh_gate, sg, ffs}, {w.sh_up, su, ffs}});
        } else {
            launch_dense_prepare(gu, m2, H, &actx, xqx, xfx, s);
            gemv_same_x(m2, H, {{w.sh_gate, sg, ffs}, {w.sh_up, su, ffs}}, &gu, xqx, xfx);
        }
        launch_expert_silu_glu(sg, su, sh_h, ffs, s);
        gemv(w.sh_down, sh_h, sh, H, ffs);
        launch_f32_gemv(w.sh_gate_inp, act.enabled && w.sh_gate_inp_bf16 ? m_bf16 : m2, gl, 1, H, s);
    }

    // Reads router launch router_seq's ids from the mailbox into h_ids: spins until every word
    // carries the launch's tag, and after 5 ms falls back to a stream sync (all earlier work done),
    // after which every word must carry it or the launch count and the host count disagree.
    void read_router_mail() {
        const auto t0 = Clock::now();
        for (int i = 0;; ++i) {
            int k = 0;
            for (; k < n_used; ++k) {
                const int id = router_mail_id(__atomic_load_n(mail_h + k, __ATOMIC_ACQUIRE), router_seq);
                if (id == -2) break;
                h_ids[k] = id;
            }
            if (k == n_used) return;
            if (prefetch_on) pf.poll(*streamer);   // Q10: a prediction still pending from the last layer
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
            if ((i & 1023) == 1023 && secs_since(t0) > 5e-3) {
                ck(cudaStreamSynchronize(s), "router sync (mailbox fallback)");
                for (k = 0; k < n_used; ++k) {
                    h_ids[k] = router_mail_id(__atomic_load_n(mail_h + k, __ATOMIC_ACQUIRE), router_seq);
                    if (h_ids[k] == -2)
                        throw std::runtime_error("qwen4exp: router mailbox word " + std::to_string(k) +
                                                 " out of step with the host's launch count");
                }
                return;
            }
        }
    }

    // The MoE section after moe_router: readback, lanes, experts, ordered sum (direct launches).
    void moe_layer(int l) {
        const LayerW& w = L[l];
        const int H = cfg.hidden;
        const bool lanes = share[l] < 1.0;   // some misses may go to the CPU lane: it needs m2 on the host
        fault_point("router");
        ++router_seq;   // this layer's router launch (direct or inside a replayed segment)
        // Readback: the router's mailbox (ids) without a stream sync, so the shared expert queued
        // behind the router keeps the GPU busy meanwhile. The CPU lane (m2 on the host), dumps and
        // the trace (weights / probs) copy and sync as before.
        const bool slow = trace || dumping || lanes;
        // Q10: this layer's prediction, when the previous layer ended before it was in, is taken here
        // or while the host waits for this layer's router (read_router_mail).
        if (prefetch_on) pf.poll(*streamer);
        if (slow) {
            ck(cudaMemcpyAsync(h_ids, eids, n_used * sizeof(int32_t), cudaMemcpyDeviceToHost, s), "ids D2H");
            if (lanes) ck(cudaMemcpyAsync(h_x, m2, (size_t)H * sizeof(float), cudaMemcpyDeviceToHost, s), "m2 D2H");
            if (trace || dumping)
                ck(cudaMemcpyAsync(h_w, ew, n_used * sizeof(float), cudaMemcpyDeviceToHost, s), "weights D2H");
            if (dumping)
                ck(cudaMemcpyAsync(h_probs.data(), probs, cfg.n_expert * sizeof(float), cudaMemcpyDeviceToHost, s),
                   "probs D2H");
        }
        const auto t_io = Clock::now();
        if (slow) {
            ck(cudaStreamSynchronize(s), "router sync");
            for (int k = 0; k < n_used; ++k)   // the mailbox must agree with the copy
                if (router_mail_id(__atomic_load_n(mail_h + k, __ATOMIC_ACQUIRE), router_seq) != h_ids[k])
                    throw std::runtime_error("qwen4exp: router mailbox disagrees with the ids copy");
        } else {
            read_router_mail();
        }
        const auto t_route = Clock::now();
        router_sync_s += secs_since(t_io);
        for (int k = 0; k < n_used; ++k) {
            if (h_ids[k] < 0 || h_ids[k] >= cfg.n_expert)
                throw std::runtime_error("qwen4exp: router returned expert id " + std::to_string(h_ids[k]) +
                                         " at layer " + std::to_string(l) + " (non-finite router logits?)");
            for (int j = 0; j < k; ++j)
                if (h_ids[j] == h_ids[k])   // the pipeline launches each slot once (top-k is distinct)
                    throw std::runtime_error("qwen4exp: router repeated expert " + std::to_string(h_ids[k]));
        }
        // Q10: score the prediction made during layer l - 1; layer l + 1's is the next launch.
        const bool predict = prefetch_on && l + 1 < cfg.n_layers;
        if (prefetch_on) pf.score(l, h_ids, *streamer);
        if (predict) pf.expect(l + 1);

        // Q4X_ROUTE_TAIL_SKIP (approximate, Strata's rule for a one-token window): an expert at rank
        // >= tail_skip that is not in VRAM is neither read nor computed and its weight is dropped.
        // The kept experts move to slots [0, nu) in router order (ids here, weights and the zeroed
        // tail of yd on the device), so the ordered sum adds exactly them, in the same order.
        int nu = n_used;
        if (tail_skip > 0) {
            RouteKeep keep;
            for (int k = 0; k < n_used; ++k)
                if (k < tail_skip || streamer->in_vram(l, h_ids[k])) keep.idx[keep.n++] = (int8_t)k;
            if (keep.n < n_used) {
                launch_route_tail_compact(ew, yd, keep, n_used, H, s);
                for (int i = 0; i < keep.n; ++i) {
                    h_ids[i] = h_ids[keep.idx[i]];
                    h_w[i] = h_w[keep.idx[i]];
                }
                for (int k = keep.n; k < n_used; ++k) {   // dumps and the trace show the dropped slots
                    h_ids[k] = -1;
                    h_w[k] = 0.0f;
                }
                st.tail_skipped += (uint64_t)(n_used - keep.n);
                nu = keep.n;
            }
        }

        // Lanes (DESIGN-v2b 4.2-4.4). VRAM hits run on the GPU. The misses (in the RAM arena or on the
        // SSD) are put in the stable order (window routing count desc, expert id asc; a decode window
        // is one token, so id asc) and the leading pcie_count() go over PCIe to the GPU lane, the rest
        // to the CPU lane, whatever tier holds them (I7 rule 1): the lanes, and so the bits, depend only
        // on the routing, the VRAM residency and the share, never on RAM-vs-SSD or I/O timing.
        uint8_t on_cpu[kMaxExpertUsed] = {};
        if (lanes) {
            moe::MissExpert miss[kMaxExpertUsed];
            int nm = 0;
            for (int k = 0; k < nu; ++k)
                if (!streamer->in_vram(l, h_ids[k])) miss[nm++] = moe::MissExpert{h_ids[k], 1};
            const int np = moe::split_misses(miss, nm, share[l]);
            for (int i = np; i < nm; ++i)
                for (int k = 0; k < nu; ++k)
                    if (h_ids[k] == miss[i].id) on_cpu[k] = 1;
        }

        // Pipelined arrival (DESIGN 2.4 step 3, T2.3). begin_layer reserves a VRAM slot for every
        // GPU-lane expert, so the whole pointer table is known before any miss lands. GPU-lane experts
        // resident in VRAM are computed first, then those whose RAM-tier H2D is already queued, then
        // each SSD miss as its read completes; the shared expert runs while the misses are in flight.
        // The CPU lane computes its RAM-tier experts while the GPU runs those, then each of its SSD
        // misses as it lands, and uploads its outputs into their slots of yd. Every expert writes only
        // its own slot k of g/u/h/yd, Q8_0 / q8_1 activation blocks never straddle the ff = 640 rows,
        // and the final sum runs in k order, so the result is bitwise the same whatever the arrival
        // order (I4).
        const auto t_wait = Clock::now();
        streamer->begin_layer(l, h_ids, nu, lanes ? on_cpu : nullptr);
        fault_point("step");
        // Q10: layer l + 1's prediction (launched right after this layer's router). Its reads are issued
        // while the SSD has no demand read of this layer: here when every expert of the batch is
        // already usable, else once the last one has landed (a prefetch read in flight is never
        // preempted, so issuing it earlier delays this layer's own misses).
        bool batch_io = false;
        for (int k = 0; k < nu; ++k) {
            const ExpertRef& r = streamer->ref(k);
            batch_io = batch_io || (r.cpu ? !r.host_ready : !r.uploaded);
        }
        if (predict && !batch_io) pf.poll(*streamer);
        double drain_s = 0;
        if (!opt.pipeline) {   // Q4X_PIPELINE=0: the T2.1 order, every expert usable before any compute
            const auto t0 = Clock::now();
            for (int k; (k = streamer->next_ready()) >= 0;) {
            }
            drain_s = secs_since(t0);
            ssd_wait_s += drain_s;
        }
        const uint8_t** ht = h_tab + (size_t)l * 3 * n_used;
        for (int k = 0; k < nu; ++k) {
            const ExpertRef& r = streamer->ref(k);
            for (int pidx = 0; pidx < 3; ++pidx)
                ht[pidx * n_used + k] = r.cpu ? nullptr : r.dev + streamer->part_offset(l, pidx);
            if (!r.cpu && r.source != ExpertSource::Vram) ++gpu_misses;
            ++lane_n[r.source == ExpertSource::Vram ? 0 : (r.source == ExpertSource::Ram ? 1 : 3) + (r.cpu ? 0 : 1)];
        }
        const uint8_t** dt = tab + (size_t)l * 3 * n_used;
        const int ff = xs.ff;
        const bool q8x = w.gu_type == GGMLType::Q8_0;
        // Arrival classes: GPU-lane experts resident before the batch, GPU-lane experts whose H2D is
        // already queued (RAM tier), CPU-lane experts already in the arena; the rest arrive from the SSD.
        std::vector<char> resident(n_used, 0), queued(n_used, 0);
        int ready_cpu[kMaxExpertUsed], n_ready_cpu = 0;
        for (int k = 0; k < nu; ++k) {
            const ExpertRef& r = streamer->ref(k);
            if (r.cpu) {
                if (r.host_ready) ready_cpu[n_ready_cpu++] = k;
                continue;
            }
            if (!r.uploaded) continue;
            if (r.ready) queued[k] = 1;
            else resident[k] = 1;
        }
        const moe::ExpertKernels& xkl = xk[l];
        moe::ExpertGroup* gh = grp_h + (size_t)l * n_used;
        const moe::ExpertGroup* gd = grp_d + (size_t)l * n_used;
        int gpos[kMaxExpertUsed] = {};   // S4: index of slot k's group in gh
        if (xkl.ok()) {
            // One group per GPU-lane slot (one token, column 0), stored by arrival class (resident,
            // queued, then the SSD arrivals in k order), so each class is one launch whatever slots
            // it holds.
            int np = 0;
            auto put = [&](int k) {
                gh[np] = moe::ExpertGroup{};
                gh[np].gate = ht[k];
                gh[np].up = ht[n_used + k];
                gh[np].down = ht[2 * n_used + k];
                gh[np].nc = 1;
                gh[np].slot[0] = k;
                gpos[k] = np++;
            };
            for (int k = 0; k < nu; ++k)
                if (resident[k]) put(k);
            for (int k = 0; k < nu; ++k)
                if (queued[k]) put(k);
            for (int k = 0; k < nu; ++k)
                if (!streamer->ref(k).cpu && !resident[k] && !queued[k]) put(k);
            if (np)
                ck(cudaMemcpyAsync(grp_d + (size_t)l * n_used, gh, (size_t)np * sizeof(moe::ExpertGroup),
                                   cudaMemcpyHostToDevice, s), "groups H2D");
        } else {
            ck(cudaMemcpyAsync(dt, ht, (size_t)3 * n_used * sizeof(void*), cudaMemcpyHostToDevice, s), "tab H2D");
        }
        const Q8Act ax{aqx, adx};   // x for gate/up: prepared after the router (moe_shared)
        // Non-Q8_0 experts in parity mode (Q4X_ACT_Q8: q8_K / q8_0 activations, which S4's q8_1
        // kernels cannot take): per slot, gate and up on the prepared x, SiLU-GLU, then h prepared
        // for the down type at slot k's offset, so slots are independent and land in their own rows.
        auto launch_slots_fmt = [&](int k0, int cnt) {
            for (int k = k0; k < k0 + cnt; ++k) {
                launch_dense_gemv_prepared(DenseW{ht[k], w.gu_type}, m2, xqx, xfx, eg + (size_t)k * ff, ff, H, &actx, s);
                launch_dense_gemv_prepared(DenseW{ht[n_used + k], w.gu_type}, m2, xqx, xfx, eu + (size_t)k * ff, ff, H,
                                           &actx, s);
            }
            launch_expert_silu_glu(eg + (size_t)k0 * ff, eu + (size_t)k0 * ff, eh + (size_t)k0 * ff, cnt * ff, s);
            for (int k = k0; k < k0 + cnt; ++k) {
                const float* h = eh + (size_t)k * ff;
                uint8_t* xq = xqh + dense_xq_bytes((size_t)k * ff);
                float* xf = xfh + (size_t)k * ff;
                launch_dense_prepare(w.down_type, h, ff, &actx, xq, xf, s);
                launch_dense_gemv_prepared(DenseW{ht[2 * n_used + k], w.down_type}, h, xq, xf, yd + (size_t)k * H, H, ff,
                                           &actx, s);
            }
        };
        // Non-Q8_0 experts in default mode: S4's kernels (gate/up/SiLU, q8_1 h, down) on groups
        // gd[g0, g0 + cnt), whose slots lie in [k_lo, k_hi]; each row is bitwise S3's GEMV + K5's
        // SiLU, as the per-slot path. The h quantizer covers [k_lo, k_hi]: a slot in between that is
        // not in the set was consumed earlier in stream order or is rewritten before its own down.
        auto launch_groups_s4 = [&](int g0, int cnt, int k_lo, int k_hi) {
            const moe::ExpertDims dims{H, ff};
            moe::ExpertActs xa;
            xa.q8_1 = xqx;
            moe::expert_gate_up(xkl, gd + g0, cnt, 1, xa, 1, eh, n_used, dims, s);
            if (moe::expert_down_f32h_supported(xkl, dims)) {   // h quantized inside down: same bytes
                moe::expert_down_f32h(xkl, gd + g0, cnt, 1, eh, n_used, yd, dims, s);
                return;
            }
            quant::quantize_q8_1(eh + (size_t)k_lo * ff, xqh + dense_xq_bytes((size_t)k_lo * ff), ff,
                                 k_hi - k_lo + 1, s);
            moe::ExpertActs ha;
            ha.q8_1 = xqh;
            moe::expert_down(xkl, gd + g0, cnt, 1, ha, n_used, yd, dims, s);
        };
        auto launch_slots = [&](int k0, int cnt) {
            if (xkl.ok()) {   // only single slots reach here (SSD arrivals)
                for (int k = k0; k < k0 + cnt; ++k) launch_groups_s4(gpos[k], 1, k, k);
                return;
            }
            if (!q8x) {
                launch_slots_fmt(k0, cnt);
                return;
            }
            launch_expert_gate_up(dt, n_used, k0, cnt, m2, act.enabled ? &ax : nullptr, act.order, eg, eu, xs, s);
            launch_expert_silu_glu(eg + (size_t)k0 * ff, eu + (size_t)k0 * ff, eh + (size_t)k0 * ff, cnt * ff, s);
            if (act.enabled) {
                launch_q8_act_quantize(eh + (size_t)k0 * ff, cnt * ff, aq + (size_t)k0 * ff, ad + (size_t)k0 * ff / 32,
                                       act.round, s);
                const Q8Act ah{aq, ad};
                launch_expert_down(dt, n_used, k0, cnt, eh, &ah, act.order, yd, xs, s);
            } else {
                launch_expert_down(dt, n_used, k0, cnt, eh, nullptr, act.order, yd, xs, s);
            }
        };
        // Launches the slots with want[k] set: S4 as one launch of their (contiguous) groups, the
        // other paths as every maximal run of consecutive slots.
        auto launch_runs = [&](const std::vector<char>& want, int& groups) {
            if (xkl.ok()) {
                int cnt = 0, k_lo = -1, k_hi = -1;
                for (int k = 0; k < n_used; ++k) {
                    if (!want[k]) continue;
                    if (k_lo < 0) k_lo = k;
                    k_hi = k;
                    ++cnt;
                }
                if (cnt) {
                    launch_groups_s4(gpos[k_lo], cnt, k_lo, k_hi);
                    ++groups;
                }
                return;
            }
            for (int k = 0; k < n_used;) {
                if (!want[k]) { ++k; continue; }
                int e = k;
                while (e < n_used && want[e]) ++e;
                launch_slots(k, e - k);
                ++groups;
                k = e;
            }
        };
        // CPU lane: experts ks[0, cnt) of the batch, outputs to h_y slot k.
        moe::CpuExpertJob jobs[kMaxExpertUsed];
        const int32_t tok0 = 0;
        auto run_cpu = [&](const int* ks, int cnt) {
            for (int i = 0; i < cnt; ++i) {
                const ExpertRef& r = streamer->ref(ks[i]);
                jobs[i] = moe::CpuExpertJob{r.host[0], r.host[1], r.host[2], 1, &tok0, h_y + (size_t)ks[i] * H};
            }
            const auto t0 = Clock::now();
            cpux->run(ctypes[l], h_x, 1, jobs, cnt);
            const double dt_s = secs_since(t0);
            cpu_lane_s += dt_s;
            refiner.ms_run += dt_s * 1e3;
            refiner.jobs += cnt;
            cpu_experts += cnt;
            cpu_bytes += cnt * expert_bytes[l];
        };
        host_gap_s += secs_since(t_route) - drain_s;
        launch_runs(resident, hit_launches);
        // (The shared expert ran right after the router: moe_shared.)

        for (int k = 0; k < n_used; ++k)
            if (queued[k]) ck(cudaStreamWaitEvent(s, streamer->ref(k).ready, 0), "cudaStreamWaitEvent");
        launch_runs(queued, hit_launches);
        if (n_ready_cpu) run_cpu(ready_cpu, n_ready_cpu);

        for (;;) {
            const auto t0 = Clock::now();
            const int k = streamer->next_ready();
            ssd_wait_s += secs_since(t0);
            if (k < 0) {
                if (predict) pf.poll(*streamer);   // this layer's reads have all landed
                break;
            }
            if (streamer->ref(k).cpu) {
                run_cpu(&k, 1);
                continue;
            }
            ck(cudaStreamWaitEvent(s, streamer->ref(k).ready, 0), "cudaStreamWaitEvent");
            launch_slots(k, 1);
            ++miss_launches;
        }
        const auto t_done = Clock::now();
        if (lanes) {   // the CPU lane's outputs into their slots of yd, one copy per run of slots
            for (int k = 0; k < nu;) {
                if (!streamer->ref(k).cpu) { ++k; continue; }
                int e = k;
                while (e < nu && streamer->ref(e).cpu) ++e;
                ck(cudaMemcpyAsync(yd + (size_t)k * H, h_y + (size_t)k * H, (size_t)(e - k) * H * sizeof(float),
                                   cudaMemcpyHostToDevice, s), "CPU lane H2D");
                k = e;
            }
        }
        expert_wait_s += secs_since(t_wait);
        st.io_wait_seconds += secs_since(t_io);
        // The ordered sum (K6) runs at the start of moe_tail (no per-step host values: captured).
        host_gap_s += secs_since(t_done);
        streamer->end_layer(s);
        if (predict) pf.poll(*streamer);

        if (trace) {
            fprintf(trace, "%d\t%d\t", n_past, l);
            for (int k = 0; k < nu; ++k) fprintf(trace, "%s%d", k ? "," : "", h_ids[k]);
            fprintf(trace, "\t");
            for (int k = 0; k < nu; ++k) fprintf(trace, "%s%.6g", k ? "," : "", h_w[k]);
            fprintf(trace, "\t");
            for (int k = 0; k < nu; ++k) {
                const ExpertSource src = streamer->ref(k).source;
                fputc(src == ExpertSource::Vram ? 'V' : src == ExpertSource::Ram ? 'R' : 'N', trace);
            }
            fputc('\n', trace);
        }
    }

    // After the ordered sum: the shared expert's gated add and the layer's dumps, then the
    // residual combine. No per-step host values: the start of the next dense segment.
    // next_mix (optional, not when dumping): the hc_mix that follows the combine (the next layer's
    // attention mixer or the head's); then the gated add and the combine are folded into its K9
    // (launch_hc_combine_mix, the same bits) and the mixer's outputs land in mix_out / inj_out;
    // ffn_out is then not stored. The ordered sum (K6) runs here, in the dense segment.
    void moe_tail(int l, const HcMixWeights* next_mix = nullptr, float* mix_out = nullptr, float* inj_out = nullptr) {
        const int H = cfg.hidden;
        launch_expert_weighted_sum(ew, yd, n_used, H, moe, s);
        if (next_mix && !dumping) {
            HcCombineIn in;
            in.b = moe;
            in.sh = sh;
            in.sh_gate = gl;
            in.inject = inj2;
            ckb(launch_hc_combine_mix(X, in, *next_mix, hd, hcs, mix_out, inj_out, s, &actx),
                "launch_hc_combine_mix (ffn)");
            return;
        }
        launch_shared_gate_add(moe, sh, gl, ffn_out, H, s);

        if (dumping) {
            std::vector<float> order(cfg.n_expert), ids_f(n_used);
            std::vector<int> idx(cfg.n_expert);
            for (int i = 0; i < cfg.n_expert; ++i) idx[i] = i;
            std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return h_probs[a] > h_probs[b]; });
            for (int i = 0; i < cfg.n_expert; ++i) order[i] = (float)idx[i];
            for (int k = 0; k < n_used; ++k) ids_f[k] = (float)h_ids[k];
            dumper.put_host("ffn_moe_probs", l, 0, {cfg.n_expert, 1, 1, 1}, 1, h_probs.data());
            dumper.put_host("ffn_moe_argsort", l, 0, {cfg.n_expert, 1, 1, 1}, 1, order.data());
            dumper.put_host("ffn_moe_topk", l, 0, {n_used, 1, 1, 1}, 1, ids_f.data());
            dumper.put_host("ffn_moe_weights_norm", l, 0, {n_used, 1, 1, 1}, 1, h_w);
            D("ffn_moe_out", l, 0, {H, 1, 1, 1}, 1, moe);
            launch_shared_gate_add(zeros, sh, gl, shg, H, s);
            D("ffn_shexp_gated", l, 0, {H, 1, 1, 1}, 1, shg);
            DF("ffn_out", l, 0, {H, 1, 1, 1}, 1, ffn_out);
        }
        DF("hc_inject", l, 1, {cfg.hc_mult, 1, 1, 1}, 1, inj2);
        launch_hc_combine(X, ffn_out, inj2, H, cfg.hc_mult, 1, s);
        DF("l_last", l, 0, {H, cfg.hc_mult, 1, 1}, 2, X);
    }

    void step(int32_t token, bool dump) {
        const auto t0 = Clock::now();
        if (n_past >= opt.ctx) throw std::runtime_error("qwen4exp: context full");
        if (token < 0 || token >= cfg.vocab_size) throw std::runtime_error("qwen4exp: token id out of range");
        if (win.T > 0 && win.t < 0) throw std::logic_error("qwen4exp: step() while a verify window is open (commit first)");
        dumping = dump && dumper.on;
        const int H = cfg.hidden, HD = cfg.hc_mult * cfg.hidden;
        const int hc = cfg.hc_mult;
        StoreStats ss0;
        ReaderStats rs0;
        if (step_log) {
            ss0 = streamer->stats();
            rs0 = reader->stats();
        }
        router_sync_s = expert_wait_s = 0;
        hit_launches = miss_launches = 0;
        ssd_wait_s = cpu_lane_s = host_gap_s = 0;
        cpu_experts = gpu_misses = 0;
        for (int& n : lane_n) n = 0;
        cpu_bytes = 0;
        dense_issue_s = 0;
        graph_launches = 0;
        // Q4X_PREFETCH_INFLIGHT: while this step runs, its next-layer prefetch keeps at most pf_cap reads in flight,
        // so the next layer's demand reads share the drive with few of them (no cap outside decode steps: the
        // batched prefill's predicted stream needs every reader).
        struct PfCap {
            Reader* r;
            explicit PfCap(Reader* rd, int n) : r(n > 0 ? rd : nullptr) { if (r) r->set_prefetch_cap(n); }
            ~PfCap() { if (r) r->set_prefetch_cap(0); }
        } pf_cap_scope(reader.get(), prefetch_on ? pf_cap : 0);

        // PLE rows of this token (needed at the first PLE layer)
        {
            const auto tp = Clock::now();
            int32_t rows32[kPleMaxHeads];
            hasher->hash(&token, 1, rows32);
            uint64_t rows64[kPleMaxHeads];
            for (int h = 0; h < pd.n_heads; ++h) rows64[h] = (uint64_t)(uint32_t)rows32[h];
            const PleBatchStats bs = ple_store->fetch_rows(rows64, (size_t)pd.n_heads, h_rows);
            st.ple_rows += bs.rows;
            st.ple_lru_hits += bs.lru_hits;
            st.ple_seconds += secs_since(tp);
        }
        // embedding row: Q8_0 dequant on the host (ggml dequantize_row_q8_0); other types are
        // dequantized on the device from the row's bytes (ggml's dequantize_row_<type>)
        if (tok_type != GGMLType::Q8_0) {
            std::memcpy(h_tokrow, tok_embd_host + (size_t)token * tok_row_bytes, tok_row_bytes);
        } else {
            const uint8_t* row = tok_embd_host + (size_t)token * tok_row_bytes;
            for (int b = 0; b < H / 32; ++b) {
                const uint8_t* blk = row + (size_t)b * 34;
                uint16_t dbits;
                std::memcpy(&dbits, blk, 2);
                const float d = fp16_to_fp32_host(dbits);
                const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
                for (int j = 0; j < 32; ++j) h_emb[b * 32 + j] = (float)q[j] * d;
            }
        }
        // MTP: cell n_past - 1 pairs the residual at n_past - 1 (the last step's, or the last kept row
        // of the last window) with this token (Q7c). Window rows never do this: their cells are caught
        // up at commit().
        if (mtp && win.t < 0 && n_past > 0 && mtp_last_row >= 0 && mtp_cells == n_past - 1) {
            mtp->front(n_past - 1, mtp_rows + (size_t)mtp_last_row * HD, mtp_embed(token), menv);
            mtp_cells = n_past;
        }
        int32_t pos = n_past;
        attn_text_positions(&pos, 1, h_pos4);
        ck(cudaMemcpyAsync(pos4, h_pos4, 4 * sizeof(int32_t), cudaMemcpyHostToDevice, s), "pos H2D");
        if (tok_type != GGMLType::Q8_0) {
            ck(cudaMemcpyAsync(tokrow_d, h_tokrow, tok_row_bytes, cudaMemcpyHostToDevice, s), "embd row H2D");
        } else {
            ck(cudaMemcpyAsync(emb, h_emb, H * sizeof(float), cudaMemcpyHostToDevice, s), "embd H2D");
        }
        ck(cudaMemcpyAsync(rows_d, h_rows, (size_t)pd.n_heads * pd.row_bytes(), cudaMemcpyHostToDevice, s),
           "PLE rows H2D");
        if (prior_res_h) {   // Q4X_ROUTE_PRIOR: VRAM residency at the step's start (the last step synced)
            const std::vector<uint8_t> res = streamer->vram_resident();
            std::memcpy(prior_res_h, res.data(), res.size());
            ck(cudaMemcpyAsync(prior_res_d, prior_res_h, res.size(), cudaMemcpyHostToDevice, s), "residency H2D");
        }

        // The mixer's residual combine, the FFN's hc_mix and the router: the end of a dense segment.
        auto ffn_head = [&](int l) {
            if (dumping) {
                DF("hc_inject", l, 0, {hc, 1, 1, 1}, 1, inj);
                launch_hc_combine(X, y, inj, H, hc, 1, s);
                DF("hc_combine", l, 0, {H, hc, 1, 1}, 2, X);
                ckb(launch_hc_mix(X, L[l].hc_ffn, hd, 1, hcs, m2, inj2, s, &actx), "launch_hc_mix (ffn)");
            } else {   // the combine folded into the mixer's K9: the same bits, one launch fewer
                HcCombineIn in;
                in.b = y;
                in.inject = inj;
                ckb(launch_hc_combine_mix(X, in, L[l].hc_ffn, hd, hcs, m2, inj2, s, &actx), "launch_hc_combine_mix");
            }
            D("hc_norm", l, 1, {HD, 1, 1, 1}, 1, hcs.xn);
            DF("hc_mixed", l, 1, {H, 1, 1, 1}, 1, m2);
            moe_router(l);
            moe_shared(l);
        };
        // Dense segments (seg_begin): 2 l = the previous layer's MoE tail (layer 0: the embedding),
        // PLE, hc_mix and the mixer (GDN: all of it and the FFN head; attention: up to its
        // position-dependent part); 2 l + 1 = an attention layer's output projection and FFN head;
        // 2 n_layers = the last MoE tail and the LM head. The MoE sections run between them.
        for (int l = 0; l < cfg.n_layers; ++l) {
            const LayerW& w = L[l];
            if (seg_begin(2 * l, 1)) {
                if (l == 0) {
                    if (tok_type != GGMLType::Q8_0) launch_dequant_rows_f32(tok_type, tokrow_d, H, 1.0f, emb, s);
                    launch_hc_init(X, emb, H, hc, 1, s);
                    D("hc_init", -1, 0, {H, hc, 1, 1}, 2, X);
                } else if (!w.ple && !dumping) {   // the tail's combine folded into this mixer's K9
                    moe_tail(l - 1, &w.hc_attn, m, inj);
                } else {
                    moe_tail(l - 1);
                }
                if (w.ple) {
                    ckb(launch_ple_block(X, rows_d, w.plew, pd, 1, ple_conv, ples, s, &actx), "launch_ple_block");
                    if (win.t >= 0)   // the window's conv input rows, for the history at commit (Q7b)
                        ck(cudaMemcpyAsync(win.ple_normed + (size_t)win.t * pd.hc_dim(), ples.normed,
                                           (size_t)pd.hc_dim() * sizeof(float), cudaMemcpyDeviceToDevice, s),
                           "window PLE rows");
                    if (dumping) {
                        D("ple_embd", -1, 0, {pd.emb_dim(), 1, 1, 1}, 1, ples.emb);
                        D("ple_gate", l, 0, {1, hc, 1, 1}, 2, ples.gate);
                        D("ple_gated_value", l, 0, {H, hc, 1, 1}, 2, ples.gated);
                        D("ple_conv_out", l, 0, {H, hc, 1, 1}, 2, ples.conv);
                    }
                }
                if (l == 0 || w.ple || dumping)
                    ckb(launch_hc_mix(X, w.hc_attn, hd, 1, hcs, m, inj, s, &actx), "launch_hc_mix (attn)");
                D("hc_norm", l, 0, {HD, 1, 1, 1}, 1, hcs.xn);
                DF("hc_mixed", l, 0, {H, 1, 1, 1}, 1, m);
                if (w.recr) {
                    gdn_layer(l);
                    ffn_head(l);
                } else {
                    attn_qkv(l);
                }
            }
            seg_end();
            if (!w.recr) {
                attn_pos(l);
                if (seg_begin(2 * l + 1, 1)) {
                    attn_wo(l);
                    ffn_head(l);
                }
                seg_end();
            }
            moe_layer(l);
        }
        if (seg_begin(2 * cfg.n_layers, 1)) {
            if (dumping) {
                moe_tail(cfg.n_layers - 1);
                ckb(launch_hc_mix(X, head_mix, hd, 1, hcs, result_norm, nullptr, s, &actx), "launch_hc_mix (head)");
            } else {
                moe_tail(cfg.n_layers - 1, &head_mix, result_norm, nullptr);
            }
            D("hc_norm", -1, 0, {HD, 1, 1, 1}, 1, hcs.xn);
            DF("result_norm", -1, 0, {H, 1, 1, 1}, 1, result_norm);
            gemv(w_out, result_norm, logits_d, cfg.vocab_size, H);
            D("result_output", -1, 0, {cfg.vocab_size, 1, 1, 1}, 1, logits_d);
        }
        seg_end();
        if (mtp) {   // this position's final residual, for the block's cell n_past (Q7c)
            ck(cudaMemcpyAsync(mtp_rows + (size_t)std::max(win.t, 0) * HD, X, (size_t)HD * sizeof(float),
                               cudaMemcpyDeviceToDevice, s),
               "MTP residual row");
            if (win.t < 0) mtp_last_row = 0;
        }
        ck(cudaGetLastError(), "forward launch");
        ck(cudaStreamSynchronize(s), "forward sync");
        // Window boundary (I7 rule 2, Q9's cadence): this step's token is committed; each multiple
        // of Q4X_SWAP_EVERY committed tokens runs one swap round here, between two tokens. Its
        // copies go on the store's copy stream and the next step's consumers wait on them.
        // A window row is committed (or not) by commit(n_keep).
        const auto tc = Clock::now();
        if (win.t < 0) streamer->commit_tokens(1);
        swap_s = secs_since(tc);
        const double step_s = secs_since(t0);
        if (step_log) {
            const StoreStats ss = streamer->stats();
            const ReaderStats rs = reader->stats();
            fprintf(step_log,
                    "%d\t%.6f\t%.6f\t%.6f\t%llu\t%llu\t%llu\t%llu\t%llu\t%d\t%d\t%.6f\t%.6f\t%.6f\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%.6f\t%d"
                    "\t%.6f\t%llu\t%llu\n",
                    n_past, step_s, router_sync_s, expert_wait_s, (unsigned long long)(ss.vram_hits - ss0.vram_hits),
                    (unsigned long long)(ss.ram_hits - ss0.ram_hits),
                    (unsigned long long)(ss.nvme_misses - ss0.nvme_misses),
                    (unsigned long long)(rs.bytes - rs0.bytes), (unsigned long long)(ss.h2d_bytes - ss0.h2d_bytes),
                    hit_launches, miss_launches, ssd_wait_s, cpu_lane_s, host_gap_s, cpu_experts, gpu_misses, lane_n[0],
                    lane_n[1], lane_n[2], lane_n[3], lane_n[4], dense_issue_s, graph_launches, swap_s,
                    (unsigned long long)(ss.swaps - ss0.swaps), (unsigned long long)(ss.swap_reads - ss0.swap_reads));
        }
        // Q4X_MISS_SHARE=auto: Strata's PcieAuto after each decode window (one token); its single
        // share replaces every layer's.
        if (const double f = refiner.window(share.empty() ? 1.0 : share[0]); f >= 0.0) {
            for (double& x : share) x = f;
            if (opt.verbose) fprintf(stderr, "qwen4exp: miss share (auto) -> %.2f at position %d\n", f, n_past);
        }
        n_past++;
        if (win.t < 0) st.tokens++;   // window rows count at commit, the accepted ones only
        st.step_seconds += step_s;
        st.ssd_wait_seconds += ssd_wait_s;
        st.cpu_lane_seconds += cpu_lane_s;
        st.host_gap_seconds += host_gap_s;
        st.dense_issue_seconds += dense_issue_s;
        st.graph_launches += (uint64_t)graph_launches;
        st.cpu_experts += (uint64_t)cpu_experts;
        st.gpu_misses += (uint64_t)gpu_misses;
        st.lane_vram += (uint64_t)lane_n[0];
        st.lane_ram_cpu += (uint64_t)lane_n[1];
        st.lane_ram_pcie += (uint64_t)lane_n[2];
        st.lane_ssd_cpu += (uint64_t)lane_n[3];
        st.lane_ssd_gpu += (uint64_t)lane_n[4];
        st.cpu_lane_bytes += (uint64_t)cpu_bytes;
        st.swap_seconds += swap_s;
        poll_device();
    }

    bool write_learned_profile(std::string* err) const {
        if (opt.profile_out.empty()) return true;
        std::error_code ec;
        const std::filesystem::path dir = std::filesystem::path(opt.profile_out).parent_path();
        if (!dir.empty()) std::filesystem::create_directories(dir, ec);
        if (ec) {
            *err = "cannot create " + dir.string() + ": " + ec.message();
            return false;
        }
        return moe::write_expert_profile(opt.profile_out, cfg.n_layers, cfg.n_expert,
                                         streamer->learned_profile(profile_prior), *err);
    }

    // ---- verify window and commit (Q7b) --------------------------------------------------------
    // Not zeroed: every buffer is written before it is read. A zeroing cudaMemset runs on the legacy
    // stream, which a non-blocking stream does not wait for, so it could land after the window's
    // first saves on s (seen: the PLE history saved by the first window wiped).
    void window_alloc() {
        if (win.alloc) return;
        const int NL = cfg.n_layers, W = Engine::kMaxWindow;
        win.qkv.assign(NL, nullptr);
        win.beta.assign(NL, nullptr);
        win.alpha.assign(NL, nullptr);
        win.z.assign(NL, nullptr);
        win.save.assign(NL, VerifyAttnSave{});
        win.keys.assign(NL, nullptr);
        for (int l = 0; l < NL; ++l) {
            if (L[l].recr) {
                win.qkv[l] = dalloc<float>((size_t)W * cfg.gdn_conv_dim, false);
                win.beta[l] = dalloc<float>((size_t)W * cfg.ssm_dt_rank, false);
                win.alpha[l] = dalloc<float>((size_t)W * cfg.ssm_dt_rank, false);
                win.z[l] = dalloc<float>((size_t)W * cfg.gdn_value_dim, false);
            } else {
                win.save[l].base = dalloc<uint8_t>(verify_attn_save_bytes(ashape, qshape, W), false);
                win.save[l].T_max = W;
                win.keys[l] = dalloc<float>((size_t)W * cfg.indexer_head_dim, false);
            }
        }
        win.conv = dalloc<float>((size_t)W * cfg.gdn_conv_dim, false);
        win.out = dalloc<float>((size_t)W * cfg.gdn_value_dim, false);
        win.ple_saved = dalloc<float>(ple_conv_state_floats(pd), false);
        win.ple_normed = dalloc<float>((size_t)W * pd.hc_dim(), false);
        win.logits = dalloc<float>((size_t)W * cfg.vocab_size, false);
        win.alloc = true;
    }

    int32_t argmax_of(const float* lg) {
        launch_argmax(lg, cfg.vocab_size, amax_scratch, amax_idx, s);
        ck(cudaMemcpyAsync(h_small, amax_idx, sizeof(int32_t), cudaMemcpyDeviceToHost, s), "argmax D2H");
        ck(cudaStreamSynchronize(s), "argmax sync");
        return h_small[0];
    }

    // ---- batched window rows (Q7d) ---------------------------------------------------------------
    // The T rows of a window go through each layer together, every kernel in its single-row
    // arithmetic per row, so row t keeps the bits of the token-major rows (= plain decode):
    //   dense GEMVs     launch_dense_gemv_cols over T columns (S3 ncols, BF16 staged columns)
    //   GDN             Q7a's window conv / delta over the T rows, the persistent state read only
    //   attention       launch_verify_attn (K18/K19, QSA keys, K23 lists, K20 per row)
    //   PLE, HC, K6     the T-row forms of the decode kernels
    //   routed experts  one router readback per layer, the union of the T rows' experts read once
    //                   through the store and computed as S4 groups of the tokens routed to them
    // Used in the default arithmetic with every layer on S4 kernels and the GPU lane only; else the
    // rows run token by token (window()).
    bool window_batched_ok() const {
        if (!opt.verify_batch || act.enabled || dumper.on || trace || tail_skip > 0 || prior_res_d) return false;
        for (int l = 0; l < cfg.n_layers; ++l)
            if (!xk[l].ok() || (!share.empty() && share[l] < 1.0)) return false;
        return true;
    }

    // One verbose line naming why verify windows fall back to one row at a time (the batched path is
    // what makes a window cheaper than the same number of plain steps, so a fallback costs tok/s).
    void window_batched_note() {
        if (!opt.verbose || batched_note) return;
        if (window_batched_ok()) return;
        batched_note = true;
        const char* why = !opt.verify_batch ? "Q4X_VERIFY_BATCH=0"
                         : act.enabled       ? "Q8 activations (Q4X_ACT_Q8/Q4X_HC_Q8)"
                         : dumper.on         ? "Q4X_DUMP"
                         : trace             ? "Q4X_TRACE"
                         : tail_skip > 0     ? "Q4X_ROUTE_TAIL_SKIP"
                         : prior_res_d       ? "Q4X_ROUTE_PRIOR"
                                             : "an expert pair without a GPU kernel or a CPU split";
        fprintf(stderr, "qwen4exp: verify windows run row by row (%s): a window costs its rows as steps\n", why);
    }

    void window_batch_alloc() {
        if (wb.alloc) return;
        const int W = Engine::kMaxWindow, H = cfg.hidden, HD = cfg.hc_mult * H, hc = cfg.hc_mult;
        const int nq = cfg.n_head * cfg.head_dim_k, nkv = cfg.n_head_kv * cfg.head_dim_k;
        const int idn = cfg.indexer_n_head * cfg.indexer_head_dim, nu = n_used, ff = xs.ff, ffs = cfg.n_ff_shexp;
        WinBatch& B = wb;
        B.X = dalloc<float>((size_t)W * HD, false);
        B.emb = dalloc<float>((size_t)W * H, false);
        B.m = dalloc<float>((size_t)W * H, false);
        B.m2 = dalloc<float>((size_t)W * H, false);
        B.y = dalloc<float>((size_t)W * H, false);
        B.res = dalloc<float>((size_t)W * H, false);
        B.inj = dalloc<float>((size_t)W * hc, false);
        B.inj2 = dalloc<float>((size_t)W * hc, false);
        B.hcs_base = dalloc<float>(hc_mix_scratch_floats(hd, W), false);
        B.hcs = hc_mix_scratch_from(B.hcs_base, hd, W);
        B.ple_base = dalloc<float>(ple_scratch_floats(pd, W), false);
        B.ples = ple_scratch_from(B.ple_base, pd, W);
        B.qf = dalloc<float>((size_t)W * 2 * nq, false);
        B.kr = dalloc<float>((size_t)W * nkv, false);
        B.vr = dalloc<float>((size_t)W * nkv, false);
        B.q_out = dalloc<float>((size_t)W * nq, false);
        B.gate_out = dalloc<float>((size_t)W * nq, false);
        B.k_out = dalloc<float>((size_t)W * nkv, false);
        B.attn_o = dalloc<float>((size_t)W * nq, false);
        B.qidx = dalloc<float>((size_t)W * idn, false);
        B.score_cap = (int64_t)W * (qsa_visible_pools((int64_t)opt.ctx - 1, qshape.kpool) + 1);
        B.scores = dalloc<float>((size_t)B.score_cap, false);
        B.cells = dalloc<int32_t>((size_t)W * qsa_max_sel(qshape), false);
        B.n_sel = dalloc<int32_t>(W, false);
        B.pos4 = dalloc<int32_t>(4 * W, false);
        B.amax = dalloc<int32_t>(W, false);
        B.eids = dalloc<int32_t>((size_t)W * nu, false);
        B.rlog = dalloc<float>((size_t)W * cfg.n_expert, false);
        B.ew = dalloc<float>((size_t)W * nu, false);
        B.sg = dalloc<float>((size_t)W * ffs, false);
        B.su = dalloc<float>((size_t)W * ffs, false);
        B.shh = dalloc<float>((size_t)W * ffs, false);
        B.sh = dalloc<float>((size_t)W * H, false);
        B.gl = dalloc<float>(W, false);
        B.eh = dalloc<float>((size_t)W * nu * ff, false);
        B.yd = dalloc<float>((size_t)W * nu * H, false);
        B.ffn = dalloc<float>((size_t)W * H, false);
        const size_t cmax = std::max({(size_t)HD, (size_t)H, (size_t)cfg.gdn_value_dim, (size_t)nq, (size_t)ffs,
                                      (size_t)pd.emb_dim(), (size_t)cfg.hc_low_rank});
        B.xq = dalloc<uint8_t>((size_t)W * dense_xq_bytes(cmax), false);
        B.xqx = dalloc<uint8_t>((size_t)W * dense_xq_bytes(H), false);
        B.xqh = dalloc<uint8_t>((size_t)W * nu * dense_xq_bytes(ff), false);
        B.rows_d = dalloc<uint8_t>((size_t)W * pd.n_heads * pd.row_bytes(), false);
        if (tok_type != GGMLType::Q8_0) {
            B.tok_d = dalloc<uint8_t>((size_t)W * tok_row_bytes, false);
            B.h_tok = halloc<uint8_t>((size_t)W * tok_row_bytes);
        }
        B.h_ids = halloc<int32_t>((size_t)W * nu);
        B.h_pos4 = halloc<int32_t>(4 * W);
        B.h_amax = halloc<int32_t>(W);
        B.h_rows = halloc<uint8_t>((size_t)W * pd.n_heads * pd.row_bytes() + 64);
        B.h_emb = halloc<float>((size_t)W * H);
        B.grp_h = halloc<moe::ExpertGroup>((size_t)cfg.n_layers * W * nu);
        B.grp_d = dalloc<moe::ExpertGroup>((size_t)cfg.n_layers * W * nu, false);
        B.pos_id = dalloc<int32_t>((size_t)W * nu, false);
        for (int i = 0; i < W * nu; ++i) B.h_ids[i] = i;
        ck(cudaMemcpyAsync(B.pos_id, B.h_ids, (size_t)W * nu * sizeof(int32_t), cudaMemcpyHostToDevice, s), "slots H2D");
        ck(cudaStreamSynchronize(s), "slots sync");
        ck(cudaEventCreateWithFlags(&B.ids_ev, cudaEventDisableTiming), "cudaEventCreate");
        B.alloc = true;
    }

    // Dense GEMV of T columns (x column t at x + t * cols, y column t at y + t * ldy), x prepared here.
    void gemv_cols(const DenseW& W, const float* x, float* y, int rows, int cols, int T, int ldy = 0) {
        launch_dense_prepare_cols(W.type, x, cols, T, wb.xq, s);
        launch_dense_gemv_cols(W, x, wb.xq, y, rows, cols, T, s, ldy);
    }
    // gemv_same_x for T columns: one prepare per run of matrices whose activation forms are equal;
    // `ready`: x is already prepared for that type in rq.
    void gemv_cols_same_x(const float* x, int cols, int T, std::initializer_list<GemvTo> outs,
                          const GGMLType* ready = nullptr, void* rq = nullptr) {
        bool have = ready != nullptr;
        GGMLType cur = have ? *ready : GGMLType::Q8_0;
        void* xq = have ? rq : wb.xq;
        for (const GemvTo& o : outs) {
            if (!have || !dense_prepare_shared(cur, o.W.type, nullptr)) {
                xq = wb.xq;
                launch_dense_prepare_cols(o.W.type, x, cols, T, xq, s);
                cur = o.W.type;
                have = true;
            }
            launch_dense_gemv_cols(o.W, x, xq, o.y, o.rows, cols, T, s);
        }
    }
    // launch_hc_mix (q4x_hc.cu hc_mix_from_xn's order of calls) for T rows, the GEMVs over T columns.
    void win_hc_mix(const float* X, const HcMixWeights& w, int T, float* mixed, float* inject_out) {
        const int hdim = hd.hc * hd.n_embd, lr = hd.low_rank, hc = hd.hc, li = lr + hc;
        const HcMixScratch& S = wb.hcs;
        launch_hc_rmsnorm(X, w.norm, S.xn, hd.n_embd, hc, T, hd.eps, s);
        if (w.down_inject) {
            gemv_cols(DenseW{w.down_inject, w.type}, S.xn, S.li, inject_out ? lr + hc : lr, hdim, T, li);
        } else if (inject_out && w.type != GGMLType::Q8_0 && w.inj_type() == w.type) {
            launch_dense_gemv2_cols(DenseW{w.down, w.type}, S.li, lr, li, DenseW{w.inject, w.type}, S.li + lr, hc, li,
                                    S.xn, wb.xq, hdim, T, s);
        } else {
            gemv_cols(DenseW{w.down, w.type}, S.xn, S.li, lr, hdim, T, li);
            if (inject_out)
                gemv_cols(DenseW{w.inject, w.inj_type()}, S.xn, S.li + lr, hc, hdim, T, li);
        }
        launch_hc_split(S.li, S.lo, inject_out, lr, hc, T, s);
        gemv_cols(DenseW{w.up, w.type}, S.lo, S.gate, hdim, lr, T);
        launch_hc_gated_mean(S.xn, S.gate, mixed, hd.n_embd, hc, T, s);
    }

    void window_batched(const int32_t* tokens, int T, int32_t* ids) {
        const auto t0 = Clock::now();
        window_batch_alloc();
        WinBatch& B = wb;
        const int H = cfg.hidden, hc = cfg.hc_mult, HD = hc * H, NL = cfg.n_layers, nu = n_used, NE = cfg.n_expert;
        const int V = cfg.vocab_size, nq = cfg.n_head * cfg.head_dim_k, nkv = cfg.n_head_kv * cfg.head_dim_k;
        const int idh = cfg.indexer_head_dim, idn = cfg.indexer_n_head * idh, ffs = cfg.n_ff_shexp, ff = xs.ff;
        const int p0 = n_past, NS = T * nu;   // NS output slots: slot t * nu + k
        if (T > moe::kExpertMaxCols) throw std::logic_error("qwen4exp: batched window wider than an S4 group");
        ssd_wait_s = router_sync_s = 0;
        for (int& n : lane_n) n = 0;
        gpu_misses = 0;
        // PLE rows (the hasher advances by T; commit restores it), embeddings, positions
        {
            const auto tp = Clock::now();
            const int nh = pd.n_heads;
            int32_t rows32[Engine::kMaxWindow * kPleMaxHeads];
            uint64_t rows64[Engine::kMaxWindow * kPleMaxHeads];
            hasher->hash(tokens, T, rows32);
            for (int i = 0; i < T * nh; ++i) rows64[i] = (uint64_t)(uint32_t)rows32[i];
            const PleBatchStats bs = ple_store->fetch_rows(rows64, (size_t)T * nh, B.h_rows);
            st.ple_rows += bs.rows;
            st.ple_lru_hits += bs.lru_hits;
            st.ple_seconds += secs_since(tp);
        }
        for (int t = 0; t < T; ++t) {
            const uint8_t* row = tok_embd_host + (size_t)tokens[t] * tok_row_bytes;
            if (tok_type != GGMLType::Q8_0) {
                std::memcpy(B.h_tok + (size_t)t * tok_row_bytes, row, tok_row_bytes);
                continue;
            }
            float* e = B.h_emb + (size_t)t * H;
            for (int b = 0; b < H / 32; ++b) {   // ggml dequantize_row_q8_0, as step()
                const uint8_t* blk = row + (size_t)b * 34;
                uint16_t dbits;
                std::memcpy(&dbits, blk, 2);
                const float d = fp16_to_fp32_host(dbits);
                const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
                for (int j = 0; j < 32; ++j) e[b * 32 + j] = (float)q[j] * d;
            }
        }
        {
            int32_t pos[Engine::kMaxWindow];
            for (int t = 0; t < T; ++t) pos[t] = p0 + t;
            attn_text_positions(pos, T, B.h_pos4);
        }
        ck(cudaMemcpyAsync(B.pos4, B.h_pos4, 4 * (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, s), "pos H2D");
        if (tok_type != GGMLType::Q8_0) {
            ck(cudaMemcpyAsync(B.tok_d, B.h_tok, (size_t)T * tok_row_bytes, cudaMemcpyHostToDevice, s), "embd rows H2D");
            launch_dequant_rows_f32(tok_type, B.tok_d, (int64_t)T * H, 1.0f, B.emb, s);
        } else {
            ck(cudaMemcpyAsync(B.emb, B.h_emb, (size_t)T * H * sizeof(float), cudaMemcpyHostToDevice, s), "embd H2D");
        }
        ck(cudaMemcpyAsync(B.rows_d, B.h_rows, (size_t)T * pd.n_heads * pd.row_bytes(), cudaMemcpyHostToDevice, s),
           "PLE rows H2D");
        launch_hc_init(B.X, B.emb, H, hc, T, s);

        for (int l = 0; l < NL; ++l) {
            const LayerW& w = L[l];
            if (w.ple) {   // launch_ple_block's calls, the key / value GEMVs over T columns
                launch_ple_dequant_rows(B.rows_d, B.ples.emb, pd, T, w.plew.emb_scale, s);
                gemv_cols(DenseW{w.plew.key, w.plew.type}, B.ples.emb, B.ples.key, pd.hc_dim(), pd.emb_dim(), T);
                gemv_cols(DenseW{w.plew.value, w.plew.type}, B.ples.emb, B.ples.value, pd.n_embd, pd.emb_dim(), T);
                launch_ple_gate_norm(B.X, B.ples.key, B.ples.value, w.plew, pd, T, B.ples.gate, B.ples.gated,
                                     B.ples.normed, s);
                launch_ple_conv_add(B.X, B.ples.gated, B.ples.normed, w.plew.conv1d, ple_conv, pd, T, B.ples.conv, s);
                ck(cudaMemcpyAsync(win.ple_normed, B.ples.normed, (size_t)T * pd.hc_dim() * sizeof(float),
                                   cudaMemcpyDeviceToDevice, s),
                   "window PLE rows");
            }
            win_hc_mix(B.X, w.hc_attn, T, B.m, B.inj);
            if (w.recr) {
                gemv_cols_same_x(B.m, H, T, {{w.qkv, win.qkv[l], cfg.gdn_conv_dim},
                                             {w.zgate, win.z[l], cfg.gdn_value_dim},
                                             {w.beta, win.beta[l], cfg.ssm_dt_rank},
                                             {w.alpha, win.alpha[l], cfg.ssm_dt_rank}});
                GdnConvArgs ca;
                ca.dims = gdn_dims_from(cfg);
                ca.qkv = win.qkv[l];
                ca.qkv_stride = cfg.gdn_conv_dim;
                ca.conv_w = w.conv1d;
                ca.conv_state = gdn_conv[l];
                ca.out = win.conv;
                ca.T = T;
                ca.eps = cfg.norm_eps;
                ca.write_state = false;
                ck(launch_gdn_conv(ca, s), "launch_gdn_conv (batched window)");
                GdnDeltaArgs da;
                da.dims = ca.dims;
                da.ba_stride = cfg.ssm_dt_rank;
                da.z_stride = cfg.gdn_value_dim;
                da.qkv_conv = win.conv;
                da.beta_raw = win.beta[l];
                da.alpha_raw = win.alpha[l];
                da.dt_bias = w.dt_bias;
                da.ssm_a = w.ssm_a;
                da.z = win.z[l];
                da.norm_w = w.ssm_norm;
                da.state = gdn_state[l];
                da.out = win.out;
                da.T = T;
                da.eps = cfg.norm_eps;
                da.write_state = false;
                ck(launch_gdn_delta(da, s), "launch_gdn_delta (batched window)");
                gemv_cols(w.ssm_out, win.out, B.y, H, cfg.gdn_value_dim, T);
            } else {
                gemv_cols_same_x(B.m, H, T, {{w.wq, B.qf, 2 * nq}, {w.wk, B.kr, nkv}, {w.wv, B.vr, nkv}});
                // the raw keys land in the window's rows (re-appended at commit)
                launch_f32_gemv_cols(w.idx_k, B.m, win.keys[l], idh, H, T, idh, s);
                launch_f32_gemv_cols(w.idx_q, B.m, B.qidx, idn, H, T, idn, s);
                VerifyAttnArgs va;
                va.shape = ashape;
                va.q_full = B.qf;
                va.k_raw = B.kr;
                va.v_raw = B.vr;
                va.q_norm = w.q_norm;
                va.k_norm = w.k_norm;
                va.pos4 = B.pos4;
                va.cache = kv[l];
                va.q_out = B.q_out;
                va.gate_out = B.gate_out;
                va.k_out = B.k_out;
                va.out = B.attn_o;
                va.qshape = qshape;
                va.qsa = &qsa[l];
                va.idx_k_raw = win.keys[l];
                va.idx_q = B.qidx;
                va.idx_k_norm = w.idx_k_norm;
                va.idx_q_norm = w.idx_q_norm;
                va.scores = B.scores;
                va.score_cap = B.score_cap;
                va.cells = B.cells;
                va.n_sel = B.n_sel;
                va.p0 = p0;
                va.T = T;
                launch_verify_attn(va, s);
                gemv_cols(w.wo, B.attn_o, B.y, H, nq, T);
            }
            launch_hc_combine(B.X, B.y, B.inj, H, hc, T, s);
            win_hc_mix(B.X, w.hc_ffn, T, B.m2, B.inj2);
            // router: T rows, one readback (the shared expert runs meanwhile)
            launch_f32_gemv_cols(w.router, B.m2, B.rlog, NE, H, T, NE, s);
            launch_router_topk_rows(B.rlog, rp, T, B.eids, B.ew, s);
            ck(cudaMemcpyAsync(B.h_ids, B.eids, (size_t)NS * sizeof(int32_t), cudaMemcpyDeviceToHost, s), "ids D2H");
            ck(cudaEventRecord(B.ids_ev, s), "cudaEventRecord");
            const GGMLType gu = w.gu_type;   // the routed experts' x (q8_1, T columns), shared with the shared expert
            launch_dense_prepare_cols(gu, B.m2, H, T, B.xqx, s);
            gemv_cols_same_x(B.m2, H, T, {{w.sh_gate, B.sg, ffs}, {w.sh_up, B.su, ffs}}, &gu, B.xqx);
            launch_expert_silu_glu(B.sg, B.su, B.shh, T * ffs, s);
            gemv_cols(w.sh_down, B.shh, B.sh, H, ffs, T);
            launch_f32_gemv_cols(w.sh_gate_inp, B.m2, B.gl, 1, H, T, 1, s);
            {
                const auto tr = Clock::now();
                ck(cudaEventSynchronize(B.ids_ev), "router sync");
                router_sync_s += secs_since(tr);
            }
            // the union: distinct experts in first-routed order, each with its (token, slot) pairs
            int32_t uid[Engine::kMaxWindow * kMaxExpertUsed];
            int unc[Engine::kMaxWindow * kMaxExpertUsed] = {};
            int utok[Engine::kMaxWindow * kMaxExpertUsed][Engine::kMaxWindow];
            int uslot[Engine::kMaxWindow * kMaxExpertUsed][Engine::kMaxWindow];
            int nU = 0;
            for (int t = 0; t < T; ++t)
                for (int k = 0; k < nu; ++k) {
                    const int e = B.h_ids[t * nu + k];
                    if (e < 0 || e >= NE)
                        throw std::runtime_error("qwen4exp: router returned expert id " + std::to_string(e) + " at layer " +
                                                 std::to_string(l) + " (non-finite router logits?)");
                    for (int j = 0; j < k; ++j)
                        if (B.h_ids[t * nu + j] == e)
                            throw std::runtime_error("qwen4exp: router repeated expert " + std::to_string(e));
                    int u = 0;
                    while (u < nU && uid[u] != e) ++u;
                    if (u == nU) uid[nU++] = e;
                    utok[u][unc[u]] = t;
                    uslot[u][unc[u]] = t * nu + k;
                    ++unc[u];
                }
            const auto t_wait = Clock::now();
            streamer->begin_layer(l, uid, nU, nullptr);
            // arrival classes (as moe_layer): resident in VRAM, H2D queued (RAM tier), then the SSD reads
            char cls[Engine::kMaxWindow * kMaxExpertUsed];
            for (int u = 0; u < nU; ++u) {
                const ExpertRef& r = streamer->ref(u);
                cls[u] = r.uploaded ? (r.ready ? 1 : 0) : 2;
                ++lane_n[r.source == ExpertSource::Vram ? 0 : (r.source == ExpertSource::Ram ? 2 : 4)];
                if (r.source != ExpertSource::Vram) ++gpu_misses;
            }
            moe::ExpertGroup* gh = B.grp_h + (size_t)l * Engine::kMaxWindow * nu;
            const moe::ExpertGroup* gd = B.grp_d + (size_t)l * Engine::kMaxWindow * nu;
            int gpos[Engine::kMaxWindow * kMaxExpertUsed] = {}, ncls[3] = {};
            int np = 0;
            for (int c = 0; c < 3; ++c)
                for (int u = 0; u < nU; ++u) {
                    if (cls[u] != c) continue;
                    const ExpertRef& r = streamer->ref(u);
                    gh[np] = moe::ExpertGroup{};
                    gh[np].gate = r.dev + streamer->part_offset(l, 0);
                    gh[np].up = r.dev + streamer->part_offset(l, 1);
                    gh[np].down = r.dev + streamer->part_offset(l, 2);
                    gh[np].nc = unc[u];
                    for (int j = 0; j < unc[u]; ++j) {
                        gh[np].tok[j] = utok[u][j];
                        gh[np].slot[j] = uslot[u][j];
                    }
                    gpos[u] = np++;
                    ++ncls[c];
                }
            ck(cudaMemcpyAsync(B.grp_d + (size_t)l * Engine::kMaxWindow * nu, gh, (size_t)np * sizeof(moe::ExpertGroup),
                               cudaMemcpyHostToDevice, s),
               "groups H2D");
            const moe::ExpertKernels& xkl = xk[l];
            const moe::ExpertDims dims{H, ff};
            auto launch_groups = [&](int g0, int cnt) {
                if (cnt <= 0) return;
                moe::ExpertActs xa;
                xa.q8_1 = B.xqx;
                moe::expert_gate_up(xkl, gd + g0, cnt, T, xa, T, B.eh, NS, dims, s);
                if (moe::expert_down_f32h_supported(xkl, dims)) {
                    moe::expert_down_f32h(xkl, gd + g0, cnt, T, B.eh, NS, B.yd, dims, s);
                    return;
                }
                // h of every slot (slots not computed yet are rewritten before their own down)
                quant::quantize_q8_1(B.eh, B.xqh, ff, NS, s);
                moe::ExpertActs ha;
                ha.q8_1 = B.xqh;
                moe::expert_down(xkl, gd + g0, cnt, T, ha, NS, B.yd, dims, s);
            };
            launch_groups(0, ncls[0]);
            for (int u = 0; u < nU; ++u)
                if (cls[u] == 1) ck(cudaStreamWaitEvent(s, streamer->ref(u).ready, 0), "cudaStreamWaitEvent");
            launch_groups(ncls[0], ncls[1]);
            for (;;) {
                const auto tw = Clock::now();
                const int u = streamer->next_ready();
                ssd_wait_s += secs_since(tw);
                if (u < 0) break;
                if (cls[u] != 2) continue;   // launched above
                ck(cudaStreamWaitEvent(s, streamer->ref(u).ready, 0), "cudaStreamWaitEvent");
                launch_groups(gpos[u], 1);
                cls[u] = 3;
            }
            for (int u = 0; u < nU; ++u)
                if (cls[u] == 2) throw std::logic_error("qwen4exp: batched window expert never became usable");
            streamer->end_layer(s);
            expert_wait_s += secs_since(t_wait);
            // K6 per row in k order plus the gated shared expert (K8) as one launch: Q8a's ordered reduce,
            // the same expressions in the same order (first product, add_rn chain, then + sh * sigmoid)
            launch_prefill_moe_combine(B.ew, B.yd, B.pos_id, B.sh, B.gl, T, nu, H, B.ffn, s);
            launch_hc_combine(B.X, B.ffn, B.inj2, H, hc, T, s);
        }
        win_hc_mix(B.X, head_mix, T, B.res, nullptr);
        gemv_cols(w_out, B.res, win.logits, V, H, T);
        if (mtp)   // every row's final residual, for the block's cells at commit (Q7c)
            ck(cudaMemcpyAsync(mtp_rows, B.X, (size_t)T * HD * sizeof(float), cudaMemcpyDeviceToDevice, s),
               "MTP residual rows");
        ck(cudaMemcpyAsync(logits_d, win.logits + (size_t)(T - 1) * V, (size_t)V * sizeof(float),
                           cudaMemcpyDeviceToDevice, s),
           "window last logits");
        for (int t = 0; t < T; ++t) launch_argmax(win.logits + (size_t)t * V, V, amax_scratch, B.amax + t, s);
        ck(cudaMemcpyAsync(B.h_amax, B.amax, (size_t)T * sizeof(int32_t), cudaMemcpyDeviceToHost, s), "argmax D2H");
        ck(cudaGetLastError(), "batched window launch");
        ck(cudaStreamSynchronize(s), "batched window sync");
        if (ids)
            for (int t = 0; t < T; ++t) ids[t] = B.h_amax[t];
        n_past = p0 + T;
        st.step_seconds += secs_since(t0);
        st.ssd_wait_seconds += ssd_wait_s;
        st.gpu_misses += (uint64_t)gpu_misses;
        st.lane_vram += (uint64_t)lane_n[0];
        st.lane_ram_pcie += (uint64_t)lane_n[2];
        st.lane_ssd_gpu += (uint64_t)lane_n[4];
        st.win_batched++;
        poll_device();
    }

    void window(const int32_t* tokens, int T, int32_t* ids) {
        if (win.T > 0) throw std::logic_error("qwen4exp: window() while a verify window is open (commit first)");
        if (T < 1 || T > Engine::kMaxWindow) throw std::invalid_argument("qwen4exp: verify window size outside 1..5");
        if (n_past + T > opt.ctx) throw std::runtime_error("qwen4exp: context full");
        if (dumper.on) throw std::logic_error("qwen4exp: verify windows do not run with Q4X_DUMP");
        if (cfg.ple_layers.size() > 1) throw std::logic_error("qwen4exp: verify windows support one PLE layer");
        for (int t = 0; t < T; ++t)
            if (tokens[t] < 0 || tokens[t] >= cfg.vocab_size) throw std::runtime_error("qwen4exp: token id out of range");
        window_alloc();
        window_batched_note();
        win.p0 = n_past;
        win.T = T;
        std::copy(tokens, tokens + T, win.tokens);
        win.hasher = *hasher;
        ck(cudaMemcpyAsync(win.ple_saved, ple_conv, ple_conv_state_floats(pd) * sizeof(float), cudaMemcpyDeviceToDevice,
                           s),
           "window PLE save");
        for (int l = 0; l < cfg.n_layers; ++l)
            if (!L[l].recr) verify_attn_save(ashape, qshape, kv[l], qsa[l], n_past, T, win.save[l], s);
        if (window_batched_ok()) {
            window_batched(tokens, T, ids);
            return;
        }
        for (int t = 0; t < T; ++t) {
            win.t = t;
            try {
                step(tokens[t], false);
            } catch (...) {
                win.t = -1;
                throw;
            }
            ck(cudaMemcpyAsync(win.logits + (size_t)t * cfg.vocab_size, logits_d, (size_t)cfg.vocab_size * sizeof(float),
                               cudaMemcpyDeviceToDevice, s),
               "window logits");
            if (ids) ids[t] = argmax_of(logits_d);
        }
        win.t = -1;
    }

    void commit(int n_keep) {
        if (win.T == 0 || win.t >= 0) throw std::logic_error("qwen4exp: commit() without an open verify window");
        if (n_keep < 0 || n_keep > win.T) throw std::invalid_argument("qwen4exp: commit n_keep outside 0..T");
        const auto t0 = Clock::now();
        for (int l = 0; l < cfg.n_layers; ++l) {
            const LayerW& w = L[l];
            if (!w.recr) {
                verify_attn_commit(ashape, qshape, kv[l], qsa[l], win.save[l], win.keys[l], w.idx_k_norm, n_keep, s);
                continue;
            }
            // The window's arguments (gdn_layer), replayed over the first n_keep rows.
            GdnConvArgs ca;
            ca.dims = gdn_dims_from(cfg);
            ca.qkv = win.qkv[l];
            ca.qkv_stride = cfg.gdn_conv_dim;
            ca.conv_w = w.conv1d;
            ca.conv_state = gdn_conv[l];
            ca.out = win.conv;
            ca.T = win.T;
            ca.eps = cfg.norm_eps;
            ca.write_state = false;
            GdnDeltaArgs da;
            da.dims = ca.dims;
            da.ba_stride = cfg.ssm_dt_rank;
            da.z_stride = cfg.gdn_value_dim;
            da.qkv_conv = win.conv;
            da.beta_raw = win.beta[l];
            da.alpha_raw = win.alpha[l];
            da.dt_bias = w.dt_bias;
            da.ssm_a = w.ssm_a;
            da.z = win.z[l];
            da.norm_w = w.ssm_norm;
            da.state = gdn_state[l];
            da.out = win.out;
            da.T = win.T;
            da.eps = cfg.norm_eps;
            da.write_state = false;
            verify_gdn_commit(ca, da, n_keep, win.conv, win.out, s);
        }
        if (!cfg.ple_layers.empty()) verify_ple_commit(pd, ple_conv, win.ple_saved, win.ple_normed, n_keep, s);
        if (mtp) {   // the accepted rows' cells whose next token is now known (Q7c)
            if (n_keep >= 1 && mtp_cells == win.p0) {
                for (int t = 0; t + 1 < n_keep; ++t)
                    mtp->front(win.p0 + t, mtp_rows + (size_t)t * cfg.hc_mult * cfg.hidden, mtp_embed(win.tokens[t + 1]),
                               menv);
                mtp_cells = win.p0 + n_keep - 1;
                mtp_last_row = n_keep - 1;
            } else {
                mtp_last_row = -1;   // R at the new n_past - 1 is not kept: no draft until reset()
            }
        }
        *hasher = *win.hasher;
        if (n_keep > 0) {
            std::vector<int32_t> rows((size_t)n_keep * hasher->params().n_heads());
            hasher->hash(win.tokens, n_keep, rows.data());
        }
        ck(cudaStreamSynchronize(s), "commit sync");
        n_past = win.p0 + n_keep;
        win.T = 0;
        st.tokens += (uint64_t)n_keep;
        const auto tc = Clock::now();
        streamer->commit_tokens(n_keep);   // the swap cadence counts accepted tokens only
        st.swap_seconds += secs_since(tc);
        st.step_seconds += secs_since(t0);
    }

    void reset() {
        const GdnDims gd = gdn_dims_from(cfg);
        win.T = 0;
        win.t = -1;
        ck(cudaStreamSynchronize(s), "reset sync");
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (L[l].recr) {
                ck(cudaMemsetAsync(gdn_conv[l], 0, gdn_conv_state_floats(gd) * sizeof(float), s), "reset GDN conv");
                ck(cudaMemsetAsync(gdn_state[l], 0, gdn_state_floats(gd) * sizeof(float), s), "reset GDN state");
            } else {
                const size_t n = (size_t)cfg.n_head_kv * opt.ctx * cfg.head_dim_k * sizeof(__half);
                ck(cudaMemsetAsync(kv[l].k, 0, n, s), "reset K");
                ck(cudaMemsetAsync(kv[l].v, 0, n, s), "reset V");
                QsaLayerState& q = qsa[l];
                ck(cudaMemsetAsync(q.k_ring, 0, (size_t)qshape.kpool * qshape.head_dim * sizeof(float), s), "reset QSA ring");
                ck(cudaMemsetAsync(q.pooled, 0, (size_t)q.max_pools * qshape.head_dim * sizeof(float), s), "reset QSA pools");
                q.n_tokens = 0;
            }
        }
        ck(cudaMemsetAsync(ple_conv, 0, ple_conv_state_floats(pd) * sizeof(float), s), "reset PLE conv");
        ck(cudaStreamSynchronize(s), "reset sync");
        hasher->reset();
        n_past = 0;
        mtp_cells = 0;
        mtp_last_row = -1;
        prefix.at = -1;   // the KV cells below the snapshot are gone
    }

    // Engine::recover: what an exception thrown anywhere in a step can leave behind.
    void recover() {
        if (s && capture_i != kNoCapture) {   // a launcher threw inside a capture
            cudaGraph_t g = nullptr;
            if (cudaStreamEndCapture(s, &g) == cudaSuccess && g) (void)cudaGraphDestroy(g);
            capture_i = kNoCapture;
        }
        ck(cudaDeviceSynchronize(), "recover sync");   // every stream that read the open batch is idle
        if (streamer) streamer->cancel_batch();
        // A router launch the host did not count (or counted without the launch) would leave every
        // later mailbox read out of step: the host counts restart from the device counters.
        int32_t c = 0;
        if (mail.counter) {
            ck(cudaMemcpy(&c, mail.counter, sizeof c, cudaMemcpyDeviceToHost), "recover router counter");
            router_seq = (uint32_t)c;
        }
        if (pmail.counter) {
            ck(cudaMemcpy(&c, pmail.counter, sizeof c, cudaMemcpyDeviceToHost), "recover prediction counter");
            pf.resync((uint32_t)c);
        }
        dumping = false;
        reset();
    }

    // Q4X_FAULT_FILE (test hook): throws at `where` once, when the file names it.
    void fault_point(const char* where) {
        if (opt.fault_file.empty()) return;
        FILE* f = std::fopen(opt.fault_file.c_str(), "r");
        if (!f) return;
        char b[16] = {};
        size_t n = std::fread(b, 1, sizeof b - 1, f);
        std::fclose(f);
        while (n && (b[n - 1] == '\n' || b[n - 1] == ' ')) b[--n] = 0;
        if (std::strcmp(b, where) != 0) return;
        std::remove(opt.fault_file.c_str());
        throw std::runtime_error(std::string("qwen4exp: injected fault at ") + where + " (Q4X_FAULT_FILE)");
    }

    // ---- prefix snapshot (srv) -----------------------------------------------------------------
    // Copies every state that later positions overwrite in place: GDN conv and state, each QSA ring
    // and its count, the PLE conv history and the host n-gram hasher, plus the MTP block's cells
    // [0, mtp_cells) and its last residual (Q7c: the block is caught up to n_past - 1 after a
    // prefill chunk). The KV cells and the pooled indexer keys of positions below n_past are written
    // once and never again before the next reset(), so restore_prefix() at the same n_past
    // continues bitwise as if those positions had just been run.
    //
    // The MTP part is O(positions) (2 * n_head_kv * head_dim_k * 2 bytes per cell) and is bounded by
    // Q4X_MTP_PREFIX_MB. When it does not fit, or when there is no residual at n_past - 1, the
    // snapshot keeps the trunk states and drops the MTP part (mtp_cells = -1): restore_prefix()
    // then reports a miss and the request prefills fully. Correctness before speed: a snapshot
    // without MTP is an honest cache miss, never a partial context.
    void prefix_copy(bool save) {
        if (win.T > 0) throw std::logic_error("qwen4exp: prefix snapshot while a verify window is open");
        const int NL = cfg.n_layers;
        const GdnDims gd = gdn_dims_from(cfg);
        if (prefix.conv.empty()) {
            prefix.conv.assign(NL, nullptr);
            prefix.state.assign(NL, nullptr);
            prefix.ring.assign(NL, nullptr);
            prefix.qsa_tokens.assign(NL, 0);
            for (int l = 0; l < NL; ++l) {
                if (L[l].recr) {
                    prefix.conv[l] = halloc<float>(gdn_conv_state_floats(gd));
                    prefix.state[l] = halloc<float>(gdn_state_floats(gd));
                } else {
                    prefix.ring[l] = halloc<float>((size_t)qshape.kpool * qshape.head_dim);
                }
            }
            prefix.ple = halloc<float>(ple_conv_state_floats(pd));
        }
        ck(cudaStreamSynchronize(s), "prefix sync");
        const auto kind = save ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
        auto cp = [&](float* dev, float* host, size_t n, const char* what) {
            ck(cudaMemcpyAsync(save ? (void*)host : (void*)dev, save ? (const void*)dev : (const void*)host,
                               n * sizeof(float), kind, s),
               what);
        };
        for (int l = 0; l < NL; ++l) {
            if (L[l].recr) {
                cp(gdn_conv[l], prefix.conv[l], gdn_conv_state_floats(gd), "prefix GDN conv");
                cp(gdn_state[l], prefix.state[l], gdn_state_floats(gd), "prefix GDN state");
            } else {
                cp(qsa[l].k_ring, prefix.ring[l], (size_t)qshape.kpool * qshape.head_dim, "prefix QSA ring");
                if (save) prefix.qsa_tokens[l] = qsa[l].n_tokens;
                else qsa[l].n_tokens = prefix.qsa_tokens[l];
            }
        }
        cp(ple_conv, prefix.ple, ple_conv_state_floats(pd), "prefix PLE conv");
        // MTP (Q7c): cell c holds the K/V front() appended for position c, and mtp_rows[mtp_last_row]
        // is the final residual at n_past - 1. Both are copied as they are; restore puts the residual
        // at row 0, where prefill's catch-up (q4x_prefill.h) and mtp_draft() read it.
        const size_t kHd = (size_t)cfg.hc_mult * cfg.hidden;   // floats of one residual row
        const size_t kPerCell = (size_t)cfg.n_head_kv * cfg.head_dim_k;   // __half per K (or V) cell
        if (save) {
            prefix.mtp_cells = -1;
            if (mtp) {
                if (mtp_last_row < 0 || mtp_cells != n_past - 1) {
                    if (opt.verbose)
                        fprintf(stderr,
                                "qwen4exp: prefix snapshot at %d: no MTP residual at n_past - 1: saved without MTP "
                                "(the request will prefill fully)\n",
                                n_past);
                } else {
                    const uint64_t bytes = 2ull * (uint64_t)mtp_cells * kPerCell * sizeof(__half) + kHd * sizeof(float);
                    const uint64_t budget = (uint64_t)opt.mtp_prefix_max_mb << 20;
                    if (bytes > budget) {
                        fprintf(stderr,
                                "qwen4exp: prefix snapshot at %d: MTP state %d cells, %.1f MB (%zu B/position) over "
                                "Q4X_MTP_PREFIX_MB=%d: saved without MTP, the request prefills fully\n",
                                n_past, mtp_cells, (double)bytes / 1e6, 2 * kPerCell * sizeof(__half),
                                opt.mtp_prefix_max_mb);
                    } else {
                        prefix.mtp_k.resize((size_t)mtp_cells * kPerCell);
                        prefix.mtp_v.resize((size_t)mtp_cells * kPerCell);
                        prefix.mtp_r.resize(kHd);
                        ck(cudaMemcpyAsync(prefix.mtp_k.data(), mtp->kv().k, prefix.mtp_k.size() * sizeof(__half),
                                           cudaMemcpyDeviceToHost, s),
                           "prefix MTP K");
                        ck(cudaMemcpyAsync(prefix.mtp_v.data(), mtp->kv().v, prefix.mtp_v.size() * sizeof(__half),
                                           cudaMemcpyDeviceToHost, s),
                           "prefix MTP V");
                        ck(cudaMemcpyAsync(prefix.mtp_r.data(), mtp_rows + (size_t)mtp_last_row * kHd,
                                           kHd * sizeof(float), cudaMemcpyDeviceToHost, s),
                           "prefix MTP residual");
                        prefix.mtp_cells = mtp_cells;
                        if (opt.verbose)
                            fprintf(stderr,
                                    "qwen4exp: prefix snapshot at %d: MTP %d cells, %.1f MB (%.0f B/position), "
                                    "budget %d MB\n",
                                    n_past, mtp_cells, (double)bytes / 1e6, (double)(2 * kPerCell * sizeof(__half)),
                                    opt.mtp_prefix_max_mb);
                    }
                }
            }
        } else if (mtp) {
            if (prefix.mtp_cells < 0)
                throw std::logic_error("qwen4exp: prefix restore without an MTP state (restore_prefix must be a miss)");
            // The snapshot is the only source of these cells: clear them first, so a short or broken
            // copy can never leave the previous request's K/V behind (the restore is self-contained).
            const size_t bytes = (size_t)prefix.mtp_cells * kPerCell * sizeof(__half);
            ck(cudaMemsetAsync(mtp->kv().k, 0, bytes, s), "prefix MTP K clear");
            ck(cudaMemsetAsync(mtp->kv().v, 0, bytes, s), "prefix MTP V clear");
            ck(cudaMemcpyAsync(mtp->kv().k, prefix.mtp_k.data(), bytes, cudaMemcpyHostToDevice, s), "prefix MTP K");
            ck(cudaMemcpyAsync(mtp->kv().v, prefix.mtp_v.data(), bytes, cudaMemcpyHostToDevice, s), "prefix MTP V");
            ck(cudaMemcpyAsync(mtp_rows, prefix.mtp_r.data(), kHd * sizeof(float), cudaMemcpyHostToDevice, s),
               "prefix MTP residual");
            mtp_cells = prefix.mtp_cells;
            mtp_last_row = 0;
            // mtp_slot only indexes the embedding staging ring, with nothing in flight here.
        }
        ck(cudaStreamSynchronize(s), "prefix sync");
        if (save) {
            prefix.hasher = *hasher;
            prefix.at = n_past;
        } else {
            *hasher = *prefix.hasher;
            n_past = prefix.at;
        }
    }

    // ---- MTP (Q7c) -----------------------------------------------------------------------------
    // The token's embedding row on the device (as step() makes it), in its own staging slot: the
    // slots cycle, and fewer than kMtpEmbSlots are in flight between two syncs.
    const float* mtp_embed(int32_t token) {
        if (token < 0 || token >= cfg.vocab_size) throw std::runtime_error("qwen4exp: MTP token id out of range");
        const int H = cfg.hidden, k = mtp_slot;
        mtp_slot = (mtp_slot + 1) % kMtpEmbSlots;
        float* dst = memb_d + (size_t)k * H;
        const uint8_t* row = tok_embd_host + (size_t)token * tok_row_bytes;
        if (tok_type != GGMLType::Q8_0) {
            uint8_t* hr = h_mrow + (size_t)k * tok_row_bytes;
            std::memcpy(hr, row, tok_row_bytes);
            ck(cudaMemcpyAsync(mrow_d + (size_t)k * tok_row_bytes, hr, tok_row_bytes, cudaMemcpyHostToDevice, s),
               "MTP embd row H2D");
            launch_dequant_rows_f32(tok_type, mrow_d + (size_t)k * tok_row_bytes, H, 1.0f, dst, s);
            return dst;
        }
        float* he = h_memb + (size_t)k * H;
        for (int b = 0; b < H / 32; ++b) {
            const uint8_t* blk = row + (size_t)b * 34;
            uint16_t dbits;
            std::memcpy(&dbits, blk, 2);
            const float d = fp16_to_fp32_host(dbits);
            const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
            for (int j = 0; j < 32; ++j) he[b * 32 + j] = (float)q[j] * d;
        }
        ck(cudaMemcpyAsync(dst, he, (size_t)H * sizeof(float), cudaMemcpyHostToDevice, s), "MTP embd H2D");
        return dst;
    }

    int mtp_draft(int32_t next, int max_n, int32_t* drafts, float* probs) {
        if (!mtp) throw std::logic_error("qwen4exp: mtp_draft without a loaded MTP head");
        if (win.T > 0) throw std::logic_error("qwen4exp: mtp_draft while a verify window is open");
        if (n_past < 1 || mtp_last_row < 0 || mtp_cells != n_past - 1)
            throw std::logic_error("qwen4exp: mtp_draft: the block is not caught up to n_past - 1");
        const auto t0 = Clock::now();
        const int HD = cfg.hc_mult * cfg.hidden;
        int n = 0;
        int32_t tok = next;
        for (int j = 0; j < max_n && n_past - 1 + j < opt.ctx; ++j) {
            const int cell = n_past - 1 + j;
            mtp->front(cell, j == 0 ? mtp_rows + (size_t)mtp_last_row * HD : mtp->R(), mtp_embed(tok), menv);
            mtp->rest(cell, menv);
            ck(cudaMemcpyAsync(h_mout, mtp->out_id(), sizeof(int32_t), cudaMemcpyDeviceToHost, s), "MTP id D2H");
            ck(cudaMemcpyAsync(h_mout + 1, mtp->out_prob(), sizeof(float), cudaMemcpyDeviceToHost, s), "MTP prob D2H");
            ck(cudaStreamSynchronize(s), "MTP draft sync");
            if (j == 0) mtp_cells = n_past;   // cell n_past - 1 is real; later cells are the chain's
            const int32_t id = h_mout[0];
            float p;
            std::memcpy(&p, h_mout + 1, sizeof p);
            // Strata's window rule (spec/window_rule.hpp choose_window): a draft is offered while its
            // probability is >= min-p; the first one below ends the chain and is not offered.
            if (id < 0 || id >= cfg.vocab_size || p < opt.mtp_min_p) break;
            drafts[n] = id;
            if (probs) probs[n] = p;
            ++n;
            tok = id;
        }
        st.mtp_rounds++;
        st.mtp_steps += (uint64_t)n;
        st.mtp_seconds += secs_since(t0);
        return n;
    }
};

Engine::Engine(const GGUFLoader& loader, const Config& cfg, const Inventory& inv, const EngineOptions& opt)
    : impl_(std::make_unique<Impl>(loader, cfg, inv, opt)) {
    impl_->init();
}

Engine::~Engine() = default;

void Engine::step(int32_t token, bool dump) { impl_->step(token, dump); }
void Engine::prefill(const int32_t* ids, int n, float* logits_all, bool dump) {
    prefill_run(*impl_, ids, n, logits_all, dump);
}
int Engine::n_past() const { return impl_->n_past; }
void Engine::reset() { impl_->reset(); }
void Engine::recover() { impl_->recover(); }
void Engine::save_prefix() { impl_->prefix_copy(true); }
bool Engine::restore_prefix() {
    if (impl_->prefix.at < 0) return false;
    // A snapshot whose MTP part was dropped (over budget, or no residual) cannot resume a context
    // with a head loaded: the caller resets and prefills fully (an honest miss).
    if ((impl_->mtp != nullptr) != (impl_->prefix.mtp_cells >= 0)) {
        if (impl_->opt.verbose)
            fprintf(stderr, "qwen4exp: prefix snapshot at %d has no MTP state for this head: cache miss\n",
                    impl_->prefix.at);
        return false;
    }
    impl_->prefix_copy(false);
    return true;
}
int Engine::prefix_n_past() const { return impl_->prefix.at; }
void Engine::window(const int32_t* tokens, int T, int32_t* ids) { impl_->window(tokens, T, ids); }
void Engine::commit(int n_keep) { impl_->commit(n_keep); }
int Engine::mtp_depth() const { return impl_->mtp ? impl_->opt.plan.mtp_depth : 0; }
int Engine::mtp_draft(int32_t next, int max_n, int32_t* drafts, float* probs) {
    return impl_->mtp_draft(next, max_n, drafts, probs);
}

void Engine::window_logits(int t, float* host) const {
    if (t < 0 || t >= kMaxWindow || !impl_->win.alloc) throw std::invalid_argument("qwen4exp: window row");
    ck(cudaMemcpy(host, impl_->win.logits + (size_t)t * impl_->cfg.vocab_size,
                  (size_t)impl_->cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost),
       "window logits D2H");
}
int Engine::vocab() const { return impl_->cfg.vocab_size; }

void Engine::logits(float* host) const {
    ck(cudaMemcpy(host, impl_->logits_d, (size_t)impl_->cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost),
       "logits D2H");
}

int32_t Engine::argmax() const {
    Impl& I = *impl_;
    launch_argmax(I.logits_d, I.cfg.vocab_size, I.amax_scratch, I.amax_idx, I.s);
    ck(cudaMemcpyAsync(I.h_small, I.amax_idx, sizeof(int32_t), cudaMemcpyDeviceToHost, I.s), "argmax D2H");
    ck(cudaStreamSynchronize(I.s), "argmax sync");
    return I.h_small[0];
}

bool Engine::write_learned_profile(std::string* err) const { return impl_->write_learned_profile(err); }

void Engine::dump_end_chunk() {
    if (impl_->dumper.on) impl_->dumper.end_chunk();
}

void Engine::dump_finish(const std::vector<int>& prompt_ids, const std::vector<int>& gen_ids) {
    Impl& I = *impl_;
    if (!I.dumper.on) return;
    const char* mode = !I.act.enabled ? "off" : I.act.order == Q8DotOrder::Avx2 ? "avx2" : "generic";
    I.dumper.finish(I.ld.shard_path(0), I.opt.ctx, prompt_ids, gen_ids, mode);
    if (I.forcer.on)
        fprintf(stderr, "qwen4exp: Q4X_FORCE: %zu tensor rows replaced by %s\n", I.forcer.forced, I.forcer.dir.c_str());
}

EngineStats Engine::stats() const {
    Impl& I = *impl_;
    EngineStats e = I.st;
    const StoreStats ss = I.streamer->stats();
    const ReaderStats rs = I.reader->stats();
    e.vram_hits = ss.vram_hits - I.st_base.vram_hits;
    e.ram_hits = ss.ram_hits - I.st_base.ram_hits;
    e.nvme_misses = ss.nvme_misses - I.st_base.nvme_misses;
    e.h2d_bytes = ss.h2d_bytes - I.st_base.h2d_bytes;
    e.swap_rounds = ss.swap_rounds - I.st_base.swap_rounds;
    e.swaps = ss.swaps - I.st_base.swaps;
    e.swap_reads = ss.swap_reads - I.st_base.swap_reads;
    const PrefetchStats& ps = I.pf.stats();
    e.pf_layers = ps.layers - I.pf_base.layers;
    e.pf_taken = ps.taken - I.pf_base.taken;
    e.pf_ids = ps.ids - I.pf_base.ids;
    e.pf_hits = ps.hits - I.pf_base.hits;
    e.pf_miss_ids = ps.miss_ids - I.pf_base.miss_ids;
    e.pf_miss_hits = ps.miss_hits - I.pf_base.miss_hits;
    e.pf_issued = ss.prefetch_issued - I.st_base.prefetch_issued;
    e.pf_skipped = ss.prefetch_skipped - I.st_base.prefetch_skipped;
    e.pf_dropped = ss.prefetch_dropped - I.st_base.prefetch_dropped;
    e.pf_demand_waits = ss.demand_waits_on_prefetch - I.st_base.demand_waits_on_prefetch;
    e.pf_promoted = ss.prefetch_promoted - I.st_base.prefetch_promoted;
    e.read_bytes = rs.bytes - I.rd_base.bytes;
    e.reader_busy_seconds = rs.busy_seconds - I.rd_base.busy_seconds;
    e.pinned_bytes = std::max(I.st.pinned_bytes, I.pinned_bytes);
    e.engine_vram_bytes = I.dev_bytes;
    return e;
}

void Engine::mark_stats() {
    Impl& I = *impl_;
    I.st.tokens = 0;
    I.st.step_seconds = I.st.io_wait_seconds = I.st.ple_seconds = 0;
    I.st.ssd_wait_seconds = I.st.cpu_lane_seconds = I.st.host_gap_seconds = I.st.dense_issue_seconds = 0;
    I.st.graph_launches = 0;
    I.st.cpu_experts = I.st.gpu_misses = 0;
    I.st.lane_vram = I.st.lane_ram_cpu = I.st.lane_ram_pcie = I.st.lane_ssd_cpu = I.st.lane_ssd_gpu = 0;
    I.st.cpu_lane_bytes = 0;
    I.st.swap_seconds = 0;
    I.st.ple_rows = I.st.ple_lru_hits = 0;
    I.st.tail_skipped = 0;
    I.st.mtp_rounds = I.st.mtp_steps = 0;
    I.st.win_batched = 0;
    I.st.mtp_seconds = 0;
    I.st_base = I.streamer->stats();
    I.rd_base = I.reader->stats();
    I.pf_base = I.pf.stats();
}

std::string Engine::stats_line() const {
    const EngineStats e = stats();
    const double acc = (double)(e.vram_hits + e.ram_hits + e.nvme_misses);
    auto pct = [&](uint64_t v) { return acc > 0 ? 100.0 * (double)v / acc : 0.0; };
    const double sp_tok = e.tokens ? e.step_seconds / (double)e.tokens : 0.0;
    const int threads = impl_->reader->threads();
    const double gbps_wall = e.step_seconds > 0 ? e.read_bytes / 1e9 / e.step_seconds : 0.0;
    const double gbps_busy = e.reader_busy_seconds > 0 ? e.read_bytes / 1e9 / (e.reader_busy_seconds / threads) : 0.0;
    const long hwm_kb = proc_status_kb("VmHWM");
    const double nt = e.tokens ? (double)e.tokens : 1.0;
    const double per_layer = nt * (double)impl_->cfg.n_layers;
    // Effective PCIe share per expert pair (Q4X_MISS_SHARE=auto: the current one).
    std::string shares;
    for (int p = 0; p < platform::kExpertPairs; ++p) {
        for (int l = 0; l < impl_->cfg.n_layers; ++l) {
            if (cpu_expert_pair(impl_->L[l].gu_type, impl_->L[l].down_type) != p) continue;
            char b[64];
            snprintf(b, sizeof b, "%s%s %.2f", shares.empty() ? "" : ", ", platform::expert_pair_name(p), impl_->share[l]);
            shares += b;
            break;
        }
    }
    const double lane_all = (double)(e.lane_vram + e.lane_ram_cpu + e.lane_ram_pcie + e.lane_ssd_cpu + e.lane_ssd_gpu);
    auto lp = [&](uint64_t v) { return lane_all > 0 ? 100.0 * (double)v / lane_all : 0.0; };
    char lanes[1280];
    snprintf(lanes, sizeof(lanes),
             "lanes: split %s (PCIe share %s), work %.1f ms/token, SSD wait %.1f ms/token, routed experts VRAM %.1f%% | "
             "RAM-CPU %.1f%% | RAM-PCIe %.1f%% | SSD-CPU %.1f%% | SSD-GPU %.1f%%, CPU lane %.1f ms/token (%.1f "
             "experts/token, pool %.1f GB/s), GPU-lane misses %.1f/token, host gap %.1f us/layer (%.1f%% of the token), dense segments issued in "
             "%.2f ms/token (%.1f graphs/token), swaps %llu in %llu rounds (%llu read from the file), swap boundary "
             "%.2f ms/token | ",
             moe::split_name(impl_->split), shares.c_str(), (e.step_seconds - e.ssd_wait_seconds) / nt * 1e3,
             e.ssd_wait_seconds / nt * 1e3, lp(e.lane_vram), lp(e.lane_ram_cpu), lp(e.lane_ram_pcie), lp(e.lane_ssd_cpu),
             lp(e.lane_ssd_gpu), e.cpu_lane_seconds / nt * 1e3, (double)e.cpu_experts / nt,
             e.cpu_lane_seconds > 0 ? (double)e.cpu_lane_bytes / 1e9 / e.cpu_lane_seconds : 0.0,
             (double)e.gpu_misses / nt, e.host_gap_seconds / per_layer * 1e6,
             e.step_seconds > 0 ? 100.0 * e.host_gap_seconds / e.step_seconds : 0.0, e.dense_issue_seconds / nt * 1e3,
             (double)e.graph_launches / nt, (unsigned long long)e.swaps, (unsigned long long)e.swap_rounds,
             (unsigned long long)e.swap_reads, e.swap_seconds / nt * 1e3);
    // Q10's precision: share of the predicted ids routed at the predicted layer (all / outside VRAM).
    char pfs[1024] = "";
    if (impl_->prefetch_on)
        snprintf(pfs, sizeof pfs,
                 "prefetch: %llu of %llu predictions in time, precision %.3f (outside VRAM %.3f of %llu ids), "
                 "reads issued %llu, skipped %llu, dropped %llu, demand waits on a prefetch %llu (requests promoted %llu) | ",
                 (unsigned long long)e.pf_taken, (unsigned long long)e.pf_layers,
                 e.pf_ids ? (double)e.pf_hits / (double)e.pf_ids : 0.0,
                 e.pf_miss_ids ? (double)e.pf_miss_hits / (double)e.pf_miss_ids : 0.0,
                 (unsigned long long)e.pf_miss_ids, (unsigned long long)e.pf_issued, (unsigned long long)e.pf_skipped,
                 (unsigned long long)e.pf_dropped, (unsigned long long)e.pf_demand_waits,
                 (unsigned long long)e.pf_promoted);
    if (impl_->prefetch_on) {   // y7: precision outside VRAM by prediction rank, this phase
        const PrefetchStats& ps = impl_->pf.stats();
        std::string r = "precision outside VRAM by rank";
        for (int k = 0; k < 16; ++k) {
            const uint64_t n = ps.rank_miss_ids[k] - impl_->pf_base.rank_miss_ids[k];
            if (!n) continue;
            char b[24];
            snprintf(b, sizeof b, " %.2f", (double)(ps.rank_miss_hits[k] - impl_->pf_base.rank_miss_hits[k]) / (double)n);
            r += b;
        }
        r += " | ";
        strncat(pfs, r.c_str(), sizeof pfs - strlen(pfs) - 1);
    }
    // A1: the approximate modes in force (none: exact).
    std::string apx = approximate_modes(impl_->opt);
    if (!apx.empty()) {
        char b[160];
        snprintf(b, sizeof b, " (tail-skipped %.2f experts/token, %zu hc projections Q8_0)",
                 (double)e.tail_skipped / nt, e.hc_q8_tensors);
        apx = "approximate: " + apx + b + " | ";
    }
    // Q7c: the MTP draft chains (host time outside step_seconds).
    char mts[256] = "";
    if (impl_->mtp)
        snprintf(mts, sizeof mts, "mtp: depth %d, %llu chains, %.2f drafts/chain, draft %.2f ms/chain, %llu batched windows | ",
                 impl_->opt.plan.mtp_depth, (unsigned long long)e.mtp_rounds,
                 e.mtp_rounds ? (double)e.mtp_steps / (double)e.mtp_rounds : 0.0,
                 e.mtp_rounds ? e.mtp_seconds / (double)e.mtp_rounds * 1e3 : 0.0, (unsigned long long)e.win_batched);
    apx = mts + apx;
    char buf[3400];
    snprintf(buf, sizeof(buf),
             "q4x stats: tokens %llu, %.3f s/token (%.2f tok/s), router-sync+expert-wait %.3f s/token, ple %.4f s/token | %s%s%s"
             "experts: VRAM hit %.1f%%, RAM hit %.1f%%, NVMe miss %.1f%% (%llu accesses) | "
             "NVMe %.2f GB read, %.2f GB/s over decode wall, %.2f GB/s per busy reader set (%d readers) | "
             "H2D %.2f GB | PLE rows %llu (LRU hits %llu) | "
             "VRAM: engine %.2f GB (resident %.2f GB, expert tier %zu slots), device used peak %.2f GB "
             "(this process %.2f at the tier, peak %.2f; others %.2f before the tier) | "
             "pinned RAM %.2f GiB (expert tier %zu slots), process RSS peak %.2f GiB",
             (unsigned long long)e.tokens, sp_tok, sp_tok > 0 ? 1.0 / sp_tok : 0.0,
             e.tokens ? e.io_wait_seconds / (double)e.tokens : 0.0,
             e.tokens ? e.ple_seconds / (double)e.tokens : 0.0, apx.c_str(), lanes, pfs, pct(e.vram_hits), pct(e.ram_hits),
             pct(e.nvme_misses), (unsigned long long)acc, e.read_bytes / 1e9, gbps_wall, gbps_busy, threads,
             e.h2d_bytes / 1e9, (unsigned long long)e.ple_rows, (unsigned long long)e.ple_lru_hits,
             e.engine_vram_bytes / 1e9, e.resident_bytes / 1e9, e.vram_tier_slots, e.device_used_peak / 1e9,
             e.engine_own_at_tier / 1e9, e.engine_own_peak / 1e9, e.others_at_tier / 1e9, e.pinned_bytes / 1073741824.0,
             e.ram_tier_slots, hwm_kb > 0 ? hwm_kb / 1048576.0 : -1.0);
    return buf;
}

} // namespace nt::q4x
