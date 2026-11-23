// Hardware probe (DESIGN-v2b 3.1, 9). Owner: S1.
//
// The CPU Q8_0 expert rate uses a probe-local Q8_0 x Q8_0 dot modelled on ggml-cpu's AVX2
// ggml_vec_dot_q8_0_q8_0 (llama.cpp ggml/src/ggml-cpu/arch/x86/quants.c, MIT, Copyright (c) 2023-2026
// The ggml authors). It times throughput only; the exact kernels are S2's (src/quant/cpu).

#include "hw_probe.h"

#include "model/qwen4exp/q4x_reader.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <thread>
#include <utility>

#include <pthread.h>
#include <sched.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#include <immintrin.h>
#define NT_PROBE_AVX2 1
#endif

namespace nt::platform {

namespace rd = nt::q4x;   // the engine's O_DIRECT reader pool (moves to nt::io with S8a)

namespace {

using Clock = std::chrono::steady_clock;
double secs_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string trim(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.pop_back();
    size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
    return s.substr(i);
}

// ---------------------------------------------------------------- host facts

struct Cpus {
    std::vector<int> logical;   // the process's CPU set
    std::vector<int> one_per_core;   // first logical CPU of each physical core in the set
};

Cpus read_cpus() {
    Cpus c;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) return c;
    std::set<std::pair<int, int>> seen;
    for (int i = 0; i < CPU_SETSIZE; ++i) {
        if (!CPU_ISSET(i, &set)) continue;
        c.logical.push_back(i);
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(i) + "/topology/";
        const std::string core = trim(read_file(base + "core_id")), pkg = trim(read_file(base + "physical_package_id"));
        const std::pair<int, int> id{pkg.empty() ? 0 : std::atoi(pkg.c_str()), core.empty() ? i : std::atoi(core.c_str())};
        if (seen.insert(id).second) c.one_per_core.push_back(i);
    }
    return c;
}

std::string cpu_model_name() {
    std::istringstream in(read_file("/proc/cpuinfo"));
    std::string line;
    while (std::getline(in, line))
        if (line.rfind("model name", 0) == 0) {
            const size_t p = line.find(':');
            if (p != std::string::npos) return trim(line.substr(p + 1));
        }
    return "unknown";
}

void read_meminfo(uint64_t* total, uint64_t* avail) {
    std::istringstream in(read_file("/proc/meminfo"));
    std::string k;
    uint64_t v = 0;
    std::string unit;
    *total = *avail = 0;
    while (in >> k >> v >> unit) {
        if (k == "MemTotal:") *total = v * 1024;
        else if (k == "MemAvailable:") *avail = v * 1024;
    }
}

std::string cgroup_path(const std::string& proc_self_cgroup) {
    std::istringstream in(proc_self_cgroup);
    std::string line;
    while (std::getline(in, line))
        if (line.rfind("0::", 0) == 0) return trim(line.substr(3));
    return {};
}

// Directories from the process's cgroup up to (not including) the root.
std::vector<std::string> cgroup_dirs(const std::string& root, const std::string& proc_self_cgroup) {
    std::vector<std::string> dirs;
    std::string p = cgroup_path(proc_self_cgroup);
    while (!p.empty() && p != "/") {
        dirs.push_back(root + p);
        const size_t s = p.find_last_of('/');
        p = s == std::string::npos ? std::string() : p.substr(0, s);
    }
    return dirs;
}

std::string bus_id(int domain, int bus, int dev) {
    char b[32];
    std::snprintf(b, sizeof b, "%04x:%02x:%02x.0", domain, bus, dev);
    return b;
}

struct GpuInfo {
    bool ok = false;
    std::string name, pci;
};

GpuInfo gpu_info() {
    GpuInfo g;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) return g;
    int dev = 0;
    cudaDeviceProp prop;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return g;
    g.ok = true;
    g.name = prop.name;
    g.pci = bus_id(prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
    return g;
}

std::string block_dev_of(const std::string& file) {
    struct stat st;
    if (file.empty() || stat(file.c_str(), &st) != 0) return {};
    const std::string link = "/sys/dev/block/" + std::to_string(major(st.st_dev)) + ":" + std::to_string(minor(st.st_dev));
    char buf[PATH_MAX];
    if (realpath(link.c_str(), buf) == nullptr)
        return "dev" + std::to_string(major(st.st_dev)) + ":" + std::to_string(minor(st.st_dev));
    std::string p = buf;
    struct stat ps;
    if (stat((p + "/partition").c_str(), &ps) == 0) p = p.substr(0, p.find_last_of('/'));   // the whole disk
    return p.substr(p.find_last_of('/') + 1);
}

bool cpu_has_avx2() {
#if defined(__x86_64__) || defined(__i386__)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#else
    return false;
#endif
}

bool cpu_has_avx512() {
#if defined(__x86_64__) || defined(__i386__)
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vnni") &&
           __builtin_cpu_supports("avx512vbmi") && __builtin_cpu_supports("bmi2");
#else
    return false;
#endif
}

// Runs fn(tid) on one thread per CPU in `cpus` (the calling thread takes cpus[0]), started together.
// The caller's affinity is restored afterwards.
template <class Fn>
void run_pinned(const std::vector<int>& cpus, Fn fn) {
    const int n = (int) cpus.size();
    if (n == 0) { fn(0); return; }
    cpu_set_t saved;
    const bool have_saved = pthread_getaffinity_np(pthread_self(), sizeof saved, &saved) == 0;
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    auto body = [&](int tid) {
        cpu_set_t s;
        CPU_ZERO(&s);
        CPU_SET(cpus[tid], &s);
        pthread_setaffinity_np(pthread_self(), sizeof s, &s);
        ready.fetch_add(1);
        while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
        fn(tid);
    };
    std::vector<std::thread> th;
    for (int t = 1; t < n; ++t) th.emplace_back(body, t);
    std::thread starter([&] {
        while (ready.load() < n) std::this_thread::yield();
        go.store(true, std::memory_order_release);
    });
    body(0);
    starter.join();
    for (auto& t : th) t.join();
    if (have_saved) pthread_setaffinity_np(pthread_self(), sizeof saved, &saved);
}

// ---------------------------------------------------------------- RAM read

uint64_t read_slice(const uint64_t* p, size_t n) {
#if defined(NT_PROBE_AVX2)
    __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        a0 = _mm256_add_epi64(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + i)));
        a1 = _mm256_add_epi64(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + i + 4)));
        a2 = _mm256_add_epi64(a2, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + i + 8)));
        a3 = _mm256_add_epi64(a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + i + 12)));
    }
    const __m256i s = _mm256_add_epi64(_mm256_add_epi64(a0, a1), _mm256_add_epi64(a2, a3));
    uint64_t r = (uint64_t) _mm256_extract_epi64(s, 0) + (uint64_t) _mm256_extract_epi64(s, 1) +
                 (uint64_t) _mm256_extract_epi64(s, 2) + (uint64_t) _mm256_extract_epi64(s, 3);
    for (; i < n; ++i) r += p[i];
    return r;
#else
    uint64_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) { r0 += p[i]; r1 += p[i + 1]; r2 += p[i + 2]; r3 += p[i + 3]; }
    for (; i < n; ++i) r0 += p[i];
    return r0 + r1 + r2 + r3;
#endif
}

// One thread per physical core streams its slice of `buf` for about `seconds`. GB/s.
double ram_read_gbps(const std::vector<int>& cores, const uint64_t* buf, size_t words, double seconds) {
    const int n = std::max<int>(1, (int) cores.size());
    std::vector<uint64_t> bytes(n, 0);
    std::atomic<uint64_t> sink{0};
    std::atomic<bool> stop{false};
    const Clock::time_point t0 = Clock::now();   // threads start together inside run_pinned
    run_pinned(cores, [&](int tid) {
        const size_t per = words / n / 16 * 16;
        const uint64_t* p = buf + per * tid;
        uint64_t s = 0, b = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            s += read_slice(p, per);
            b += per * sizeof(uint64_t);
            if (tid == 0 && secs_since(t0) >= seconds) stop.store(true);
        }
        bytes[tid] = b;
        sink.fetch_add(s);
    });
    // every pass counted, every thread's last pass included in the wall time
    const double wall = secs_since(t0);
    uint64_t total = 0;
    for (uint64_t b : bytes) total += b;
    return wall > 0 ? (double) total / wall / 1e9 : 0.0;
}

// ---------------------------------------------------------------- GPU copies

struct Gpu {
    void* host = nullptr;
    void* dev = nullptr;
    size_t bytes = 0;
    cudaStream_t stream = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    bool ok = false;
    explicit Gpu(size_t b) : bytes(b) {
        ok = cudaHostAlloc(&host, bytes, cudaHostAllocDefault) == cudaSuccess && cudaMalloc(&dev, bytes) == cudaSuccess &&
             cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess;
        if (ok) std::memset(host, 1, bytes);
    }
    ~Gpu() {
        if (e0) (void) cudaEventDestroy(e0);
        if (e1) (void) cudaEventDestroy(e1);
        if (stream) (void) cudaStreamDestroy(stream);
        if (dev) (void) cudaFree(dev);
        if (host) (void) cudaFreeHost(host);
    }
    // One timed copy; GB/s or 0 on error.
    double copy(bool h2d) {
        if (!ok) return 0.0;
        float ms = 0.0f;
        const auto kind = h2d ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
        if (cudaEventRecord(e0, stream) != cudaSuccess ||
            cudaMemcpyAsync(h2d ? dev : host, h2d ? host : dev, bytes, kind, stream) != cudaSuccess ||
            cudaEventRecord(e1, stream) != cudaSuccess || cudaEventSynchronize(e1) != cudaSuccess ||
            cudaEventElapsedTime(&ms, e0, e1) != cudaSuccess || ms <= 0.0f)
            return 0.0;
        return (double) bytes / (ms * 1e-3) / 1e9;
    }
    double best_of(bool h2d, int n) {
        double best = 0.0;
        copy(h2d);   // warm-up
        for (int i = 0; i < n; ++i) best = std::max(best, copy(h2d));
        return best;
    }
};

uint64_t sysfs_u64(const std::string& path) {
    const std::string s = trim(read_file(path));
    return s.empty() ? 0 : std::strtoull(s.c_str(), nullptr, 10);
}

// ---------------------------------------------------------------- CPU Q8_0 expert rate

struct BlockQ8 {
    uint16_t d;   // fp16 scale
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8) == 34, "Q8_0 block");

float f16_to_f32(uint16_t h) {
#if defined(NT_PROBE_AVX2)
    return _cvtsh_ss(h);
#else
    const uint32_t s = (uint32_t) (h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) bits = s;
        else { float f = std::ldexp((float) m, -24); std::memcpy(&bits, &f, 4); bits |= s; }
    } else if (e == 31) bits = s | 0x7f800000u | (m << 13);
    else bits = s | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
#endif
}

uint16_t f32_to_f16(float f) {
#if defined(NT_PROBE_AVX2)
    return _cvtss_sh(f, 0);
#else
    uint32_t b;
    std::memcpy(&b, &f, 4);
    const uint32_t s = (b >> 16) & 0x8000;
    const int e = (int) ((b >> 23) & 0xff) - 112;
    if (e <= 0) return (uint16_t) s;
    if (e >= 31) return (uint16_t) (s | 0x7c00);
    return (uint16_t) (s | (e << 10) | ((b >> 13) & 0x3ff));
#endif
}

float dot_q8(const BlockQ8* x, const BlockQ8* y, int nb) {
#if defined(NT_PROBE_AVX2)
    __m256 acc = _mm256_setzero_ps();
    const __m256i ones = _mm256_set1_epi16(1);
    for (int i = 0; i < nb; ++i) {
        const __m256 d = _mm256_set1_ps(f16_to_f32(x[i].d) * f16_to_f32(y[i].d));
        const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs));
        const __m256i qy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[i].qs));
        const __m256i dot = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(qx, qx), _mm256_sign_epi8(qy, qx)), ones);
        acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(dot), acc);
    }
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
#else
    float sum = 0.0f;
    for (int i = 0; i < nb; ++i) {
        int s = 0;
        for (int j = 0; j < 32; ++j) s += (int) x[i].qs[j] * (int) y[i].qs[j];
        sum += f16_to_f32(x[i].d) * f16_to_f32(y[i].d) * (float) s;
    }
    return sum;
#endif
}

void quantize_q8(const float* x, BlockQ8* y, int n) {
    for (int b = 0; b < n / 32; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b * 32 + j]));
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        y[b].d = f32_to_f16(d);
        for (int j = 0; j < 32; ++j) y[b].qs[j] = (int8_t) std::lround(x[b * 32 + j] * id);
    }
}

// Qwen3.8-Flash-Next expert shape: n_embd 2560, n_ff 640 (gate, up: 640 x 2560; down: 2560 x 640).
constexpr int kEmbd = 2560, kFf = 640;
constexpr size_t kMatBlocks = (size_t) kEmbd * kFf / 32;
constexpr size_t kExpertBytes = 3 * kMatBlocks * sizeof(BlockQ8);   // 5,222,400

// The pool rate for one token: each thread claims whole experts (gate, up, silu*mul, quantize, down)
// from a set much larger than the LLC; GB/s of expert bytes over wall time.
double cpu_q8_rate(const std::vector<int>& cpus, double seconds) {
    const int n_experts = 48;   // 250 MB
    std::vector<BlockQ8> w((size_t) n_experts * 3 * kMatBlocks);
    std::mt19937 rng(7);
    for (auto& b : w) {
        b.d = f32_to_f16(0.002f + (float) (rng() % 64) * 1e-5f);
        for (auto& q : b.qs) q = (int8_t) ((int) (rng() % 255) - 127);
    }
    std::vector<float> x(kEmbd);
    for (auto& v : x) v = (float) ((int) (rng() % 2001) - 1000) * 1e-3f;
    std::vector<BlockQ8> xq(kEmbd / 32);
    quantize_q8(x.data(), xq.data(), kEmbd);

    std::atomic<int64_t> next{0};
    std::atomic<bool> stop{false};
    std::atomic<int64_t> done{0};
    std::atomic<float> sink{0.0f};
    const Clock::time_point t0 = Clock::now();
    run_pinned(cpus, [&](int tid) {
        std::vector<float> g(kFf), u(kFf), y(kEmbd);
        std::vector<BlockQ8> hq(kFf / 32);
        float acc = 0.0f;
        int64_t mine = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            const int64_t j = next.fetch_add(1, std::memory_order_relaxed);
            const BlockQ8* gate = w.data() + (size_t) (j % n_experts) * 3 * kMatBlocks;
            const BlockQ8* up = gate + kMatBlocks;
            const BlockQ8* down = up + kMatBlocks;
            for (int r = 0; r < kFf; ++r) {
                g[r] = dot_q8(gate + (size_t) r * (kEmbd / 32), xq.data(), kEmbd / 32);
                u[r] = dot_q8(up + (size_t) r * (kEmbd / 32), xq.data(), kEmbd / 32);
                g[r] = g[r] / (1.0f + std::exp(-g[r])) * u[r];
            }
            quantize_q8(g.data(), hq.data(), kFf);
            for (int r = 0; r < kEmbd; ++r) y[r] = dot_q8(down + (size_t) r * (kFf / 32), hq.data(), kFf / 32);
            acc += y[j % kEmbd];
            ++mine;
            if (tid == 0 && secs_since(t0) >= seconds) stop.store(true);
        }
        done.fetch_add(mine);
        float cur = sink.load();
        while (!sink.compare_exchange_weak(cur, cur + acc)) {}
    });
    const double wall = secs_since(t0);
    return wall > 0 ? (double) done.load() * (double) kExpertBytes / wall / 1e9 : 0.0;
}

// Strata v0.2.19 on this box (strata-data/RESULTS.md, sb-b-steady.engine.log "PCIe share:" lines):
// IQ2_XS mix pool rate 17.1-20.2 GB/s with 5 workers + host; median of the 8 readings 19.55.
constexpr double kStrataIq2xsBoxA = 19.55;
constexpr int kStrataThreadsBoxA = 6;

// ---------------------------------------------------------------- SSD

void* aligned(size_t align, size_t bytes) {
    void* p = nullptr;
    return posix_memalign(&p, align, bytes) == 0 ? p : nullptr;
}

// One (size, QD) row: requests at random 32-byte-aligned offsets (GGUF tensor alignment), read as
// their aligned O_DIRECT spans by `qd` reader threads, two batches of 2*qd in flight at all times.
NvmeRate nvme_row(const std::string& file, uint64_t bytes, int qd, double seconds, bool* direct) {
    NvmeRate row;
    row.bytes = bytes;
    row.qd = qd;
    // Buffers and groups outlive the reader: its destructor drains requests still in flight.
    std::vector<std::unique_ptr<void, void (*)(void*)>> bufs;
    rd::ReadGroup groups[2];
    try {
        rd::ReaderConfig cfg;
        cfg.threads = qd;
        rd::Reader reader(cfg);
        const int fid = reader.open_file(file);
        *direct = reader.is_direct(fid);
        const size_t align = reader.dio_align(fid), mem_align = reader.dio_mem_align(fid);
        const uint64_t size = reader.file_size(fid);
        const size_t span_max = rd::dio_span_max(bytes, align);
        if (size < span_max + align) return row;
        const int per = 2 * qd;
        for (int i = 0; i < 2 * per; ++i) bufs.emplace_back(aligned(mem_align, span_max), std::free);
        for (auto& b : bufs)
            if (!b) return row;
        std::mt19937_64 rng(0x9e3779b97f4a7c15ull ^ (bytes * 131 + qd));
        const uint64_t slots = (size - span_max - align) / 32;
        auto submit = [&](int g) {
            for (int i = 0; i < per; ++i) {
                const rd::DioSpan s = rd::dio_span((rng() % slots) * 32, bytes, align);
                rd::ReadRequest r;
                r.file = fid;
                r.offset = s.offset;
                r.len = s.len;
                r.dst = bufs[(size_t) g * per + i].get();
                reader.submit(r, &groups[g]);
            }
        };
        // warm-up: wakes the drive from its idle state
        submit(0);
        groups[0].wait();
        const Clock::time_point t0 = Clock::now();
        submit(0);
        submit(1);
        int64_t reqs = 0;
        for (int g = 0;; g ^= 1) {
            groups[g].wait();
            reqs += per;
            if (secs_since(t0) >= seconds) {
                groups[g ^ 1].wait();
                reqs += per;
                break;
            }
            submit(g);
        }
        const double wall = secs_since(t0);
        row.gbps = (double) reqs * (double) bytes / wall / 1e9;
        row.lat_us = wall * 1e6 * qd / (double) reqs;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "hw_probe: SSD row %llu B QD %d failed: %s\n", (unsigned long long) bytes, qd, e.what());
        row.gbps = 0.0;
    }
    return row;
}

// ---------------------------------------------------------------- JSON (flat object)

std::string esc(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\';
        if ((unsigned char) c < 0x20) continue;
        o += c;
    }
    return o;
}

std::string num(double v) {
    char b[40];
    std::snprintf(b, sizeof b, "%.17g", v);
    return b;
}

// key -> raw value text (strings unescaped). False on a syntax error.
bool parse_flat(const std::string& t, std::map<std::string, std::string>* out, std::map<std::string, bool>* is_str) {
    size_t i = 0;
    auto ws = [&] { while (i < t.size() && std::strchr(" \t\r\n", t[i]) != nullptr) ++i; };
    auto str = [&](std::string* s) {
        if (i >= t.size() || t[i] != '"') return false;
        ++i;
        s->clear();
        while (i < t.size() && t[i] != '"') {
            if (t[i] == '\\') {
                if (++i >= t.size()) return false;
            }
            *s += t[i++];
        }
        if (i >= t.size()) return false;
        ++i;
        return true;
    };
    ws();
    if (i >= t.size() || t[i++] != '{') return false;
    for (;;) {
        ws();
        if (i < t.size() && t[i] == '}') { ++i; break; }
        std::string k, v;
        if (!str(&k)) return false;
        ws();
        if (i >= t.size() || t[i++] != ':') return false;
        ws();
        bool s = false;
        if (i < t.size() && t[i] == '"') {
            if (!str(&v)) return false;
            s = true;
        } else {
            const size_t b = i;
            while (i < t.size() && std::strchr(",} \t\r\n", t[i]) == nullptr) ++i;
            v = t.substr(b, i - b);
            if (v.empty()) return false;
        }
        (*out)[k] = v;
        (*is_str)[k] = s;
        ws();
        if (i < t.size() && t[i] == ',') { ++i; continue; }
        if (i < t.size() && t[i] == '}') { ++i; break; }
        return false;
    }
    ws();
    return i == t.size();
}

} // namespace

const char* expert_pair_name(int pair) {
    static const char* names[kExpertPairs] = {"q8_0_q8_0", "iq2_s_q2_0", "iq2_xxs_q2_0", "iq1_m_q2_0"};
    return pair >= 0 && pair < kExpertPairs ? names[pair] : "?";
}

std::string default_cache_path() {
    const char* x = std::getenv("XDG_CACHE_HOME");
    std::string base;
    if (x != nullptr && x[0] == '/') base = x;
    else {
        const char* h = std::getenv("HOME");
        base = std::string(h != nullptr ? h : ".") + "/.cache";
    }
    return base + "/ntransformer/hwprobe.json";
}

uint64_t cgroup_memory_limit(const std::string& root, const std::string& proc_self_cgroup) {
    uint64_t lim = 0;
    for (const std::string& d : cgroup_dirs(root, proc_self_cgroup))
        for (const char* f : {"/memory.max", "/memory.high"}) {
            const std::string v = trim(read_file(d + f));
            if (v.empty() || v == "max") continue;
            const uint64_t n = std::strtoull(v.c_str(), nullptr, 10);
            if (n > 0 && (lim == 0 || n < lim)) lim = n;
        }
    return lim;
}

double cgroup_cpu_quota(const std::string& root, const std::string& proc_self_cgroup) {
    double q = 0.0;
    for (const std::string& d : cgroup_dirs(root, proc_self_cgroup)) {
        std::istringstream in(read_file(d + "/cpu.max"));
        std::string quota;
        double period = 0.0;
        if (!(in >> quota >> period) || quota == "max" || period <= 0.0) continue;
        const double c = std::strtod(quota.c_str(), nullptr) / period;
        if (c > 0.0 && (q == 0.0 || c < q)) q = c;
    }
    return q;
}

uint64_t ram_budget_for(uint64_t ram_total, uint64_t ram_available, uint64_t cgroup_limit) {
    const uint64_t avail = cgroup_limit > 0 ? std::min(ram_available, cgroup_limit) : ram_available;
    const uint64_t headroom = (2ull << 30) + ram_total / 64;
    return avail > headroom ? avail - headroom : 0;
}

void read_dynamic(HwProbe* p) {
    read_meminfo(&p->ram_total, &p->ram_available);
    const std::string self = read_file("/proc/self/cgroup");
    p->cgroup_mem_limit = cgroup_memory_limit("/sys/fs/cgroup", self);
    p->cpu_quota = cgroup_cpu_quota("/sys/fs/cgroup", self);
    p->ram_budget = ram_budget_for(p->ram_total, p->ram_available, p->cgroup_mem_limit);
    const Cpus c = read_cpus();
    int w = std::max(0, (int) c.one_per_core.size() - 1);
    if (p->cpu_quota > 0.0) w = std::max(0, std::min(w, (int) p->cpu_quota - 1));
    p->workers = w;
    p->vram_total = p->vram_free = 0;
    if (gpu_info().ok) {
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) {
            p->vram_total = tot;
            p->vram_free = fr;
            // amdgpu: the runtime does not count other processes' VRAM (the desktop); sysfs does
            const std::string dir = "/sys/bus/pci/devices/" + p->gpu_pci + "/";
            const uint64_t st = sysfs_u64(dir + "mem_info_vram_total"), su = sysfs_u64(dir + "mem_info_vram_used");
            if (st > 0 && su <= st) p->vram_free = std::min<uint64_t>(p->vram_free, st - su);
        }
    }
}

std::string host_key(const ProbeOptions& opt) {
    const GpuInfo g = gpu_info();
    const Cpus c = read_cpus();
    uint64_t tot = 0, av = 0;
    read_meminfo(&tot, &av);
    std::string k = "cpu=" + cpu_model_name() + "|logical=" + std::to_string(c.logical.size()) +
                    "|ram_gib=" + std::to_string((tot + (1ull << 29)) >> 30) + "|gpu=" + g.name + "@" + g.pci +
                    "|ssd=" + block_dev_of(opt.nvme_file) + "|sizes=";
    for (uint64_t s : opt.nvme_sizes) k += std::to_string(s) + ",";
    k += "|qd=";
    for (int q : opt.nvme_qd) k += std::to_string(q) + ",";
    return k;
}

HwProbe measure_hw(const ProbeOptions& opt) {
    const Clock::time_point t0 = Clock::now();
    HwProbe p;
    p.key = host_key(opt);
    const GpuInfo g = gpu_info();
    const Cpus c = read_cpus();
    p.cpu_model = cpu_model_name();
    p.gpu_name = g.name;
    p.gpu_pci = g.pci;
    p.nvme_dev = block_dev_of(opt.nvme_file);
    p.logical = (int) c.logical.size();
    p.phys_cores = std::max<int>(1, (int) c.one_per_core.size());
    p.smt = std::max(1, p.logical / p.phys_cores);
    p.avx2 = cpu_has_avx2();
    p.avx512 = cpu_has_avx512();
    read_dynamic(&p);

    // RAM: 256 MiB, 16x a large LLC
    const size_t words = (256u << 20) / sizeof(uint64_t);
    std::unique_ptr<uint64_t, void (*)(void*)> buf(static_cast<uint64_t*>(aligned(64, words * sizeof(uint64_t))), std::free);
    if (buf) {
        for (size_t i = 0; i < words; ++i) buf.get()[i] = i;
        p.ram_rd = ram_read_gbps(c.one_per_core, buf.get(), words, 0.4);
    }
    if (g.ok) {
        Gpu gpu(64u << 20);
        if (gpu.ok) {
            p.h2d = gpu.best_of(true, 4);
            p.d2h = gpu.best_of(false, 4);
            if (buf) {
                std::atomic<bool> stop{false};
                uint64_t copied = 0;
                double copy_s = 0.0;
                std::thread dma([&] {
                    const Clock::time_point c0 = Clock::now();
                    while (!stop.load()) {
                        if (gpu.copy(true) <= 0.0) break;
                        copied += gpu.bytes;
                    }
                    copy_s = secs_since(c0);
                });
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                p.ram_rd_concurrent = ram_read_gbps(c.one_per_core, buf.get(), words, 0.4);
                stop.store(true);
                dma.join();
                p.h2d_concurrent = copy_s > 0 ? (double) copied / copy_s / 1e9 : 0.0;
            }
        } else {
            std::fprintf(stderr, "hw_probe: GPU buffers unavailable, no H2D/D2H rows\n");
        }
    }
    if (!g.ok || p.ram_rd_concurrent == 0.0) p.ram_rd_concurrent = p.ram_rd;   // no DMA to compete with
    buf.reset();

    // CPU expert rates: Q8_0 measured on workers + host; the i-quant pairs await S2's kernels and use
    // Strata's Box A pool rate scaled by thread count.
    std::vector<int> pool(c.one_per_core.begin(), c.one_per_core.begin() + std::min<size_t>(c.one_per_core.size(), p.workers + 1));
    p.cpu_rate[kPairQ8_0] = cpu_q8_rate(pool, 0.5);
    p.cpu_rate_src[kPairQ8_0] = "measured";
    const double scale = (double) pool.size() / kStrataThreadsBoxA;
    for (int i = kPairIQ2_S; i < kExpertPairs; ++i) {
        p.cpu_rate[i] = kStrataIq2xsBoxA * scale;
        p.cpu_rate_src[i] = "strata-boxA-iq2xs-mix*" + std::to_string(pool.size()) + "/6";
    }

    // SSD
    for (uint64_t bytes : opt.nvme_sizes)
        for (int qd : opt.nvme_qd) {
            if (opt.nvme_file.empty()) continue;
            bool direct = false;
            p.nvme.push_back(nvme_row(opt.nvme_file, bytes, qd, opt.nvme_seconds, &direct));
            p.nvme_direct = direct;
        }
    for (const auto& r : p.nvme) {
        if (!opt.nvme_sizes.empty() && r.bytes == opt.nvme_sizes[0] && r.qd == 6) p.nvme_rd = r.gbps;
    }
    if (p.nvme_rd == 0.0)
        for (const auto& r : p.nvme) p.nvme_rd = std::max(p.nvme_rd, r.gbps);
    p.probe_s = secs_since(t0);
    return p;
}

std::string to_json(const HwProbe& p) {
    std::string j = "{\n";
    auto s = [&](const char* k, const std::string& v) { j += "  \"" + std::string(k) + "\": \"" + esc(v) + "\",\n"; };
    auto n = [&](const std::string& k, const std::string& v) { j += "  \"" + k + "\": " + v + ",\n"; };
    n("format", std::to_string(p.format));
    s("key", p.key);
    s("cpu_model", p.cpu_model);
    s("gpu_name", p.gpu_name);
    s("gpu_pci", p.gpu_pci);
    s("nvme_dev", p.nvme_dev);
    n("logical", std::to_string(p.logical));
    n("phys_cores", std::to_string(p.phys_cores));
    n("smt", std::to_string(p.smt));
    n("avx2", p.avx2 ? "true" : "false");
    n("avx512", p.avx512 ? "true" : "false");
    n("h2d_gbps", num(p.h2d));
    n("d2h_gbps", num(p.d2h));
    n("ram_rd_gbps", num(p.ram_rd));
    n("ram_rd_concurrent_gbps", num(p.ram_rd_concurrent));
    n("h2d_concurrent_gbps", num(p.h2d_concurrent));
    n("nvme_direct", p.nvme_direct ? "true" : "false");
    n("nvme_rd_gbps", num(p.nvme_rd));
    n("nvme_rows", std::to_string(p.nvme.size()));
    for (size_t i = 0; i < p.nvme.size(); ++i) {
        const NvmeRate& r = p.nvme[i];
        const std::string base = "nvme" + std::to_string(i) + "_";
        n(base + "bytes", std::to_string(r.bytes));
        n(base + "qd", std::to_string(r.qd));
        n(base + "gbps", num(r.gbps));
        n(base + "lat_us", num(r.lat_us));
    }
    for (int i = 0; i < kExpertPairs; ++i) {
        n(std::string("cpu_rate_") + expert_pair_name(i) + "_gbps", num(p.cpu_rate[i]));
        s((std::string("cpu_rate_") + expert_pair_name(i) + "_src").c_str(), p.cpu_rate_src[i]);
    }
    n("probe_s", num(p.probe_s));
    // dynamic, informational: probe_hw() re-reads them
    n("vram_total", std::to_string(p.vram_total));
    n("vram_free", std::to_string(p.vram_free));
    n("ram_total", std::to_string(p.ram_total));
    n("ram_available", std::to_string(p.ram_available));
    n("cgroup_mem_limit", std::to_string(p.cgroup_mem_limit));
    n("cpu_quota", num(p.cpu_quota));
    n("ram_budget", std::to_string(p.ram_budget));
    j += "  \"workers\": " + std::to_string(p.workers) + "\n}\n";
    return j;
}

bool from_json(const std::string& text, HwProbe* out) {
    std::map<std::string, std::string> m;
    std::map<std::string, bool> is_str;
    if (!parse_flat(text, &m, &is_str)) return false;
    bool ok = true;
    auto str = [&](const std::string& k, std::string* v) {
        auto it = m.find(k);
        if (it == m.end() || !is_str[k]) { ok = false; return; }
        *v = it->second;
    };
    auto dbl = [&](const std::string& k, double* v) {
        auto it = m.find(k);
        if (it == m.end() || is_str[k]) { ok = false; return; }
        char* end = nullptr;
        errno = 0;
        *v = std::strtod(it->second.c_str(), &end);
        if (end == it->second.c_str() || *end != 0 || (errno == ERANGE && *v != 0.0)) ok = false;
    };
    auto u64 = [&](const std::string& k, uint64_t* v) {
        auto it = m.find(k);
        if (it == m.end() || is_str[k] || it->second.find_first_not_of("0123456789") != std::string::npos) { ok = false; return; }
        *v = std::strtoull(it->second.c_str(), nullptr, 10);
    };
    auto i32 = [&](const std::string& k, int* v) { uint64_t u = 0; u64(k, &u); *v = (int) u; };
    auto bln = [&](const std::string& k, bool* v) {
        auto it = m.find(k);
        if (it == m.end() || is_str[k] || (it->second != "true" && it->second != "false")) { ok = false; return; }
        *v = it->second == "true";
    };
    HwProbe p;
    i32("format", &p.format);
    if (!ok || p.format != 1) return false;
    str("key", &p.key);
    str("cpu_model", &p.cpu_model);
    str("gpu_name", &p.gpu_name);
    str("gpu_pci", &p.gpu_pci);
    str("nvme_dev", &p.nvme_dev);
    i32("logical", &p.logical);
    i32("phys_cores", &p.phys_cores);
    i32("smt", &p.smt);
    bln("avx2", &p.avx2);
    bln("avx512", &p.avx512);
    dbl("h2d_gbps", &p.h2d);
    dbl("d2h_gbps", &p.d2h);
    dbl("ram_rd_gbps", &p.ram_rd);
    dbl("ram_rd_concurrent_gbps", &p.ram_rd_concurrent);
    dbl("h2d_concurrent_gbps", &p.h2d_concurrent);
    bln("nvme_direct", &p.nvme_direct);
    dbl("nvme_rd_gbps", &p.nvme_rd);
    uint64_t rows = 0;
    u64("nvme_rows", &rows);
    if (!ok || rows > 64) return false;
    for (uint64_t i = 0; i < rows; ++i) {
        NvmeRate r;
        const std::string base = "nvme" + std::to_string(i) + "_";
        u64(base + "bytes", &r.bytes);
        i32(base + "qd", &r.qd);
        dbl(base + "gbps", &r.gbps);
        dbl(base + "lat_us", &r.lat_us);
        p.nvme.push_back(r);
    }
    for (int i = 0; i < kExpertPairs; ++i) {
        dbl(std::string("cpu_rate_") + expert_pair_name(i) + "_gbps", &p.cpu_rate[i]);
        str(std::string("cpu_rate_") + expert_pair_name(i) + "_src", &p.cpu_rate_src[i]);
    }
    dbl("probe_s", &p.probe_s);
    u64("vram_total", &p.vram_total);
    u64("vram_free", &p.vram_free);
    u64("ram_total", &p.ram_total);
    u64("ram_available", &p.ram_available);
    u64("cgroup_mem_limit", &p.cgroup_mem_limit);
    dbl("cpu_quota", &p.cpu_quota);
    u64("ram_budget", &p.ram_budget);
    i32("workers", &p.workers);
    if (!ok) return false;
    *out = std::move(p);
    return true;
}

bool save_json(const std::string& path, const HwProbe& p) {
    const size_t slash = path.find_last_of('/');
    if (slash != std::string::npos && slash > 0) {
        // mkdir -p of the parent
        std::string dir = path.substr(0, slash);
        for (size_t i = 1; i <= dir.size(); ++i)
            if (i == dir.size() || dir[i] == '/') mkdir(dir.substr(0, i).c_str(), 0755);
    }
    const std::string tmp = path + ".tmp." + std::to_string(getpid());
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) return false;
    const std::string j = to_json(p);
    const bool ok = std::fwrite(j.data(), 1, j.size(), f) == j.size() && std::fflush(f) == 0 && fsync(fileno(f)) == 0;
    if (std::fclose(f) != 0 || !ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}

HwProbe probe_hw(const ProbeOptions& opt, bool* from_cache) {
    const std::string path = opt.cache_path.empty() ? default_cache_path() : opt.cache_path;
    HwProbe p;
    bool hit = false;
    if (!opt.force) {
        HwProbe c;
        hit = from_json(read_file(path), &c) && c.key == host_key(opt);
        if (hit) {
            p = std::move(c);
            read_dynamic(&p);
        }
    }
    if (!hit) {
        p = measure_hw(opt);
        if (opt.save && !save_json(path, p)) std::fprintf(stderr, "hw_probe: cannot write %s\n", path.c_str());
    }
    if (from_cache != nullptr) *from_cache = hit;
    return p;
}

} // namespace nt::platform
