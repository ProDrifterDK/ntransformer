// Lane determinism E2E on a synthetic mixed-type expert file (DESIGN-v2b 4.2-4.4, 9: task Q3t; it
// replaces v2 S10's executor test). Owner: Q3t.
//
// The MoE section of qwen4exp (Q3, q4x_forward.cpp moe_layer) is driven here over the same shared parts,
// in the same order, without a model: the stable miss split (miss_split.h), ExpertStore with the CPU-lane
// flags, CpuExperts on the pool for the CPU lane (arena experts at once, SSD-landed ones as they land),
// S4's expert kernels for the GPU lane by arrival class (resident, queued RAM H2D, SSD arrivals), the CPU
// outputs uploaded into their slots, and K6's ordered sum in k order.
//
// File: 4 layers x 64 experts at the real expert shapes (hidden 2560, ff 640), separate gate/up/down
// tensors, one type pair per layer: IQ2_XXS/Q2_0, IQ2_S/Q2_0, IQ1_M/Q2_0, Q8_0/Q8_0 (~0.59 GB, in --dir or
// Q4X_LANES_DIR, default $TMPDIR or /var/tmp; reused while its header and sampled experts match). Every
// tensor starts at a 32 B multiple that is not 4 KiB-aligned. Blocks are valid (finite fp16 scales).
//
// Failure modes this test must catch:
//   F1 a CPU-lane expert computed from the wrong bytes: host[] off by in_off, a stale arena slot, or a
//      read buffer reused before the pool is done
//   F2 a CPU-lane output uploaded into the wrong slot of yd, not at all, or from the previous layer
//   F3 a GPU-lane expert launched before its H2D landed, from the wrong VRAM slot, or with the wrong
//      activation column / h row (S4 groups by arrival class)
//   F4 I7 rule 1: the lane of a miss chosen by its tier (RAM vs SSD), so the bits follow prefetch,
//      reader timing or the RAM size
//   F5 I7 rule 2: VRAM membership changed by prefetch, reads or timing (vram_digest)
//   F6 I7 rule 3 / I4: the bits depend on the worker count, the reader count or the arrival order
//   F7 AllCpu (Q4X_MISS_SPLIT=cpu) not bitwise the plain CPU computation (CpuExperts on the generator's
//      bytes, single thread, then the k-order sum in IEEE f32)
//   F8 a vacuous run: the variants never put the same expert in different tiers, or a lane/source
//      combination never occurs
//
// Checks: every slot of every batch bitwise against its lane's reference computed straight from the
// generator's bytes (CPU lane: CpuExperts with a caller-only pool; GPU lane: the same S4 kernels on a
// plain upload of the expert), every layer output bitwise against the host k-order sum of the reference
// slots, the planned lanes honored by the store (ref(k).cpu), output / lane / VRAM-digest hashes equal
// across the variants of each mode, the tier mix differing across variants, and every lane/source
// combination present. The GPU-lane slots are also compared with the CPU reference (mixed mode, within
// tolerance; reported).
// Variants: readers 6/2/4, CPU workers 5/1/3, injected read delays 0 / up to 3 ms / up to 1.5 ms, prefetch
// of the next layer's experts (plus wrong guesses) off/on/on, RAM slots per layer 24/12/40.
// Artifact: JSON of hashes and timings (--log or Q4X_LANES_LOG, default <dir>/q4x_lanes_log.json).
// Exit 77 (SKIP) when no GPU is visible.

#include "core/cpu_pool.h"
#include "io/direct_reader.h"
#include "model/qwen4exp/q4x_moe.h"
#include "moe/cpu_experts.h"
#include "moe/expert_kernels.h"
#include "moe/expert_store.h"
#include "moe/miss_split.h"
#include "quant/cpu/quant_cpu.h"
#include "quant/gpu/gemv.h"

#include <cuda_runtime.h>

#include <sys/syscall.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <thread>

#include "moe_synth_file.h"   // check(), cuda_ok(), hashes, hex64(), aligned_buf(), stats_json() (S8a)

namespace {

namespace q = nt::quant;
using nt::GGMLType;

constexpr int kLayers = 4, kExperts = 64, kUsed = 8, kTokens = 32;
constexpr int kHidden = 2560, kFf = 640;
constexpr size_t kVramPerLayer = 16;
constexpr uint64_t kMagic = 0x31534e414c583451ull;   // "Q4XLANS1"

struct LayerType {
    q::QType gu, dn;
    double cpu_rate;   // GB/s, docs/benchmarks/hwprobe-9070xt-2026-11-23.json (the fixed share's input)
};
const LayerType kType[kLayers] = {{q::QType::IQ2_XXS, q::QType::Q2_0, 14.570308226566267},
                                  {q::QType::IQ2_S, q::QType::Q2_0, 21.333308696162273},
                                  {q::QType::IQ1_M, q::QType::Q2_0, 13.242122639656067},
                                  {q::QType::Q8_0, q::QType::Q8_0, 45.649946431958334}};
constexpr double kLinkGbps = 14.421254931362864;

int block_of(q::QType t) { return t == q::QType::Q8_0 ? 32 : t == q::QType::Q2_0 ? 64 : 256; }
size_t part_len(int l, int p) {
    return p < 2 ? q::row_bytes(kType[l].gu, kHidden) * kFf : q::row_bytes(kType[l].dn, kFf) * kHidden;
}
q::QType part_type(int l, int p) { return p < 2 ? kType[l].gu : kType[l].dn; }

// Valid blocks from random bytes (cpu_experts.cpp synthetic_blocks): fp16 scales small and normal,
// Q8_0 values in [-127, 127].
void gen_part(int l, int p, int e, uint8_t* out) {
    const q::QType t = part_type(l, p);
    const size_t bytes = part_len(l, p);
    uint64_t s = splitmix64(((uint64_t)l << 40) ^ ((uint64_t)p << 32) ^ (uint64_t)e ^ 0x51a7e5ull) | 1;
    for (size_t i = 0; i < bytes; i += 8) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        std::memcpy(out + i, &s, std::min<size_t>(8, bytes - i));
    }
    const size_t bb = q::row_bytes(t, block_of(t));
    for (uint8_t* b = out; b + bb <= out + bytes; b += bb) {
        if (t == q::QType::IQ1_M) {   // the scale is the top nibbles of the four 16-bit scale words: 0x2c00
            b[49] &= 0x0f; b[51] &= 0x0f; b[53] = (uint8_t)((b[53] & 0x0f) | 0xc0); b[55] = (uint8_t)((b[55] & 0x0f) | 0x20);
            continue;
        }
        b[1] = (uint8_t)(0x20 | (b[1] & 0x03));   // d = 2^-7 .. 2^-6
        if (t == q::QType::Q8_0)
            for (size_t j = 2; j < bb; ++j) if (b[j] == 0x80) b[j] = 0x81;
    }
}

struct LaneFile {
    std::string path;
    uint64_t base[kLayers][3] = {};
    uint64_t size = 0;
};

LaneFile lane_layout(const std::string& dir) {
    LaneFile f;
    f.path = dir + "/q4x_lanes_v1.bin";
    uint64_t off = 4096;
    int t = 0;
    for (int l = 0; l < kLayers; ++l)
        for (int p = 0; p < 3; ++p, ++t) {
            off = (off + 4095) / 4096 * 4096 + 32ull * (1 + (uint64_t)(t * 37) % 127);   // never aligned
            f.base[l][p] = off;
            off += (uint64_t)kExperts * part_len(l, p);
        }
    f.size = (off + 4095) / 4096 * 4096;
    return f;
}

bool lane_file_valid(const LaneFile& f) {
    const int fd = ::open(f.path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    bool ok = lseek(fd, 0, SEEK_END) == (off_t)f.size;
    uint64_t magic = 0;
    ok = ok && pread(fd, &magic, 8, 0) == 8 && magic == kMagic;
    std::vector<uint8_t> want(part_len(3, 0)), got(part_len(3, 0));
    for (int i = 0; ok && i < 12; ++i) {   // one sampled expert per tensor
        const int l = i / 3, p = i % 3, e = (i * 23 + 5) % kExperts;
        const size_t n = part_len(l, p);
        gen_part(l, p, e, want.data());
        ok = pread(fd, got.data(), n, (off_t)(f.base[l][p] + (uint64_t)e * n)) == (ssize_t)n &&
             std::memcmp(got.data(), want.data(), n) == 0;
    }
    ::close(fd);
    return ok;
}

bool lane_file_create(const LaneFile& f) {
    if (lane_file_valid(f)) return true;
    std::printf("creating %s (%.3f GB)\n", f.path.c_str(), f.size / 1e9);
    const int fd = ::open(f.path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { std::perror("open"); return false; }
    bool ok = ftruncate(fd, (off_t)f.size) == 0 && pwrite(fd, &kMagic, 8, 0) == 8;
    std::vector<uint8_t> buf(part_len(3, 0));
    for (int l = 0; ok && l < kLayers; ++l)
        for (int p = 0; ok && p < 3; ++p)
            for (int e = 0; ok && e < kExperts; ++e) {
                const size_t n = part_len(l, p);
                gen_part(l, p, e, buf.data());
                ok = pwrite(fd, buf.data(), n, (off_t)(f.base[l][p] + (uint64_t)e * n)) == (ssize_t)n;
            }
    fsync(fd);
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
    return ok && lane_file_valid(f);
}

// ------------------------------------------------------------------ workload

// Routing: kUsed distinct experts per (token, layer), skewed towards a per-layer hot set; positive
// weights; x in [-1, 1).
struct Workload {
    int32_t ids[kTokens][kLayers][kUsed];
    float w[kTokens][kLayers][kUsed];
    std::vector<float> x[kTokens][kLayers];
};

void make_workload(Workload& wl) {
    std::mt19937_64 rng(0x5eed0003u);
    for (int t = 0; t < kTokens; ++t)
        for (int l = 0; l < kLayers; ++l) {
            int n = 0;
            while (n < kUsed) {
                const double u = std::uniform_real_distribution<double>(0, 1)(rng);
                const int e = (int)((uint64_t)(std::pow(u, 2.5) * kExperts) * 13 + (uint64_t)l * 7) % kExperts;
                bool dup = false;
                for (int j = 0; j < n; ++j) dup = dup || wl.ids[t][l][j] == e;
                if (!dup) wl.ids[t][l][n++] = e;
            }
            float sum = 0;
            for (int k = 0; k < kUsed; ++k) sum += wl.w[t][l][k] = 0.05f + (float)(rng() % 1000) * 1e-3f;
            for (int k = 0; k < kUsed; ++k) wl.w[t][l][k] /= sum;
            wl.x[t][l].resize(kHidden);
            for (float& v : wl.x[t][l]) v = (float)((int)(rng() % 2000) - 1000) * 1e-3f;
        }
}

// out[i] = (((w0*y0[i] + w1*y1[i]) + w2*y2[i]) + ...), each product rounded before its add (K6).
void host_ordered_sum(const float* w, const float* y, float* out) {
    for (int i = 0; i < kHidden; ++i) {
        volatile float acc = w[0] * y[i];
        for (int k = 1; k < kUsed; ++k) {
            volatile float p = w[k] * y[(size_t)k * kHidden + i];
            acc = acc + p;
        }
        out[i] = acc;
    }
}

nt::moe::ExpertKernels kernels_of(int l) {
    const bool q8 = kType[l].gu == q::QType::Q8_0;
    return nt::moe::expert_kernels(static_cast<GGMLType>((uint32_t)kType[l].gu),
                                   static_cast<GGMLType>((uint32_t)kType[l].dn), false,
                                   q8 ? nt::moe::ExpertAct::F32 : nt::moe::ExpertAct::Q8_1);
}
size_t q8_1_bytes(size_t values) { return values / 32 * 36; }

// Device scratch of one MoE section (Q3's buffers for one layer).
struct DevBufs {
    float *x = nullptr, *h = nullptr, *yd = nullptr, *out = nullptr, *w = nullptr;
    uint8_t *xq = nullptr, *hq = nullptr;
    nt::moe::ExpertGroup* groups = nullptr;
    void alloc() {
        cuda_ok(cudaMalloc((void**)&x, kHidden * sizeof(float)), "x");
        cuda_ok(cudaMalloc((void**)&h, (size_t)kUsed * kFf * sizeof(float)), "h");
        cuda_ok(cudaMalloc((void**)&yd, (size_t)kUsed * kHidden * sizeof(float)), "yd");
        cuda_ok(cudaMalloc((void**)&out, kHidden * sizeof(float)), "out");
        cuda_ok(cudaMalloc((void**)&w, kUsed * sizeof(float)), "w");
        cuda_ok(cudaMalloc((void**)&xq, q8_1_bytes(kHidden)), "xq");
        cuda_ok(cudaMalloc((void**)&hq, q8_1_bytes((size_t)kUsed * kFf)), "hq");
        cuda_ok(cudaMalloc((void**)&groups, kUsed * sizeof(nt::moe::ExpertGroup)), "groups");
    }
    void release() {
        for (void* p : {(void*)x, (void*)h, (void*)yd, (void*)out, (void*)w, (void*)xq, (void*)hq, (void*)groups})
            (void)cudaFree(p);
    }
};

// ------------------------------------------------------------------ references

// Reference outputs straight from the generator's bytes, cached per (token, layer, slot, lane).
struct Reference {
    nt::CpuPool pool{nt::CpuPoolOptions{}};   // the caller only
    nt::moe::CpuExperts cpux{pool, kHidden, kFf};
    DevBufs d;
    uint8_t* dev_w[3] = {};
    std::vector<uint8_t> host_w[3];
    cudaStream_t s = nullptr;
    std::unordered_map<uint64_t, std::vector<float>> cache;
    double gpu_vs_cpu_max_rel = 0;   // mixed mode: GPU-lane slot vs the CPU reference, relative L2

    Reference() {
        d.alloc();
        for (int p = 0; p < 3; ++p) {
            host_w[p].resize(part_len(3, p));
            cuda_ok(cudaMalloc((void**)&dev_w[p], part_len(3, p)), "ref weights");
        }
        cuda_ok(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "ref stream");
    }
    ~Reference() {
        d.release();
        for (uint8_t* p : dev_w) (void)cudaFree(p);
        (void)cudaStreamDestroy(s);
    }

    const std::vector<float>& slot(const Workload& wl, int t, int l, int k, bool cpu) {
        const uint64_t key = (((uint64_t)t * kLayers + l) * kUsed + k) * 2 + (cpu ? 1 : 0);
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;
        const int e = wl.ids[t][l][k];
        for (int p = 0; p < 3; ++p) gen_part(l, p, e, host_w[p].data());
        std::vector<float> y(kHidden);
        if (cpu) {
            const int32_t tok0 = 0;
            nt::moe::CpuExpertJob job{host_w[0].data(), host_w[1].data(), host_w[2].data(), 1, &tok0, y.data()};
            cpux.run(nt::moe::ExpertTypes{kType[l].gu, kType[l].dn}, wl.x[t][l].data(), 1, &job, 1);
        } else {
            const nt::moe::ExpertKernels xk = kernels_of(l);
            for (int p = 0; p < 3; ++p)
                cuda_ok(cudaMemcpyAsync(dev_w[p], host_w[p].data(), part_len(l, p), cudaMemcpyHostToDevice, s), "ref H2D");
            nt::moe::ExpertGroup g{};
            g.gate = dev_w[0];
            g.up = dev_w[1];
            g.down = dev_w[2];
            g.nc = 1;
            cuda_ok(cudaMemcpyAsync(d.groups, &g, sizeof g, cudaMemcpyHostToDevice, s), "ref group");
            cuda_ok(cudaMemcpyAsync(d.x, wl.x[t][l].data(), kHidden * sizeof(float), cudaMemcpyHostToDevice, s), "ref x");
            nt::moe::ExpertActs xa, ha;
            const bool q8 = xk.act == nt::moe::ExpertAct::F32;
            if (q8) {
                xa.f32 = d.x;
                ha.f32 = d.h;
            } else {
                q::quantize_q8_1(d.x, d.xq, kHidden, 1, s);
                xa.q8_1 = d.xq;
                ha.q8_1 = d.hq;
            }
            const nt::moe::ExpertDims dims{kHidden, kFf};
            nt::moe::expert_gate_up(xk, d.groups, 1, 1, xa, 1, d.h, 1, dims, s);
            if (!q8) q::quantize_q8_1(d.h, d.hq, kFf, 1, s);
            nt::moe::expert_down(xk, d.groups, 1, 1, ha, 1, d.yd, dims, s);
            cuda_ok(cudaMemcpyAsync(y.data(), d.yd, kHidden * sizeof(float), cudaMemcpyDeviceToHost, s), "ref D2H");
            cuda_ok(cudaStreamSynchronize(s), "ref sync");
            const std::vector<float>& c = slot(wl, t, l, k, true);
            double num = 0, den = 0;
            for (int i = 0; i < kHidden; ++i) {
                num += ((double)y[i] - c[i]) * ((double)y[i] - c[i]);
                den += (double)c[i] * c[i];
            }
            gpu_vs_cpu_max_rel = std::max(gpu_vs_cpu_max_rel, std::sqrt(num / std::max(den, 1e-30)));
        }
        return cache.emplace(key, std::move(y)).first->second;
    }
};

// ------------------------------------------------------------------ one run of Q3's flow

struct Variant {
    const char* name;
    nt::moe::SplitMode mode;
    int readers, workers, max_delay_us;
    bool prefetch;
    size_t ram_per_layer;
};

struct RunOut {
    std::vector<float> out;                    // [token][layer][hidden]
    std::vector<float> yd;                     // [token][layer][k][hidden]
    std::vector<uint8_t> lane_cpu, lane_vram;  // [token][layer][k]
    uint64_t lane_n[5] = {};                   // VRAM, RAM-CPU, RAM-GPU, SSD-CPU, SSD-GPU
    StoreStats st;
    double seconds = 0, ssd_wait_s = 0, cpu_lane_s = 0, max_batch_ms = 0;
    std::vector<double> batch_ms;
};

RunOut run_variant(const LaneFile& lf, const Workload& wl, const Variant& v) {
    namespace m = nt::moe;
    RunOut r;
    const size_t NB = (size_t)kTokens * kLayers;
    r.out.resize(NB * kHidden);
    r.yd.resize(NB * kUsed * kHidden);
    r.lane_cpu.resize(NB * kUsed);
    r.lane_vram.resize(NB * kUsed);

    std::atomic<uint64_t> dseed{0x9e37u + (uint64_t)v.max_delay_us};
    ReaderConfig rc{v.readers, false, {}};
    if (v.max_delay_us > 0)
        rc.test_hook = [&dseed, d = v.max_delay_us](const ReadRequest&) {
            thread_local std::mt19937 rng((uint32_t)dseed.fetch_add(1));
            std::this_thread::sleep_for(std::chrono::microseconds(rng() % (uint32_t)d));
        };
    Reader rd(rc);
    const int fid = rd.open_file(lf.path);
    ExpertStoreConfig cfg;
    cfg.n_layers = kLayers;
    cfg.n_experts = kExperts;
    cfg.layers.resize(kLayers);
    for (int l = 0; l < kLayers; ++l)
        for (int p = 0; p < 3; ++p) cfg.layers[(size_t)l].push_back({fid, lf.base[l][p], part_len(l, p), part_len(l, p)});
    cfg.vram_slots.assign(kLayers, kVramPerLayer);
    cfg.ram_slots.assign(kLayers, v.ram_per_layer);
    cfg.ram_arena_bytes = 64ull << 20;
    cfg.check_invariants = true;
    ExpertStore store(cfg, rd);

    nt::CpuPool pool(m::cpu_expert_pool_options(v.workers, false));
    m::CpuExperts cpux(pool, kHidden, kFf);
    m::SplitConfig sc;
    sc.mode = v.mode;
    double share[kLayers];
    m::ExpertKernels xk[kLayers];
    for (int l = 0; l < kLayers; ++l) {
        share[l] = m::start_share(sc, kLinkGbps, kType[l].cpu_rate);
        xk[l] = kernels_of(l);
        check(xk[l].ok(), "S4 kernels for layer " + std::to_string(l));
    }

    DevBufs d;
    d.alloc();
    cudaStream_t s;
    cuda_ok(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    float *h_x, *h_y, *h_out, *h_yd;
    m::ExpertGroup* gh;
    cuda_ok(cudaMallocHost((void**)&h_x, kHidden * sizeof(float)), "h_x");
    cuda_ok(cudaMallocHost((void**)&h_y, (size_t)kUsed * kHidden * sizeof(float)), "h_y");
    cuda_ok(cudaMallocHost((void**)&h_out, kHidden * sizeof(float)), "h_out");
    cuda_ok(cudaMallocHost((void**)&h_yd, (size_t)kUsed * kHidden * sizeof(float)), "h_yd");
    cuda_ok(cudaMallocHost((void**)&gh, kUsed * sizeof(m::ExpertGroup)), "groups");
    std::mt19937 guess(7);

    const auto t_run = Clock::now();
    for (int t = 0; t < kTokens; ++t)
        for (int l = 0; l < kLayers; ++l) {
            const auto t_b = Clock::now();
            const size_t b = (size_t)t * kLayers + l;
            const int32_t* ids = wl.ids[t][l];
            // Lanes (Q3): misses in the stable order, the leading pcie_count() to PCIe, the rest to the CPU.
            uint8_t on_cpu[kUsed] = {};
            {
                m::MissExpert miss[kUsed];
                int nm = 0;
                for (int k = 0; k < kUsed; ++k)
                    if (!store.in_vram(l, ids[k])) miss[nm++] = m::MissExpert{ids[k], 1};
                const int np = m::split_misses(miss, nm, share[l]);
                for (int i = np; i < nm; ++i)
                    for (int k = 0; k < kUsed; ++k)
                        if (ids[k] == miss[i].id) on_cpu[k] = 1;
            }
            store.begin_layer(l, ids, kUsed, on_cpu);
            if (v.prefetch) {   // Q10's shape: the next layer's experts during this one, plus wrong guesses
                const int nl = (l + 1) % kLayers, nt_ = l + 1 < kLayers ? t : t + 1;
                if (nt_ < kTokens) store.prefetch(nl, wl.ids[nt_][nl], kUsed);
                int32_t g[4];
                for (int32_t& e : g) e = (int32_t)(guess() % kExperts);
                store.prefetch(nl, g, 4);
            }
            std::vector<char> resident(kUsed, 0), queued(kUsed, 0);
            int ready_cpu[kUsed], n_ready_cpu = 0;
            for (int k = 0; k < kUsed; ++k) {
                const ExpertRef& er = store.ref(k);
                check(er.cpu == (on_cpu[k] != 0 && er.source != ExpertSource::Vram),
                      std::string(v.name) + ": store lane differs from the planned lane");
                r.lane_cpu[b * kUsed + k] = er.cpu;
                r.lane_vram[b * kUsed + k] = er.source == ExpertSource::Vram;
                ++r.lane_n[er.source == ExpertSource::Vram ? 0
                                                           : (er.source == ExpertSource::Ram ? 1 : 3) + (er.cpu ? 0 : 1)];
                if (er.cpu) {
                    if (er.host_ready) ready_cpu[n_ready_cpu++] = k;
                    continue;
                }
                if (!er.uploaded) continue;
                if (er.ready) queued[k] = 1;
                else resident[k] = 1;
            }
            // S4 groups by arrival class: resident, queued, then the SSD arrivals in k order.
            int gpos[kUsed] = {}, ng = 0;
            auto put = [&](int k) {
                const ExpertRef& er = store.ref(k);
                gh[ng] = m::ExpertGroup{};
                gh[ng].gate = er.dev + store.part_offset(l, 0);
                gh[ng].up = er.dev + store.part_offset(l, 1);
                gh[ng].down = er.dev + store.part_offset(l, 2);
                gh[ng].nc = 1;
                gh[ng].slot[0] = k;
                gpos[k] = ng++;
            };
            for (int k = 0; k < kUsed; ++k) if (resident[k]) put(k);
            for (int k = 0; k < kUsed; ++k) if (queued[k]) put(k);
            for (int k = 0; k < kUsed; ++k)
                if (!store.ref(k).cpu && !resident[k] && !queued[k]) put(k);
            if (ng) cuda_ok(cudaMemcpyAsync(d.groups, gh, (size_t)ng * sizeof(m::ExpertGroup), cudaMemcpyHostToDevice, s), "groups");
            cuda_ok(cudaMemcpyAsync(d.x, wl.x[t][l].data(), kHidden * sizeof(float), cudaMemcpyHostToDevice, s), "x");
            std::memcpy(h_x, wl.x[t][l].data(), kHidden * sizeof(float));
            cuda_ok(cudaMemcpyAsync(d.w, wl.w[t][l], kUsed * sizeof(float), cudaMemcpyHostToDevice, s), "w");
            const bool f32 = xk[l].act == m::ExpertAct::F32;
            if (!f32) q::quantize_q8_1(d.x, d.xq, kHidden, 1, s);
            auto launch = [&](int g0, int cnt, int k_lo, int k_hi) {
                const m::ExpertDims dims{kHidden, kFf};
                m::ExpertActs xa, ha;
                if (f32) {
                    xa.f32 = d.x;
                    ha.f32 = d.h;
                } else {
                    xa.q8_1 = d.xq;
                    ha.q8_1 = d.hq;
                }
                m::expert_gate_up(xk[l], d.groups + g0, cnt, 1, xa, 1, d.h, kUsed, dims, s);
                if (!f32)
                    q::quantize_q8_1(d.h + (size_t)k_lo * kFf, d.hq + q8_1_bytes((size_t)k_lo * kFf), kFf, k_hi - k_lo + 1, s);
                m::expert_down(xk[l], d.groups + g0, cnt, 1, ha, kUsed, d.yd, dims, s);
            };
            auto launch_class = [&](const std::vector<char>& want) {
                int cnt = 0, k_lo = -1, k_hi = -1;
                for (int k = 0; k < kUsed; ++k) {
                    if (!want[k]) continue;
                    if (k_lo < 0) k_lo = k;
                    k_hi = k;
                    ++cnt;
                }
                if (cnt) launch(gpos[k_lo], cnt, k_lo, k_hi);
            };
            m::CpuExpertJob jobs[kUsed];
            const int32_t tok0 = 0;
            auto run_cpu = [&](const int* ks, int cnt) {
                for (int i = 0; i < cnt; ++i) {
                    const ExpertRef& er = store.ref(ks[i]);
                    jobs[i] = m::CpuExpertJob{er.host[0], er.host[1], er.host[2], 1, &tok0, h_y + (size_t)ks[i] * kHidden};
                }
                const auto t0 = Clock::now();
                cpux.run(m::ExpertTypes{kType[l].gu, kType[l].dn}, h_x, 1, jobs, cnt);
                r.cpu_lane_s += secs_since(t0);
            };
            launch_class(resident);
            for (int k = 0; k < kUsed; ++k)
                if (queued[k]) cuda_ok(cudaStreamWaitEvent(s, store.ref(k).ready, 0), "wait queued");
            launch_class(queued);
            if (n_ready_cpu) run_cpu(ready_cpu, n_ready_cpu);
            for (;;) {
                const auto t0 = Clock::now();
                const int k = store.next_ready();
                r.ssd_wait_s += secs_since(t0);
                if (k < 0) break;
                if (store.ref(k).cpu) {
                    run_cpu(&k, 1);
                    continue;
                }
                cuda_ok(cudaStreamWaitEvent(s, store.ref(k).ready, 0), "wait arrival");
                launch(gpos[k], 1, k, k);
            }
            for (int k = 0; k < kUsed;) {   // CPU outputs into their slots, one copy per run of slots
                if (!store.ref(k).cpu) { ++k; continue; }
                int e = k;
                while (e < kUsed && store.ref(e).cpu) ++e;
                cuda_ok(cudaMemcpyAsync(d.yd + (size_t)k * kHidden, h_y + (size_t)k * kHidden,
                                        (size_t)(e - k) * kHidden * sizeof(float), cudaMemcpyHostToDevice, s), "CPU lane H2D");
                k = e;
            }
            nt::q4x::launch_expert_weighted_sum(d.w, d.yd, kUsed, kHidden, d.out, s);
            store.end_layer(s);
            cuda_ok(cudaMemcpyAsync(h_out, d.out, kHidden * sizeof(float), cudaMemcpyDeviceToHost, s), "out D2H");
            cuda_ok(cudaMemcpyAsync(h_yd, d.yd, (size_t)kUsed * kHidden * sizeof(float), cudaMemcpyDeviceToHost, s), "yd D2H");
            cuda_ok(cudaStreamSynchronize(s), "batch sync");
            std::memcpy(r.out.data() + b * kHidden, h_out, kHidden * sizeof(float));
            std::memcpy(r.yd.data() + b * kUsed * kHidden, h_yd, (size_t)kUsed * kHidden * sizeof(float));
            r.batch_ms.push_back(secs_since(t_b) * 1e3);
        }
    store.drain_reads();
    r.seconds = secs_since(t_run);
    r.st = store.stats();
    (void)cudaFreeHost(h_x);
    (void)cudaFreeHost(h_y);
    (void)cudaFreeHost(h_out);
    (void)cudaFreeHost(h_yd);
    (void)cudaFreeHost(gh);
    d.release();
    (void)cudaStreamDestroy(s);
    return r;
}

uint64_t hash_floats(const std::vector<float>& v) { return hash_bytes((const uint8_t*)v.data(), v.size() * 4); }
uint64_t hash_u8(const std::vector<uint8_t>& v) {
    uint64_t h = kHashInit;
    for (uint8_t c : v) h = hash_step(h, c);
    return h;
}

// Every slot against its lane's reference and every output against the host k-order sum.
int compare_to_reference(Reference& ref, const Workload& wl, const RunOut& r, const char* name) {
    int bad_slots = 0, bad_out = 0;
    std::vector<float> ys((size_t)kUsed * kHidden), o(kHidden);
    for (int t = 0; t < kTokens; ++t)
        for (int l = 0; l < kLayers; ++l) {
            const size_t b = (size_t)t * kLayers + l;
            for (int k = 0; k < kUsed; ++k) {
                const std::vector<float>& y = ref.slot(wl, t, l, k, r.lane_cpu[b * kUsed + k] != 0);
                std::memcpy(ys.data() + (size_t)k * kHidden, y.data(), kHidden * sizeof(float));
                if (std::memcmp(y.data(), r.yd.data() + (b * kUsed + k) * kHidden, kHidden * sizeof(float)) != 0) {
                    if (bad_slots++ < 4)
                        std::printf("  %s: token %d layer %d slot %d (%s lane, expert %d) differs from the reference\n", name, t,
                                    l, k, r.lane_cpu[b * kUsed + k] ? "CPU" : "GPU", wl.ids[t][l][k]);
                }
            }
            host_ordered_sum(wl.w[t][l], ys.data(), o.data());
            if (std::memcmp(o.data(), r.out.data() + b * kHidden, kHidden * sizeof(float)) != 0) ++bad_out;
        }
    check(bad_slots == 0, std::string(name) + ": " + std::to_string(bad_slots) + " slot(s) not bitwise the reference");
    check(bad_out == 0, std::string(name) + ": " + std::to_string(bad_out) + " layer output(s) not bitwise the host sum");
    return bad_slots + bad_out;
}

} // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::puts("SKIP: no GPU visible");
        return 77;
    }
    cuda_ok(cudaSetDevice(0), "set device");
    syscall(SYS_ioprio_set, 1 /*IOPRIO_WHO_PROCESS*/, 0, 3 << 13 /*IDLE*/);
    std::string dir, log;
    if (const char* e = std::getenv("Q4X_LANES_DIR")) dir = e;
    else if (const char* t = std::getenv("TMPDIR")) dir = t;
    else dir = "/var/tmp";
    if (const char* e = std::getenv("Q4X_LANES_LOG")) log = e;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--dir") dir = argv[++i];
        else if (std::string(argv[i]) == "--log") log = argv[++i];
    }
    if (log.empty()) log = dir + "/q4x_lanes_log.json";
    const LaneFile lf = lane_layout(dir);
    if (!lane_file_create(lf)) {
        std::puts("FAIL: cannot create the synthetic file");
        return 1;
    }
    Workload* wl = new Workload;
    make_workload(*wl);

    using nt::moe::SplitMode;
    const Variant fixed_v[3] = {{"fixed-a", SplitMode::Hybrid, 6, 5, 0, false, 24},
                                {"fixed-b", SplitMode::Hybrid, 2, 1, 3000, true, 12},
                                {"fixed-c", SplitMode::Hybrid, 4, 3, 1500, true, 40}};
    const Variant cpu_v[2] = {{"allcpu-a", SplitMode::Cpu, 6, 5, 0, false, 24},
                              {"allcpu-b", SplitMode::Cpu, 2, 2, 3000, true, 12}};
    std::string js = "{\"test\":\"test_q4x_lanes\",\"file\":\"" + lf.path + "\",\"file_bytes\":" + std::to_string(lf.size) +
                     ",\"layers\":[\"iq2_xxs/q2_0\",\"iq2_s/q2_0\",\"iq1_m/q2_0\",\"q8_0/q8_0\"],\"experts\":64,\"tokens\":" +
                     std::to_string(kTokens) + ",\"n_used\":" + std::to_string(kUsed) + ",\"vram_slots_per_layer\":" +
                     std::to_string(kVramPerLayer) + ",\"shares\":[";
    {
        nt::moe::SplitConfig sc;
        for (int l = 0; l < kLayers; ++l)
            js += (l ? "," : "") + std::to_string(nt::moe::start_share(sc, kLinkGbps, kType[l].cpu_rate));
    }
    js += "],\"runs\":[";
    const auto t0 = Clock::now();
    double mixed_rel = 0;
    try {
        Reference ref;
        auto mode_runs = [&](const Variant* vs, int n, bool first_mode) {
            std::vector<RunOut> runs;
            for (int i = 0; i < n; ++i) {
                runs.push_back(run_variant(lf, *wl, vs[i]));
                const RunOut& r = runs.back();
                compare_to_reference(ref, *wl, r, vs[i].name);
                std::vector<double> bm = r.batch_ms;
                std::sort(bm.begin(), bm.end());
                char b[640];
                std::snprintf(b, sizeof b,
                              "%s{\"name\":\"%s\",\"split\":\"%s\",\"readers\":%d,\"cpu_workers\":%d,\"max_delay_us\":%d,"
                              "\"prefetch\":%s,\"ram_slots_per_layer\":%zu,\"out_hash\":\"%s\",\"yd_hash\":\"%s\","
                              "\"lane_hash\":\"%s\",\"vram_digest\":\"%s\",\"lanes\":{\"vram\":%" PRIu64 ",\"ram_cpu\":%" PRIu64
                              ",\"ram_gpu\":%" PRIu64 ",\"ssd_cpu\":%" PRIu64 ",\"ssd_gpu\":%" PRIu64
                              "},\"seconds\":%.4f,\"batch_ms_median\":%.4f,\"batch_ms_max\":%.4f,\"ssd_wait_s\":%.4f,"
                              "\"cpu_lane_s\":%.4f,\"store\":",
                              first_mode && i == 0 ? "" : ",", vs[i].name, vs[i].mode == SplitMode::Cpu ? "cpu" : "hybrid fixed",
                              vs[i].readers, vs[i].workers, vs[i].max_delay_us, vs[i].prefetch ? "true" : "false",
                              vs[i].ram_per_layer, hex64(hash_floats(r.out)).c_str(), hex64(hash_floats(r.yd)).c_str(),
                              hex64(hash_u8(r.lane_cpu) ^ (hash_u8(r.lane_vram) << 1)).c_str(),
                              hex64(r.st.vram_digest).c_str(), r.lane_n[0], r.lane_n[1], r.lane_n[2], r.lane_n[3], r.lane_n[4],
                              r.seconds, bm[bm.size() / 2], bm.back(), r.ssd_wait_s, r.cpu_lane_s);
                js += b + stats_json(r.st) + "}";
                std::printf("%-9s out %s lanes V %" PRIu64 " ram-cpu %" PRIu64 " ram-gpu %" PRIu64 " ssd-cpu %" PRIu64
                            " ssd-gpu %" PRIu64 " ram_hits %" PRIu64 " nvme %" PRIu64 " prefetch %" PRIu64 " %.2f s\n",
                            vs[i].name, hex64(hash_floats(r.out)).c_str(), r.lane_n[0], r.lane_n[1], r.lane_n[2], r.lane_n[3],
                            r.lane_n[4], r.st.ram_hits, r.st.nvme_misses, r.st.prefetch_issued, r.seconds);
                std::fflush(stdout);
            }
            bool tiers_differ = false;
            for (int i = 1; i < n; ++i) {
                const std::string w = std::string(vs[i].name) + " vs " + vs[0].name;
                check(runs[i].out == runs[0].out, w + ": layer outputs differ (I7)");
                check(runs[i].yd == runs[0].yd, w + ": expert slot outputs differ (I7)");
                check(runs[i].lane_cpu == runs[0].lane_cpu && runs[i].lane_vram == runs[0].lane_vram, w + ": lanes differ (I7)");
                check(runs[i].st.vram_digest == runs[0].st.vram_digest, w + ": VRAM digest differs (I7 rule 2)");
                tiers_differ = tiers_differ || runs[i].lane_n[1] != runs[0].lane_n[1] || runs[i].lane_n[2] != runs[0].lane_n[2];
            }
            check(tiers_differ, std::string(vs[0].name) + ": RAM-vs-SSD membership never differed between variants (vacuous)");
            return runs;
        };
        const std::vector<RunOut> fr = mode_runs(fixed_v, 3, true);
        mixed_rel = ref.gpu_vs_cpu_max_rel;
        const std::vector<RunOut> cr = mode_runs(cpu_v, 2, false);
        for (int i = 0; i < 5; ++i)
            check(fr[0].lane_n[i] > 0, "fixed-a: lane/source combination " + std::to_string(i) + " never occurs (vacuous)");
        check(cr[0].lane_n[0] == 0 && cr[0].lane_n[2] == 0 && cr[0].lane_n[4] == 0, "allcpu: an expert ran on the GPU");
        check(cr[0].lane_n[1] > 0 && cr[0].lane_n[3] > 0, "allcpu: no RAM-held or no SSD-landed CPU expert (vacuous)");
        // Mixed mode: the GPU lane's q8_1 / f32 arithmetic against the CPU lane's (GEMV-level noise).
        check(mixed_rel > 0 && mixed_rel < 0.05, "mixed mode: GPU-lane slots vs the CPU reference, relative L2 " +
                                                       std::to_string(mixed_rel) + " outside (0, 0.05)");
        js += "],\"reference\":{\"fixed_out_hash\":\"" + hex64(hash_floats(fr[0].out)) + "\",\"allcpu_out_hash\":\"" +
              hex64(hash_floats(cr[0].out)) + "\",\"gpu_lane_vs_cpu_rel_l2_max\":" + std::to_string(mixed_rel) +
              ",\"cpu_isa\":\"" + q::cpu_isa_name(q::cpu_isa()) + "\",\"silu\":\"" +
              nt::moe::silu_form_name(nt::moe::silu_form()) + "\"}";
        std::printf("mixed mode: GPU-lane slots vs CPU reference, max relative L2 %.3g\n", mixed_rel);
    } catch (const std::exception& e) {
        check(false, std::string("unexpected exception: ") + e.what());
        js += "]";
    }
    js += ",\"seconds\":" + std::to_string(secs_since(t0)) + ",\"failures\":[";
    for (size_t i = 0; i < g_failures.size(); ++i) {
        std::string f = g_failures[i];
        for (auto& c : f) if (c == '"' || c == '\\') c = '\'';
        js += (i ? ",\"" : "\"") + f + "\"";
    }
    js += std::string("],\"result\":\"") + (g_fail ? "FAIL" : "PASS") + "\"}\n";
    if (FILE* fo = std::fopen(log.c_str(), "w")) {
        std::fputs(js.c_str(), fo);
        std::fclose(fo);
        std::printf("log: %s\n", log.c_str());
    }
    delete wl;
    std::printf("%s: %d failure(s) in %.1f s\n", g_fail ? "FAIL" : "PASS", g_fail, secs_since(t0));
    return g_fail ? 1 : 0;
}
