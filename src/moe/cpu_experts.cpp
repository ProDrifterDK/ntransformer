// CPU miss lane (DESIGN-v2b 4.1, 4.2, 4.4). Owner: S5.
//
// swiglu_row emulates ggml_vec_swiglu_f32 / ggml_v_silu / ggml_v_expf (ggml/src/ggml-cpu/vec.h and
// vec.cpp at llama.cpp e6d624b9a, the __AVX512F__ && __AVX512DQ__ and __AVX2__ && __FMA__ branches) one
// lane at a time in portable code. The dots and activation quantizers are S2's (src/quant/cpu).
//
// ggml: MIT License, Copyright (c) 2023-2026 The ggml authors. (third_party/NOTICE-ggml-strata.md)

#include "cpu_experts.h"

#include "platform/hw_probe.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

// Exact code: every multiply and add rounds on its own; fused steps are std::fma, as in the intrinsics.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace nt::moe {

namespace {

using quant::QType;

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("cpu_experts: ") + what);
}

inline float as_float(uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

inline uint32_t as_u32(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return u;
}

// ggml_v_expf, AVX2 + FMA form, one lane.
float expf_avx2(float x) {
    const float r = 0x1.8p23f;
    const float z = std::fma(x, 0x1.715476p+0f, r);
    const float n = z - r;
    const float b = std::fma(-n, 0x1.7f7d1cp-20f, std::fma(-n, 0x1.62e4p-1f, x));
    const uint32_t e = as_u32(z) << 23;
    const float k = as_float(e + as_u32(1.0f));
    const bool c = std::fabs(n) > 126.0f;
    const float u = b * b;
    const float j = std::fma(std::fma(std::fma(0x1.0e4020p-7f, b, 0x1.573e2ep-5f), u,
                                      std::fma(0x1.555e66p-3f, b, 0x1.fffdb6p-2f)),
                             u, 0x1.ffffecp-1f * b);
    if (!c) return std::fma(j, k, k);
    const uint32_t g = n <= 0.0f ? 0x82000000u : 0u;
    const float s1 = as_float(g + 0x7f000000u);
    const float s2 = as_float(e - g);
    if (std::fabs(n) > 192.0f) return s1 * s1;
    return std::fma(s2, j, s2) * s1;
}

// ggml_v_expf, AVX-512 form, one lane: the polynomial ends in + 1 and _mm512_scalef_ps applies 2^n.
float expf_avx512(float x) {
    const float r = 0x1.8p23f;
    const float z = std::fma(x, 0x1.715476p+0f, r);
    const float n = z - r;
    const float b = std::fma(-n, 0x1.7f7d1cp-20f, std::fma(-n, 0x1.62e4p-1f, x));
    const float u = b * b;
    const float j = std::fma(std::fma(std::fma(0x1.0e4020p-7f, b, 0x1.573e2ep-5f), u,
                                      std::fma(0x1.555e66p-3f, b, 0x1.fffdb6p-2f)),
                             u, std::fma(0x1.ffffecp-1f, b, 1.0f));
    if (std::fabs(n) > 192.0f) return n <= 0.0f ? 0.0f : INFINITY;
    if (std::isnan(n)) return n + j;
    return std::ldexp(j, (int) n);   // scalef: n is integral here and |n| <= 192
}

int block_size(QType t) {
    switch (t) {
        case QType::Q8_0: return quant::QK8_0;
        case QType::Q2_0: return quant::QK2_0;
        default:          return quant::QK_K;
    }
}

// Rows per work item: about 16 KiB of weights, a multiple of 16 rows (16 output floats = one cache line).
int rows_per_item(size_t row_bytes, int rows) {
    int r = (int) std::max<size_t>(16, (16384 / std::max<size_t>(row_bytes, 1)) & ~size_t(15));
    return std::min(r, rows);
}

bool cpu_has_avx512_silu() {
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq");
#else
    return false;
#endif
}

} // namespace

SiluForm silu_form() {
    static const SiluForm form = [] {
        const SiluForm native = cpu_has_avx512_silu() ? SiluForm::avx512 : SiluForm::avx2;
        const char* v = std::getenv("Q4X_CPU_SILU");
        if (v == nullptr || v[0] == '\0' || std::strcmp(v, "native") == 0) return native;
        if (std::strcmp(v, "avx2") == 0) return SiluForm::avx2;
        if (std::strcmp(v, "avx512") == 0) return SiluForm::avx512;
        std::fprintf(stderr, "cpu_experts: invalid Q4X_CPU_SILU=%s; using native (%s)\n", v,
                     native == SiluForm::avx512 ? "avx512" : "avx2");
        return native;
    }();
    return form;
}

const char* silu_form_name(SiluForm f) { return f == SiluForm::avx512 ? "avx512" : "avx2"; }

void swiglu_row(SiluForm form, int n, float* y, const float* x, const float* g) {
    for (int i = 0; i < n; ++i) {
        const float e = form == SiluForm::avx512 ? expf_avx512(0.0f - x[i]) : expf_avx2(0.0f - x[i]);
        y[i] = (x[i] / (1.0f + e)) * g[i];
    }
}

CpuPoolOptions cpu_expert_pool_options(int workers, bool env_override) {
    CpuPoolOptions o;
    o.workers = std::max(0, workers);
    if (env_override) {
        if (const char* v = std::getenv("Q4X_CPU_WORKERS"); v != nullptr && v[0] != '\0') {
            char* end = nullptr;
            errno = 0;
            const long w = std::strtol(v, &end, 10);
            if (errno == 0 && end != v && *end == '\0' && w >= 0 && w <= 1024) o.workers = (int) w;
            else std::fprintf(stderr, "cpu_experts: invalid Q4X_CPU_WORKERS=%s; using %d\n", v, o.workers);
        }
    }
    o.pin = physical_first_pin_order();
    o.spin_us = kCpuExpertSpinUs;
    o.grain = 1;   // work items are already sized (rows_per_item)
    return o;
}

CpuPoolOptions cpu_expert_pool_options(const platform::HwProbe& probe) {
    return cpu_expert_pool_options(probe.workers, true);
}

CpuExperts::CpuExperts(CpuPool& pool, int n_embd, int n_ff)
    : pool_(pool), n_embd_(n_embd), n_ff_(n_ff), isa_(quant::cpu_isa()), silu_(silu_form()) {
    require(n_embd > 0 && n_ff > 0, "n_embd and n_ff must be positive");
}

void CpuExperts::run(const ExpertTypes& types, const float* x, int T, const CpuExpertJob* jobs, int n_jobs) {
    if (n_jobs <= 0) return;
    require(T > 0 && x != nullptr && jobs != nullptr, "x, T and jobs required");
    const QType act = quant::vec_dot_type(types.gate_up), hact = quant::vec_dot_type(types.down);
    const quant::VecDotFn dot_gu = quant::vec_dot_fn(types.gate_up, isa_);
    const quant::VecDotFn dot_d = quant::vec_dot_fn(types.down, isa_);
    const quant::QuantizeRowFn quant_x = quant::quantize_row_fn(act, isa_);
    const quant::QuantizeRowFn quant_h = quant::quantize_row_fn(hact, isa_);
    require(dot_gu && dot_d && quant_x && quant_h, "expert type without a CPU kernel");
    require(n_embd_ % block_size(types.gate_up) == 0 && n_embd_ % block_size(act) == 0,
            "n_embd is not a multiple of the gate/up block sizes");
    require(n_ff_ % block_size(types.down) == 0 && n_ff_ % block_size(hact) == 0,
            "n_ff is not a multiple of the down block sizes");
    const size_t rb_gu = quant::row_bytes(types.gate_up, n_embd_), rb_d = quant::row_bytes(types.down, n_ff_);
    const size_t rb_x = quant::row_bytes(act, n_embd_), rb_h = quant::row_bytes(hact, n_ff_);

    pair0_.resize((size_t) n_jobs + 1);
    pair0_[0] = 0;
    for (int jb = 0; jb < n_jobs; ++jb) {
        const CpuExpertJob& j = jobs[jb];
        require(j.n_tok >= 0, "negative n_tok");
        if (j.n_tok > 0) {
            require(j.gate && j.up && j.down && j.tok && j.out, "job pointers required");
            for (int t = 0; t < j.n_tok; ++t) require(j.tok[t] >= 0 && j.tok[t] < T, "token index outside [0, T)");
        }
        pair0_[jb + 1] = pair0_[jb] + j.n_tok;
    }
    const int64_t pairs = pair0_[n_jobs];
    if (pairs == 0) return;
    qx_.resize((size_t) T * rb_x);
    g_.resize((size_t) pairs * n_ff_);
    u_.resize((size_t) pairs * n_ff_);
    h_.resize((size_t) pairs * n_ff_);
    qh_.resize((size_t) pairs * rb_h);
    if (left_cap_ < n_jobs) {
        left_.reset(new std::atomic<int>[n_jobs]);
        left_cap_ = n_jobs;
    }

    // 1. quantize x per token (one index runs on the caller without waking the pool)
    pool_.run(T, [&](int64_t t) { quant_x(x + (size_t) t * n_embd_, qx_.data() + (size_t) t * rb_x, n_embd_); });

    // 2. gate and up rows; the last item of a job computes its swiglu and quantizes h
    const int r_gu = rows_per_item(rb_gu, n_ff_);
    const int chunks_gu = (n_ff_ + r_gu - 1) / r_gu;
    const int64_t per_job_gu = 2 * (int64_t) chunks_gu;
    for (int jb = 0; jb < n_jobs; ++jb) left_[jb].store((int) per_job_gu, std::memory_order_relaxed);
    pool_.run((int64_t) n_jobs * per_job_gu, [&](int64_t item) {
        const int jb = (int) (item / per_job_gu);
        const CpuExpertJob& j = jobs[jb];
        if (j.n_tok == 0) return;
        const int64_t rest = item % per_job_gu;
        const bool is_up = rest >= chunks_gu;
        const int r0 = (int) (rest % chunks_gu) * r_gu, r1 = std::min(n_ff_, r0 + r_gu);
        const uint8_t* w = static_cast<const uint8_t*>(is_up ? j.up : j.gate);
        float* out = (is_up ? u_.data() : g_.data()) + (size_t) pair0_[jb] * n_ff_;
        for (int r = r0; r < r1; ++r) {
            const uint8_t* row = w + (size_t) r * rb_gu;
            for (int t = 0; t < j.n_tok; ++t)
                dot_gu(n_embd_, out + (size_t) t * n_ff_ + r, row, qx_.data() + (size_t) j.tok[t] * rb_x);
        }
        if (left_[jb].fetch_sub(1, std::memory_order_acq_rel) == 1) {
            for (int t = 0; t < j.n_tok; ++t) {
                const size_t p = (size_t) pair0_[jb] + t;
                float* h = h_.data() + p * n_ff_;
                swiglu_row(silu_, n_ff_, h, g_.data() + p * n_ff_, u_.data() + p * n_ff_);
                quant_h(h, qh_.data() + p * rb_h, n_ff_);
            }
        }
    });

    // 3. down rows: one output value per (row, token), written by the item that owns the row
    const int r_d = rows_per_item(rb_d, n_embd_);
    const int chunks_d = (n_embd_ + r_d - 1) / r_d;
    pool_.run((int64_t) n_jobs * chunks_d, [&](int64_t item) {
        const int jb = (int) (item / chunks_d);
        const CpuExpertJob& j = jobs[jb];
        if (j.n_tok == 0) return;
        const int r0 = (int) (item % chunks_d) * r_d, r1 = std::min(n_embd_, r0 + r_d);
        const uint8_t* w = static_cast<const uint8_t*>(j.down);
        for (int r = r0; r < r1; ++r) {
            const uint8_t* row = w + (size_t) r * rb_d;
            for (int t = 0; t < j.n_tok; ++t)
                dot_d(n_ff_, j.out + (size_t) t * n_embd_ + r, row, qh_.data() + ((size_t) pair0_[jb] + t) * rb_h);
        }
    });
}

namespace {

// Valid blocks of type t from random bytes: fp16 scales small and normal, Q8_0 values in [-127, 127].
void synthetic_blocks(QType t, uint8_t* p, size_t bytes, uint64_t seed) {
    uint64_t s = seed | 1;
    for (size_t i = 0; i < bytes; i += 8) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        std::memcpy(p + i, &s, std::min<size_t>(8, bytes - i));
    }
    const size_t bb = quant::row_bytes(t, block_size(t));
    for (uint8_t* b = p; b + bb <= p + bytes; b += bb) {
        if (t == QType::IQ1_M) {   // the scale is the top nibbles of the four 16-bit scale words: 0x2c00
            b[49] &= 0x0f; b[51] &= 0x0f; b[53] = (uint8_t) ((b[53] & 0x0f) | 0xc0); b[55] = (uint8_t) ((b[55] & 0x0f) | 0x20);
            continue;
        }
        b[1] = (uint8_t) (0x20 | (b[1] & 0x03));   // d = 2^-7 .. 2^-6
        if (t == QType::Q8_0)
            for (size_t j = 2; j < bb; ++j) if (b[j] == 0x80) b[j] = 0x81;
    }
}

} // namespace

double lane_rate(CpuPool& pool, const ExpertTypes& types, int n_embd, int n_ff, int k, int readings, double seconds) {
    using Clock = std::chrono::steady_clock;
    const size_t mat_gu = quant::row_bytes(types.gate_up, n_embd) * n_ff, mat_d = quant::row_bytes(types.down, n_ff) * n_embd;
    const size_t eb = 2 * mat_gu + mat_d;
    require(eb > 0 && k > 0 && readings > 0, "lane_rate: bad shape");
    const int n_ex = (int) std::max<size_t>((size_t) k + 1, (96u << 20) / eb);
    std::vector<uint8_t> w((size_t) n_ex * eb);
    for (int e = 0; e < n_ex; ++e) {
        uint8_t* base = w.data() + (size_t) e * eb;
        synthetic_blocks(types.gate_up, base, 2 * mat_gu, 0x9e3779b97f4a7c15ull * (e + 1));
        synthetic_blocks(types.down, base + 2 * mat_gu, mat_d, 0xc2b2ae3d27d4eb4full * (e + 1));
    }
    std::vector<float> x((size_t) n_embd), y((size_t) k * n_embd);
    uint64_t s = 0x243f6a8885a308d3ull;
    for (float& v : x) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; v = (float) ((int) (s % 2001) - 1000) * 1e-3f; }
    CpuExperts lane(pool, n_embd, n_ff);
    const int32_t tok0 = 0;
    std::vector<CpuExpertJob> jobs((size_t) k);
    size_t cursor = 0;
    auto layer = [&] {
        for (int i = 0; i < k; ++i) {
            const uint8_t* base = w.data() + (cursor++ % (size_t) n_ex) * eb;
            jobs[i] = {base, base + mat_gu, base + 2 * mat_gu, 1, &tok0, y.data() + (size_t) i * n_embd};
        }
        lane.run(types, x.data(), 1, jobs.data(), k);
    };
    layer();   // warm-up: scratch sized, workers awake
    std::vector<double> rates;
    for (int r = 0; r < readings; ++r) {
        const Clock::time_point t0 = Clock::now();
        int64_t calls = 0;
        double dt = 0.0;
        do {
            layer();
            ++calls;
            dt = std::chrono::duration<double>(Clock::now() - t0).count();
        } while (dt < seconds);
        rates.push_back((double) calls * (double) k * (double) eb / dt / 1e9);
    }
    std::sort(rates.begin(), rates.end());
    return rates[rates.size() / 2];
}

} // namespace nt::moe
