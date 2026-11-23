#pragma once

// CPU miss lane: routed experts computed on the CPU pool from their quantized blobs in host memory (the
// pinned RAM arena or the read buffer of an SSD-landed expert), for a window of 1..T tokens
// (DESIGN-v2b 4.1, 4.2, 4.4). Owner: S5.
//
// One expert for one token, as the oracle's ggml-cpu computes it (llama.cpp e6d624b9a, build_moe_ffn with
// LLM_FFN_SILU, separate gate and up): x is quantized to the gate/up weight's vec_dot type, g = gate . x
// and u = up . x row by row, h = swiglu(g, u) = silu(g) * u (ggml_vec_swiglu_f32), h is quantized to the
// down weight's vec_dot type, y = down . h row by row. The router weight and the sum over the k experts
// are applied by the caller (on the GPU, in k order).
//
// Window invariance (I7 rule 3): every output value is one vec_dot written by one thread, and
// quantization and swiglu work per token, so the bits do not depend on the worker count, the work split
// or how the window's tokens are grouped into calls.

#include "core/cpu_pool.h"
#include "quant/cpu/quant_cpu.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

namespace nt::platform { struct HwProbe; }

namespace nt::moe {

// Spin before a pool thread parks. Covers the gap between the two dispatches of one layer and between
// layers of one token, so a token's layers find the workers awake; an idle pool parks after it.
constexpr int kCpuExpertSpinUs = 2000;

// The qwen4exp pool: probe.workers (physical cores - 1, within the cgroup CPU quota) or Q4X_CPU_WORKERS,
// pinned with physical_first_pin_order(), spin kCpuExpertSpinUs, one work item per claim.
CpuPoolOptions cpu_expert_pool_options(const platform::HwProbe& probe);
// Same rule from a worker count (the probe's or a test's); env_override reads Q4X_CPU_WORKERS.
CpuPoolOptions cpu_expert_pool_options(int workers, bool env_override = true);

// ggml_vec_swiglu_f32 is ISA-dependent in the oracle: a GGML_NATIVE build uses the AVX-512 silu
// (ggml_v_expf with scalef) when the CPU has AVX512F+DQ, else the AVX2 silu (ggml_v_expf with an
// exponent add). Both are emulated lane by lane in portable code. Q4X_CPU_SILU=native|avx2|avx512,
// default native = the form a native oracle build on this CPU uses (avx2 on CPUs without AVX-512,
// which is the upstream box).
enum class SiluForm { avx2, avx512 };
SiluForm silu_form();   // read once per process
const char* silu_form_name(SiluForm f);
// y[i] = silu(x[i]) * g[i] in the given form.
void swiglu_row(SiluForm form, int n, float* y, const float* x, const float* g);

// gate, up: n_ff rows of n_embd values; down: n_embd rows of n_ff values (row-major ggml blobs).
struct ExpertTypes {
    quant::QType gate_up = quant::QType::Q8_0;
    quant::QType down = quant::QType::Q8_0;
};

struct CpuExpertJob {
    const void* gate = nullptr;
    const void* up = nullptr;
    const void* down = nullptr;
    int n_tok = 0;                 // window tokens routed to this expert
    const int32_t* tok = nullptr;  // their indices in x, any order, each < T
    float* out = nullptr;          // n_tok rows of n_embd: row j is this expert's output for token tok[j]
};

// Owns the scratch of one layer call (grown on demand, reused). Not thread-safe: one caller at a time.
class CpuExperts {
public:
    CpuExperts(CpuPool& pool, int n_embd, int n_ff);

    // x: T rows of n_embd floats. Throws std::invalid_argument on a type without a CPU kernel, a shape that
    // is not a multiple of the block sizes, or a token index outside [0, T).
    void run(const ExpertTypes& types, const float* x, int T, const CpuExpertJob* jobs, int n_jobs);

    int n_embd() const { return n_embd_; }
    int n_ff() const { return n_ff_; }

private:
    CpuPool& pool_;
    int n_embd_, n_ff_;
    quant::CpuIsa isa_;
    SiluForm silu_;
    std::vector<uint8_t> qx_, qh_;                // quantized x per token, quantized h per (job, token)
    std::vector<float> g_, u_, h_;                // gate/up outputs and swiglu per (job, token)
    std::vector<int64_t> pair0_;                  // first (job, token) pair of each job
    std::unique_ptr<std::atomic<int>[]> left_;    // gate/up items left per job
    int left_cap_ = 0;
};

// The lane's decode rate for one expert type pair, GB/s of expert bytes: CpuExperts::run on `pool` with
// one token and k experts per call, rotating over synthetic valid experts of about 96 MB (weights from
// DRAM). Median of `readings` readings of `seconds` each, the statistic of S5's lane bench (a best-of
// would describe an idle machine, not the desktop the lane shares). The hardware probe's CPU rates
// (S1's planner input) come from here.
double lane_rate(CpuPool& pool, const ExpertTypes& types, int n_embd, int n_ff, int k, int readings, double seconds);

} // namespace nt::moe
