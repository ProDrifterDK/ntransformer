#pragma once

// qwen4exp (Qwen3.8-Flash-Next) device-resident decode forward and CLI entry. Owner: T2.1.
//
// One token per step (prefill is token by token until Phase 3). The host only hashes the
// PLE n-gram, dequantizes the token's embedding row, reads the router's expert ids back
// once per layer to drive the streamer, and samples. Everything else runs on one compute
// stream: dense weights are uploaded once into a VRAM arena, routed experts come from the
// T1.5 streamer (VRAM SLRU tier <- pinned RAM SLRU tier <- O_DIRECT GGUF reads) and PLE rows
// from the T1.6 row store.
//
// Environment:
//   Q4X_VRAM_GB      VRAM expert tier in GB (default 8, capped by free device memory)
//   Q4X_RAM_GB       pinned RAM expert tier in GiB (default 5)
//   Q4X_VRAM_PROT    VRAM SLRU protected percent (default 75, T0.4 recommendation)
//   Q4X_RAM_PROT     RAM SLRU protected percent (default 50, T0.4 recommendation)
//   Q4X_DEVICE_MAX_GB      cap on total device use (all processes) after the VRAM tier (default 14)
//   Q4X_DEVICE_RESERVE_GB  device memory left free when sizing the VRAM tier (default 1)
//   Q4X_READERS      reader threads (default 6)
//   Q4X_READ_CHUNK_KB  largest expert read request in KiB, a multiple of 4 (default 0 = one
//                    request per expert matrix); smaller requests raise the NVMe queue depth
//   Q4X_STEP_LOG=<file>  per-step timing and tier counters, one line per forward step (T2.3);
//                    work part = step_s - ssd_wait_s, host_gap_s = C1's per-layer host gap summed
//   Q4X_PIPELINE=0   disable pipelined arrival (wait for every expert of a layer, then compute);
//                    for A/B measurement only, the logits are the same bits either way
//   Q4X_PART_H2D=0   copy an NVMe miss to VRAM only once all its matrices are read (default 1:
//                    each matrix is copied as soon as it lands); A/B only, same bits
//   Q4X_MISS_SPLIT   cpu | gpu | hybrid (default): where the routed experts that miss VRAM (in
//                    the RAM arena or on the SSD) are computed, moe/miss_split.h; gpu is the
//                    Phase 2 behaviour (no CPU pool)
//   Q4X_MISS_SHARE   fixed (default: from the hardware probe cache, measured once when absent) |
//                    auto (refined online, not repeatable) | <0..1>: hybrid's PCIe share
//   Q4X_CPU_WORKERS  CPU lane pool workers besides the caller (default physical cores - 1)
//   Q4X_IGNORE_EOS=1 (CLI) keep generating past EOS, like the oracle dump tool's --n-gen
//   Q4X_ACT_Q8       llama.cpp CPU parity mode (q4x_moe.h): every Q8_0 GEMV (forward, hc_mix,
//                    PLE, routed experts, LM head) quantizes its activations to Q8_0, and the
//                    BF16 indexer projections get BF16-rounded activations, as ggml-cpu does;
//                    other weight types take their ggml-cpu vec_dot_type activations
//                    (q4x_dense.h: q8_0, q8_K or BF16)
//   Q4X_DUMP=<dir>   oracle-format activation dump of the prompt pass (qwen4exp-dump-v1)
//   Q4X_DUMP_GEN=1   also dump the generated tokens (one chunk per token)
//   Q4X_DUMP_FILTER=<regex>  with Q4X_DUMP: keep only the tensors whose key (e.g. Kcur-3.dup1)
//                    the ECMAScript regex matches anywhere; Q4X_FORCE still forces every
//                    tensor the oracle dump holds (long prompts, e.g. the L set)
//   Q4X_FORCE=<dir>  with Q4X_DUMP: after each dumped tensor of the prompt pass, the oracle
//                    dump's value replaces ours, so each tensor checks one op on the
//                    reference's inputs (DESIGN 5.3); not with Q4X_DUMP_GEN
//   Q4X_TRACE=<file> routing trace: one line per (token, layer)

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace nt {
class GGUFLoader;
}

namespace nt::q4x {

struct Config;
struct Inventory;

struct GenOptions {
    std::string prompt;
    int   max_tokens     = 64;
    float temperature    = 0.7f;
    int   top_k          = 40;
    float top_p          = 0.9f;
    float repeat_penalty = 1.1f;
    int   repeat_window  = 64;
    uint64_t seed        = 42;
    int   ctx            = 4096;
    bool  verbose        = true;

    std::vector<int> token_ids;
    std::string dump_logits;
    bool inspect = false;   // --inspect: print hparams and tensor inventory, then exit
};

// Returns -1 when the file is not a qwen4exp model, otherwise the process exit code.
int run_cli(const std::string& model_path, const GenOptions& opt);

// ---------------------------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------------------------

struct EngineOptions {
    int    ctx = 4096;                 // KV / QSA capacity in tokens
    double vram_tier_gb = 8.0;         // expert VRAM tier (GB, 1e9 B)
    double ram_tier_gib = 5.0;         // expert pinned RAM tier (GiB)
    int    vram_protected_percent = 75;
    int    ram_protected_percent = 50;
    int    readers = 6;
    int    read_chunk_kb = 0;          // Q4X_READ_CHUNK_KB (0 = one request per expert matrix)
    std::string step_log;              // Q4X_STEP_LOG
    bool   pipeline = true;            // Q4X_PIPELINE (0: wait for every expert, then compute)
    bool   part_h2d = true;            // Q4X_PART_H2D (0: copy a miss to VRAM only once all parts are in)
    double device_reserve_gb = 1.0;    // device memory left free when sizing the VRAM tier
    std::string dump_dir;              // Q4X_DUMP
    bool   dump_gen = false;           // Q4X_DUMP_GEN
    std::string dump_filter;           // Q4X_DUMP_FILTER (empty: every tensor)
    std::string trace_path;            // Q4X_TRACE
    std::string force_dir;             // Q4X_FORCE: oracle dump whose values replace ours after
                                       // each dumped tensor of the prompt pass (needs Q4X_DUMP)
    bool   verbose = true;

    // Fills the fields above from the environment variables listed at the top of this file.
    void from_env();
};

struct EngineStats {
    uint64_t tokens = 0;
    double   load_seconds = 0;          // resident upload
    size_t   resident_bytes = 0;        // dense weights in VRAM
    double   step_seconds = 0;          // summed wall time of step()
    double   io_wait_seconds = 0;       // time blocked in the streamer (begin_layer/next_ready)
    double   ple_seconds = 0;           // time in PLE row fetches
    double   ssd_wait_seconds = 0;      // blocked in the store waiting for reads (step time - this = work)
    double   cpu_lane_seconds = 0;      // CPU pool computing misses
    double   host_gap_seconds = 0;      // router readback -> first expert launch, last expert -> ordered sum
    uint64_t cpu_experts = 0, gpu_misses = 0;   // misses computed by the CPU lane / uploaded to the GPU
    uint64_t vram_hits = 0, ram_hits = 0, nvme_misses = 0;
    uint64_t read_bytes = 0, h2d_bytes = 0;
    double   reader_busy_seconds = 0;
    uint64_t ple_rows = 0, ple_lru_hits = 0;
    size_t   engine_vram_bytes = 0;     // everything this engine cudaMalloc'd (incl. expert tier)
    size_t   pinned_bytes = 0;          // pinned host memory (expert RAM tier + staging)
    size_t   device_used_peak = 0;      // device total - free, peak seen (includes other processes)
    size_t   vram_tier_slots = 0, ram_tier_slots = 0;
};

class Engine {
public:
    // Opens the shards, uploads the resident weights and builds the streamer and the PLE
    // store. Throws std::runtime_error with a message on failure.
    Engine(const GGUFLoader& loader, const Config& cfg, const Inventory& inv,
           const EngineOptions& opt);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    // Runs the forward for `token` at position n_past() and advances it. The logits stay on
    // the device until logits()/argmax(). dump selects whether this token goes to Q4X_DUMP.
    void step(int32_t token, bool dump);
    int  n_past() const;

    // Copies the last step's logits (vocab floats) to host memory.
    void logits(float* host) const;
    // Device argmax of the last step's logits (ties to the lower id, NaN never wins).
    int32_t argmax() const;
    int vocab() const;

    // Closes the current dump chunk: tensors dumped since the previous call form one chunk
    // (one llama_process call of the oracle format).
    void dump_end_chunk();
    // Writes manifest.json, tokens.json and the tensor files of Q4X_DUMP (no-op without it).
    void dump_finish(const std::vector<int>& prompt_ids, const std::vector<int>& gen_ids);

    EngineStats stats() const;
    std::string stats_line() const;
    // Restarts the per-phase counters of stats() (tokens, step/wait time, tier accesses,
    // bytes) from now, e.g. at the start of decode; load time and peaks are kept.
    void mark_stats();

    struct Impl;
private:
    std::unique_ptr<Impl> impl_;
};

} // namespace nt::q4x
