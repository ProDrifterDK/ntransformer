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
// Placement (task Q4): the tier sizes, the miss split, the pool and the arena split come from
// moe::plan_moe() (src/moe/planner.h) on this file's footprint and the hardware probe; the Q4X_*
// variables below override its inputs. `--plan` prints the plan and exits without loading.
//
// Environment:
//   Q4X_VRAM_GB      VRAM expert tier in GB (default: the planner's, VRAM free - reserve - dense - KV)
//   Q4X_RAM_GB       pinned RAM arena in GiB (default: the probe's min(MemAvailable, cgroup) - (2 GiB + RAM/64))
//   Q4X_VRAM_PROT    VRAM SLRU protected percent (default 75, T0.4 recommendation)
//   Q4X_RAM_PROT     RAM SLRU protected percent (default 50, T0.4 recommendation)
//   Q4X_DEVICE_MAX_GB      cap on total device use (all processes) after the VRAM tier (default 14); the
//                    tier leaves 0.12 GB for the engine's later allocations (kPostTierBytes) and
//                    follows the live device memory (the desktop's few MB move it by a few slots).
//                    The default mode's bits never depend on the tier (docs/QWEN4EXP.md, determinism)
//   Q4X_DEVICE_RESERVE_GB  device memory left free (default 2.0, Strata's >= 2.0 GB-free rule)
//   Q4X_RAM_PROFILE_PCT  profile-ranked part of the arena, 0-99 (default 0, task SIM); the rest is SLRU
//                    admission, seeded with the next profile ranks
//   Q4X_PROFILE      STRP expert profile (Strata's format) loaded into the arena at start; default
//                    ~/.cache/ntransformer/profiles/<first shard name>.strp when present; none = off
//   Q4X_SWAP_EVERY, Q4X_SWAP_MAX  adaptive VRAM swaps (S8b): every forward step commits its token
//                    (Q9's cadence), and each multiple of EVERY committed tokens runs one round of
//                    at most MAX swaps at the step's end (default 16, 96; 0 = off)
//   Q4X_PROFILE_OUT  where the CLI writes the learned STRP profile on exit (Strata's #477 ranking:
//                    VRAM experts, then the session's routing counts, then the loaded profile);
//                    default the Q4X_PROFILE default path above; none = not written
//   Q4X_READERS      reader threads (default: the plan's, moe::kReadersDefault = 32, when it has an SSD
//                    tier; else 6)
//   Q4X_READ_MERGE_KB  largest merged read in KiB (default 4096; 0 = off): the reads one expert batch or
//                    prefetch issues are sorted by offset and touching parts (the same matrix of
//                    consecutive experts) are read in one request (moe/expert_store.h merge_max)
//   Q4X_RAM_RANK_WINDOW  arena victims with a loaded profile: the worst profile rank among this many oldest
//                    evictable probation entries (0/1 = the SLRU tail; moe/expert_store.h ram_rank_window).
//                    Timing only (I7: never VRAM membership, never bits)
//   Q4X_VRAM_RANK_WINDOW  the same for VRAM victims (probation segment, outside the current batch): VRAM
//                    membership stays a function of the demand sequence and the profile (I7); bits change only
//                    where residency picks a lane (hybrid / cpu split, CPU share)
//   Q4X_READ_CHUNK_KB  largest expert read request in KiB, a multiple of 4; smaller requests raise
//                    the NVMe queue depth. 0 = adaptive (Q10): a demand miss submitted while
//                    fewer reads than readers are in flight is split over the idle readers
//                    (pieces >= 128 KiB; normal decode batches only, a prompt's stream batches and every
//                    prefetch merge instead). -1: one request per expert matrix. Unset (y7): adaptive where
//                    the plan prefetches by default (SSD tier, experts <= 3 MB, MTP off), else -1 (Q10
//                    measured Q8_0 14 % slower with chunks, docs/benchmarks/9070xt-2026-11-24-q10)
//   Q4X_PREFETCH     1: next-layer prefetch (Q10, q4x_prefetch.h): layer l+1's router on layer
//                    l's FFN input picks the experts read into the RAM arena during layer l; the
//                    prediction precision is in the stats line. Same bits either way (I7).
//                    Default (y7): on when the plan has an SSD tier, experts of at most 3 MB
//                    (moe::kReadersLargeExpertBytes) and MTP off; 0 / 1 force it off / on (on still needs
//                    an SSD tier). Q10 measured Q8_0 9-22 % slower with it. A demand batch that routes a predicted expert
//                    moves its prefetch reads still queued to demand priority (moe/expert_store.h)
//   Q4X_PREFETCH_INFLIGHT  0-64: prefetch reads in flight at once during a decode step (default 2;
//                    0 = no cap); the drive shares its bandwidth with the reads it holds, so fewer
//                    of them slow the next layer's demand reads less (y7). Timing only
//   Q4X_PREFETCH_K   1-n_used: only the K best-ranked predictions are read (default n_used = 10).
//                    Timing only
//   Q4X_STEP_LOG=<file>  per-step timing and tier counters, one line per forward step (T2.3);
//                    work part = step_s - ssd_wait_s, host_gap_s = C1's per-layer host gap summed,
//                    dense_issue_s = host time issuing the dense segments, graphs = graphs launched,
//                    swap_s / swaps / swap_reads = the swap boundary at the step's end (host time
//                    in commit_tokens, swaps, swapped-in experts read from the file)
//   Q4X_PIPELINE=0   disable pipelined arrival (wait for every expert of a layer, then compute);
//                    for A/B measurement only, the logits are the same bits either way
//   Q4X_PART_H2D=0   copy an NVMe miss to VRAM only once all its matrices are read (default 1:
//                    each matrix is copied as soon as it lands); A/B only, same bits
//   Q4X_GRAPHS       1 (default): each dense segment (the launches between two MoE sections, minus
//                    the position-dependent attention/QSA kernels) is captured once per window size
//                    T and replayed as one graph; 0: launched kernel by kernel. Same bits either way
//   Q4X_MISS_SPLIT   cpu | gpu | hybrid: where the routed experts that miss VRAM (in the RAM arena
//                    or on the SSD) are computed, moe/miss_split.h; gpu is the Phase 2 behaviour
//                    (no CPU pool). Unset: gpu, whose bits do not follow VRAM residency; plan_moe()
//                    names cpu or hybrid as an opt-in when it predicts them faster (moe/planner.h)
//   Q4X_MISS_SHARE   fixed (default: from the hardware probe cache, measured once when absent) |
//                    auto (refined online, not repeatable) | <0..1>: hybrid's PCIe share
//   Q4X_CPU_WORKERS  CPU lane pool workers besides the caller (default physical cores - 1)
//   Q4X_IGNORE_EOS=1 (CLI) keep generating past EOS, like the oracle dump tool's --n-gen
//   Q4X_VERIFY_TEST=<depth>[:<ids file>] (CLI, greedy; test hook of Q7b) decode through verify
//                    windows (Engine::window / commit) with forced drafts; the logits and ids must be
//                    plain decode's (docs/QWEN4EXP.md, "Verify windows and commit")
//   Q4X_VERIFY_BATCH 1 (default): a verify window runs its T rows layer by layer (Q7d: dense GEMVs over
//                    T columns, the routed experts' union read once, the window GDN / attention kernels
//                    over T rows); each row keeps plain decode's bits. 0, Q4X_ACT_Q8=1, any CPU-lane
//                    split, the approximate routing modes and non-S4 expert layers (the Q8_0 file):
//                    the rows run as decode steps one after another (Q7b)
//   Q4X_MTP_HEAD=<gguf>  (CLI --mtp-head) Strata's qwen4exp-mtp head (docs/QWEN4EXP_MTP.md): checked
//                    against the model and reserved by the planner; loaded only when the plan keeps
//                    MTP (moe/planner.h: on in R0/R1, off in R2 unless Q4X_MTP_DEPTH forces it).
//                    No head: MTP off, nothing allocated
//   Q4X_MTP_DEPTH    0-4 drafts per window (planner default 3; 0 = off)
//   Q4X_MTP_MIN_P    0-1: a draft is offered while its probability is >= it; the first one below
//                    ends the chain unoffered (default 0.5, Strata's --spec-min-p and window rule)
//   Q4X_MTP_TEST=wrong  (CLI test hook, Q7c) every MTP window gets one forced-wrong draft; the ids
//                    and logits must stay plain greedy's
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
//   Q4X_FAULT_FILE=<file>  (test hook of Engine::recover) when the file exists and holds "prefill",
//                    "step" or "router", the engine removes it and throws at that point: after a
//                    batched-prefill / decode store batch opened, or at a decode MoE section after its
//                    router launch and before the host counted it
//
// Approximate modes (task A1, Strata's definitions, docs/DETAILS.md:1143-1172 and :1203 of v0.2.19).
// Default off; any of them on changes the output and is named after "approximate:" in --plan, the
// stats line and the bench JSON. HC_Q8 is repeatable like exact mode; the two routing modes depend
// on VRAM residency, so they repeat only at an equal VRAM tier (slot count), docs/benchmarks/
// 9070xt-2026-11-24-a1.
//   Q4X_ROUTE_TAIL_SKIP=R  rank 1-9 (0 off): a routed expert outside VRAM at top-k rank >= R
//                    (0-based, the router's order) is neither read nor computed; its weight
//                    is dropped without renormalising the others. Off when the VRAM tier holds
//                    90 % or more of the experts.
//   Q4X_ROUTE_PRIOR=L    bias (0 off): the top-k is picked on logit + L for the experts in VRAM
//                    at the step's start; the weights stay the router's softmax over the
//                    unbiased logits, renormalised over the picked ones
//   Q4X_HC_Q8=1      the BF16 hyper-connection down/up projections of every layer are quantized
//                    to Q8_0 at load (ggml's reference rounding) and read with f32 activations;
//                    inject rows and the head mixer stay as stored. A no-op on a file whose
//                    projections are Q8_0 already (Unsloth Q8_0)

#include "moe/planner.h"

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
    std::string mtp_head;   // --mtp-head (overrides Q4X_MTP_HEAD)
    bool inspect = false;   // --inspect: print hparams and tensor inventory, then exit
    // --validate-gguf: CPU-only preflight of the trunk (and --mtp-head, when given) against the
    // forward's own tensor contract (q4x_contract.h). No device, no allocation. --json-out writes
    // the same facts as JSON; the exit code is 0 only when there is no discrepancy.
    bool validate_gguf = false;
    std::string json_out;
    bool plan = false;      // --plan: print the placement plan (plan_moe) and exit without loading
    // --bench <prompts.json>: one engine, a warm-up pass over the prompts (discarded), then
    // bench_reps passes; each request starts from an empty context (reset()) with the expert tiers
    // kept warm, greedy, max_tokens generated past EOS. JSON to bench_json (default stdout).
    std::string bench_prompts;
    int bench_reps = 6;
    std::string bench_json;
    // --serve (srv, q4x_serve.h): the OpenAI-compatible server on serve_host:serve_port, model id
    // serve_model_id (--alias).
    bool serve = false;
    std::string serve_host = "127.0.0.1";
    int serve_port = 18310;
    std::string serve_model_id = "qwen3.8-flash-next-abliterated-q4kxl";
};

// Returns -1 when the file is not a qwen4exp model, otherwise the process exit code.
int run_cli(const std::string& model_path, const GenOptions& opt);

// ---------------------------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------------------------

struct EngineOptions {
    int    ctx = 4096;                 // KV / QSA capacity in tokens
    int    prefill_tokens = 0;         // longest prompt prefilled at once (0: unknown); sizes the prefill chunk
    int    vram_protected_percent = 75;
    int    ram_protected_percent = 50;
    int    readers = 6;                // load and decode readers (Q4X_READERS; plan_engine: the plan's)
    double device_max_gb = 14.0;       // Q4X_DEVICE_MAX_GB
    std::string profile;               // Q4X_PROFILE (empty: the default path when present; "none": off)
    int    swap_every = 16, swap_max = 96;   // Q4X_SWAP_EVERY, Q4X_SWAP_MAX
    std::string profile_out;           // Q4X_PROFILE_OUT (plan_engine: empty -> the default path; "none" -> empty)
    // Placement from plan_engine(); the engine plans itself when plan.ok is false.
    moe::Plan plan;
    platform::HwProbe hw;              // the probe the plan used (H2D, CPU rates, workers)
    int    read_merge_kb = 4096;       // Q4X_READ_MERGE_KB (largest merged expert read; 0 = one request per part)
    int    ram_rank_window = 0;        // Q4X_RAM_RANK_WINDOW (rank-aware arena victims; 0/1 = SLRU tail)
    int    vram_rank_window = 0;       // Q4X_VRAM_RANK_WINDOW (rank-aware VRAM victims; 0/1 = SLRU tail)
    int    read_chunk_kb = -2;         // Q4X_READ_CHUNK_KB (-1: one request per matrix; 0 adaptive; -2 unset: plan_engine's rule)
    std::string step_log;              // Q4X_STEP_LOG
    bool   pipeline = true;            // Q4X_PIPELINE (0: wait for every expert, then compute)
    bool   part_h2d = true;            // Q4X_PART_H2D (0: copy a miss to VRAM only once all parts are in)
    bool   graphs = true;              // Q4X_GRAPHS (0: launch the dense segments kernel by kernel)
    bool   verify_batch = true;        // Q4X_VERIFY_BATCH (0: verify-window rows token by token)
    double device_reserve_gb = 2.0;    // Q4X_DEVICE_RESERVE_GB, set by plan_engine
    std::string dump_dir;              // Q4X_DUMP
    bool   dump_gen = false;           // Q4X_DUMP_GEN
    std::string dump_filter;           // Q4X_DUMP_FILTER (empty: every tensor)
    std::string trace_path;            // Q4X_TRACE
    std::string fault_file;            // Q4X_FAULT_FILE (test hook)
    std::string force_dir;             // Q4X_FORCE: oracle dump whose values replace ours after
                                       // each dumped tensor of the prompt pass (needs Q4X_DUMP)
    int    route_tail_skip = 0;        // Q4X_ROUTE_TAIL_SKIP (approximate; 0 off)
    float  route_prior = 0.0f;         // Q4X_ROUTE_PRIOR (approximate; 0 off)
    bool   hc_q8 = false;              // Q4X_HC_Q8 (approximate)
    std::string mtp_head;              // Q4X_MTP_HEAD (empty: MTP off)
    float  mtp_min_p = 0.5f;           // Q4X_MTP_MIN_P
    // Q4X_MTP_PREFIX_MB: host cap, in MiB, for the MTP part of a prefix snapshot (the block's K/V
    // cells are O(positions): 2 * n_head_kv * head_dim_k * 2 bytes per position). A save whose MTP
    // part would exceed it keeps the other states and drops the MTP part, so restore_prefix()
    // reports a miss and the request prefills fully (an honest cache miss, never a partial state).
    int    mtp_prefix_max_mb = 256;
    bool   verbose = true;

    // Fills the fields above from the environment variables listed at the top of this file (the
    // planner's own variables are read by plan_engine).
    void from_env();
};

// The planner's file-side inputs for this model at opt.ctx (MoeFootprint, DESIGN-v2b 3.1): dense
// GPU bytes from the inventory, KV/state/scratch from the config, per layer the bytes of one expert
// slot and its CPU type pair (-1: no CPU kernel).
// hc_q8: Q4X_HC_Q8, which shrinks the BF16 hyper-connection projections to Q8_0 bytes.
moe::MoeFootprint engine_footprint(const Config& cfg, const Inventory& inv, int ctx, bool hc_q8 = false);

// The approximate modes opt turns on ("route_tail_skip=7, hc_q8"), empty in exact mode.
std::string approximate_modes(const EngineOptions& opt);

// Plans the placement (moe::plan_moe) from the footprint, the hardware probe (cache; measured once
// when absent and a hybrid share needs it) and the Q4X_* overrides; fills opt->plan and opt->hw.
// Returns false with *err on a malformed variable or a refused plan. *text gets the --plan text.
bool plan_engine(const GGUFLoader& ld, const Config& cfg, const Inventory& inv, EngineOptions* opt,
                 std::string* text, std::string* err);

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
    double   dense_issue_seconds = 0;   // host time issuing the dense segments (graph or kernel launches)
    uint64_t graph_launches = 0;        // dense-segment graphs launched (Q4X_GRAPHS)
    uint64_t cpu_experts = 0, gpu_misses = 0;   // misses computed by the CPU lane / uploaded to the GPU
    // Routed experts per lane and source tier at begin_layer: VRAM hit, RAM arena -> CPU pool, RAM
    // arena -> PCIe -> GPU, SSD -> CPU pool, SSD -> GPU; and the expert bytes the CPU pool computed.
    uint64_t lane_vram = 0, lane_ram_cpu = 0, lane_ram_pcie = 0, lane_ssd_cpu = 0, lane_ssd_gpu = 0;
    uint64_t cpu_lane_bytes = 0;
    // Adaptive swaps at the token boundary: host time in commit_tokens (part of step_seconds),
    // rounds, swaps, and swapped-in experts read from the file (commit blocks on those reads).
    double   swap_seconds = 0;
    uint64_t swap_rounds = 0, swaps = 0, swap_reads = 0;
    // Next-layer prefetch (Q10): predictions expected / taken in time, predicted ids scored and
    // routed, the same for the ids outside VRAM when taken; store prefetch reads issued, skipped
    // (already in a tier), dropped (no free slot); demand batches that found a prefetch in flight.
    uint64_t pf_layers = 0, pf_taken = 0, pf_ids = 0, pf_hits = 0, pf_miss_ids = 0, pf_miss_hits = 0;
    uint64_t pf_issued = 0, pf_skipped = 0, pf_dropped = 0, pf_demand_waits = 0;
    uint64_t pf_promoted = 0;   // queued prefetch requests a demand batch moved to DEMAND priority (y7)
    uint64_t vram_hits = 0, ram_hits = 0, nvme_misses = 0;
    uint64_t read_bytes = 0, h2d_bytes = 0;
    double   reader_busy_seconds = 0;
    uint64_t ple_rows = 0, ple_lru_hits = 0;
    size_t   engine_vram_bytes = 0;     // everything this engine cudaMalloc'd (incl. expert tier)
    size_t   pinned_bytes = 0;          // pinned host memory (expert RAM tier + staging)
    size_t   device_used_peak = 0;      // device total - free, peak seen (includes other processes)
    // This process alone (amdgpu drm fdinfo; 0 where unavailable): right after the VRAM tier is
    // allocated, and the peak seen; others_at_tier = device used - this process, before the tier.
    // The engine holds Q4X_DEVICE_MAX_GB when engine_own_peak <= max - others_at_tier.
    size_t   engine_own_at_tier = 0, engine_own_peak = 0, others_at_tier = 0;
    size_t   vram_tier_slots = 0, ram_tier_slots = 0;
    uint64_t tail_skipped = 0;          // Q4X_ROUTE_TAIL_SKIP: routed entries dropped
    size_t   hc_q8_tensors = 0;         // Q4X_HC_Q8: BF16 projections quantized at load
    // MTP (Q7c): draft chains run, draft steps, host time in mtp_draft (not in step_seconds).
    uint64_t mtp_rounds = 0, mtp_steps = 0;
    uint64_t win_batched = 0;   // verify windows run layer by layer (Q7d, Q4X_VERIFY_BATCH)
    double   mtp_seconds = 0;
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
    // Runs the prompt ids[0..n) from n_past() (q4x_prefill.h): layer-major chunks in the default
    // arithmetic, else step(id, dump) per token (Q4X_ACT_Q8, Q4X_DUMP, Q4X_TRACE, Q4X_PREFILL=0). The
    // last position's logits stay on the device; logits_all (host, n * vocab floats) gets every one.
    void prefill(const int32_t* ids, int n, float* logits_all, bool dump);
    int  n_past() const;

    // Verify window (DESIGN-v2 5, task Q7b). Runs tokens[0, T) (1 <= T <= kMaxWindow: the last
    // accepted token and its drafts) at positions n_past() .. n_past() + T - 1. Row t's logits are
    // bitwise those step() gives after the same tokens: the rows run layer by layer together (Q7d,
    // Q4X_VERIFY_BATCH: every kernel in its single-row arithmetic per row, the routed experts' union
    // read once), or, where that does not apply, as decode steps one after another; either way the
    // GDN layers run Q7a's window kernels from the persistent state without writing it; the KV
    // cells, the QSA indexer, the PLE history and the n-gram hasher are saved first. n_past()
    // advances by T. ids (optional, T entries): each row's device argmax. Not with Q4X_DUMP.
    // The window stays open until commit(); step() and window() refuse to run meanwhile.
    static constexpr int kMaxWindow = 5;
    void window(const int32_t* tokens, int T, int32_t* ids);
    // Closes the window keeping rows 0 .. n_keep - 1 (0 <= n_keep <= T): GDN states replay them,
    // the rest is restored and the accepted indexer keys and n-grams go in again, so every state
    // is bitwise that of n_keep step() calls and n_past() = window start + n_keep. The expert store
    // commits n_keep tokens (swap cadence) and stats().tokens counts them.
    void commit(int n_keep);
    // Copies row t (< T) of the open or last window's logits (vocab floats) to host memory.
    void window_logits(int t, float* host) const;
    // MTP self-speculation (DESIGN-v2b 5, task Q7c). mtp_depth(): the planner's depth when the head
    // is loaded, else 0. The block's K/V follows the committed context: every step() and every
    // commit() catches up the cells whose next token became known, so after step() or
    // commit(n_keep >= 1) mtp_draft(next, ...) drafts from the last position's residual and next
    // (the argmax there): up to max_n tokens for positions n_past() + 1 ..., each while its own
    // probability is >= Q4X_MTP_MIN_P (Strata's window rule; may be 0 drafts). Returns the count;
    // probs (optional) gets each draft's probability. Drafts never change the output: the caller
    // verifies them with window() / commit().
    int mtp_depth() const;
    int mtp_draft(int32_t next, int max_n, int32_t* drafts, float* probs);
    // Empties the context (KV, GDN, QSA and PLE states, n_past = 0) for a new request; the expert
    // tiers, the PLE row cache and the counters are kept.
    void reset();
    // After an exception escaped step() / prefill() / window(): ends an open graph capture, waits
    // for the device, closes the expert store's open batch (ExpertStore::cancel_batch), sets the
    // host's router-mailbox counts to the device's, then reset() (the prefix snapshot is dropped).
    // The next request runs as on a fresh context. Throws when the device itself failed.
    void recover();
    // Prefix cache (srv). save_prefix() snapshots the context at n_past() (pinned host copies of the
    // GDN, QSA ring, PLE and n-gram states, plus the MTP block's cells and last residual when a head
    // is loaded and Q4X_MTP_PREFIX_MB allows it; the trunk KV cells below n_past() stay in place);
    // restore_prefix() returns to it bitwise, whatever ran after the save, until reset() drops it
    // (false when there is none, or when the snapshot has no MTP state for the loaded head: the
    // caller resets and prefills fully, so a snapshot is never a partial context). prefix_n_past():
    // the saved n_past, -1 for none. Not with a verify window open (throws std::logic_error).
    void save_prefix();
    bool restore_prefix();
    int prefix_n_past() const;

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

    // Writes the learned profile (ExpertStore::learned_profile, prior = the loaded Q4X_PROFILE) to
    // EngineOptions::profile_out atomically; no-op when it is empty. False with *err on failure.
    bool write_learned_profile(std::string* err) const;

    struct Impl;
private:
    std::unique_ptr<Impl> impl_;
};

} // namespace nt::q4x
