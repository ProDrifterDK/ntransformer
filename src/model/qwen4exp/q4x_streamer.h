#pragma once

// qwen4exp expert streamer: pinned RAM slab tier and VRAM slot tier
// (DESIGN 2.4-2.6). Owner: T1.5.
//
// Experts are read in place from the GGUF: expert e of a layer is a list of
// parts (gate, up, down, or gate_up, down), part p at file offset
// base_p + e * stride_p, len_p bytes, usually not sector-aligned. The reader
// fetches the aligned superset of each part into a pinned RAM slot and
// records in_off; the H2D copies len_p bytes from slot + in_off into the VRAM
// slot, laid out [part0 | part1 | ...] at part_offset(p).
//
// Decode use, one layer at a time from one orchestrator thread:
//
//   s.begin_layer(l, ids, n);         // claims VRAM slots, submits reads / H2Ds
//   for k: if s.ref(k).uploaded, launch expert k (wait on ref(k).ready if set)
//   while ((k = s.next_ready()) >= 0) // blocks until one more H2D is enqueued
//       cudaStreamWaitEvent(compute, s.ref(k).ready); launch expert k
//   s.end_layer(compute);             // fences every VRAM slot of the layer
//
// Refs stay in the caller's k order whatever the arrival order (I4: the
// expert reduction order is the caller's and never the I/O order).
//
// Invariants, checked in every build (the cost is noise next to a 1.7 MB read);
// a violation throws std::logic_error naming the invariant:
//   I1  a VRAM slot is never chosen as a victim or written while its fence
//       (the last compute event recorded by end_layer) or its previous H2D is
//       incomplete; if every candidate is fenced the oldest fence is waited.
//   I2  a RAM slot that is READING, or whose H2D is in flight, is never
//       stolen; a slot claimed by the current demand batch is never reused by
//       a prefetch.
//   I3  keys are layer * n_experts + expert integers, range-checked.
//   I5  every O_DIRECT buffer, offset and length is DIO-aligned (q4x_reader).
//
// A demand batch with more distinct experts than VRAM slots, or more VRAM
// misses than RAM slots, throws std::length_error before touching any state.
// A failed read surfaces from next_ready()/wait_all() as the reader's
// exception; the failed experts are dropped from both tiers and the batch ends.

#include "q4x_reader.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace nt::q4x {

constexpr int kMaxExpertParts = 3;

// One expert tensor of one layer: expert e lives at base + e * stride, len bytes.
struct ExpertTensorPart {
    int      file = -1;   // Reader file id
    uint64_t base = 0;    // absolute file offset of expert 0
    uint64_t stride = 0;  // bytes between consecutive experts
    size_t   len = 0;     // bytes per expert (== stride for GGUF expert tensors)
};

struct StreamerConfig {
    int n_layers = 0;
    int n_experts = 0;
    // layers[l] lists the parts of layer l; every layer has the same part
    // count and part lengths (the slot layout is shared).
    std::vector<std::vector<ExpertTensorPart>> layers;
    size_t vram_slots = 0;
    size_t ram_slots = 0;
    int vram_protected_percent = 50;   // SLRU protected share (DESIGN 2.4)
    int ram_protected_percent = 0;
    size_t io_align = 4096;            // superset alignment; >= every file's dio_align
    size_t ram_arena_bytes = size_t(1) << 30;   // pinned allocation unit
    // Largest single read request (T2.3). 0 reads each part's aligned span in one
    // request; otherwise the span is split into requests of at most read_chunk
    // bytes (a multiple of io_align), so the reader pool keeps more reads of one
    // layer in flight (queue depth) and finishes them more evenly.
    size_t read_chunk = 0;
    // Copy each part of a demand miss to VRAM as soon as that part's reads land (T2.3).
    // false: the whole expert is copied once all its parts are in (the T1.5 behavior).
    bool part_h2d = true;
};

enum class ExpertSource : int { Vram = 0, Ram = 1, Nvme = 2 };

struct ExpertRef {
    uint64_t key = 0;
    const uint8_t* dev = nullptr;   // VRAM slot base; valid until end_layer
    int vram_slot = -1;
    ExpertSource source = ExpertSource::Nvme;
    bool uploaded = false;          // data resident or its H2D enqueued
    // When set, the consumer stream must cudaStreamWaitEvent on it before
    // reading dev. Null when the data was resident before the batch.
    cudaEvent_t ready = nullptr;
};

struct StreamerStats {
    uint64_t batches = 0;
    uint64_t vram_hits = 0, ram_hits = 0, nvme_misses = 0;
    uint64_t h2d_copies = 0, h2d_bytes = 0;
    uint64_t read_requests = 0, read_bytes = 0, read_errors = 0;
    uint64_t prefetch_issued = 0, prefetch_skipped = 0, prefetch_dropped = 0;
    uint64_t demand_waits_on_prefetch = 0;
    uint64_t vram_fence_skips = 0;    // fenced VRAM slots passed over as victims (I1)
    uint64_t vram_fence_waits = 0;    // waits on the oldest fence (all candidates fenced)
    uint64_t ram_busy_skips = 0;      // busy/claimed RAM slots passed over as victims (I2)
    uint64_t ram_waits = 0;           // demand waits for a RAM slot to become free
    uint64_t vram_evictions = 0, ram_evictions = 0;
};

class Streamer {
public:
    // The reader may be shared with other users (PLE store). Allocates the
    // pinned RAM arenas, the VRAM arena, events and a copy stream on the
    // current device. Throws on invalid config or allocation failure.
    Streamer(const StreamerConfig& cfg, Reader& reader);
    ~Streamer();   // waits for this streamer's in-flight reads and copies
    Streamer(const Streamer&) = delete;
    Streamer& operator=(const Streamer&) = delete;

    uint64_t key(int layer, int expert) const;   // I3: range-checked
    size_t vram_slot_bytes() const;
    size_t ram_slot_bytes() const;
    int parts() const;
    size_t part_offset(int part) const;   // device offset of part p inside a VRAM slot
    size_t part_len(int part) const;
    cudaStream_t copy_stream() const;

    // Demand batch for one layer; ids may repeat (repeats share a slot).
    // Must be followed by end_layer() before the next begin_layer().
    void begin_layer(int layer, const int32_t* ids, int n);
    const ExpertRef& ref(int k) const;
    int batch_size() const;
    // Enqueues the H2D of every expert part (gate, up, down) whose reads have
    // landed, as each lands (T2.3), and returns the index k of one more expert
    // whose parts are all enqueued; -1 when every expert of the batch is
    // uploaded. ref(k).ready fires after its last part. Blocks while reads are
    // outstanding. Rethrows a read failure (the batch is aborted
    // and needs no end_layer()).
    int next_ready();
    void wait_all();
    // Records the fence of every VRAM slot of the batch on stream (the stream
    // that consumed the experts) and releases the batch's RAM claims.
    void end_layer(cudaStream_t stream);

    // Prefetch into the RAM tier at PREFETCH priority. Never blocks, never
    // evicts a busy or claimed slot (I2); experts already in either tier are
    // skipped, and requests that find no evictable slot are dropped.
    void prefetch(int layer, const int32_t* ids, int n);

    // Blocks until every read this streamer submitted has finished.
    void drain_reads();

    StreamerStats stats() const;
    // Tier membership without touching LRU order (tests, stats).
    bool in_vram(int layer, int expert) const;
    bool in_ram(int layer, int expert) const;

    struct Impl;
private:
    std::unique_ptr<Impl> impl_;
};

} // namespace nt::q4x
