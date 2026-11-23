#pragma once

// qwen4exp PLE row store: O_DIRECT small reads plus a row LRU (DESIGN 2.2).
// Owner: T1.6.
//
// The PLE table (per_layer_token_embd.weight, ~54.4 GB at Q8_0) stays on NVMe.
// A token needs ple_n_heads rows of row_bytes (16 x 170 B at Q8_0: a 160
// element Q8_0 row is 5 blocks x 34 B). Row r lives at file offset
// table_offset + r * row_bytes, generally not sector-aligned, so each row is
// fetched as ONE read of the DIO-aligned sector span covering it: 512 B, or
// 1 KiB when the row straddles a sector (~33 % of rows at 170 B). The span
// alignment is the file's dio_align (statx STATX_DIOALIGN with a 4 KiB
// fallback, DESIGN 2.2), queried through the shared Reader of T1.5. Reads go
// through the pool at PLE priority: after DEMAND experts, before PREFETCH.
//
// A small RAM LRU (default 64 MB, about 380K rows at 170 B) keeps fetched rows
// packed and raw; dequant happens on the GPU, so the upload to the device is
// n * row_bytes. Frequent n-grams repeat rows, which the LRU catches.
//
// Invariants, checked in every build; a violation throws the exception named
// in each rule:
//   L1  the bytes returned for row r are exactly the file bytes at
//       table_offset + r * row_bytes, whatever the sector alignment: the
//       wanted bytes are taken at span.in_off inside the aligned superset,
//       and the offset/length/buffer alignment (I5) is checked by the reader.
//   L2  an LRU entry is only ever returned for the row it was filled with,
//       and rows are copied out under the store lock, so an eviction racing a
//       batch never hands out another row's bytes.
//   L3  duplicate rows within one batch are read once and every duplicate
//       copy is identical.
//   L4  a row that cannot be read throws std::out_of_range before any I/O:
//       rows >= n_rows, and rows whose aligned span crosses EOF (the table
//       ends flush with its shard file, so the padding tail rows past the
//       head ranges are unreachable as one O_DIRECT request; readable_rows()
//       is the addressable limit, 90 rows below n_rows on the real file).
//       A failed read surfaces as the reader's exception with nothing cached
//       for it.

#include "io/direct_reader.h"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace nt::q4x {

struct PleStoreConfig {
    int      file = -1;         // Reader file id of the shard holding the table
    uint64_t table_offset = 0;  // absolute byte offset of the table in the file
    uint64_t n_rows = 0;        // rows in the table (ple_table ne[1])
    size_t   row_bytes = 0;     // packed bytes of one row (170 at Q8_0)
    size_t   lru_max_rows = 0;  // 0 -> the 64 MB default via ple_lru_rows_from_env
    size_t   wave_rows = 512;   // distinct misses submitted per reader wave
};

// One fetch_rows call.
struct PleBatchStats {
    size_t rows = 0;             // rows requested, duplicates included
    size_t lru_hits = 0;         // served from the LRU, duplicates included
    size_t reads = 0;            // sector reads submitted
    size_t read_bytes = 0;       // aligned bytes read
    size_t straddle_reads = 0;   // reads whose span covers two sectors
    double seconds = 0.0;        // wall time of the whole call
};

// Lifetime counters, stats().
struct PleStoreStats {
    uint64_t batches = 0;
    uint64_t rows = 0;            // fetch_rows calls, duplicates included
    uint64_t lru_hits = 0;
    uint64_t lru_misses = 0;      // distinct misses
    uint64_t reads = 0, read_bytes = 0, straddle_reads = 0;
    uint64_t evictions = 0;
    size_t   lru_rows = 0;        // rows currently cached
};

class PleRowStore {
public:
    // The reader may be shared with the expert streamer (T1.5). Throws
    // std::invalid_argument on a bad config and std::logic_error when the
    // table does not fit in its file.
    explicit PleRowStore(io::Reader& reader, const PleStoreConfig& cfg);
    ~PleRowStore();
    PleRowStore(const PleRowStore&) = delete;
    PleRowStore& operator=(const PleRowStore&) = delete;

    // Fetches n rows into dst (n * row_bytes, packed in the caller's order;
    // rows may repeat). LRU hits are served without I/O; the distinct misses
    // are submitted as one read each (deterministic ascending row order),
    // waited for, cached and copied out. Blocks until every read of this
    // batch is done. Throws std::out_of_range (L4) or the reader's failure.
    PleBatchStats fetch_rows(const uint64_t* rows, size_t n, void* dst);

    // Row r's file offset and its aligned sector span (wiring, tests).
    // A row >= n_rows throws std::out_of_range.
    uint64_t row_offset(uint64_t row) const;
    io::DioSpan row_span(uint64_t row) const;
    bool     row_straddles(uint64_t row) const;

    size_t   row_bytes() const;
    uint64_t n_rows() const;
    uint64_t readable_rows() const;   // rows whose full span fits in the file
    size_t   lru_max_rows() const;
    size_t   dio_align() const;

    PleStoreStats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Rows to cache for Q4X_PLE_LRU_MB MiB (1..65536; 64 when unset or invalid)
// at the given row size; fallback_rows when the env is unusable.
size_t ple_lru_rows_from_env(size_t row_bytes, size_t fallback_rows);

} // namespace nt::q4x
