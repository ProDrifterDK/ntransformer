// qwen4exp PLE row store: row reads at sector boundaries and the LRU
// (DESIGN 5.4, T1.6). Host only: no GPU calls.
//
// Failure modes this test must catch:
//   - wrong bytes for rows whose span straddles a sector boundary (in_off)
//   - wrong bytes for a row that starts exactly on a sector boundary
//   - wrong bytes for the first and last readable rows of the table
//   - an LRU entry returned for a row other than the one requested (L2)
//   - an LRU hit that does not promote to MRU, so the wrong row is evicted
//   - duplicate rows in one batch read twice, or copied inconsistently (L3)
//   - an out-of-range row accepted silently instead of std::out_of_range (L4)
//   - a failed read swallowed, or its row cached as if it were valid (L4)
//   - a latency regression on the 16-row batch path going unnoticed (no log)
//
// Checks (each phase prints PASS/FAIL; any FAIL exits 1):
//   bytes_* : rows at and around sector boundaries of the real GGUF shard
//             (straddling, boundary-starting, internal), the first and last
//             rows, and random rows are compared byte for byte against plain
//             buffered reads of the same file (read-only). Every sampled row
//             is fetched twice: the second fetch must be an LRU hit with
//             identical bytes and no reads. Mixed batches with duplicates are
//             checked for one read per distinct row and identical copies.
//   lru_*   : capacity bound, MRU promotion deciding the eviction victim,
//             duplicate dedup, the eviction counter, and bytes still exact
//             after churn.
//   error_* : out-of-range rows rejected before any I/O (dst untouched), a
//             reader failure surfaced and nothing cached for it.
//   bench   : 16-row batch latency p50/p99 over N batches on this NVMe,
//             logged with the reader count, alignment and O_DIRECT mode.
//
// Artifact: a JSON log (--log or Q4X_PLE_STORE_LOG, default
// $TMPDIR/q4x_ple_store_log.json) with per-row hashes, LRU counters and the
// latency histogram.
//
// The model comes from --model or Q4X_TEST_MODEL (the FIRST shard of a
// split GGUF; the loader refuses later shards). Exit 77 (SKIP) when no
// model is reachable.

#include "model/loader.h"
#include "model/qwen4exp/q4x_model.h"
#include "model/qwen4exp/q4x_ple_store.h"
#include "io/direct_reader.h"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

using namespace nt::q4x;
using namespace nt::io;
using nt::GGUFTensorInfo;
using nt::GGUFLoader;
using Clock = std::chrono::steady_clock;

namespace {

int g_fail = 0;
std::vector<std::string> g_failures;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_fail;
        g_failures.push_back(what);
        std::printf("  FAIL: %s\n", what.c_str());
        std::fflush(stdout);
    }
}

uint64_t fnv1a(const uint8_t* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

// Plain buffered read of the exact row range: the reference path, fully
// independent of the store's O_DIRECT reader.
bool read_reference(std::ifstream& f, uint64_t off, size_t len, uint8_t* dst) {
    f.clear();
    f.seekg((std::streamoff)off);
    if (!f) return false;
    f.read(reinterpret_cast<char*>(dst), (std::streamsize)len);
    return (size_t)f.gcount() == len;
}

std::string hex64(uint64_t v) {
    char buf[17];
    std::snprintf(buf, sizeof buf, "%016" PRIx64, v);
    return buf;
}

// Nearest-rank percentile, in microseconds.
double pct_us(std::vector<double> us, double p) {
    if (us.empty()) return 0.0;
    std::sort(us.begin(), us.end());
    size_t idx = (size_t)std::ceil(p / 100.0 * (double)us.size());
    if (idx == 0) idx = 1;
    return us[idx - 1];
}

std::string json_escape(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if ((unsigned char)c < 0x20) o += ' ';
        else o += c;
    }
    return o;
}

struct SampleRow {
    uint64_t row;
    const char* kind;   // "straddle" | "boundary_start" | "internal"
};

} // namespace

int main(int argc, char** argv) {
    std::string model;
    std::string log_path;
    int batches = 256;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", what); std::exit(2); }
            return argv[++i];
        };
        if (a == "--model") model = next("--model");
        else if (a == "--log") log_path = next("--log");
        else if (a == "--batches") batches = std::atoi(next("--batches").c_str());
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); std::exit(2); }
    }
    if (model.empty()) {
        if (const char* e = std::getenv("Q4X_TEST_MODEL")) model = e;
    }
    if (model.empty()) {
        // The real Q8_0 file measured in docs/benchmarks/qwen4exp-q8_0-inventory.txt.
        model = "/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/"
                "unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf";
    }
    if (log_path.empty()) {
        if (const char* e = std::getenv("Q4X_PLE_STORE_LOG")) log_path = e;
    }
    if (log_path.empty()) {
        const char* tmp = std::getenv("TMPDIR");
        log_path = std::string(tmp && *tmp ? tmp : "/var/tmp") + "/q4x_ple_store_log.json";
    }
    if (batches == 256) {
        if (const char* e = std::getenv("Q4X_PLE_BENCH_BATCHES"); e && *e) {
            const int v = std::atoi(e);
            if (v > 0) batches = v;   // --batches wins over the env
        }
    }
    if (::access(model.c_str(), R_OK) != 0) {
        std::printf("SKIP: no reachable qwen4exp model (%s); set Q4X_TEST_MODEL\n", model.c_str());
        return 77;
    }
    if (batches < 1) batches = 1;

    // ------------------------------------------------------------- locate
    std::printf("phase locate: model %s\n", model.c_str());
    GGUFLoader loader;
    if (!loader.load(model)) {
        std::printf("  FAIL: GGUF load failed\n");
        return 1;
    }
    const GGUFTensorInfo* ti = loader.tensor_info("per_layer_token_embd.weight");
    if (!ti) {
        std::printf("  FAIL: per_layer_token_embd.weight not found (not a qwen4exp file?)\n");
        return 1;
    }
    const uint64_t n_rows = (uint64_t)ti->shape[1];
    if (ti->shape[0] != 160 || n_rows == 0 || ti->nbytes % n_rows != 0) {
        std::printf("  FAIL: unexpected ple_table shape [%" PRId64 ", %" PRId64 "] nbytes %zu\n",
                    ti->shape[0], ti->shape[1], ti->nbytes);
        return 1;
    }
    const size_t rb = ti->nbytes / n_rows;
    const int shard = loader.tensor_shard("per_layer_token_embd.weight");
    const std::string shard_path = loader.shard_path(shard);
    const uint64_t table_off = loader.tensor_file_offset("per_layer_token_embd.weight");

    // Rows the head ranges can address (DESIGN 1.1: head_offsets + head_vocab_sizes).
    uint64_t rows_needed = n_rows - 1;
    if (const auto* off = loader.kv_int_array("qwen4exp.ple.head_offsets")) {
        if (const auto* voc = loader.kv_int_array("qwen4exp.ple.head_vocab_sizes")) {
            if (!off->empty() && off->size() == voc->size()) {
                uint64_t need = 0;
                for (size_t i = 0; i < off->size(); ++i) {
                    const uint64_t end = (uint64_t)(*off)[i] + (uint64_t)(*voc)[i];
                    if (end > need) need = end;
                }
                if (need > 0 && need < n_rows) rows_needed = need;
            }
        }
    }
    std::printf("  ple_table: %s [160, %" PRIu64 "] row %zu B, rows_needed %" PRIu64
                ", shard %d (%s) @%" PRIu64 "\n",
                ggml_type_name(ti->ggml_type), n_rows, rb, rows_needed, shard,
                shard_path.c_str(), table_off);

    ReaderConfig rc;
    rc.threads = reader_threads_from_env(6);
    Reader reader(rc);
    const int file = reader.open_file(shard_path);
    const size_t align = reader.dio_align(file);
    const size_t mem_align = reader.dio_mem_align(file);
    std::printf("  reader: %d threads, O_DIRECT %d, dio_align %zu, mem_align %zu\n",
                reader.threads(), reader.is_direct(file) ? 1 : 0, align, mem_align);

    // Rows whose aligned span fits in the file (the table ends flush with the
    // shard, so the padding tail past the head ranges is unreachable).
    const uint64_t fsize = reader.file_size(file);
    const uint64_t last_span_end = fsize & ~((uint64_t)align - 1);
    const uint64_t readable = last_span_end > table_off
        ? std::min(n_rows, (last_span_end - table_off) / rb) : 0;
    if (table_off + (uint64_t)ti->nbytes == fsize)
        std::printf("  table ends flush with the shard (padding tail rows %" PRIu64 " .. %" PRIu64
                    " are unreadable)\n", readable, n_rows - 1);
    else
        check(table_off + (uint64_t)ti->nbytes <= fsize, "table fits in the shard file");

    std::ifstream ref(shard_path, std::ios::binary);
    if (!ref) {
        std::printf("  FAIL: cannot open %s for reference reads\n", shard_path.c_str());
        return 1;
    }

    // ------------------------------------------------------------ samples
    // Rows at and around sector boundaries: for anchors spread over the
    // table, the nearest row of each alignment kind within a small window.
    auto kind_of = [&](uint64_t r) -> const char* {
        const uint64_t off = table_off + r * (uint64_t)rb;
        const size_t in = (size_t)(off % align);
        if (in == 0) return "boundary_start";
        if (in + rb > align) return "straddle";
        return "internal";
    };
    std::vector<SampleRow> samples;
    std::unordered_set<uint64_t> seen;
    auto add_kind_row = [&](uint64_t r, const char* kind) -> bool {
        if (r >= n_rows || std::strcmp(kind_of(r), kind) != 0) return false;
        if (!seen.count(r)) {
            seen.insert(r);
            samples.push_back({r, kind});
        }
        return true;
    };
    auto add_row = [&](uint64_t r) {
        if (r >= n_rows || seen.count(r)) return;
        seen.insert(r);
        samples.push_back({r, kind_of(r)});
    };
    add_row(0);
    add_row(1);
    add_row(readable - 1);
    add_row(readable - 2);
    for (int a = 0; a < 16; ++a) {
        const uint64_t base = (uint64_t)(a + 1) * rows_needed / 17;
        for (const char* kind : {"straddle", "boundary_start", "internal"}) {
            for (uint64_t d = 0; d < 8192; ++d) {
                if (base >= d && add_kind_row(base - d, kind)) break;
                if (add_kind_row(base + d, kind)) break;
            }
        }
    }
    std::mt19937_64 rng(0x51a5eed0f00d1234ull);
    for (int i = 0; i < 96; ++i) add_row(rng() % rows_needed);
    const size_t n_straddle = (size_t)std::count_if(samples.begin(), samples.end(),
        [](const SampleRow& s) { return std::strcmp(s.kind, "straddle") == 0; });
    std::printf("phase bytes: %zu sample rows (%zu straddle, align %zu)\n",
                samples.size(), n_straddle, align);

    // --------------------------------------------------------- bytes check
    const size_t lru_rows = ple_lru_rows_from_env(rb, std::max<size_t>(1, (size_t(64) << 20) / rb));
    size_t mismatches = 0;
    double p50 = 0.0, p99 = 0.0, mean = 0.0, straddle_pct = 0.0;
    size_t total_reads = 0;
    {
        PleStoreConfig pc;
        pc.file = file;
        pc.table_offset = table_off;
        pc.n_rows = n_rows;
        pc.row_bytes = rb;
        pc.lru_max_rows = lru_rows;
        pc.wave_rows = 64;
        PleRowStore store(reader, pc);
        std::vector<uint8_t> exp(rb);

        // span arithmetic cross-checked against direct computation
        for (const SampleRow& s : samples) {
            const uint64_t off = table_off + s.row * (uint64_t)rb;
            check(store.row_offset(s.row) == off, "row_offset of " + std::to_string(s.row));
            const DioSpan sp = store.row_span(s.row);
            check(sp.in_off == (size_t)(off % align), "span in_off for " + std::to_string(s.row));
            check(store.row_straddles(s.row) == (std::strcmp(s.kind, "straddle") == 0),
                  "row_straddles agrees with arithmetic for " + std::to_string(s.row));
        }

        std::vector<uint8_t> got(samples.size() * rb);
        std::vector<std::pair<uint64_t, uint64_t>> hashes;   // row -> fnv1a of expected bytes
        // first fetch: batches of 16, the shape of one token's 16 heads
        for (size_t b = 0; b < samples.size(); b += 16) {
            std::vector<uint64_t> rows;
            for (size_t j = b; j < samples.size() && j < b + 16; ++j) rows.push_back(samples[j].row);
            std::vector<uint8_t> dst(rows.size() * rb, 0xAA);
            const PleBatchStats bs = store.fetch_rows(rows.data(), rows.size(), dst.data());
            check(bs.reads == rows.size(), "first fetch reads == n for batch at " + std::to_string(b));
            for (size_t j = 0; j < rows.size(); ++j) {
                if (!read_reference(ref, table_off + rows[j] * (uint64_t)rb, rb, exp.data())) {
                    check(false, "reference read failed for row " + std::to_string(rows[j]));
                    continue;
                }
                if (std::memcmp(dst.data() + j * rb, exp.data(), rb) != 0) {
                    ++mismatches;
                    check(false, "bytes mismatch (first fetch) row " + std::to_string(rows[j]) +
                          " kind " + samples[b + j].kind);
                }
                hashes.emplace_back(rows[j], fnv1a(exp.data(), rb));
                std::memcpy(got.data() + (b + j) * rb, dst.data() + j * rb, rb);
            }
        }
        check(mismatches == 0, "first fetch: all sample rows byte-exact");
        std::printf("  bytes: first fetch over %zu rows: %s\n", samples.size(),
                    mismatches ? "FAIL" : "PASS");

        // second fetch: everything must now be LRU hits, byte identical, no reads
        size_t hit_mismatches = 0;
        for (size_t b = 0; b < samples.size(); b += 16) {
            std::vector<uint64_t> rows;
            for (size_t j = b; j < samples.size() && j < b + 16; ++j) rows.push_back(samples[j].row);
            std::vector<uint8_t> dst(rows.size() * rb, 0xAA);
            const PleBatchStats bs = store.fetch_rows(rows.data(), rows.size(), dst.data());
            check(bs.reads == 0, "second fetch reads == 0 at " + std::to_string(b));
            check(bs.lru_hits == rows.size(), "second fetch all hits at " + std::to_string(b));
            for (size_t j = 0; j < rows.size(); ++j)
                if (std::memcmp(dst.data() + j * rb, got.data() + (b + j) * rb, rb) != 0)
                    ++hit_mismatches;
        }
        check(hit_mismatches == 0, "second fetch bytes identical to first");
        std::printf("  bytes: second fetch (all LRU hits): %s\n", hit_mismatches ? "FAIL" : "PASS");

        // mixed batch of cached rows with duplicates (L3)
        {
            const std::vector<uint64_t> rows = {samples[0].row, samples[1].row, samples[0].row,
                                                samples[2].row, samples[1].row, samples[3].row,
                                                samples[3].row, samples[0].row,
                                                samples[4].row, samples[4].row,
                                                samples[5].row, samples[6].row,
                                                samples[6].row, samples[7].row,
                                                samples[7].row, samples[8].row};
            std::vector<uint8_t> dst(rows.size() * rb, 0xAA);
            const PleBatchStats bs = store.fetch_rows(rows.data(), rows.size(), dst.data());
            check(bs.reads == 0 && bs.lru_hits == rows.size(),
                  "mixed batch of cached rows is all hits");
            for (size_t j = 0; j + 1 < rows.size(); ++j)
                for (size_t k = j + 1; k < rows.size(); ++k)
                    if (rows[j] == rows[k])
                        check(std::memcmp(dst.data() + j * rb, dst.data() + k * rb, rb) == 0,
                              "duplicate copies identical (cached, L3)");
        }
        // the same duplicate pattern over uncached rows: one read per distinct row
        {
            std::vector<uint64_t> rows;
            for (int i = 0; i < 9; ++i) rows.push_back(n_rows / 2 + rng() % (n_rows / 2 - 1));
            const std::vector<uint64_t> dup = {rows[0], rows[1], rows[0], rows[2], rows[1],
                                               rows[3], rows[3], rows[0], rows[4], rows[4],
                                               rows[5], rows[6], rows[6], rows[7], rows[7],
                                               rows[8]};
            std::vector<uint8_t> dst(dup.size() * rb, 0xAA);
            const PleBatchStats bs = store.fetch_rows(dup.data(), dup.size(), dst.data());
            check(bs.reads == rows.size(), "uncached mixed batch: reads == distinct rows");
            for (size_t j = 0; j + 1 < dup.size(); ++j)
                for (size_t k = j + 1; k < dup.size(); ++k)
                    if (dup[j] == dup[k])
                        check(std::memcmp(dst.data() + j * rb, dst.data() + k * rb, rb) == 0,
                              "uncached duplicate copies identical (L3)");
            for (size_t j = 0; j < dup.size(); ++j) {
                if (!read_reference(ref, table_off + dup[j] * (uint64_t)rb, rb, exp.data())) continue;
                check(std::memcmp(dst.data() + j * rb, exp.data(), rb) == 0,
                      "uncached mixed batch bytes exact");
            }
        }
        std::printf("  bytes: duplicate dedup (L3): %s\n", g_fail ? "see FAILs above" : "PASS");

        // ---------------------------------------------------------- bench
        // 16-row batches of fresh random rows: the per-token I/O shape.
        std::vector<double> lat_us;
        size_t straddle_reads = 0;
        double total_s = 0.0;
        for (int b = 0; b < batches; ++b) {
            std::vector<uint64_t> rows;
            for (int h = 0; h < 16; ++h) rows.push_back(rng() % rows_needed);
            std::vector<uint8_t> dst(rows.size() * rb);
            const PleBatchStats bs = store.fetch_rows(rows.data(), rows.size(), dst.data());
            lat_us.push_back(bs.seconds * 1e6);
            straddle_reads += bs.straddle_reads;
            total_reads += bs.reads;
            total_s += bs.seconds;
            // the first batches are also byte-checked against the reference
            if (b < 8) {
                for (size_t j = 0; j < rows.size(); ++j) {
                    if (!read_reference(ref, table_off + rows[j] * (uint64_t)rb, rb, exp.data())) continue;
                    check(std::memcmp(dst.data() + j * rb, exp.data(), rb) == 0,
                          "bench batch bytes exact");
                }
            }
        }
        p50 = pct_us(lat_us, 50.0);
        p99 = pct_us(lat_us, 99.0);
        mean = total_s * 1e6 / (double)batches;
        straddle_pct = total_reads ? 100.0 * (double)straddle_reads / (double)total_reads : 0.0;
        std::printf("bench: PLE 16-row batch latency on this NVMe: p50 %.1f us, p99 %.1f us, "
                    "mean %.1f us over %d batches (O_DIRECT %d, dio_align %zu, %d readers, "
                    "row %zu B, %zu reads, %.1f%% straddling sectors)\n",
                    p50, p99, mean, batches, reader.is_direct(file) ? 1 : 0, align,
                    reader.threads(), rb, total_reads, straddle_pct);
        check(total_reads <= (size_t)batches * 16, "bench reads bounded");
        check(p50 > 0.0, "bench measured a nonzero latency");

        // artifact
        std::string json = "{\n";
        json += "  \"model\": \"" + json_escape(model) + "\",\n";
        json += "  \"shard\": \"" + json_escape(shard_path) + "\",\n";
        json += "  \"o_direct\": " + std::string(reader.is_direct(file) ? "true" : "false") + ",\n";
        json += "  \"dio_align\": " + std::to_string(align) + ",\n";
        json += "  \"readers\": " + std::to_string(reader.threads()) + ",\n";
        json += "  \"row_bytes\": " + std::to_string(rb) + ",\n";
        json += "  \"n_rows\": " + std::to_string(n_rows) + ",\n";
        json += "  \"rows_needed\": " + std::to_string(rows_needed) + ",\n";
        json += "  \"lru_rows\": " + std::to_string(lru_rows) + ",\n";
        json += "  \"bytes_check\": {\n    \"samples\": " + std::to_string(samples.size()) +
                ", \"straddle_samples\": " + std::to_string(n_straddle) +
                ", \"mismatches\": " + std::to_string(mismatches) + ",\n    \"rows\": [\n";
        for (size_t i = 0; i < hashes.size(); ++i) {
            json += "      {\"row\": " + std::to_string(hashes[i].first) +
                    ", \"fnv1a\": \"" + hex64(hashes[i].second) + "\"}";
            json += (i + 1 < hashes.size()) ? ",\n" : "\n";
        }
        json += "    ]\n  },\n";
        json += "  \"latency\": {\"batches\": " + std::to_string((uint64_t)batches) +
                ", \"rows_per_batch\": 16, \"p50_us\": " + std::to_string(p50) +
                ", \"p99_us\": " + std::to_string(p99) + ", \"mean_us\": " + std::to_string(mean) +
                ", \"min_us\": " + std::to_string(lat_us.empty() ? 0.0 : *std::min_element(lat_us.begin(), lat_us.end())) +
                ", \"max_us\": " + std::to_string(lat_us.empty() ? 0.0 : *std::max_element(lat_us.begin(), lat_us.end())) +
                ", \"straddle_pct\": " + std::to_string(straddle_pct) + ", \"reads\": " +
                std::to_string(total_reads) + "}\n";
        json += "}\n";
        {
            std::ofstream lf(log_path, std::ios::binary);
            if (lf) lf << json;
            else std::printf("  WARN: could not write log %s\n", log_path.c_str());
        }
        std::printf("  artifact: %s\n", log_path.c_str());
    }

    // ------------------------------------------------------------ lru rules
    std::printf("phase lru: capacity, promotion and eviction order\n");
    {
        const uint64_t a = 150000001, b = 150000002, c = 150000003, d = 150000004;
        PleStoreConfig pc;
        pc.file = file;
        pc.table_offset = table_off;
        pc.n_rows = n_rows;
        pc.row_bytes = rb;
        pc.lru_max_rows = 3;
        pc.wave_rows = 8;
        PleRowStore s(reader, pc);
        std::vector<uint8_t> buf(16 * rb);
        std::vector<uint8_t> exp(rb);

        const PleBatchStats b1 = s.fetch_rows(&a, 1, buf.data());
        check(b1.reads == 1 && b1.lru_hits == 0, "cold row is one read, no hits");
        check(s.stats().lru_rows == 1, "one row cached");
        const PleBatchStats b2 = s.fetch_rows(&a, 1, buf.data());
        check(b2.reads == 0 && b2.lru_hits == 1, "warm row is a hit without I/O");
        s.fetch_rows(&b, 1, buf.data());
        s.fetch_rows(&c, 1, buf.data());
        // MRU order now: c, b, a
        s.fetch_rows(&a, 1, buf.data());   // promotes a: a, c, b
        const PleBatchStats bd = s.fetch_rows(&d, 1, buf.data());
        check(bd.reads == 1, "insert into full LRU is a read");
        check(s.stats().lru_rows == 3, "capacity respected");
        check(s.stats().evictions == 1, "one eviction");
        // b was the victim of d's insert; a, c, d survived
        const uint64_t surv[3] = {a, c, d};
        const PleBatchStats b4 = s.fetch_rows(surv, 3, buf.data());
        check(b4.reads == 0 && b4.lru_hits == 3, "survivors are hits");
        // re-inserting b now evicts the untouched LRU end (a), not the
        // promoted rows: the batch above left the order d, c, a
        const uint64_t again[4] = {a, c, d, b};
        const PleBatchStats bb2 = s.fetch_rows(&b, 1, buf.data());
        check(bb2.reads == 1 && bb2.lru_hits == 0, "evicted victim is a miss again");
        check(s.stats().evictions == 2, "second eviction took the untouched row");
        for (const uint64_t r : again) {
            if (!read_reference(ref, table_off + r * (uint64_t)rb, rb, exp.data())) continue;
            s.fetch_rows(&r, 1, buf.data());
            check(std::memcmp(buf.data(), exp.data(), rb) == 0,
                  "lru phase bytes exact for " + std::to_string(r));
        }
        std::printf("  lru: promotion and eviction victim: %s\n", g_fail ? "see FAILs above" : "PASS");

        // duplicates in one batch, small capacity (L3 even under eviction)
        {
            const uint64_t x = 160000001, y = 160000002;
            PleStoreConfig p2 = pc;
            p2.lru_max_rows = 4;
            PleRowStore s2(reader, p2);
            const std::vector<uint64_t> four = {x, x, x, x};
            const PleBatchStats bx = s2.fetch_rows(four.data(), 4, buf.data());
            check(bx.reads == 1 && bx.lru_hits == 0, "four duplicates, one read");
            const std::vector<uint64_t> mix = {x, y, x, y};
            const PleBatchStats bm = s2.fetch_rows(mix.data(), 4, buf.data());
            check(bm.reads == 1 && bm.lru_hits == 2, "mixed duplicates: one new read, two hits");
            for (size_t j = 0; j < 4; ++j)
                if (!read_reference(ref, table_off + mix[j] * (uint64_t)rb, rb, exp.data()))
                    check(false, "reference read failed in dup phase");
                else
                    check(std::memcmp(buf.data() + j * rb, exp.data(), rb) == 0,
                          "duplicate batch slot " + std::to_string(j) + " exact");
        }

        // one batch bigger than the cache: churn without corruption
        {
            PleStoreConfig p3 = pc;
            p3.lru_max_rows = 8;
            p3.wave_rows = 8;
            PleRowStore s3(reader, p3);
            std::vector<uint64_t> rows;
            for (uint64_t i = 0; i < 32; ++i) rows.push_back(170000000ull + i);
            std::vector<uint8_t> big(rows.size() * rb, 0xAA);
            const PleBatchStats bn = s3.fetch_rows(rows.data(), rows.size(), big.data());
            check(bn.reads == 32, "oversized batch reads every distinct row");
            check(s3.stats().lru_rows == 8, "cache bounded at 8");
            check(s3.stats().evictions == 24, "24 evictions during the batch");
            // the last 8 inserted are still resident (ascending insert order)
            const std::vector<uint64_t> last8(rows.end() - 8, rows.end());
            const PleBatchStats bl = s3.fetch_rows(last8.data(), 8, big.data());
            check(bl.reads == 0 && bl.lru_hits == 8, "most recent 8 survive the churn");
            for (size_t j = 0; j < 8; ++j)
                if (read_reference(ref, table_off + last8[j] * (uint64_t)rb, rb, exp.data()))
                    check(std::memcmp(big.data() + j * rb, exp.data(), rb) == 0,
                          "post-churn bytes exact for " + std::to_string(last8[j]));
        }
    }

    // ------------------------------------------------------------- errors
    std::printf("phase error: range check and reader failure\n");
    {
        PleStoreConfig pc;
        pc.file = file;
        pc.table_offset = table_off;
        pc.n_rows = n_rows;
        pc.row_bytes = rb;
        pc.lru_max_rows = 64;
        pc.wave_rows = 8;
        PleRowStore s(reader, pc);
        std::vector<uint8_t> buf(4 * rb, 0xAA);
        std::vector<uint8_t> exp(rb);

        // out-of-range rows rejected before any I/O, dst untouched (L4)
        const uint64_t bad2[2] = {5, n_rows};
        std::fill(buf.begin(), buf.end(), 0xAA);
        bool threw = false;
        try { s.fetch_rows(bad2, 2, buf.data()); } catch (const std::out_of_range&) { threw = true; }
        check(threw, "row == n_rows throws std::out_of_range");
        check(buf[0] == 0xAA, "no bytes served before the throw");
        const uint64_t huge = UINT64_MAX;
        threw = false;
        try { s.fetch_rows(&huge, 1, buf.data()); } catch (const std::out_of_range&) { threw = true; }
        check(threw, "row == UINT64_MAX throws std::out_of_range");
        threw = false;
        try { s.fetch_rows(&n_rows, 1, buf.data()); } catch (const std::out_of_range&) { threw = true; }
        check(threw, "row == n_rows alone throws");
        // the padding tail rows past readable_rows() throw too (span past EOF)
        if (s.readable_rows() < n_rows) {
            const uint64_t tail = s.readable_rows();
            threw = false;
            try { s.fetch_rows(&tail, 1, buf.data()); } catch (const std::out_of_range&) { threw = true; }
            check(threw, "padding tail row == readable_rows throws (span crosses EOF)");
            check(tail >= rows_needed, "the hash never addresses the padding tail");
        }
        // the last readable row itself is fine
        const uint64_t last = s.readable_rows() - 1;
        const PleBatchStats bl = s.fetch_rows(&last, 1, buf.data());
        check(bl.reads == 1, "last readable row is readable");
        if (read_reference(ref, table_off + last * (uint64_t)rb, rb, exp.data()))
            check(std::memcmp(buf.data(), exp.data(), rb) == 0, "last readable row bytes exact");

        // reader failure surfaces, and nothing is cached for the failed row
        std::atomic<bool> inject{false};
        ReaderConfig rc2;
        rc2.threads = 2;
        rc2.test_hook = [&](const ReadRequest&) {
            if (inject.load(std::memory_order_acquire))
                throw std::runtime_error("injected read failure");
        };
        Reader r2(rc2);
        const int f2 = r2.open_file(shard_path);
        PleStoreConfig p2 = pc;
        p2.file = f2;
        PleRowStore s2(r2, p2);
        const uint64_t row = 123456789;
        inject.store(true);
        threw = false;
        try { s2.fetch_rows(&row, 1, buf.data()); } catch (const std::runtime_error&) { threw = true; }
        check(threw, "reader failure surfaces from fetch_rows");
        check(s2.stats().lru_rows == 0, "failed row is not cached");
        inject.store(false);
        const PleBatchStats bok = s2.fetch_rows(&row, 1, buf.data());
        check(bok.reads == 1, "retry after failure is a read");
        if (read_reference(ref, table_off + row * (uint64_t)rb, rb, exp.data()))
            check(std::memcmp(buf.data(), exp.data(), rb) == 0, "retried row bytes exact");
    }

    // -------------------------------------------------------------- verdict
    std::printf("phases done: %d failure(s)\n", g_fail);
    for (const std::string& f : g_failures) std::printf("  failed: %s\n", f.c_str());
    return g_fail ? 1 : 0;
}
