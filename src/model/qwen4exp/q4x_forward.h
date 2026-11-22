#pragma once

// qwen4exp (Qwen3.8-Flash-Next) device-resident decode forward and CLI entry.
// Owner: T2.1. T0.1 only provides the CLI contract used by src/main.cpp.

#include <cstdint>
#include <string>
#include <vector>

namespace nt::q4x {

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

} // namespace nt::q4x
