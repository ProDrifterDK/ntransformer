#pragma once

// `ntransformer --validate-gguf`: the forward's own tensor contract (q4x_contract.h) run over a
// GGUF's headers on the CPU, before anything touches the device. No GPU init, no allocation, no
// tensor data.

#include <cstdio>
#include <string>

namespace nt::q4x {

// Validates `model` and, when non-empty, the MTP head `mtp_head` against the model's Config.
// Writes a human summary to `out` and, when `json_out` is non-empty, the same facts as JSON.
// Returns 0 when there is no discrepancy, 1 when the files (or their hparams) would be refused by
// the forward, 2 when a file cannot be read or the JSON cannot be written.
int validate_gguf(const std::string& model, const std::string& mtp_head, const std::string& json_out, FILE* out);

} // namespace nt::q4x
