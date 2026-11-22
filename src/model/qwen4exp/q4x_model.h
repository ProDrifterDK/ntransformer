#pragma once

// qwen4exp tensor inventory and model handle (GGUFLoader based). Owner: T0.2.

#include <string>

namespace nt::q4x {

// --inspect: prints the hparams and the tensor inventory of a qwen4exp GGUF
// (header only, no tensor data). Returns the process exit code.
int inspect(const std::string& model_path);

} // namespace nt::q4x
