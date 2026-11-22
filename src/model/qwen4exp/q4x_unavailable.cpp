// Stand-in for nt::q4x::run_cli in builds that leave the MoE engines out
// (wave64 HIP targets, see NT_MOE_ENGINES in CMakeLists.txt). Like
// src/model/moe_unavailable.cpp it declines (-1) for other architectures and
// reports the missing engine for its own.

#include "model/loader.h"
#include <cstdio>
#include <string>

namespace nt::q4x {
struct GenOptions;
int run_cli(const std::string& model_path, const GenOptions&);

int run_cli(const std::string& model_path, const GenOptions&) {
    GGUFLoader peek;
    if (!peek.load(model_path)) return -1;
    if (peek.kv_string("general.architecture", "") != "qwen4exp") return -1;
    fprintf(stderr, "Qwen3.8-Flash-Next (qwen4exp) is not available in this build: the MoE "
            "engines need 32-lane warps (build for a wave32 target)\n");
    return 1;
}
} // namespace nt::q4x
