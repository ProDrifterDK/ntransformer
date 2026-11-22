// qwen4exp CLI entry. Owner: T2.1.

#include "q4x_forward.h"
#include "q4x_model.h"
#include "model/loader.h"
#include <cstdio>

namespace nt::q4x {

int run_cli(const std::string& model_path, const GenOptions& opt) {
    {
        GGUFLoader peek;
        if (!peek.load(model_path)) {
            return -1;
        }
        if (peek.kv_string("general.architecture", "") != "qwen4exp") {
            return -1;
        }
    }
    if (opt.inspect) {
        return inspect(model_path);
    }
    fprintf(stderr, "qwen4exp: generation not implemented\n");
    return 1;
}

} // namespace nt::q4x
