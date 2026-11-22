// qwen4exp tensor inventory and model handle. Owner: T0.2.

#include "q4x_model.h"
#include "q4x_config.h"
#include <cstdio>

namespace nt::q4x {

int inspect(const std::string& model_path) {
    fprintf(stderr, "qwen4exp: --inspect not implemented (%s)\n", model_path.c_str());
    return 1;
}

} // namespace nt::q4x
