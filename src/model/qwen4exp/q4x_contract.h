#pragma once

// qwen4exp tensor contract: the single list of names, shapes and accepted types the forward
// uploads, derived from Config. Pure header arithmetic: no device, no allocation, no tensor data.
//
// The forward (q4x_forward.cpp, Engine::Impl::init) takes every upload's (cols, rows, elements)
// from model_contract() and refuses a file through check_model() before it allocates anything.
// `ntransformer --validate-gguf` runs the same two functions on a clean CPU, so a file that the
// validator accepts is a file the forward's load accepts (and vice versa): the table is not
// duplicated in the CLI.
//
// Roles, not modules: a want's `role` labels which part of the forward reads it, for the
// validator's human/JSON output.

#include "q4x_config.h"
#include "q4x_model.h"   // Inventory + ggml_type_name
#include "../loader.h"

#include <cstdint>
#include <string>
#include <vector>

namespace nt::q4x {

// How the forward compares a tensor against `ne`:
//   Exact2 / Exact3: shape.size() >= N and the first N dims equal ne (dense matrices compare
//                    ne[0] as cols and ne[1] as rows, exactly as Engine::Impl::dense does;
//                    expert tensors compare all three).
//   Elems:           the element count equals the product of ne (Engine::Impl::f32 accepts a
//                    gamma in any shape whose total size matches).
enum class WantShape { Exact2 = 2, Exact3 = 3, Elems = 0 };

struct TensorWant {
    std::string name;            // absolute GGUF name ("blk.3.attn_qkv.weight", "output.weight")
    std::vector<int64_t> ne;     // expected ne (ggml order: ne[0] is the row width)
    WantShape shape = WantShape::Exact2;
    std::vector<GGMLType> types; // accepted file types, in preference order
    const char* role = "";       // "embedding", "trunk.gdn", "trunk.attn", "trunk.moe", "trunk.ple",
                                 // "experts", "head", "ple_table"
};

enum class IssueKind { Missing, Unexpected, Shape, Type, Layout, Other };
const char* issue_kind_name(IssueKind k);

struct Issue {
    IssueKind kind = IssueKind::Other;
    std::string name;      // tensor or "(config)"
    std::string expected;  // ne / accepted types / layout, as text
    std::string got;       // the file's ne / type, as text
    std::string detail;    // why the forward refuses it
};

// Every tensor the trunk forward uploads for this Config, in file order per layer. Variant
// selection is read from the GGUF headers (an hc down+inject pair or the merged down_inject),
// because that is the choice Engine::Impl::hc makes; every shape and type still comes from cfg.
std::vector<TensorWant> model_contract(const Config& cfg, const GGUFLoader& ld);

// The kinds the forward's upload helpers accept, computed from the same predicates:
//   gemv    -> dense_gemv_supported (Engine::Impl::dense)
//   dequant -> dense_dequant_supported (token_embd's row dequant)
//   norm    -> f32's F32/F16/BF16 widening
//   expert  -> dense_gemv_supported && != BF16 (the routed-expert kernels)
//   ple_row -> Q8_0 / IQ4_NL (PleDims::row_bytes)
std::vector<GGMLType> gemv_types();
std::vector<GGMLType> dequant_types();
std::vector<GGMLType> norm_types();
std::vector<GGMLType> expert_types();
std::vector<GGMLType> ple_row_types();

// Resolves an absolute name against an Inventory (block suffix lookup or the globals).
const GGUFTensorInfo* find_tensor(const Inventory& inv, const std::string& name);

// Compares the file with the contract: presence, ne, nbytes and type, the cross-tensor rules the
// forward's load enforces (one weight type per hyper-connection mixer, gate/up expert type
// equality, the Q8_0-down rule, PLE key/value equality), the wired layout variants, and the file
// tensors no part of the trunk forward reads. `hc_q8` mirrors Q4X_HC_Q8, which narrows the
// hyper-connection matrices to BF16+Q8_0. Returns one Issue per discrepancy; empty means the
// forward's load would accept the file as far as the headers can tell.
std::vector<Issue> check_model(const Config& cfg, const GGUFLoader& ld, bool hc_q8);

// One line of human text for an issue, used as the forward's exception message and by the CLI.
std::string issue_text(const Issue& is);

// "[a, b, c]" for a shape or a type list, for messages and JSON.
std::string ne_text(const std::vector<int64_t>& ne);
std::string type_text(const std::vector<GGMLType>& ts);

} // namespace nt::q4x
