#pragma once

// qwen4exp tensor inventory, routed-expert descriptors and MoE footprint (GGUFLoader based). Owners: T0.2, Q1.
// The inventory reads only GGUF headers: names, types, shapes and file offsets.
// No tensor data is touched.

#include "q4x_config.h"
#include "../loader.h"
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

namespace nt::q4x {

enum class TensorClass : int {
    RoutedExpert = 0,   // ffn_{gate,up,gate_up,down}_exps
    SharedExpert,       // ffn_{gate,up,down}_shexp and the shared-expert gate ffn_gate_inp_shexp
    PleTable,           // per_layer_token_embd (and its .scale)
    TokenEmbd,          // token_embd
    Output,             // output (LM head)
    DenseOther,         // every other trunk tensor (attention, GDN, HC, PLE projections, routers, norms)
    Mtp,                // blocks at index >= n_layers and nextn.* tensors
    Count
};

const char* tensor_class_name(TensorClass c);
const char* ggml_type_name(GGMLType t);

struct TensorRef {
    const GGUFTensorInfo* info = nullptr;
    uint64_t file_offset = 0;   // absolute byte offset inside its shard file
    TensorClass cls = TensorClass::DenseOther;
    int layer = -1;             // blk index, -1 for global tensors
};

// Tensors of one block, keyed by the name suffix after "blk.<il>." (e.g. "ffn_gate_exps.weight").
struct LayerTensors {
    bool recr = false;
    std::unordered_map<std::string, const GGUFTensorInfo*> by_suffix;
    const GGUFTensorInfo* get(const std::string& suffix) const;
};

// One routed-expert matrix of a trunk layer. Expert e's slice is [base + e * stride, + bytes) in split
// file `shard`. A merged ffn_gate_up_exps tensor gives gate and up the same stride, up one part later.
struct ExpertPart {
    GGMLType type = GGMLType::F32;
    int shard = 0;
    uint64_t base = 0;     // absolute file offset of expert 0's slice
    uint64_t stride = 0;   // bytes from one expert's slice to the next
    uint64_t bytes = 0;    // bytes of one expert's slice
    int64_t cols = 0;      // ne0: input width
    int64_t rows = 0;      // ne1: output rows
};

// Routed experts of one trunk layer. Mixed-precision files change the types and sizes per layer.
struct ExpertLayer {
    ExpertPart gate, up, down;
    uint64_t bytes() const { return gate.bytes + up.bytes + down.bytes; }
};

// How a fused-or-separate weight pair is stored across the trunk layers.
enum class Variant : int { Absent = 0, Separate, Merged, Mixed };
const char* variant_name(Variant v);

struct Inventory {
    std::vector<TensorRef> tensors;     // file order, all shards
    std::vector<LayerTensors> layers;   // n_layer_all entries

    const GGUFTensorInfo* token_embd = nullptr;
    const GGUFTensorInfo* output = nullptr;         // null when tied to token_embd
    const GGUFTensorInfo* ple_table = nullptr;
    const GGUFTensorInfo* ple_table_scale = nullptr;
    const GGUFTensorInfo* hc_head_norm = nullptr;
    const GGUFTensorInfo* hc_head_down = nullptr;
    const GGUFTensorInfo* hc_head_up = nullptr;

    Variant experts_gate_up = Variant::Absent;     // ffn_gate_up_exps vs ffn_gate_exps + ffn_up_exps
    Variant hc_down_inject  = Variant::Absent;     // hc_*_down_inject vs hc_*_down + hc_*_inject
    Variant gdn_qkv_gate    = Variant::Absent;     // attn_qkv_gate vs attn_qkv + attn_gate (linear layers)
    Variant gdn_beta_alpha  = Variant::Absent;     // ssm_beta_alpha vs ssm_beta + ssm_alpha
    Variant attn_qkv        = Variant::Absent;     // attn_qkv vs attn_q + attn_k + attn_v (full layers)

    bool has_mtp = false;
    int  mtp_tensor_count = 0;
    std::vector<const GGUFTensorInfo*> scale_tensors;   // every "*.scale" tensor
    std::vector<std::string> unexpected;                // names the qwen4exp loader would not use

    int64_t  ple_rows = 0;              // per_layer_token_embd ne[1]
    uint64_t ple_row_bytes = 0;         // bytes of one PLE row
    std::vector<ExpertLayer> experts;   // per trunk layer (n_layers)

    // MoE footprint read from the GGUF: the file-side inputs of the planner's MoeFootprint (DESIGN-v2b 3.1).
    // KV, state and scratch bytes depend on the context length and are not in the file.
    uint64_t dense_gpu_bytes = 0;         // GPU-resident weights read every token: dense trunk, shared
                                          // expert, output head (token_embd only when the head is tied);
                                          // never routed experts or the PLE table
    uint64_t routed_bytes = 0;            // every routed expert of every trunk layer
    uint64_t routed_bytes_per_token = 0;  // n_expert_used * sum over layers of experts[l].bytes()

    uint64_t class_bytes[(int)TensorClass::Count] = {};
    uint64_t total_bytes = 0;
};

// Builds the inventory from the GGUF headers and checks that every tensor the qwen4exp
// forward needs exists with the expected shape. Returns false with err on a missing
// or misshapen tensor.
bool build_inventory(const GGUFLoader& loader, const Config& cfg, Inventory& inv, std::string& err);

// Prints the per-class byte and type table, offset alignment summary, routed experts per layer, expert
// and dense type mix, MoE footprint, variants, MTP, .scale tensors and PLE facts. With per_tensor, also
// lists every tensor.
void print_inventory(const GGUFLoader& loader, const Config& cfg, const Inventory& inv,
                     bool per_tensor, FILE* out);

// --inspect: prints the hparams and the tensor inventory of a qwen4exp GGUF
// (header only, no tensor data). Returns the process exit code.
int inspect(const std::string& model_path);

} // namespace nt::q4x
