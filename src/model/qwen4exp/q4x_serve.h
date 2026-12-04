#pragma once

// qwen4exp OpenAI-compatible HTTP server (srv): `ntransformer -m <first shard> --serve [--host H]
// [--port P] -c <ctx>`. Owner: srv.
//
// Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions (stream true: SSE; false: one
// JSON). One request runs at a time; the others wait for the engine (their connections are read
// and parked meanwhile). Listens on 127.0.0.1 unless --host says otherwise.
//
// Prompt: the GGUF's chat template (Qwen3.8 / Unsloth, tokenizer.chat_template) as C++: merged
// system messages, the reasoning-effort line, <tools> with each tool as Python json.dumps, user /
// assistant (<think> block and <tool_call> XML) / tool (<tool_response>) turns, and the generation
// prompt '<|im_start|>assistant\n<think>\n'. Output: text up to </think> is reasoning_content,
// <tool_call> blocks become OpenAI tool_calls (arguments as a JSON string), the rest is content.
//
// Prefix cache: the prompt is prefilled in two calls, [0, b) and [b, n) with b the last multiple of
// the prefill chunk below n, and the context is snapshotted at b (Engine::save_prefix: the trunk's
// recurrent states, the trunk KV cells stay in place, and with an MTP head the block's own cells and
// last residual when Q4X_MTP_PREFIX_MB allows it). A request whose first b' tokens equal the
// snapshot's restores it instead of prefilling them; a snapshot without the MTP state is a miss and
// the request prefills fully. Chunks always start at multiples of the chunk size, so a cached request
// runs the same chunks on the same tokens as the same request cold: the same logits, byte for byte
// (x_ntransformer.logits_fnv shows it).

#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace nt {
class Tokenizer;
}

namespace nt::q4x {

class Engine;
struct Config;
struct GenOptions;

// Host sampling of the CLI (q4x_run_cli.cpp): repeat penalty, top-k, temperature, top-p.
int sample_host(std::vector<float>& logits, const GenOptions& opt, const std::vector<int>& history,
                std::mt19937_64& rng);

struct ServeOptions {
    std::string host = "127.0.0.1";
    int port = 18310;
    std::string model_id = "qwen3.8-flash-next-abliterated-q4kxl";
    std::string chat_template;   // tokenizer.chat_template (kept for /v1/models; the format is C++)
    int chunk = 512;             // the engine's prefill chunk (moe::prefill_chunk_for)
};

// Serves until the process is stopped (SIGINT / SIGTERM end the accept loop). Returns the exit code.
int run_serve(Engine& eng, const Tokenizer& tok, const Config& cfg, const GenOptions& gen, const ServeOptions& so);

} // namespace nt::q4x
