// qwen4exp OpenAI-compatible HTTP server (q4x_serve.h). Owner: srv.
//
// Plain POSIX sockets (HTTP/1.1, Content-Length bodies, Connection: close) and nlohmann/json
// (third_party/nlohmann, v3.12.0 as vendored by llama.cpp e6d624b9a, sha256 08f19bbc...).

#include "q4x_serve.h"

#include "q4x_config.h"
#include "q4x_forward.h"
#include "inference/tokenizer.h"

#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace nt::q4x {
namespace {

using json = nlohmann::ordered_json;

std::atomic<bool> g_stop{false};
std::atomic<int> g_listen_fd{-1};

void on_signal(int) {
    g_stop = true;
    const int fd = g_listen_fd.exchange(-1);
    if (fd >= 0) ::shutdown(fd, SHUT_RDWR);
}

// ------------------------------------------------------------------ text helpers ----

bool is_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }

// Jinja's |trim (Python str.strip(): ASCII whitespace is all the template's text needs).
std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && is_ws(s[a])) ++a;
    while (b > a && is_ws(s[b - 1])) --b;
    return s.substr(a, b - a);
}

bool starts_with(const std::string& s, const std::string& p) { return s.compare(0, p.size(), p) == 0; }
bool ends_with(const std::string& s, const std::string& p) {
    return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}

// Python json.dumps(x, ensure_ascii=False) (Jinja tojson in transformers): ", " and ": "
// separators, keys in their order, non-ASCII text as is.
void py_dumps(const json& v, std::string& o) {
    switch (v.type()) {
        case json::value_t::object: {
            o += '{';
            bool first = true;
            for (auto it = v.begin(); it != v.end(); ++it) {
                if (!first) o += ", ";
                first = false;
                py_dumps(json(it.key()), o);
                o += ": ";
                py_dumps(it.value(), o);
            }
            o += '}';
            break;
        }
        case json::value_t::array: {
            o += '[';
            for (size_t i = 0; i < v.size(); ++i) {
                if (i) o += ", ";
                py_dumps(v[i], o);
            }
            o += ']';
            break;
        }
        case json::value_t::string: {
            o += '"';
            for (unsigned char c : v.get_ref<const std::string&>()) {
                switch (c) {
                    case '"': o += "\\\""; break;
                    case '\\': o += "\\\\"; break;
                    case '\n': o += "\\n"; break;
                    case '\r': o += "\\r"; break;
                    case '\t': o += "\\t"; break;
                    case '\b': o += "\\b"; break;
                    case '\f': o += "\\f"; break;
                    default:
                        if (c < 0x20) {
                            char b[8];
                            std::snprintf(b, sizeof b, "\\u%04x", c);
                            o += b;
                        } else {
                            o += (char)c;
                        }
                }
            }
            o += '"';
            break;
        }
        case json::value_t::boolean: o += v.get<bool>() ? "true" : "false"; break;
        case json::value_t::null: o += "null"; break;
        default: o += v.dump(); break;   // numbers
    }
}

std::string py_dumps(const json& v) {
    std::string o;
    py_dumps(v, o);
    return o;
}

// render_content(): a string, or the text items of a parts list; null / absent is "".
std::string render_content(const json& m) {
    if (!m.contains("content") || m["content"].is_null()) return "";
    const json& c = m["content"];
    if (c.is_string()) return c.get<std::string>();
    if (c.is_array()) {
        std::string o;
        for (const json& it : c) {
            if (it.is_object() && it.contains("text") && it["text"].is_string()) o += it["text"].get<std::string>();
            else if (it.is_object() && (it.contains("image_url") || it.value("type", "") == "image"))
                throw std::invalid_argument("this model is text-only: image content is not supported");
            else throw std::invalid_argument("unexpected item type in content");
        }
        return o;
    }
    throw std::invalid_argument("unexpected content type");
}

// ------------------------------------------------------------------ chat template ----

struct ChatArgs {
    bool enable_thinking = true;
    std::string reasoning_effort;   // "" = template default (xhigh)
};

// The GGUF's tokenizer.chat_template (Unsloth's Qwen3.8 template) for add_generation_prompt = true.
std::string render_chat(const json& messages, const json& tools, const ChatArgs& ca) {
    if (!messages.is_array() || messages.empty()) throw std::invalid_argument("no messages provided");
    const int N = (int)messages.size();
    int num_sys = 0;
    std::string merged;
    for (int i = 0; i < N; ++i) {
        const json& m = messages[i];
        const std::string role = m.value("role", "");
        if (num_sys != i || (role != "system" && role != "developer")) break;
        const std::string sc = trim(render_content(m));
        if (!sc.empty()) merged += (merged.empty() ? "" : "\n") + sc;
        ++num_sys;
    }
    std::string ri;
    if (ca.enable_thinking) {
        std::string e = ca.reasoning_effort.empty() ? "xhigh" : ca.reasoning_effort;
        if (e == "high") e = "xhigh";
        if (e != "xhigh" && e != "medium" && e != "low")
            throw std::invalid_argument("unexpected reasoning effort " + e + ". Supported types are xhigh (default), medium, and low.");
        if (e == "xhigh")
            ri = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, "
                 "consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
        else if (e == "low")
            ri = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion "
                 "without unnecessary elaboration.";
    }
    std::string o;
    if (tools.is_array() && !tools.empty()) {
        o += "<|im_start|>system\n";
        if (!ri.empty()) o += ri + "\n\n";
        o += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
        for (const json& t : tools) o += "\n" + py_dumps(t);
        o += "\n</tools>";
        o += "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
             "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
             "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple "
             "lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow "
             "the specified format: an inner <function=...></function> block must be nested within "
             "<tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional "
             "reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If "
             "there is no function call available, answer the question like normal with your current knowledge and "
             "do not tell the user about function calls\n</IMPORTANT>";
        if (!merged.empty()) o += "\n\n" + merged;
        o += "<|im_end|>\n";
    } else if (!merged.empty()) {
        o += "<|im_start|>system\n" + (ri.empty() ? std::string() : ri + "\n\n") + merged + "<|im_end|>\n";
    } else if (!ri.empty()) {
        o += "<|im_start|>system\n" + ri + "<|im_end|>\n";
    }
    // The preserve_thinking default (undefined) keeps every assistant turn's <think> block, so the
    // template's last_query_index scan does not change the text.
    for (int i = num_sys; i < N; ++i) {
        const json& m = messages[i];
        const std::string role = m.value("role", "");
        const std::string content = trim(render_content(m));
        if (role == "system" || role == "developer") throw std::invalid_argument("system message must be at the beginning");
        if (role == "user") {
            o += "<|im_start|>user\n" + content + "<|im_end|>\n";
        } else if (role == "assistant") {
            std::string rc;
            if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) rc = m["reasoning_content"].get<std::string>();
            o += "<|im_start|>assistant\n<think>\n" + trim(rc) + "\n</think>\n\n" + content;
            if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                bool first = true;
                for (json tc : m["tool_calls"]) {
                    if (tc.contains("function")) tc = tc["function"];
                    if (!tc.contains("name") || !tc["name"].is_string()) throw std::invalid_argument("tool call is missing a function name");
                    const std::string name = tc["name"].get<std::string>();
                    if (first) o += (trim(content).empty() ? "" : "\n\n") + std::string("<tool_call>\n<function=") + name + ">\n";
                    else o += "\n<tool_call>\n<function=" + name + ">\n";
                    first = false;
                    json args = tc.value("arguments", json());
                    if (args.is_string()) {   // OpenAI sends a JSON string: the template wants the mapping
                        const std::string a = trim(args.get<std::string>());
                        args = a.empty() ? json::object() : json::parse(a, nullptr, false);
                        if (args.is_discarded() || !args.is_object())
                            throw std::invalid_argument("tool call arguments of " + name + " are not a JSON object");
                    }
                    if (args.is_object()) {
                        for (auto it = args.begin(); it != args.end(); ++it) {
                            o += "<parameter=" + it.key() + ">\n";
                            o += it.value().is_string() ? it.value().get<std::string>() : py_dumps(it.value());
                            o += "\n</parameter>\n";
                        }
                    }
                    o += "</function>\n</tool_call>";
                }
            }
            o += "<|im_end|>\n";
        } else if (role == "tool") {
            if (i > 0 && messages[i - 1].value("role", "") != "tool") o += "<|im_start|>user";
            o += "\n<tool_response>\n" + content + "\n</tool_response>";
            if (i + 1 == N || messages[i + 1].value("role", "") != "tool") o += "<|im_end|>\n";
        } else {
            throw std::invalid_argument("unexpected message role: " + role);
        }
    }
    o += "<|im_start|>assistant\n";
    o += ca.enable_thinking ? "<think>\n" : "<think>\n\n</think>\n\n";
    return o;
}

// ------------------------------------------------------------------ output parsing ----

const char* kThinkEnd = "</think>";
const char* kToolOpen = "<tool_call>";

struct Parsed {
    std::string reasoning, content;
    json tool_calls = json::array();
    bool in_tool = false;   // a <tool_call> began
};

// Converts one <parameter> value by the tool's schema: strings stay text, other types parse as JSON
// when they can.
json param_value(const json& tools, const std::string& fn, const std::string& pn, const std::string& v) {
    std::string type;
    if (tools.is_array())
        for (const json& t : tools) {
            const json f = t.contains("function") ? t["function"] : t;
            if (f.value("name", "") != fn) continue;
            const json props = f.contains("parameters") ? f["parameters"].value("properties", json::object()) : json::object();
            if (props.contains(pn) && props[pn].is_object()) type = props[pn].value("type", "");
        }
    if (type == "string") return v;
    json j = json::parse(v, nullptr, false);
    return j.is_discarded() ? json(v) : j;
}

// The whole generated text so far -> reasoning (until </think>), content (until the first <tool_call>)
// and, when final, the parsed tool calls.
Parsed parse_output(const std::string& raw, bool thinking, bool final, const json& tools, uint64_t req_seq) {
    Parsed p;
    std::string rest = raw;
    if (thinking) {
        const size_t e = raw.find(kThinkEnd);
        if (e == std::string::npos) {
            p.reasoning = raw;
            return p;
        }
        p.reasoning = raw.substr(0, e);
        rest = raw.substr(e + std::strlen(kThinkEnd));
    }
    size_t a = 0;
    while (a < rest.size() && is_ws(rest[a])) ++a;
    rest = rest.substr(a);
    const size_t t = rest.find(kToolOpen);
    p.content = t == std::string::npos ? rest : rest.substr(0, t);
    p.in_tool = t != std::string::npos;
    if (!final) return p;
    p.reasoning = trim(p.reasoning);
    p.content = trim(p.content);
    if (!p.in_tool) return p;
    size_t pos = t;
    int k = 0;
    while ((pos = rest.find(kToolOpen, pos)) != std::string::npos) {
        const size_t end = rest.find("</tool_call>", pos);
        const std::string blk = rest.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
        pos = end == std::string::npos ? rest.size() : end;
        const size_t f = blk.find("<function=");
        if (f == std::string::npos) continue;
        const size_t fe = blk.find('>', f);
        if (fe == std::string::npos) continue;
        const std::string name = trim(blk.substr(f + 10, fe - f - 10));
        json args = json::object();
        size_t q = fe;
        while ((q = blk.find("<parameter=", q)) != std::string::npos) {
            const size_t ne = blk.find('>', q);
            if (ne == std::string::npos) break;
            const std::string pn = trim(blk.substr(q + 11, ne - q - 11));
            size_t ve = blk.find("</parameter>", ne);
            if (ve == std::string::npos) {
                const size_t nx = blk.find("<parameter=", ne);
                const size_t fn_end = blk.find("</function>", ne);
                ve = std::min(nx, fn_end == std::string::npos ? blk.size() : fn_end);
            }
            std::string v = blk.substr(ne + 1, ve - ne - 1);
            if (starts_with(v, "\n")) v = v.substr(1);
            if (ends_with(v, "\n")) v.pop_back();
            args[pn] = param_value(tools, name, pn, v);
            q = ve;
        }
        char id[48];
        std::snprintf(id, sizeof id, "call_%llx_%d", (unsigned long long)req_seq, k++);
        p.tool_calls.push_back({{"id", id}, {"type", "function"},
                                {"function", {{"name", name}, {"arguments", args.dump()}}}});
    }
    return p;
}

// Bytes of s that are complete UTF-8 sequences from the start.
size_t utf8_complete(const std::string& s) {
    size_t n = s.size(), i = n;
    for (int back = 0; back < 4 && i > 0; ++back) {
        const unsigned char c = (unsigned char)s[i - 1];
        if ((c & 0xC0) == 0x80) {
            --i;
            continue;
        }
        const int len = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
        return (n - (i - 1) >= (size_t)len) ? n : i - 1;
    }
    return n;
}

// Length of the longest suffix of s that is a proper prefix of one of the markers (held back while
// streaming, so a marker split over tokens is never sent as text).
size_t holdback(const std::string& s, const std::vector<std::string>& marks) {
    size_t h = 0;
    for (const std::string& m : marks)
        for (size_t k = std::min(m.size() - 1, s.size()); k > h; --k)
            if (s.compare(s.size() - k, k, m, 0, k) == 0) {
                h = k;
                break;
            }
    return h;
}

uint64_t fnv1a_bytes(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const unsigned char* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

long rss_kb() {
    std::ifstream f("/proc/self/status");
    for (std::string l; std::getline(f, l);)
        if (starts_with(l, "VmRSS:")) return std::atol(l.c_str() + 6);
    return -1;
}

// ------------------------------------------------------------------ HTTP ----

struct Request {
    std::string method, path, body;
};

bool send_all(int fd, const std::string& s) {
    size_t o = 0;
    while (o < s.size()) {
        const ssize_t w = ::send(fd, s.data() + o, s.size() - o, MSG_NOSIGNAL);
        if (w <= 0) return false;
        o += (size_t)w;
    }
    return true;
}

bool read_request(int fd, Request* r) {
    std::string buf;
    char tmp[65536];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        const ssize_t n = ::recv(fd, tmp, sizeof tmp, 0);
        if (n <= 0) return false;
        buf.append(tmp, (size_t)n);
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > (1u << 20) && hdr_end == std::string::npos) return false;
    }
    std::istringstream hs(buf.substr(0, hdr_end));
    std::string line;
    std::getline(hs, line);
    std::istringstream rl(line);
    rl >> r->method >> r->path;
    size_t clen = 0;
    while (std::getline(hs, line)) {
        std::string l = line;
        std::transform(l.begin(), l.end(), l.begin(), [](unsigned char c) { return (char)std::tolower(c); });
        if (starts_with(l, "content-length:")) clen = (size_t)std::strtoull(l.c_str() + 15, nullptr, 10);
    }
    if (clen > (256u << 20)) return false;
    r->body = buf.substr(hdr_end + 4);
    while (r->body.size() < clen) {
        const ssize_t n = ::recv(fd, tmp, sizeof tmp, 0);
        if (n <= 0) return false;
        r->body.append(tmp, (size_t)n);
    }
    r->body.resize(clen);
    const size_t q = r->path.find('?');
    if (q != std::string::npos) r->path.resize(q);
    return true;
}

void respond(int fd, int code, const json& j) {
    const std::string body = j.dump(-1, ' ', false, json::error_handler_t::replace);
    const char* st = code == 200 ? "OK" : code == 400 ? "Bad Request" : code == 404 ? "Not Found" : "Internal Server Error";
    std::string h = "HTTP/1.1 " + std::to_string(code) + " " + st +
                    "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
                    "\r\nConnection: close\r\n\r\n";
    send_all(fd, h + body);
}

json error_json(const std::string& msg, const char* type) {
    return {{"error", {{"message", msg}, {"type", type}, {"code", nullptr}}}};
}

// ------------------------------------------------------------------ the server ----

struct Server {
    Engine& eng;
    const Tokenizer& tok;
    const Config& cfg;
    const GenOptions& gen;
    const ServeOptions& so;
    std::mutex mu;   // one request on the engine at a time
    uint64_t seq = 0;
    bool sse_started = false;   // the current request's SSE headers went out (errors then go as an event)
    bool engine_used = false;   // the current request reached the engine (a failure then needs recover())
    std::vector<int32_t> snap_ids;   // the snapshot's tokens (eng.prefix_n_past() of them)
    std::vector<float> logits;
    long created = (long)std::time(nullptr);

    Server(Engine& e, const Tokenizer& t, const Config& c, const GenOptions& g, const ServeOptions& s)
        : eng(e), tok(t), cfg(c), gen(g), so(s), logits((size_t)e.vocab()) {}

    // A request failed inside the engine (an exception mid-step can leave an expert-store batch open,
    // a graph capture or the router mailbox count behind): back to a fresh context, the prefix
    // snapshot dropped. A device that cannot recover ends the process (exit 70).
    void recover() {
        snap_ids.clear();
        try {
            eng.recover();
            std::fprintf(stderr, "qwen4exp serve: engine recovered after the failed request (context reset)\n");
        } catch (const std::exception& e) {
            std::fprintf(stderr, "qwen4exp serve: engine recovery failed (%s): exiting\n", e.what());
            std::_Exit(70);
        }
    }

    json models() const {
        return {{"object", "list"},
                {"data", json::array({{{"id", so.model_id}, {"object", "model"}, {"created", created},
                                       {"owned_by", "ntransformer"}, {"meta", {{"n_ctx", gen.ctx}}}}})}};
    }

    void chat(int fd, const json& rq) {
        const auto t0 = std::chrono::steady_clock::now();
        const bool stream = rq.value("stream", false);
        ChatArgs ca;
        if (rq.contains("chat_template_kwargs") && rq["chat_template_kwargs"].is_object()) {
            const json& k = rq["chat_template_kwargs"];
            if (k.contains("enable_thinking") && k["enable_thinking"].is_boolean()) ca.enable_thinking = k["enable_thinking"].get<bool>();
            if (k.contains("reasoning_effort") && k["reasoning_effort"].is_string()) ca.reasoning_effort = k["reasoning_effort"].get<std::string>();
        }
        if (rq.contains("reasoning_effort") && rq["reasoning_effort"].is_string()) ca.reasoning_effort = rq["reasoning_effort"].get<std::string>();
        if (ca.reasoning_effort == "none") {
            ca.enable_thinking = false;
            ca.reasoning_effort.clear();
        } else if (ca.reasoning_effort == "minimal") {
            ca.reasoning_effort = "low";
        }
        json tools = rq.value("tools", json::array());
        const std::string tool_choice = rq.contains("tool_choice") && rq["tool_choice"].is_string() ? rq["tool_choice"].get<std::string>() : "auto";
        if (tool_choice == "none") tools = json::array();   // the model is not shown the tools
        const std::string text = render_chat(rq.at("messages"), tools, ca);
        std::vector<int> ids = tok.encode_special(text);
        const int n = (int)ids.size();
        int max_tokens = rq.value("max_completion_tokens", rq.value("max_tokens", -1));
        if (max_tokens < 0 || max_tokens > gen.ctx - n) max_tokens = gen.ctx - n;
        if (n < 1 || n >= gen.ctx) throw std::invalid_argument("prompt of " + std::to_string(n) + " tokens does not fit the context " + std::to_string(gen.ctx));
        GenOptions g = gen;
        g.temperature = rq.value("temperature", 1.0f);
        g.top_p = rq.value("top_p", 0.95f);
        g.top_k = rq.value("top_k", 20);
        g.repeat_penalty = rq.value("repeat_penalty", 1.0f);
        std::mt19937_64 rng(rq.value("seed", (uint64_t)42));
        std::vector<std::string> stops;
        if (rq.contains("stop")) {
            if (rq["stop"].is_string()) stops.push_back(rq["stop"].get<std::string>());
            else if (rq["stop"].is_array())
                for (const json& s : rq["stop"])
                    if (s.is_string() && !s.get<std::string>().empty()) stops.push_back(s.get<std::string>());
        }
        const bool use_cache = rq.value("cache_prompt", true);
        const uint64_t id = ++seq;
        const std::string cid = "chatcmpl-ntq4x-" + std::to_string(id) + "-" + std::to_string(created);

        // ---- prompt: restore the snapshot when it is a prefix, then [start, b) + save, then [b, n)
        const int C = std::max(1, so.chunk);
        const int b = ((n - 1) / C) * C;
        int start = 0;
        const int have = eng.prefix_n_past();
        engine_used = true;
        if (use_cache && have > 0 && have <= b && (int)snap_ids.size() == have &&
            std::equal(snap_ids.begin(), snap_ids.end(), ids.begin()) && eng.restore_prefix()) {
            start = have;
        } else {
            eng.reset();
            snap_ids.clear();
        }
        // SSE starts before the prompt: a long prefill sends a comment line per chunk, so the client sees
        // the stream alive (prefill runs chunk by chunk here: the same chunks Engine::prefill makes).
        bool client_ok = true;
        if (stream) {
            client_ok = send_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
            sse_started = true;
        }
        const auto tp0 = std::chrono::steady_clock::now();
        auto prefill_range = [&](int from, int to) {
            for (int i = from; i < to; i += C) {
                const int T = std::min(C, to - i);
                eng.prefill(ids.data() + i, T, nullptr, false);
                if (stream && client_ok && i + T < n)
                    client_ok = send_all(fd, ": prefill " + std::to_string(i + T) + "/" + std::to_string(n) + "\n\n");
            }
        };
        if (b > start) {
            prefill_range(start, b);
            eng.save_prefix();
            snap_ids.assign(ids.begin(), ids.begin() + b);
        }
        prefill_range(b, n);
        const double prompt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
        eng.mark_stats();   // decode-phase counters (step seconds, MTP draft seconds, windows) from here

        // ---- decode
        auto sse = [&](const json& j) {
            if (client_ok) client_ok = send_all(fd, "data: " + j.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n");
        };
        auto chunk = [&](const json& delta, const json& finish) {
            return json{{"id", cid}, {"object", "chat.completion.chunk"}, {"created", (long)std::time(nullptr)},
                        {"model", so.model_id},
                        {"choices", json::array({{{"index", 0}, {"delta", delta}, {"logprobs", nullptr}, {"finish_reason", finish}}})}};
        };
        if (stream) sse(chunk({{"role", "assistant"}, {"content", nullptr}}, nullptr));
        std::vector<int> history(ids.begin(), ids.end()), out;
        std::string raw;
        size_t sent_r = 0, sent_c = 0;
        std::string finish = "length";
        uint64_t lfnv = 1469598103934665603ull;
        std::vector<std::string> marks = stops;
        marks.push_back(kThinkEnd);
        marks.push_back(kToolOpen);
        const auto td0 = std::chrono::steady_clock::now();
        int steps = 0, rows = 0;
        // Greedy decode through MTP verify windows (as q4x_run_cli.cpp does): the drafts never decide
        // a token, the window's rows do, and the ids and logits are plain greedy's, bitwise. Sampling
        // keeps the plain step loop (a draft cannot be verified against a sample).
        const bool mtp_windows = g.temperature <= 0.0f && eng.mtp_depth() > 0;
        const int mtp_depth = std::min(eng.mtp_depth(), Engine::kMaxWindow - 1);
        long mtp_offered = 0, mtp_accepted = 0;
        bool stopped = false;
        // The row that decides a token is hashed when it is produced (before sampling's in-place
        // repeat penalty, as the plain loop always did); x_ntransformer.logits_fnv is over those rows.
        auto hash_row = [&]() {
            ++rows;
            lfnv = fnv1a_bytes(logits.data(), logits.size() * sizeof(float), lfnv);
        };
        eng.logits(logits.data());
        hash_row();
        int next = g.temperature <= 0.0f ? eng.argmax() : sample_host(logits, g, history, rng);
        // One emitted token: apply the server's stop rules. False when generation ends on this token
        // (EOS or a stop string), so nothing after it is emitted.
        auto emit = [&](int id) -> bool {
            if (id < 0) throw std::runtime_error("argmax found no finite logit");
            if (id == cfg.eos_id || id == 248044 /* <|endoftext|> */) {
                finish = "stop";
                return false;
            }
            out.push_back(id);
            history.push_back(id);
            raw += tok.decode_piece(id);
            bool stop_hit = false;
            for (const std::string& s : stops) {
                const size_t at = raw.find(s);
                if (at != std::string::npos) {
                    raw.resize(at);
                    stop_hit = true;
                }
            }
            if (stop_hit) {
                finish = "stop";
                return false;
            }
            if (stream) {
                std::string safe = raw.substr(0, utf8_complete(raw));
                safe.resize(safe.size() - holdback(safe, marks));
                const Parsed p = parse_output(safe, ca.enable_thinking, false, tools, id);
                json d = json::object();
                if (p.reasoning.size() > sent_r) d["reasoning_content"] = p.reasoning.substr(sent_r);
                if (p.content.size() > sent_c) d["content"] = p.content.substr(sent_c);
                sent_r = std::max(sent_r, p.reasoning.size());
                sent_c = std::max(sent_c, p.content.size());
                if (!d.empty()) sse(chunk(d, nullptr));
            }
            return true;
        };
        while (!stopped && client_ok && (int)out.size() < max_tokens) {
            if (!emit(next)) break;
            if (client_ok && (int)out.size() < max_tokens) {
                if (!mtp_windows) {
                    eng.step(next, false);
                    ++steps;
                    eng.logits(logits.data());
                    hash_row();
                    next = g.temperature <= 0.0f ? eng.argmax() : sample_host(logits, g, history, rng);
                    continue;
                }
                // MTP: draft from the last committed position's residual, then verify with a window.
                int32_t toks[Engine::kMaxWindow], ids_w[Engine::kMaxWindow];
                int T = std::min(mtp_depth + 1, max_tokens - (int)out.size() + 1);
                T = std::min(T, gen.ctx - eng.n_past());   // cells n_past .. n_past + T - 1
                const int nd = T >= 2 ? eng.mtp_draft(next, T - 1, toks + 1, nullptr) : 0;
                if (nd == 0) {   // no draft to verify: row 0 alone is a plain step
                    eng.step(next, false);
                    ++steps;
                    eng.logits(logits.data());
                    hash_row();
                    next = eng.argmax();
                    continue;
                }
                toks[0] = next;
                T = 1 + nd;
                eng.window(toks, T, ids_w);
                int keep = 1;
                while (keep < T && toks[keep] == ids_w[keep - 1]) ++keep;
                for (int r = 1; r < keep; ++r)   // an accepted EOS ends generation: plain greedy stops there
                    if (toks[r] == cfg.eos_id || toks[r] == 248044) {
                        keep = r;
                        break;
                    }
                eng.commit(keep);
                steps += keep;
                mtp_offered += nd;
                mtp_accepted += keep - 1;
                for (int r = 1; r < keep && client_ok && (int)out.size() < max_tokens; ++r) {
                    eng.window_logits(r - 1, logits.data());   // the row that decides toks[r]
                    hash_row();
                    if (!emit(toks[r])) {
                        stopped = true;
                        break;
                    }
                }
                if (stopped || !client_ok || (int)out.size() >= max_tokens) break;
                eng.window_logits(keep - 1, logits.data());   // the row that decides the next token
                hash_row();
                next = ids_w[keep - 1];
            }
        }
        const double decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
        const Parsed p = parse_output(raw, ca.enable_thinking, true, tools, id);
        if (!p.tool_calls.empty()) finish = "tool_calls";
        const EngineStats es = eng.stats();
        const json usage = {{"prompt_tokens", n}, {"completion_tokens", (int)out.size()},
                            {"total_tokens", n + (int)out.size()}, {"prompt_tokens_details", {{"cached_tokens", start}}}};
        char lf[24];
        std::snprintf(lf, sizeof lf, "%016llx", (unsigned long long)lfnv);
        const json x = {{"cache", start > 0 ? "hit" : "miss"}, {"cached_tokens", start}, {"snapshot_at", b},
                        {"prompt_s", prompt_s}, {"prompt_tok_s", prompt_s > 0 ? (n - start) / prompt_s : 0.0},
                        {"decode_s", decode_s}, {"decode_tok_s", decode_s > 0 && steps > 0 ? steps / decode_s : 0.0},
                        {"logits_fnv", lf}, {"logits_rows", rows},
                        {"mtp_depth", eng.mtp_depth()}, {"mtp_offered", mtp_offered},
                        {"mtp_accepted", mtp_accepted},
                        {"mtp_acceptance", mtp_offered ? (double)mtp_accepted / (double)mtp_offered : 0.0},
                        {"win_batched", es.win_batched}, {"step_s", es.step_seconds},
                        {"mtp_s", es.mtp_seconds}, {"engine_tokens", es.tokens},
                        {"engine_vram_gb", es.engine_vram_bytes / 1e9}, {"device_used_peak_gb", es.device_used_peak / 1e9},
                        {"rss_mb", rss_kb() / 1024.0}, {"prompt_text_bytes", text.size()}};
        if (stream) {
            json d = json::object();
            if (!p.tool_calls.empty()) {
                json tcs = p.tool_calls;
                for (size_t i = 0; i < tcs.size(); ++i) tcs[i]["index"] = (int)i;
                d["tool_calls"] = tcs;
            }
            if (!d.empty()) sse(chunk(d, nullptr));
            json last = chunk(json::object(), finish);
            last["usage"] = usage;
            last["x_ntransformer"] = x;
            sse(last);
            if (client_ok) send_all(fd, "data: [DONE]\n\n");
        } else {
            json msg = {{"role", "assistant"}, {"content", p.content.empty() && !p.tool_calls.empty() ? json(nullptr) : json(p.content)}};
            if (!p.reasoning.empty()) msg["reasoning_content"] = p.reasoning;
            if (!p.tool_calls.empty()) msg["tool_calls"] = p.tool_calls;
            respond(fd, 200, {{"id", cid}, {"object", "chat.completion"}, {"created", (long)std::time(nullptr)},
                              {"model", so.model_id},
                              {"choices", json::array({{{"index", 0}, {"message", msg}, {"logprobs", nullptr}, {"finish_reason", finish}}})},
                              {"usage", usage}, {"x_ntransformer", x}});
        }
        std::fprintf(stderr,
                     "qwen4exp serve: request %llu: prompt %d tokens (cache %s, %d cached, snapshot at %d), prefill %.2f s "
                     "(%.1f tok/s), %zu generated, decode %.2f s (%.2f tok/s), finish %s, total %.2f s, logits fnv %s, "
                     "engine VRAM %.2f GB, device peak %.2f GB, RSS %.0f MB%s%s\n",
                     (unsigned long long)id, n, start > 0 ? "hit" : "miss", start, b, prompt_s,
                     prompt_s > 0 ? (n - start) / prompt_s : 0.0, out.size(), decode_s,
                     decode_s > 0 && steps > 0 ? steps / decode_s : 0.0, finish.c_str(),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), lf,
                     es.engine_vram_bytes / 1e9, es.device_used_peak / 1e9, rss_kb() / 1024.0,
                     eng.mtp_depth() > 0 ? (", MTP drafts offered " + std::to_string(mtp_offered) + ", accepted " +
                                            std::to_string(mtp_accepted) + ", acceptance " +
                                            std::to_string(mtp_offered ? (double)mtp_accepted / (double)mtp_offered : 0.0))
                                               .c_str()
                                         : "",
                     client_ok ? "" : " (client went away)");
    }

    void handle(int fd) {
        Request r;
        if (!read_request(fd, &r)) {
            ::close(fd);
            return;
        }
        try {
            if (r.method == "GET" && (r.path == "/health" || r.path == "/v1/health")) {
                respond(fd, 200, {{"status", "ok"}});
            } else if (r.method == "GET" && (r.path == "/v1/models" || r.path == "/models")) {
                respond(fd, 200, models());
            } else if (r.method == "POST" && (r.path == "/tokenize" || r.path == "/apply-template")) {
                // llama.cpp server's debug routes: the token ids of {"content"} (special tokens parsed),
                // and the prompt text a chat request renders to. No engine work.
                json rq = json::parse(r.body, nullptr, false);
                if (rq.is_discarded() || !rq.is_object()) throw std::invalid_argument("body must be a JSON object");
                if (r.path == "/tokenize") {
                    respond(fd, 200, {{"tokens", tok.encode_special(rq.value("content", std::string()))}});
                } else {
                    ChatArgs ca;
                    if (rq.contains("reasoning_effort") && rq["reasoning_effort"].is_string())
                        ca.reasoning_effort = rq["reasoning_effort"].get<std::string>();
                    json tools = rq.value("tools", json::array());
                    if (rq.contains("tool_choice") && rq["tool_choice"] == "none") tools = json::array();
                    respond(fd, 200, {{"prompt", render_chat(rq.at("messages"), tools, ca)}});
                }
            } else if (r.method == "POST" && (r.path == "/v1/chat/completions" || r.path == "/chat/completions")) {
                json rq = json::parse(r.body, nullptr, false);
                if (rq.is_discarded() || !rq.is_object() || !rq.contains("messages")) {
                    respond(fd, 400, error_json("body must be a JSON object with messages", "invalid_request_error"));
                } else {
                    std::lock_guard<std::mutex> lk(mu);
                    sse_started = false;
                    engine_used = false;
                    auto fail = [&](int code, const char* what, const char* type) {
                        if (sse_started) send_all(fd, "data: " + error_json(what, type).dump() + "\n\n");
                        else respond(fd, code, error_json(what, type));
                        if (engine_used) recover();
                    };
                    try {
                        chat(fd, rq);
                    } catch (const std::invalid_argument& e) {
                        fail(400, e.what(), "invalid_request_error");
                    } catch (const json::exception& e) {
                        fail(400, e.what(), "invalid_request_error");
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "qwen4exp serve: error: %s\n", e.what());
                        fail(500, e.what(), "server_error");
                    }
                }
            } else {
                respond(fd, 404, error_json("no route " + r.method + " " + r.path, "not_found_error"));
            }
        } catch (const std::invalid_argument& e) {
            respond(fd, 400, error_json(e.what(), "invalid_request_error"));
        } catch (const json::exception& e) {
            respond(fd, 400, error_json(e.what(), "invalid_request_error"));
        } catch (const std::exception& e) {
            std::fprintf(stderr, "qwen4exp serve: error: %s\n", e.what());
            respond(fd, 500, error_json(e.what(), "server_error"));
        }
        ::close(fd);
    }
};

} // namespace

int run_serve(Engine& eng, const Tokenizer& tok, const Config& cfg, const GenOptions& gen, const ServeOptions& so) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        std::perror("qwen4exp serve: socket");
        return 1;
    }
    const int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons((uint16_t)so.port);
    if (::inet_pton(AF_INET, so.host.c_str(), &a.sin_addr) != 1) {
        std::fprintf(stderr, "qwen4exp serve: bad --host %s (an IPv4 address)\n", so.host.c_str());
        ::close(fd);
        return 1;
    }
    if (::bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0 || ::listen(fd, 64) != 0) {
        std::perror("qwen4exp serve: bind/listen");
        ::close(fd);
        return 1;
    }
    g_listen_fd = fd;
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::signal(SIGPIPE, SIG_IGN);
    Server srv(eng, tok, cfg, gen, so);
    (void)tok.encode_special("");   // builds the special-token table before any request thread reads it
    std::fprintf(stderr, "qwen4exp serve: listening on http://%s:%d (model %s, ctx %d, prefill chunk %d, MTP depth %d)\n",
                 so.host.c_str(), so.port, so.model_id.c_str(), gen.ctx, so.chunk, eng.mtp_depth());
    while (!g_stop) {
        const int c = ::accept(fd, nullptr, nullptr);
        if (c < 0) {
            if (g_stop) break;
            continue;
        }
        std::thread([&srv, c] { srv.handle(c); }).detach();
    }
    {
        std::lock_guard<std::mutex> lk(srv.mu);   // let a running request finish
    }
    std::fprintf(stderr, "qwen4exp serve: stopped\n");
    if (g_listen_fd.exchange(-1) >= 0) ::close(fd);
    return 0;
}

} // namespace nt::q4x
