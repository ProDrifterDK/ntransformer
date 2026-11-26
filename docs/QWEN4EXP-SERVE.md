# qwen4exp OpenAI-compatible server

`ntransformer --serve` serves a qwen4exp GGUF to OpenAI clients (the Hermes profile `local-qwen38`).

```bash
ntransformer -m <first shard>.gguf --serve --host 127.0.0.1 --port 18310 \
    --alias qwen3.8-flash-next-abliterated-q4kxl -c 65536
```

On this box it runs on demand: `qwen38.socket` listens on 18310 and starts `qwen38.service`
(`systemd-socket-proxyd --exit-idle-time=120s` to 18311), which requires `qwen38-ntransformer.service`
(the server on 18311, `StopWhenUnneeded=yes`, `ExecStartPost` waits for `/health`, refused while the
clean-box flag exists). 120 s after the last connection the proxy exits and the server stops, which frees
its VRAM and RAM; the next connection starts both again. The server unit pins 3 GiB of RAM
(`Q4X_RAM_GB=3`), caps the unit at 6G with no swap and keeps the device at or below 14.34 GB
(`Q4X_DEVICE_MAX_GB`). SIGINT/SIGTERM let the running request finish, then write the learned expert profile.

The unit runs `~/.local/lib/ntransformer/ntransformer`, never a build tree. Install a build there only
after verifying it (tests, the exact-mode logits shas, the serve E2E):

```bash
scripts/deploy.sh build-hip/ntransformer <sha256 of the verified binary>
```

It refuses other bytes and a worktree with uncommitted changes, renames the copy into place (a running
server keeps its old inode until it stops), keeps the previous binary as `ntransformer.prev` and records
`ntransformer.sha256` and a line in `deploy.log` (time, sha256, commit, branch, source).

A request that fails inside the engine (an exception mid-step) gets its error (HTTP 500, or an SSE error
event once the stream started), then `Engine::recover()` returns the engine to a fresh context: it ends an
open graph capture, waits for the device, closes the expert store's open batch
(`ExpertStore::cancel_batch`), resets the router-mailbox counts to the device's and calls `reset()`, which
drops the prefix snapshot. Without the count reset the next decode reads the previous launch's ids from
the mailbox and silently routes wrong. If the device itself failed, the process exits (70). The test hook
`Q4X_FAULT_FILE=<file>` throws once where the file says (`prefill`, `step`, `router`).

## Routes

| route | |
|---|---|
| `GET /health`, `GET /v1/models` | answered while a generation runs |
| `POST /v1/chat/completions` | `stream` true (SSE, `data: [DONE]`) or false; `max_tokens` / `max_completion_tokens`, `temperature` (<= 0: greedy), `top_p`, `top_k`, `seed` (default 42), `stop`, `tools`, `tool_choice` (`none` hides the tools), `reasoning_effort` (`xhigh`, `high`, `medium`, `low`, `minimal` = low, `none` = no thinking), `chat_template_kwargs.enable_thinking`, `cache_prompt` (false: cold) |
| `POST /tokenize`, `POST /apply-template` | llama.cpp's debug routes: the ids of `{"content"}`, the prompt a chat body renders to |

One request runs at a time; the others wait. Replies carry `usage.prompt_tokens_details.cached_tokens` and
`x_ntransformer` (cache hit or miss, prompt and decode timings, `logits_fnv`: FNV-1a over every logits row
the request sampled from, device and RSS figures). SSE sends `: prefill i/n` comments while the prompt
runs.

## Prompt and output

The GGUF's `tokenizer.chat_template` (Unsloth's Qwen3.8 template) is ported to C++ (`render_chat`). The
5 cases in the srv lane's E2E render byte-identical to jinja2 with transformers' `tojson`. The tokenizer
runs the `qwen35` pre-tokenizer expression with special-token parsing; 19 texts (rendered prompts, code,
6 scripts, emoji, marks) give llama.cpp's ids exactly (`llama-tokenize --no-escape`). Output text up to
`</think>` is `reasoning_content`; `<tool_call><function=..><parameter=..>` blocks become OpenAI
`tool_calls` (arguments as a JSON string, each value typed by the tool's schema).

## Prefix cache

Hermes resends the conversation every turn. The server prefills the prompt in chunks that start at
multiples of the prefill chunk (512), snapshots the context at the last multiple below the prompt length
(`Engine::save_prefix`: GDN conv/state, QSA rings, PLE conv, n-gram hasher; the KV cells stay in place),
and restores it for a later prompt that starts with the same tokens. A cached request runs the same
chunks on the same tokens as the same request cold, so its tokens and logits are the same bytes
(`x_ntransformer.logits_fnv` of a `cache_prompt: false` run shows it). The snapshot is taken inside the
prompt, so a re-rendered assistant turn (reasoning dropped or changed by the client) does not break it.
