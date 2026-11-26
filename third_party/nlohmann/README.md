nlohmann/json v3.12.0 (MIT, https://github.com/nlohmann/json), single header, used only by the qwen4exp
HTTP server (src/model/qwen4exp/q4x_serve.cpp).

Copied byte for byte from llama.cpp e6d624b9a `vendor/nlohmann/json.hpp`, which carries llama.cpp's
deep-nesting backport (json-deep-nesting.patch there: nlohmann/json #5387 / #5389 / #5721 / #5285).

sha256 08f19bbcc66ff3082f5caf58867b1232987dba98d82e2b29d870722fce42776b  json.hpp

Check: `sha256sum third_party/nlohmann/json.hpp`.
