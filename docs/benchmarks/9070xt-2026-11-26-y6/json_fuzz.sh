#!/bin/bash
# Fuzz json_str (copied verbatim from q4x_run_cli.cpp by line range) against Python's strict JSON/UTF-8 reader.
# Failure modes: invalid byte emitted raw (strict decode fails); valid multi-byte sequence altered; truncated
# sequence at the end emitted raw; overlong / surrogate / > U+10FFFF passed through; quote, backslash or a
# control byte unescaped.
set -eu
W=${TMPDIR:-/tmp}/y6-json-fuzz; mkdir -p $W
SRC=${1:-$(cd "$(dirname "$0")/../../.." && pwd)/src/model/qwen4exp/q4x_run_cli.cpp}
python3 -I - "$SRC" "$W/json_fuzz.cpp" <<'EOF'
import sys, re
src = open(sys.argv[1]).read()
a = src.index('// Length of the well-formed UTF-8') if '// Length of the well-formed UTF-8' in src else src.index('std::string json_str(')
b = src.index('double median(')
body = src[a:b]
open(sys.argv[2], 'w').write('#include <string>\n#include <cstdio>\n#include <iostream>\n#include <iterator>\n' + body + '''
int main() { std::string s((std::istreambuf_iterator<char>(std::cin)), {}); std::cout << json_str(s); }
''')
EOF
g++-14 -O1 -std=c++20 -Wall -Wextra -o $W/json_fuzz $W/json_fuzz.cpp
python3 -I - "$W/json_fuzz" <<'EOF'
import sys, json, random, subprocess
exe = sys.argv[1]
def run(b):
    out = subprocess.run([exe], input=b, capture_output=True, check=True).stdout
    return json.loads(out.decode('utf-8'))   # strict: raises on invalid UTF-8
rng = random.Random(7)
fixed = [b'', b'abc', b'"\\\x01\n\x1f', 'h\u00e9llo \u20ac \U0001F600 \u4e2d'.encode(), b'\xf0\x9f\x98',
         b'today? \xf0\x9f\x98', b'\xc0\x80', b'\xed\xa0\x80', b'\xf4\x90\x80\x80', b'\xf5\x80\x80\x80', b'\x80',
         b'\xe0\x80\xaf', b'\xef\xbf\xbf', b'\xf4\x8f\xbf\xbf', b'\xed\x9f\xbf', b'\xc2']
fails = 0
cases = fixed + [bytes(rng.randrange(256) for _ in range(rng.randrange(1, 24))) for _ in range(4000)] + \
        [''.join(chr(rng.choice([rng.randrange(0x20, 0x7f), rng.randrange(0xa0, 0xd7ff), rng.randrange(0xe000, 0x10ffff)]))
                 for _ in range(rng.randrange(1, 12))).encode() for _ in range(2000)]
for b in cases:
    try:
        got = run(b)
    except Exception as e:
        fails += 1; print('STRICT LOAD FAIL', b, e); continue
    try:
        want = b.decode('utf-8')          # valid input must round-trip exactly
        if got != want: fails += 1; print('VALID ALTERED', b, repr(got))
    except UnicodeDecodeError:
        if '\ufffd' not in got: fails += 1; print('INVALID WITHOUT U+FFFD', b, repr(got))
        # every valid char of the input survives: re-encoding got without U+FFFD is a subsequence of b
        kept = got.replace('\ufffd', '').encode()
        it = iter(b)
        if not all(ch in it for ch in kept): fails += 1; print('NOT A SUBSEQUENCE', b, repr(got))
print(f'{len(cases)} cases, {fails} failures')
sys.exit(1 if fails else 0)
EOF
