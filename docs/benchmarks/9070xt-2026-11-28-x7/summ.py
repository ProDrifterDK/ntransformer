#!/usr/bin/env python3
"""Lane x7: one line per prof.sh session: last P512 chunk (s, GB, router sync, SSD wait), drive GB/s while busy,
mean service per request class, decode tok/s and file MB/token per prompt of the measured pass, VRAM tier slots.
usage: summ.py <dumps/x7 dir> <name> [<name> ...]
"""
import json
import os
import re
import subprocess
import sys

d = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
for n in sys.argv[2:]:
    b = os.path.join(d, n)
    if not os.path.exists(b + '.err'):
        continue
    err = open(b + '.err', errors='replace').read()
    ch = re.findall(r'prefill chunk 512 tokens at 0: ([\d.]+) s .*?router sync ([\d.]+) s, SSD wait ([\d.]+) s.*?read ([\d.]+) GB',
                    err)
    slots = re.search(r'VRAM (\d+) slots', err)
    line = f'{n:10s}'
    if ch:
        s, rs, sw, gb = ch[-1]
        line += f' P512 {s} s ({512/float(s):.1f} tok/s) read {gb} GB rs {rs} sw {sw}'
    line += f" slots {slots.group(1) if slots else '?'}"
    try:
        g = subprocess.run([sys.executable, os.path.join(here, 'gaps.py'), b], capture_output=True, text=True).stdout
        idle = re.search(r'\{0: ([\d.]+)', g)
        sv = re.findall(r'(single|merged): n (\d+) mean (\d+) KiB, mean service ([\d.]+) ms', g)
        line += f" idle {idle.group(1) if idle else '?'} ms " + ' '.join(f'{k}:{kb}K/{ms}ms' for k, _, kb, ms in sv)
    except Exception as e:  # noqa
        line += f' gaps? {e}'
    try:
        j = json.load(open(b + '.json', 'rb'))
        parts = []
        for r in j.get('runs', []):
            if r.get('warmup'):
                continue
            parts.append(f"{r['prompt']}:{r['decode_tok_s']:.2f}/{r['file_mb_per_token']:.1f}MB")
        if parts:
            line += ' | ' + ' '.join(parts)
    except Exception:
        pass
    print(line)
