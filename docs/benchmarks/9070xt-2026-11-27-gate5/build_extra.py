#!/usr/bin/env python3
"""g7 (gate 5): extra.json for qwen4exp_bench.py --gate (merged into gate.json), from the raw artifacts only.

usage: build_extra.py <gate5 dir>
Reads dumps/g7/{corr.out, ctest.out, sessions.jsonl, ntransformer-g7}, <gate5>/{equal-ram.json, gate2.json}, every
PC801 probe file (dumps/drive-*.out, dumps/g6/drive.out) and the model files' stat; writes <gate5>/extra.json.
Nothing is typed in by hand except labels; a missing artifact becomes "not run".
"""
import glob
import hashlib
import json
import os
import re
import sys

E = '/home/prodrifterdk/.hermes/workspaces/qwen38-engine'
G = E + '/dumps/g7'
M = '/home/prodrifterdk/.hermes/models'
FILES = sorted(glob.glob(M + '/qwen3.8-flash-next-ista/IQ2_XS/*.gguf') +
               glob.glob(M + '/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/*.gguf'))
PROBE_RE = re.compile(r'k (\d+) threads (\d+) req (\d+) KiB: ([0-9.]+) GB/s')


def rd(p):
    return open(p, errors='replace').read() if os.path.exists(p) else None


def lj(p):
    return json.load(open(p, errors='replace')) if os.path.exists(p) else None


def probe(path):
    """x6's drive.sh output: {'k<k> t<threads> <KiB> KiB': GB/s}, plus the first line (time, load)."""
    t = rd(path)
    if t is None:
        return None
    rows = {f'k{k} t{th} {kib} KiB': float(g) for k, th, kib, g in PROBE_RE.findall(t)}
    first = t.splitlines()[0] if t.strip() else ''
    r520 = [v for kk, v in rows.items() if kk.startswith('k1 ')]
    return {'file': path, 'first_line': first, 'done': 'PROBE_DONE' in t or 'REWRITE_TEST_DONE' in t or len(rows) == 11,
            'rows': rows, 'k1_520KiB_min_max': [min(r520), max(r520)] if r520 else None,
            'k4_t16_2068KiB': rows.get('k4 t16 2068 KiB')}


def main():
    od = sys.argv[1]
    ex: dict = {'lane': 'g7 (Phase 3B wave 3 gate 5: gate 4 missed rows on rewritten model files)',
          'date': '2026-11-27/28', 'tree': 'feature/qwen4exp d46fb77',
          'box': 'Box A2: Ryzen 9 9950X, RX 9070 XT PCIe 5.0 x16, 2x16 GB DDR5-4800, models on SK hynix PC801 (nvme2n1)'}
    b = G + '/ntransformer-g7'
    ex['binary_sha256'] = hashlib.sha256(open(b, 'rb').read()).hexdigest() if os.path.exists(b) else None
    ex['model_files'] = {os.path.basename(f): {'size': os.stat(f).st_size, 'ctime': int(os.stat(f).st_ctime),
                                               'inode': os.stat(f).st_ino} for f in FILES}
    corr = rd(G + '/corr.out') or ''
    ex['exact_logits'] = {'checks': re.findall(r'^CHECK (.*)$', corr, re.M),
                          'all_pass': 'CHECK A1' in corr and 'FAIL' not in corr}
    m = re.search(r'(\d+)% tests passed, (\d+) tests failed out of (\d+)', rd(G + '/ctest.out') or '')
    ex['ctest'] = f'test_q4x|test_moe|test_quant on HIP: {m.group(0)}' if m else 'not run'
    probes = {'gate4_g6_0540': probe(E + '/dumps/g6/drive.out')}
    for p in sorted(glob.glob(E + '/dumps/drive-*.out')):
        probes[os.path.basename(p)[6:-4]] = probe(p)
    ex['drive_probes'] = probes
    ex['equal_ram'] = lj(od + '/equal-ram.json') or 'not run'
    ex['gate2'] = lj(od + '/gate2.json') or 'not run'
    sess = [json.loads(l) for l in open(G + '/sessions.jsonl')] if os.path.exists(G + '/sessions.jsonl') else []
    if sess:
        ex['timed_window'] = {'first_session_start': min(s['pre']['t'] for s in sess),
                              'last_session_end': max(s['post']['t'] for s in sess), 'sessions': len(sess),
                              'rc_nonzero': [s['name'] for s in sess if s['rc'] != 0],
                              'bonsai_not_inactive': [s['name'] for s in sess if s.get('bonsai') != 'inactive/inactive'],
                              'pre_vram_used_gb': [round(min(s['pre']['vram_used'] for s in sess) / 1e9, 3),
                                                   round(max(s['pre']['vram_used'] for s in sess) / 1e9, 3)],
                              'pre_mem_available_gib': [round(min(s['pre']['mem_available_kb'] for s in sess) / 2 ** 20, 2),
                                                        round(max(s['pre']['mem_available_kb'] for s in sess) / 2 ** 20, 2)],
                              'nvme2_temp_c_max': max((s['post'].get('nvme2_temp_mc') or 0) / 1e3 for s in sess),
                              'cycles': sorted({s['cycle'] for s in sess})}
    json.dump(ex, open(od + '/extra.json', 'w'), indent=1)
    print('extra.json written:', {k: (v if isinstance(v, (bool, str)) else type(v).__name__) for k, v in ex.items()})


if __name__ == '__main__':
    main()
