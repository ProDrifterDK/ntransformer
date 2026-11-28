#!/usr/bin/env python3
"""g8 (gate 6): extra.json for qwen4exp_bench.py --gate (merged into gate.json), from the raw artifacts only.
g6's build_extra.py (correctness, KL, MTP exactness, det, serve, lanes, secondary) plus g7's (binary sha, model file
stat, every PC801 probe, timed window), with wave 7's lane checks (x7 / y7 acc.sh on the merged binary).

usage: build_extra.py <gate6 dir>
Reads dumps/g8/{accept.out, acc-x7.out, acc-y7.out, acc-x7/ctest.out, ctest.out, kl/SHA256.txt, mtpdiv.out,
det-determinism.json, serve-v1/, sessions.jsonl, sessions-post.jsonl, ntransformer-g8}, dumps/{x7,y7}/ab/sessions.jsonl,
<gate6>/{kl-q8.json, kl-iq2.json, equal-ram.json, lab.json, lanes-acceptance.json, gate2.json} and every
dumps/drive-*.out; writes <gate6>/extra.json. Nothing is typed in by hand except labels; a missing artifact becomes
"not run".
"""
import glob
import hashlib
import json
import os
import re
import sys

E = '/home/prodrifterdk/.hermes/workspaces/qwen38-engine'
G = E + '/dumps/g8'
RUNS = '/home/prodrifterdk/.hermes/workspaces/strata-data/runs'
M = '/home/prodrifterdk/.hermes/models'
FILES = sorted(glob.glob(M + '/qwen3.8-flash-next-ista/IQ2_XS/*.gguf') +
               glob.glob(M + '/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/*.gguf'))
PROBE_RE = re.compile(r'k (\d+) threads (\d+) req (\d+) KiB: ([0-9.]+) GB/s')
CT_RE = re.compile(r'(\d+)% tests passed, (\d+) tests failed out of (\d+)')


def rd(p):
    return open(p, errors='replace').read() if os.path.exists(p) else None


def lj(p):
    return json.load(open(p, errors='replace')) if os.path.exists(p) else None


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def probe(path):
    """x6's drive.sh output: {'k<k> t<threads> <KiB> KiB': GB/s}, plus the first line (time, load)."""
    t = rd(path)
    if t is None:
        return None
    rows = {f'k{k} t{th} {kib} KiB': float(g) for k, th, kib, g in PROBE_RE.findall(t)}
    first = t.splitlines()[0] if t.strip() else ''
    r520 = [v for kk, v in rows.items() if kk.startswith('k1 ')]
    return {'file': path, 'first_line': first, 'done': 'PROBE_DONE' in t or len(rows) == 11,
            'rows': rows, 'k1_520KiB_min_max': [min(r520), max(r520)] if r520 else None,
            'k4_t16_2068KiB': rows.get('k4 t16 2068 KiB')}


def kl(path):
    d = lj(path)
    if not d:
        return None
    return {lab: {'kl_test_ref': round(s['kl_test_ref_mean'], 6), 'kl_ref_test': round(s['kl_ref_test_mean'], 6),
                  'top1': round(s['top1_agree'], 4)} for lab, s in d['summary'].items()}, \
        {lab: g['pass'] for lab, g in d['gate'].items()}


def shas(p):
    return {l.split()[1]: l.split()[0] for l in (rd(p) or '').splitlines() if len(l.split()) == 2}


def ours_runs(p):
    d = lj(p)
    if not d:
        return None
    out = {'slots': d.get('vram_tier_slots'), 'pinned_gib': d.get('pinned_gib'), 'approximate': d.get('approximate')}
    for r in d['runs']:
        if not r['warmup']:
            out[r['prompt']] = {'decode_tok_s': round(r['decode_tok_s'], 2), 'prompt_s': round(r['prompt_s'], 3),
                                'mtp_acceptance': r.get('mtp_acceptance')}
    return out


def strata_runs(name):
    p = f'{RUNS}/g8-{name}.jsonl'
    if not os.path.exists(p):
        return None
    out = {}
    for line in open(p):
        r = json.loads(line)
        if r.get('kind') == 'req' and r.get('phase') == 'measure' and r.get('done'):
            d = r['done']
            out[r['prompt']] = {'decode_tok_s': round(d['generated'] / d['decode_ms'] * 1e3, 2),
                                'prompt_tok_s': round(d['prompt'] / d['prompt_ms'] * 1e3, 1)}
    return out


def window(sess):
    if not sess:
        return 'not run'
    return {'first_session_start': min(s['pre']['t'] for s in sess),
            'last_session_end': max(s['post']['t'] for s in sess), 'sessions': len(sess),
            'rc_nonzero': [s['name'] for s in sess if s['rc'] != 0],
            'bonsai_not_inactive': [s['name'] for s in sess if s.get('bonsai', 'inactive/inactive') != 'inactive/inactive'
                                    or s.get('bonsai_after', '000') != '000'],
            'duplicate_names': sorted({s['name'] for s in sess if [x['name'] for x in sess].count(s['name']) > 1}),
            'pre_vram_used_gb': [round(min(s['pre']['vram_used'] for s in sess) / 1e9, 3),
                                 round(max(s['pre']['vram_used'] for s in sess) / 1e9, 3)],
            'pre_mem_available_gib': [round(min(s['pre']['mem_available_kb'] for s in sess) / 2 ** 20, 2),
                                      round(max(s['pre']['mem_available_kb'] for s in sess) / 2 ** 20, 2)],
            'nvme2_temp_c_max': max((s['post'].get('nvme2_temp_mc') or 0) / 1e3 for s in sess),
            'cycles': sorted({s['cycle'] for s in sess})}


def main():
    od = sys.argv[1]
    ex: dict = {'lane': 'g8 (Phase 3B wave 3: section-10 gates after wave 7, gate 6)',
                'tree': 'feature/qwen4exp 87ac469 (dd36ac8 + merge x7 55d5f7c + merge y7 87ac469)',
                'box': 'Box A2: Ryzen 9 9950X, RX 9070 XT PCIe 5.0 x16, 2x16 GB DDR5-4800, models on SK hynix PC801 (nvme2n1)'}
    b = G + '/ntransformer-g8'
    ex['binary_sha256'] = hashlib.sha256(open(b, 'rb').read()).hexdigest() if os.path.exists(b) else None
    ex['model_files'] = {os.path.basename(f): {'size': os.stat(f).st_size, 'ctime': int(os.stat(f).st_ctime),
                                               'mtime': int(os.stat(f).st_mtime), 'inode': os.stat(f).st_ino}
                         for f in FILES}
    acc = rd(G + '/accept.out') or ''
    ex['accept'] = {'checks': re.findall(r'^CHECK (.*)$', acc, re.M),
                    'all_pass': bool(acc) and 'FAIL' not in acc and 'CHECK' in acc}
    lanes = {}
    for lane in ('x7', 'y7'):
        t = rd(G + f'/acc-{lane}.out') or ''
        lanes[lane] = {'checks': re.findall(r'^CHECK (.*)$', t, re.M),
                       'all_pass': bool(t) and 'FAIL' not in t and 'CHECK' in t}
    m = CT_RE.search(rd(G + '/acc-x7/ctest.out') or '')
    lanes['x7']['ctest'] = m.group(0) if m else 'not run'
    ex['lanes_correctness_on_merged_binary'] = lanes
    m = CT_RE.search(rd(G + '/ctest.out') or '')
    ex['ctest'] = f'test_q4x|test_moe|test_quant on HIP: {m.group(0)}' if m else 'not run'
    sv = rd(G + '/serve-v1/fnvcmp.out')
    ex['serve_e2e'] = {'driver': rd(G + '/serve-v1/driver.log'), 'fnvcmp_vs_s6_run_v1': sv}
    q8, iq = kl(od + '/kl-q8.json'), kl(od + '/kl-iq2.json')
    a, g6 = shas(G + '/kl/SHA256.txt'), shas(E + '/dumps/g6/kl/SHA256.txt')
    ex['quality_gate'] = {'set': 'Q5 KL set (prose, code, chat, spanish; 1989 positions)',
                          'reference': 'llama.cpp CPU -ub 512 (Q5 dumps)',
                          'kl': {'q8': q8[0] if q8 else None, 'iq2': iq[0] if iq else None},
                          'gate1_pass': {'q8_0': q8[1].get('gate') if q8 else None, 'iq2xs': iq[1].get('gate') if iq else None},
                          'q8_0_parity_mode_pass': q8[1].get('par') if q8 else None,
                          'logits_byte_identical_to_g6': {'same': sorted(k for k in a if g6.get(k) == a[k]),
                                                          'different': sorted(k for k in a if k in g6 and g6[k] != a[k]),
                                                          'n': len(a)} if a else 'not run'}
    md = rd(G + '/mtpdiv.out') or ''
    ex['mtp_exactness'] = {
        'parity_gpu': [c for c in ex['accept']['checks'] if c.startswith('A12')],
        'default_mode_single_requests': re.findall(r'^(margin .*)$', md, re.M),
        'default_mode_runs': re.findall(r'^(div-\S+ rc=\d+ sha \w+.*)$', md, re.M)}
    det = lj(G + '/det-determinism.json')
    if det:
        ex['determinism_hog'] = {g: {k: v.get(k) for k in ('ok', 'sessions', 'distinct_ids_logits_per_prompt',
                                                           'max_distinct_within_one_session', 'tiers_distinct', 'hog_mb',
                                                           'problems', 'decode_tok_s_median')}
                                 for g, v in det['groups'].items()}
    probes = {'gate4_g6_0540': probe(E + '/dumps/g6/drive.out')}
    for p in sorted(glob.glob(E + '/dumps/drive-*.out')):
        probes[os.path.basename(p)[6:-4]] = probe(p)
    ex['drive_probes'] = probes
    ex['equal_ram'] = lj(od + '/equal-ram.json') or 'not run'
    ex['lanes_ab'] = lj(od + '/lab.json') or 'not run'
    ex['lanes_acceptance'] = lj(od + '/lanes-acceptance.json') or 'not run'
    ex['gate2'] = lj(od + '/gate2.json') or 'not run'
    sess = jl(G + '/sessions.jsonl')
    ex['timed_window'] = {'gate': window(sess), 'lab_x7': window(jl(E + '/dumps/x7/ab/sessions.jsonl')),
                          'lab_y7': window(jl(E + '/dumps/y7/ab/sessions.jsonl')),
                          'post': window(jl(G + '/sessions-post.jsonl'))}
    sec = {}
    for s in jl(G + '/sessions-post.jsonl'):
        n = s['name']
        sec[n] = {'rc': s['rc'], 'ours_ram_gb': s.get('ours_ram_gb'), 'strata_copy_gib': s.get('strata_copy_gib'),
                  'box_pre_vram_gb': round(s['pre']['vram_used'] / 1e9, 3),
                  'result': strata_runs(n) if s['arm'].endswith('strata') else ours_runs(f'{G}/{n}.json')}
    ex['secondary'] = sec or 'not run'
    json.dump(ex, open(od + '/extra.json', 'w'), indent=1)
    print('extra.json written:', {k: (v if isinstance(v, (bool, str)) else type(v).__name__) for k, v in ex.items()})


if __name__ == '__main__':
    main()
