#!/usr/bin/env python3
"""g8 (gate 6): row-by-row comparison of the section-10 gate.json files of gate 4 (g6), gate 5 (g7) and gate 6 (g8),
with each gate's drive state. g6's compare.py rows (every section-10 row; the planner row reads op) plus g7's Gate 2
per row group and drive table. Gate 5 re-measured only gate 4's missed rows: its other cells print "-".

usage: compare.py g6=<gate.json> g7=<gate.json> g8=<gate.json> [--json out.json]
Columns: per run ours and Strata medians [min-max] n, the ratio ours / Strata and its Gate 1 verdict, then the ratio's
change from gate 5 to gate 6 and from gate 4 to gate 6. A missing row prints "-" / "not run", never as a pass.
Drive state per gate:
  probe     x6's drive.sh (random O_DIRECT reads of IQ2_XS shard 1), k1 520 KiB rows (8-128 threads) and k4 t16
            2068 KiB: gate 4 dumps/g6/drive.out (05:39, end of its window); gate 5 gate5-start / gate5-end; gate 6
            gate6-start, the lanes' x7-ab-start / x7-ab-end / y7-start / y7-end (the last one is right before the
            gate cycles) and gate6-end
  in-run    ours' SSD rate while waiting (file MB / wait ms, the flag's input) and Strata's OS read rate over the
            request wall time, medians per arm and prompt; flagged cycles
"""
import json
import math
import re
import sys

E = '/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps'
ROWS = [  # (label, ours arm, strata arm, prompts, metric, gate1 test on the ratio)
    ('Decode IQ2_XS no MTP vs (b)', 'ob', 'sb', ['S1', 'S2', 'P512'], 'decode_tok_s', '>=1.0'),
    ('Decode IQ2_XS MTP planner choice vs (a)', 'op', 'sa', ['S1', 'S2', 'P512'], 'decode_tok_s', '>=1.0'),
    ('Decode IQ2_XS MTP depth 3 vs (a)', 'oa', 'sa', ['S1', 'S2', 'P512'], 'decode_tok_s', '>=1.0'),
    ('Decode Q8_0 vs (c), equal RAM', 'oc', 'sc', ['P1chat76', 'S1', 'S2', 'P512'], 'decode_tok_s', '>=1.2'),
    ('Prefill IQ2_XS P512 tok/s vs (b)', 'ob', 'sb', ['P512'], 'prompt_tok_s', '>=1.0'),
    ('Prefill IQ2_XS P512 tok/s vs (a)', 'oa', 'sa', ['P512'], 'prompt_tok_s', '>=1.0'),
    ('Prefill Q8_0 P1 s (time ratio)', 'oc', 'sc', ['P1chat76'], 'prompt_s', '<=1.0'),
    ('Decode IQ2_XS Q4X_HC_Q8=1 (approximate, labelled) vs (b)', 'oh', 'sb', ['S1', 'S2', 'P512'], 'decode_tok_s', 'none'),
]
PROBES = {'g6': 'file', 'g7': ('gate5-',), 'g8': ('gate6-start', 'x7-ab-', 'y7-start', 'y7-end', 'gate6-end')}
PROBE_RE = re.compile(r'k (\d+) threads (\d+) req (\d+) KiB: ([0-9.]+) GB/s')
ARGS = [a for a in sys.argv[1:] if '=' in a and not a.startswith('--')]
RUNS = tuple(a.split('=', 1)[0] for a in ARGS)


def st(arms, arm, p, k):
    return arms.get(arm, {}).get('prompts', {}).get(p, {}).get(k)


def cell(s):
    return f"{s['median']:.2f} [{s['min']:.2f}-{s['max']:.2f}] n{s['n']}" if s else '-'


def ratio(arms, o, s, p, k):   # ours / Strata (for prompt_s a time ratio: lower is better)
    a, b = st(arms, o, p, k), st(arms, s, p, k)
    return round(a['median'] / b['median'], 3) if a and b else None


def verdict(r, test):
    if r is None:
        return 'not run'
    if test == 'none':
        return 'not gated'
    return 'pass' if (r >= float(test[2:]) if test.startswith('>=') else r <= float(test[2:])) else 'MISS'


def geo(v):
    v = [x for x in v if x]
    return round(math.exp(sum(math.log(x) for x in v) / len(v)), 3) if len(v) == 3 else None


def delta(a, b):
    return f'{b - a:+.3f}' if a is not None and b is not None else None


def probe_text(run, g):
    pr = PROBES.get(run)
    if pr == 'file':
        t = open(E + '/g6/drive.out').read()
        rows = PROBE_RE.findall(t)
        k1 = ' / '.join(x for k, th, kib, x in rows if k == '1')
        k4 = [x for k, th, kib, x in rows if k == '4']
        return f'gate 4 05:39 (dumps/g6/drive.out): k1 520 KiB {k1} GB/s; k4 t16 2068 KiB {k4[0] if k4 else "-"} GB/s'
    dp = g.get('drive_probes', {})
    return ' || '.join(f"{n}: k1 520 KiB " + ' / '.join(f'{x:.2f}' for kk, x in v['rows'].items() if kk.startswith('k1 ')) +
                       f" GB/s; k4 t16 2068 KiB {v.get('k4_t16_2068KiB')} GB/s"
                       for n, v in sorted(dp.items(), key=lambda kv: kv[1]['first_line'] if kv[1] else '')
                       if v and n.startswith(pr)) or 'none'


def main():
    gs = [json.load(open(a.split('=', 1)[1])) for a in ARGS]
    out = {'rows': [], 'gate2': {}, 'determinism': {}, 'kl': {}, 'drive': {}}
    hdr = ['gate', 'prompt'] + [f'{r} ours' for r in RUNS] + [f'{r} Strata' for r in RUNS] + \
          [f'{r} ratio' for r in RUNS] + [f'{r} Gate 1' for r in RUNS] + \
          [f'ratio {RUNS[i]} -> {RUNS[-1]}' for i in range(len(RUNS) - 2, -1, -1)]
    print('| ' + ' | '.join(hdr) + ' |')
    print('|' + '---|' * len(hdr))
    ratios = {}
    for lab, o, s, ps, k, test in ROWS:
        for p in ps:
            row: dict = {'gate': lab, 'prompt': p}
            rs = [ratio(g.get('arms', {}), o, s, p, k) for g in gs]
            ratios[(lab, p)] = rs
            for r, g in zip(RUNS, gs):
                row[f'{r}_ours'] = cell(st(g.get('arms', {}), o, p, k))
            for r, g in zip(RUNS, gs):
                row[f'{r}_strata'] = cell(st(g.get('arms', {}), s, p, k))
            for r, x in zip(RUNS, rs):
                row[f'{r}_ratio'] = x
            for r, x in zip(RUNS, rs):
                row[f'{r}_gate1'] = verdict(x, test)
            for i in range(len(RUNS) - 2, -1, -1):
                row[f'delta_{RUNS[i]}_{RUNS[-1]}'] = delta(rs[i], rs[-1])
            out['rows'].append(row)
            print('| ' + ' | '.join(str(v) if v is not None else '-' for v in row.values()) + ' |')
    print('\n| Gate 2 | ' + ' | '.join(RUNS) + ' |')
    print('|---|' + '---|' * len(RUNS))
    n = len(RUNS)
    g2 = {f'{lab} geomean >= 1.3': [geo([ratios[(lab, p)][i] for p in ('S1', 'S2', 'P512')]) for i in range(n)]
          for lab in ('Decode IQ2_XS no MTP vs (b)', 'Decode IQ2_XS MTP planner choice vs (a)',
                      'Decode IQ2_XS MTP depth 3 vs (a)')}
    q8 = [[ratios[('Decode Q8_0 vs (c), equal RAM', p)][i] for p in ('P1chat76', 'S1', 'S2', 'P512')] for i in range(n)]
    g2['Q8_0 decode minimum >= 1.5'] = [min(v) if all(x is not None for x in v) else None for v in q8]
    g2['P512 prefill vs (b) >= 1.3'] = ratios[('Prefill IQ2_XS P512 tok/s vs (b)', 'P512')]
    g2['P512 prefill vs (a) >= 1.3'] = ratios[('Prefill IQ2_XS P512 tok/s vs (a)', 'P512')]
    g2['Q8_0 P1 prefill time <= 0.8'] = ratios[('Prefill Q8_0 P1 s (time ratio)', 'P1chat76')]
    for lab, vs in g2.items():
        thr = float(lab.split('= ')[1])
        ok = (lambda v: v <= thr) if '<=' in lab else (lambda v: v >= thr)
        out['gate2'][lab] = dict(zip(RUNS, vs))
        print(f'| {lab} | ' + ' | '.join(f"{v} {'pass' if ok(v) else 'MISS'}" if v else '-' for v in vs) + ' |')
    print('\n| determinism arm | prompt | ' + ' | '.join(f'{r} distinct ids / logits (n)' for r in RUNS) + ' |')
    print('|---|---|' + '---|' * len(RUNS))
    ds = [g.get('gates', {}).get('determinism', {}).get('arms', {}) for g in gs]
    for arm in sorted(set().union(*ds)):
        for p in sorted(set().union(*[d.get(arm, {}) for d in ds])):
            vs = [d.get(arm, {}).get(p) for d in ds]
            f = lambda v: f"{v['distinct_outputs']} / {v['distinct_logits']} (n{v['n']})" if v else '-'
            out['determinism'][f'{arm} {p}'] = dict(zip(RUNS, vs))
            print(f'| {arm} | {p} | ' + ' | '.join(f(v) for v in vs) + ' |')
    print('\ndeterminism Gate 1: ' + ', '.join(f"{r} {g.get('gates', {}).get('determinism', {}).get('gate1_pass')}"
                                              for r, g in zip(RUNS, gs)))
    ks = [g.get('quality_gate', {}).get('kl', {}) for g in gs]
    for m in ('iq2', 'q8'):
        for mode in ('vulkan', 'gate', 'par'):
            vs = [(k.get(m) or {}).get(mode) for k in ks]
            if any(vs):
                out['kl'][f'{m} {mode}'] = dict(zip(RUNS, vs))
                print(f'KL {m} {mode}: ' + '  '.join(f'{r} {v}' for r, v in zip(RUNS, vs)))
    print('\n| drive | ' + ' | '.join(RUNS) + ' |')
    print('|---|' + '---|' * len(RUNS))
    lines = {}
    for r, g in zip(RUNS, gs):
        d: dict = {'probe': probe_text(r, g)}
        arms = g.get('arms', {})
        for arm, ps, key in (('ob', ['S1', 'S2', 'P512'], 'ssd_gbps_waiting'), ('oa', ['S1', 'S2', 'P512'], 'ssd_gbps_waiting'),
                             ('oc', ['S1', 'S2', 'P512'], 'ssd_gbps_waiting'),
                             ('sb', ['S1', 'S2', 'P512'], 'os_read_gbps_wall'), ('sa', ['P512'], 'os_read_gbps_wall'),
                             ('sc', ['S1', 'S2', 'P512'], 'os_read_gbps_wall'),
                             ('ob', ['S1', 'S2', 'P512'], 'file_mb_per_token'), ('sb', ['S1', 'S2', 'P512'], 'file_mb_per_token')):
            d[f'{arm} {key}'] = ' / '.join(f"{st(arms, arm, p, key)['median']:.2f}" if st(arms, arm, p, key) else '-'
                                           for p in ps) + f" ({'/'.join(ps)})"
        fc = g.get('flagged_cycles', {})
        d['flagged cycles'] = f"{len([c for c in fc if int(c) >= 1])} of {len(g.get('measured_cycles', []))} measured"
        d['nvme2 temp max C'] = max([v.get('nvme2_temp_c_max') or 0 for v in arms.values()] or [0])
        lines[r] = d
    for key in lines[RUNS[0]]:
        print(f'| {key} | ' + ' | '.join(str(lines[r].get(key, '-')) for r in RUNS) + ' |')
    out['drive'] = lines
    if '--json' in sys.argv:
        json.dump(out, open(sys.argv[sys.argv.index('--json') + 1], 'w'), indent=1)


if __name__ == '__main__':
    main()
