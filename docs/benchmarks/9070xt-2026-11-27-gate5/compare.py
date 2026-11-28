#!/usr/bin/env python3
"""g7 (gate 5): row-by-row comparison of gate 4's missed rows across gate 3 (g5), gate 4 (g6) and gate 5 (g7), with
each gate's drive state. g6's compare.py logic (medians [min-max] n, ratio = ours / Strata, Gate 1 verdict), cut to
the re-measured rows, plus Gate 2 per row group and the read rates both engines saw.

usage: compare.py g5=<gate.json> g6=<gate.json> g7=<gate.json> [--json out.json]
Drive state per gate:
  probe     x6's drive.sh (random O_DIRECT reads of IQ2_XS shard 1), the k1 520 KiB rows (8-128 threads) and k4 t16
            2068 KiB; gate 3 had no probe in its window (x6's daytime run on 11-26, loaded box, is the nearest one)
  in-run    ours' SSD rate while waiting (file MB / wait ms, the flag's input) and Strata's OS read rate over the
            request wall time, medians per arm and prompt; flagged cycles
A missing row prints "-" / "not run", never as a pass.
"""
import json
import math
import re
import sys

E = '/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps'
ROWS = [  # (label, ours arm, strata arm, prompts, metric, gate1 test)
    ('Decode IQ2_XS no MTP vs (b)', 'ob', 'sb', ['S1', 'S2', 'P512'], 'decode_tok_s', '>=1.0'),
    ('Decode Q8_0 vs (c), equal RAM', 'oc', 'sc', ['P1chat76', 'S1', 'S2', 'P512'], 'decode_tok_s', '>=1.2'),
    ('Prefill IQ2_XS P512 tok/s vs (b)', 'ob', 'sb', ['P512'], 'prompt_tok_s', '>=1.0'),
    ('Prefill IQ2_XS P512 tok/s vs (a)', 'oa', 'sa', ['P512'], 'prompt_tok_s', '>=1.0'),
]
PROBES = {'g5': None,   # none in gate 3's window
          'g6': [E + '/g6/drive.out'],
          'g7': 'extra'}   # gate.json drive_probes gate5-start / gate5-end
X6_1126 = 'x6 drive.sh 2026-11-26 daytime, loaded box (x6 README): k1 520 KiB 2.89 / 3.11 / 2.99 / 2.85 / 3.47 GB/s at 8-128 threads'
PROBE_RE = re.compile(r'k (\d+) threads (\d+) req (\d+) KiB: ([0-9.]+) GB/s')
ARGS = [a for a in sys.argv[1:] if '=' in a and not a.startswith('--')]
RUNS = tuple(a.split('=', 1)[0] for a in ARGS)


def st(arms, arm, p, k):
    return arms.get(arm, {}).get('prompts', {}).get(p, {}).get(k)


def cell(s):
    return f"{s['median']:.2f} [{s['min']:.2f}-{s['max']:.2f}] n{s['n']}" if s else '-'


def ratio(arms, o, s, p, k):
    a, b = st(arms, o, p, k), st(arms, s, p, k)
    return round(a['median'] / b['median'], 3) if a and b else None


def verdict(r, test):
    if r is None:
        return 'not run'
    return 'pass' if (r >= float(test[2:]) if test.startswith('>=') else r <= float(test[2:])) else 'MISS'


def geo(v):
    v = [x for x in v if x]
    return round(math.exp(sum(math.log(x) for x in v) / len(v)), 3) if v else None


def q8min(ratios, i):
    v = [ratios[('Decode Q8_0 vs (c), equal RAM', p)][i] for p in ('P1chat76', 'S1', 'S2', 'P512')]
    v = [x for x in v if x is not None]
    return min(v) if v else None


def probe_line(path_text):
    rows = PROBE_RE.findall(path_text)
    k1 = ' / '.join(g for k, th, kib, g in rows if k == '1')
    k4 = [g for k, th, kib, g in rows if k == '4']
    return f'k1 520 KiB {k1} GB/s at 8/16/32/64/128 threads; k4 t16 2068 KiB {k4[0] if k4 else "-"} GB/s'


def main():
    gs = [json.load(open(a.split('=', 1)[1])) for a in ARGS]
    out = {'rows': [], 'gate2': {}, 'drive': {}}
    hdr = ['gate', 'prompt'] + [f'{r} ours' for r in RUNS] + [f'{r} Strata' for r in RUNS] + \
          [f'{r} ratio' for r in RUNS] + [f'{r} Gate 1' for r in RUNS] + \
          [f'ratio {RUNS[i]} -> {RUNS[-1]}' for i in range(len(RUNS) - 1)]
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
            for i in range(len(RUNS) - 1):
                row[f'delta_{RUNS[i]}'] = f'{rs[-1] - rs[i]:+.3f}' if rs[i] is not None and rs[-1] is not None else None
            out['rows'].append(row)
            print('| ' + ' | '.join(str(v) if v is not None else '-' for v in row.values()) + ' |')
    # Gate 2 per group: no-MTP geomean >= 1.3, Q8_0 decode minimum >= 1.5, P512 prefill >= 1.3 (b and a)
    print('\n| Gate 2 | ' + ' | '.join(RUNS) + ' |')
    print('|---|' + '---|' * len(RUNS))
    g2 = {'no-MTP decode geomean >= 1.3': [geo([ratios[('Decode IQ2_XS no MTP vs (b)', p)][i] for p in ('S1', 'S2', 'P512')])
                                           for i in range(len(RUNS))],
          'Q8_0 decode minimum >= 1.5': [q8min(ratios, i) for i in range(len(RUNS))],
          'P512 prefill vs (b) >= 1.3': [ratios[('Prefill IQ2_XS P512 tok/s vs (b)', 'P512')][i] for i in range(len(RUNS))],
          'P512 prefill vs (a) >= 1.3': [ratios[('Prefill IQ2_XS P512 tok/s vs (a)', 'P512')][i] for i in range(len(RUNS))]}
    for lab, vs in g2.items():
        thr = float(lab.split('>= ')[1])
        out['gate2'][lab] = dict(zip(RUNS, vs))
        print(f'| {lab} | ' + ' | '.join(f"{v} {'pass' if v and v >= thr else 'MISS'}" if v else '-' for v in vs) + ' |')
    # drive state
    print('\n| drive | ' + ' | '.join(RUNS) + ' |')
    print('|---|' + '---|' * len(RUNS))
    lines = {}
    for r, g in zip(RUNS, gs):
        d = {}
        pr = PROBES.get(r)
        if pr is None:
            d['probe'] = 'none in the window; nearest: ' + X6_1126
        elif pr == 'extra':
            dp = g.get('drive_probes', {})
            d['probe'] = ' || '.join(f"{n}: k1 520 KiB " + ' / '.join(f'{x:.2f}' for kk, x in v['rows'].items()
                                                                     if kk.startswith('k1 ')) +
                                     f" GB/s; k4 t16 2068 KiB {v.get('k4_t16_2068KiB')} GB/s"
                                     for n, v in dp.items() if v and n.startswith('gate5-'))
        else:
            d['probe'] = 'gate 4 05:39 (dumps/g6/drive.out): ' + probe_line(open(pr[0]).read())
        arms = g.get('arms', {})
        for arm, ps, key in (('ob', ['S1', 'S2', 'P512'], 'ssd_gbps_waiting'), ('oc', ['S1', 'S2', 'P512'], 'ssd_gbps_waiting'),
                             ('sb', ['S1', 'S2', 'P512'], 'os_read_gbps_wall'), ('sa', ['P512'], 'os_read_gbps_wall'),
                             ('sc', ['S1', 'S2', 'P512'], 'os_read_gbps_wall')):
            d[f'{arm} {key}'] = ' / '.join(f"{st(arms, arm, p, key)['median']:.2f}" if st(arms, arm, p, key) else '-' for p in ps) + \
                f" ({'/'.join(ps)})"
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
