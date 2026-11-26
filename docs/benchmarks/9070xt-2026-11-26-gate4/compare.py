#!/usr/bin/env python3
"""g6: row-by-row comparison of section-10 gate.json files (tools/qwen4exp_bench.py --gate output): gate 3 (g5,
9070xt-2026-11-25-gate3) and this run (g6), g5's compare.py with the runs given on the command line.

usage: compare.py <name>=<gate.json>... [--json out.json]    (g6: compare.py g5=../9070xt-2026-11-25-gate3/gate.json g6=gate.json)
Prints a markdown table: per gate row each run's ours and Strata medians [min-max], the ratio and its Gate 1 verdict;
then determinism and KL. A missing row prints as "-" / "not run", never as a pass. The planner row reads op (the planner turns MTP on
since y5). The last column is the change of the ratio from the first run to the last.
"""
import json
import sys


def cell(arms, arm, p, k):
    s = arms.get(arm, {}).get('prompts', {}).get(p, {}).get(k)
    return f"{s['median']:.2f} [{s['min']:.2f}-{s['max']:.2f}] n{s['n']}" if s else '-'


ROWS = [  # (label, ours arm, strata arm, prompts, metric, gate1 test on the ratio)
    ('Decode IQ2_XS no MTP vs (b)', 'ob', 'sb', ['S1', 'S2', 'P512'], 'decode_tok_s', '>=1.0'),
    ('Decode IQ2_XS MTP planner choice vs (a)', 'op', 'sa', ['S1', 'S2', 'P512'], 'decode_tok_s', '>=1.0'),
    ('Decode IQ2_XS MTP depth 3 vs (a)', 'oa', 'sa', ['S1', 'S2', 'P512'], 'decode_tok_s', '>=1.0'),
    ('Decode Q8_0 vs (c)', 'oc', 'sc', ['P1chat76', 'S1', 'S2', 'P512'], 'decode_tok_s', '>=1.2'),
    ('Prefill IQ2_XS P512 tok/s vs (b)', 'ob', 'sb', ['P512'], 'prompt_tok_s', '>=1.0'),
    ('Prefill IQ2_XS P512 tok/s vs (a)', 'oa', 'sa', ['P512'], 'prompt_tok_s', '>=1.0'),
    ('Prefill Q8_0 P1 s (time ratio)', 'oc', 'sc', ['P1chat76'], 'prompt_s', '<=1.0'),
    ('Decode IQ2_XS Q4X_HC_Q8=1 (approximate, labelled) vs (b)', 'oh', 'sb', ['S1', 'S2', 'P512'], 'decode_tok_s', 'none'),
]
ARGS = [a for a in sys.argv[1:] if '=' in a and not a.startswith('--')]
RUNS = tuple(a.split('=', 1)[0] for a in ARGS)


def ratio(arms, o, s, p, k):   # ours / Strata (for prompt_s a time ratio: lower is better)
    a = arms.get(o, {}).get('prompts', {}).get(p, {}).get(k)
    b = arms.get(s, {}).get('prompts', {}).get(p, {}).get(k)
    return round(a['median'] / b['median'], 3) if a and b else None


def verdict(r, test):
    if r is None:
        return 'not run'
    if test == 'none':
        return 'not gated'
    return 'pass' if (r >= float(test[2:]) if test.startswith('>=') else r <= float(test[2:])) else 'MISS'


def main():
    gs = [json.load(open(a.split('=', 1)[1])) for a in ARGS]
    out = {'rows': [], 'determinism': {}, 'kl': {}}
    hdr = ['gate', 'prompt'] + [f'{r} ours' for r in RUNS] + [f'{r} Strata' for r in RUNS] + \
          [f'{r} ratio' for r in RUNS] + [f'{r} Gate 1' for r in RUNS] + [f'ratio {RUNS[0]} -> {RUNS[-1]}']
    print('| ' + ' | '.join(hdr) + ' |')
    print('|' + '---|' * len(hdr))
    for lab, o, s, ps, k, test in ROWS:
        for p in ps:
            row: dict = {'gate': lab, 'prompt': p}
            rs = [ratio(g.get('arms', {}), o, s, p, k) for g in gs]
            for r, g in zip(RUNS, gs):
                row[f'{r}_ours'] = cell(g.get('arms', {}), o, p, k)
            for r, g in zip(RUNS, gs):
                row[f'{r}_strata'] = cell(g.get('arms', {}), s, p, k)
            for r, x in zip(RUNS, rs):
                row[f'{r}_ratio'] = x
            for r, x in zip(RUNS, rs):
                row[f'{r}_gate1'] = verdict(x, test)
            row['delta'] = f'{rs[-1] - rs[0]:+.3f}' if rs[0] is not None and rs[-1] is not None else None
            out['rows'].append(row)
            print('| ' + ' | '.join(str(v) if v is not None else '-' for v in row.values()) + ' |')
    print()
    print('| determinism arm | prompt | ' + ' | '.join(f'{r} distinct ids / logits (n)' for r in RUNS) + ' |')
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
            vs = [k.get(m, {}).get(mode) for k in ks]
            if any(vs):
                out['kl'][f'{m} {mode}'] = dict(zip(RUNS, vs))
                print(f'KL {m} {mode}: ' + '  '.join(f'{r} {v}' for r, v in zip(RUNS, vs)))
    if '--json' in sys.argv:
        json.dump(out, open(sys.argv[sys.argv.index('--json') + 1], 'w'), indent=1)


if __name__ == '__main__':
    main()
