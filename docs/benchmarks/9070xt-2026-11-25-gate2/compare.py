#!/usr/bin/env python3
"""Q12: row-by-row comparison of two section-10 gate.json files (tools/qwen4exp_bench.py --gate output).

usage: compare.py <q11 gate.json> <q12 gate.json> [--json out.json]
Prints a markdown table: per gate row the Q11 and Q12 medians [min-max] (ours and Strata), the ratio and the
Gate 1 verdict of each; then determinism and KL. A missing row prints as "-" (not run), never as a pass.
"""
import json
import sys


def cell(arms, arm, p, k):
    s = arms.get(arm, {}).get('prompts', {}).get(p, {}).get(k)
    return f"{s['median']:.2f} [{s['min']:.2f}-{s['max']:.2f}] n{s['n']}" if s else '-'


ROWS = [  # (label, gate key, ours arm, strata arm, prompt, metric, gate1 test on the ratio)
    ('Decode IQ2_XS no MTP', 'decode_iq2xs_nomtp', 'ob', 'sb', ['S1', 'S2', 'P512'], 'decode_tok_s', '>=1.0'),
    ('Decode IQ2_XS MTP planner choice (MTP off: ob)', 'decode_iq2xs_mtp_planner', 'ob', 'sa', ['S1', 'S2', 'P512'],
     'decode_tok_s', '>=1.0'),
    ('Decode IQ2_XS MTP depth 3', 'decode_iq2xs_mtp_depth3', 'oa', 'sa', ['S1', 'S2', 'P512'], 'decode_tok_s', '>=1.0'),
    ('Decode Q8_0', 'decode_q8_0', 'oc', 'sc', ['P1chat76', 'S1', 'S2', 'P512'], 'decode_tok_s', '>=1.2'),
    ('Prefill IQ2_XS P512 tok/s vs (b)', 'prefill_iq2xs_p512', 'ob', 'sb', ['P512'], 'prompt_tok_s', '>=1.0'),
    ('Prefill IQ2_XS P512 tok/s vs (a)', 'prefill_iq2xs_p512', 'oa', 'sa', ['P512'], 'prompt_tok_s', '>=1.0'),
    ('Prefill Q8_0 P1 s (time ratio)', 'prefill_q8_0_p1', 'oc', 'sc', ['P1chat76'], 'prompt_s', '<=1.0'),
]


def ratio(arms, o, s, p, k):   # ours / Strata (for prompt_s a time ratio: lower is better)
    a = arms.get(o, {}).get('prompts', {}).get(p, {}).get(k)
    b = arms.get(s, {}).get('prompts', {}).get(p, {}).get(k)
    return round(a['median'] / b['median'], 3) if a and b else None


def verdict(r, test):
    if r is None:
        return 'not run'
    return 'pass' if (r >= float(test[2:]) if test.startswith('>=') else r <= float(test[2:])) else 'MISS'


def main():
    a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
    out = {'rows': [], 'determinism': {}, 'kl': {}}
    print('| gate | prompt | Q11 ours | Q12 ours | Q11 Strata | Q12 Strata | Q11 ratio | Q12 ratio | Q11 Gate 1 | Q12 Gate 1 |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for lab, key, o, s, ps, k, test in ROWS:
        for p in ps:
            r1 = ratio(a.get('arms', {}), o, s, p, k)
            r2 = ratio(b.get('arms', {}), o, s, p, k)
            row = {'gate': lab, 'prompt': p, 'q11_ours': cell(a['arms'], o, p, k), 'q12_ours': cell(b.get('arms', {}), o, p, k),
                   'q11_strata': cell(a['arms'], s, p, k), 'q12_strata': cell(b.get('arms', {}), s, p, k),
                   'q11_ratio': r1, 'q12_ratio': r2, 'q11_gate1': verdict(r1, test), 'q12_gate1': verdict(r2, test)}
            out['rows'].append(row)
            print('| ' + ' | '.join(str(row[c]) if row[c] is not None else '-' for c in row) + ' |')
    print()
    print('| determinism arm | prompt | Q11 distinct ids / logits | Q12 distinct ids / logits (n) |')
    print('|---|---|---|---|')
    da = a['gates'].get('determinism', {}).get('arms', {})
    db = b.get('gates', {}).get('determinism', {}).get('arms', {})
    for arm in sorted(set(da) | set(db)):
        for p in sorted(set(da.get(arm, {})) | set(db.get(arm, {}))):
            x, y = da.get(arm, {}).get(p), db.get(arm, {}).get(p)
            f = lambda v: f"{v['distinct_outputs']} / {v['distinct_logits']} (n{v['n']})" if v else '-'
            out['determinism'][f'{arm} {p}'] = {'q11': x, 'q12': y}
            print(f'| {arm} | {p} | {f(x)} | {f(y)} |')
    print(f"\ndeterminism Gate 1: Q11 {a['gates'].get('determinism', {}).get('gate1_pass')}, "
          f"Q12 {b.get('gates', {}).get('determinism', {}).get('gate1_pass')}")
    ka, kb = a.get('quality_gate', {}).get('kl', {}), b.get('quality_gate', {}).get('kl', {})
    for m in ('iq2', 'q8'):
        for mode in ('vulkan', 'gate', 'par'):
            x, y = ka.get(m, {}).get(mode), kb.get(m, {}).get(mode)
            if x or y:
                out['kl'][f'{m} {mode}'] = {'q11': x, 'q12': y}
                print(f'KL {m} {mode}: Q11 {x}  Q12 {y}')
    if '--json' in sys.argv:
        json.dump(out, open(sys.argv[sys.argv.index('--json') + 1], 'w'), indent=1)


if __name__ == '__main__':
    main()
