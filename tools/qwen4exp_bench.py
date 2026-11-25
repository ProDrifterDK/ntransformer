#!/usr/bin/env python3
"""qwen4exp decode benchmark summarizer (T2.3).

Parses the run directory written by the T2.3 bench driver (bench.sh): for each run tag
<tag>.err (engine / llama-cli stderr), <tag>.steps.tsv (ours, Q4X_STEP_LOG), <tag>.samples.tsv
(0.5 s samples of device VRAM used, nvme0n1 sectors read, MemAvailable) and <tag>.time
(/usr/bin/time -v). Prints a table and writes a JSON summary with per-run values and medians
per group (a group is the tag with its trailing -<rep> removed).

usage: qwen4exp_bench.py --runs <dir> --out <json> [--prompt-len 76] [--skip 32] [tags-glob ...]
"""
import argparse
import glob
import json
import math
import os
import re
import statistics


def num(s):
    return float(s.replace(',', '.'))


def read(path):
    try:
        with open(path, errors='replace') as f:
            return f.read()
    except OSError:
        return ''


def samples(path):
    rows = []
    for line in read(path).splitlines():
        if not line or line.startswith('#'):
            continue
        p = line.split('\t')
        if len(p) < 4:
            continue
        try:
            temp = int(p[4]) if len(p) > 4 and p[4] else -1
            rows.append((float(p[0]), int(p[1]), int(p[2]), int(p[3]), temp))
        except ValueError:
            pass
    return rows


def window_rate(rows, t0, t1):
    """NVMe GB/s between t0 and t1 from the sector counter (nearest samples)."""
    sel = [r for r in rows if t0 <= r[0] <= t1]
    if len(sel) < 2:
        return None
    return (sel[-1][2] - sel[0][2]) * 512 / 1e9 / (sel[-1][0] - sel[0][0])


def sampled(rows, decode_s):
    """Device VRAM peak and the decode-window NVMe rate. The window ends at the last sample
    where the process still held VRAM (baseline + 1 GB)."""
    if not rows:
        return {}
    base = rows[0][1]
    held = [r for r in rows if r[1] > base + 1e9]
    out = {'device_vram_peak_gb': max(r[1] for r in rows) / 1e9, 'device_vram_baseline_gb': base / 1e9,
           'run_nvme_gb': (rows[-1][2] - rows[0][2]) * 512 / 1e9,
           'min_mem_available_gib': min(r[3] for r in rows) / 1048576}
    if any(r[4] >= 0 for r in rows):
        out['nvme_temp_max_c'] = max(r[4] for r in rows) / 1000
    if held and decode_s:
        t_exit = held[-1][0]
        out['decode_window_nvme_gbps'] = window_rate(rows, t_exit - decode_s, t_exit)
    return out


def max_rss_gib(path):
    m = re.search(r'Maximum resident set size \(kbytes\): (\d+)', read(path))
    return int(m.group(1)) / 1048576 if m else None


def parse_ours(tag, d, prompt_len, skip):
    err = read(f'{d}/{tag}.err')
    r = {'engine': 'ours', 'tag': tag}
    m = re.search(r'decode ([\d.]+) s over (\d+) fed-back tokens', err)
    if not m:
        r['error'] = 'no decode line'
        return r
    r['decode_s'], r['decode_tokens'] = float(m.group(1)), int(m.group(2))
    r['decode_tok_s'] = r['decode_tokens'] / r['decode_s']
    m = re.search(r'prompt ([\d.]+) s \(', err)
    r['prompt_s'] = float(m.group(1)) if m else None
    m = re.search(r'expert tiers: VRAM (\d+) slots x (\d+) B = ([\d.]+) GB .*?pinned RAM (\d+) slots x (\d+) B = '
                  r'([\d.]+) GiB.*?(\d+) readers, read chunk (\d+) KiB', err)
    if m:
        r.update(vram_tier_slots=int(m.group(1)), vram_tier_gb=float(m.group(3)), ram_tier_slots=int(m.group(4)),
                 ram_tier_gib=float(m.group(6)), readers=int(m.group(7)), read_chunk_kib=int(m.group(8)))
    m = re.search(r'decode phase: q4x stats: .*?VRAM hit ([\d.]+)%, RAM hit ([\d.]+)%, NVMe miss ([\d.]+)%.*?'
                  r'NVMe ([\d.]+) GB read, ([\d.]+) GB/s over decode wall, ([\d.]+) GB/s per busy reader set.*?'
                  r'H2D ([\d.]+) GB.*?engine ([\d.]+) GB.*?device used peak ([\d.]+) GB \| pinned RAM ([\d.]+) GiB'
                  r'.*?process RSS peak ([\d.]+) GiB', err)
    if m:
        v = [float(x) for x in m.groups()]
        r.update(vram_hit_pct=v[0], ram_hit_pct=v[1], nvme_miss_pct=v[2], nvme_gb=v[3], nvme_gbps_wall=v[4],
                 nvme_gbps_busy=v[5], h2d_gb=v[6], engine_vram_gb=v[7], device_used_peak_gb=v[8],
                 pinned_gib=v[9], rss_peak_gib=v[10])
    m = re.search(r'resident weights ([\d.]+) GB in ([\d.]+) s', err)
    if m:
        r['load_s'] = float(m.group(2))
    m = re.search(r'generated ids: \[([\d,]*)\]', err)
    if m:
        r['gen_ids'] = [int(x) for x in m.group(1).split(',') if x]
    # per-step log: steady tail = decode steps after the first `skip`
    steps = []
    for line in read(f'{d}/{tag}.steps.tsv').splitlines():
        if line.startswith('#') or not line.strip():
            continue
        p = line.split('\t')
        steps.append({'pos': int(p[0]), 's': float(p[1]), 'sync': float(p[2]), 'wait': float(p[3]),
                      'v': int(p[4]), 'r': int(p[5]), 'n': int(p[6]), 'rb': int(p[7]), 'h2d': int(p[8])})
    dec = [s for s in steps if s['pos'] >= prompt_len]
    tail = dec[skip:]
    if tail:
        acc = sum(s['v'] + s['r'] + s['n'] for s in tail)
        ts = sum(s['s'] for s in tail)
        r['steady'] = {'from_decode_step': skip, 'steps': len(tail), 'tok_s': len(tail) / ts,
                       'vram_hit_pct': 100 * sum(s['v'] for s in tail) / acc,
                       'ram_hit_pct': 100 * sum(s['r'] for s in tail) / acc,
                       'nvme_miss_pct': 100 * sum(s['n'] for s in tail) / acc,
                       'nvme_gbps_step': sum(s['rb'] for s in tail) / 1e9 / ts,
                       'nvme_gb_per_token': sum(s['rb'] for s in tail) / 1e9 / len(tail),
                       'router_sync_s_per_token': sum(s['sync'] for s in tail) / len(tail),
                       'expert_wait_s_per_token': sum(s['wait'] for s in tail) / len(tail)}
    if dec:
        r['decode_steps_logged'] = len(dec)
    r.update(sampled(samples(f'{d}/{tag}.samples.tsv'), r.get('decode_s')))
    r['max_rss_gib_time'] = max_rss_gib(f'{d}/{tag}.time')
    return r


def parse_llama(tag, d):
    err = read(f'{d}/{tag}.err')
    out = read(f'{d}/{tag}.out')
    r = {'engine': 'llama.cpp', 'tag': tag}
    m = re.search(r'prompt eval time =\s*([\d.,]+) ms /\s*(\d+) tokens', err)
    if m:
        r['prompt_s'], r['prompt_tokens'] = num(m.group(1)) / 1e3, int(m.group(2))
    m = re.search(r'\|\s+eval time =\s*([\d.,]+) ms /\s*(\d+) tokens', err)
    if not m:
        r['error'] = 'no eval time line'
        oom = re.search(r'(out of memory|failed to allocate|ErrorOutOfDeviceMemory|unable to allocate)[^\n]*', err + out)
        if oom:
            r['error'] += ': ' + oom.group(0)[:200]
        return r
    r['decode_s'], r['decode_tokens'] = num(m.group(1)) / 1e3, int(m.group(2))
    r['decode_tok_s'] = r['decode_tokens'] / r['decode_s']
    bufs = {}
    for name, mib in re.findall(r'(\S+) (?:model |KV |compute |RS |)buffer size =\s*([\d.,]+) MiB', err):
        bufs[name] = bufs.get(name, 0) + num(mib)
    r['buffers_mib'] = bufs
    r.update(sampled(samples(f'{d}/{tag}.samples.tsv'), r['decode_s']))
    r['max_rss_gib_time'] = max_rss_gib(f'{d}/{tag}.time')
    return r


def group_of(tag):
    return re.sub(r'-\d+$', '', tag)


def med(vals):
    vals = [v for v in vals if isinstance(v, (int, float))]
    return statistics.median(vals) if vals else None


GATE_DOC = """--gate <sessions.jsonl> (Q11, DESIGN-v2b section 10): the interleaved sessions of gate.sh. Ours from
<dumps>/<name>.json (--bench JSON), Strata from <strata-runs>/q11-<name>.jsonl (serve_driver) and its .engine.log
("decode waited X ms", one line per request in request order). Cycle 0 is the discarded warm-up cycle. A cycle is
flagged when a session's SSD rate while waiting (file MB / wait ms) falls below 60 % of the probe (ours: the
engine's reader at expert-sized reads, --probe-gbps per file) or, for Strata, when its storage read rate over the
request (the OS MB of its "file tier I/O" line / request wall time; it prints no wait here) falls below 60 % of its
own median for the arm and prompt (a deviation: its demand reads never reach the probe). Flagged cycles are kept."""

STRATA_RUNS = '/home/prodrifterdk/.hermes/workspaces/strata-data/runs'


def geo(vals):
    vals = [v for v in vals if v]
    return math.exp(sum(math.log(v) for v in vals) / len(vals)) if vals else None


def stat(vals):
    vals = [v for v in vals if isinstance(v, (int, float))]
    if not vals:
        return None
    return {'median': round(statistics.median(vals), 3), 'min': round(min(vals), 3), 'max': round(max(vals), 3),
            'n': len(vals)}


def strata_session(name, runs_dir, prefix='q11'):
    """Measured requests of one Strata session: prompt -> row."""
    p = f'{runs_dir}/{prefix}-{name}.jsonl'
    if not os.path.exists(p):
        return None
    reqs, summ = [], {}
    for line in open(p):
        r = json.loads(line)
        if r.get('kind') == 'req':
            reqs.append(r)
        elif r.get('kind') == 'summary':
            summ = r
    elog = read(p[:-6] + '.engine.log')
    waits = [float(m) for m in re.findall(r'decode waited ([0-9.]+) ms', elog)]
    osread = [float(m) for m in re.findall(r'file tier I/O this request: the OS read ([0-9.]+) MB', elog)]
    out = {'_summary': {'vram_used_peak_gb': (summ.get('vram_used_peak') or 0) / 1e9,
                        'rss_peak_gib': (summ.get('mem_peak') or {}).get('VmHWM', 0) / 2 ** 30,
                        'shmem_peak_gib': (summ.get('mem_peak') or {}).get('RssShmem', 0) / 2 ** 30,
                        'rc': summ.get('rc'), 'waits_found': len(waits), 'requests': len(reqs)}}
    for i, r in enumerate(reqs):
        if r.get('phase') != 'measure' or not r.get('done'):
            continue
        d = r['done']
        w = waits[i] if len(waits) == len(reqs) else None
        osmb = osread[i] if len(osread) == len(reqs) else None
        out[r['prompt']] = {
            'decode_tok_s': d['generated'] / d['decode_ms'] * 1e3, 'prompt_tok_s': d['prompt'] / d['prompt_ms'] * 1e3,
            'prompt_s': d['prompt_ms'] / 1e3, 'ids': r.get('ids'),
            'mtp_acceptance': d['drafts_accepted'] / d['drafts_offered'] if d.get('drafts_offered') else None,
            'vram_hit': d['hits'] / d['lookups'] if d.get('lookups') else None,
            'file_mb_per_token': d.get('file_mb', 0) / max(1, d['generated']),
            'ssd_wait_ms_per_token': w / d['generated'] if w is not None else None,
            'ssd_gbps_waiting': d.get('file_mb', 0) / w if w else None,
            # Strata 0.1.65 prints no wait on this box's runs: the OS's storage reads over the request's wall time
            'os_read_gbps_wall': osmb / (d['prompt_ms'] + d['decode_ms']) if osmb is not None else None}
    return out


def ours_session(name, dumps):
    p = f'{dumps}/{name}.json'
    if not os.path.exists(p):
        return None
    # gen_text can end inside a UTF-8 sequence (the engine writes the decoded bytes as they are)
    j = json.loads(open(p, errors='replace').read())
    out = {'_summary': {k: j.get(k) for k in ('split', 'regime', 'vram_tier_slots', 'ram_tier_slots', 'engine_vram_gb',
                                              'device_used_peak_gb', 'pinned_gib', 'pool_workers', 'approximate',
                                              'mtp_depth', 'repeatable')}}
    plen = {q['name']: len(q['ids']) for q in json.load(open(j['prompts_file']))}
    for r in j['runs']:
        if r['warmup']:
            continue
        wait_s = r['ssd_wait_ms'] * r['decode_steps'] / 1e3
        out[r['prompt']] = {
            'decode_tok_s': r['decode_tok_s'], 'prompt_s': r['prompt_s'], 'ids': r['gen_ids'],
            'prompt_tok_s': plen[r['prompt']] / r['prompt_s'] if r['prompt_s'] > 0 else None,
            'gen_hash': r['gen_hash'], 'logits_hash': r.get('logits_hash'), 'work_ms': r['work_ms'],
            'ssd_wait_ms_per_token': r['ssd_wait_ms'], 'file_mb_per_token': r['file_mb_per_token'],
            'vram_hit': r['vram_hit'], 'pool_gbps': r['pool_gbps'], 'lanes_per_token': r['lanes_per_token'],
            'mtp_acceptance': r.get('mtp_acceptance'), 'nonfinite_last': r['nonfinite_last'],
            'ssd_gbps_waiting': (r['file_mb_per_token'] / r['ssd_wait_ms']) if wait_s > 0.2 else None}
    return out


def first_div(a, b):
    if a is None or b is None:
        return None
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return -1 if len(a) == len(b) else min(len(a), len(b))


def gate(a):
    sess = [json.loads(l) for l in open(a.gate) if l.strip()]
    probe = dict(kv.split('=') for kv in a.probe_gbps.split(','))
    file_of = lambda arm: 'q8' if arm in ('sc', 'oc', 'od') or arm.startswith('oc-') else 'iq2'
    data = {}   # arm -> cycle -> session dict
    excl = set(a.exclude.split(',')) if a.exclude else set()
    for s in sess:
        arm = s['arm']
        if s['name'] in excl:
            data.setdefault('_excluded', []).append(s['name'])
            continue
        d = strata_session(s['name'], a.strata_runs, a.strata_prefix) if arm.startswith('s') else ours_session(s['name'], a.dumps)
        if d is None or s['rc'] != 0:
            data.setdefault('_failed', []).append(s['name'])
            continue
        d['_box'] = {'pre': s['pre'], 'post': s['post'],
                     'nvme2_read_gb': (s['post']['nvme2_sectors_read'] - s['pre']['nvme2_sectors_read']) * 512 / 1e9}
        data.setdefault(arm, {})[s['cycle']] = d
    # SSD slowdown flags
    flags = {}
    for arm, cyc in data.items():
        if arm.startswith('_'):
            continue
        prompts = {p for c in cyc.values() for p in c if not p.startswith('_')}
        for p in prompts:
            key = 'ssd_gbps_waiting' if arm.startswith('o') else 'os_read_gbps_wall'
            rates = {c: v[p][key] for c, v in cyc.items() if p in v and v[p].get(key)}
            if not rates:
                continue
            ref = float(probe[file_of(arm)]) if arm.startswith('o') else statistics.median(rates.values())
            for c, r in rates.items():
                if r < 0.6 * ref:
                    flags.setdefault(c, []).append(f'{arm} {p}: {r:.2f} GB/s < 0.6 x {ref:.2f}')
    measured = sorted({c for v in data.values() if isinstance(v, dict) for c in v if c >= 1})

    def per(arm, p, key):
        return [data[arm][c][p][key] for c in measured if arm in data and c in data[arm] and p in data[arm][c]
                and data[arm][c][p].get(key) is not None]

    arms = {}
    for arm, cyc in data.items():
        if arm.startswith('_'):
            continue
        prompts = sorted({p for c in cyc.values() for p in c if not p.startswith('_')})
        row = {'cycles': sorted(c for c in cyc if c >= 1), 'prompts': {}}
        for p in prompts:
            row['prompts'][p] = {k: stat(per(arm, p, k)) for k in
                                 ('decode_tok_s', 'prompt_s', 'prompt_tok_s', 'work_ms', 'ssd_wait_ms_per_token',
                                  'file_mb_per_token', 'vram_hit', 'pool_gbps', 'mtp_acceptance', 'ssd_gbps_waiting',
                                  'os_read_gbps_wall')
                                 if per(arm, p, k)}
            row['prompts'][p]['distinct_outputs'] = len({tuple(x) for x in per(arm, p, 'ids')})
            if arm.startswith('o'):
                row['prompts'][p]['distinct_logits'] = len(set(per(arm, p, 'logits_hash')))
        sm = [cyc[c]['_summary'] for c in row['cycles']]
        for k in ('vram_used_peak_gb', 'device_used_peak_gb', 'pinned_gib', 'rss_peak_gib', 'shmem_peak_gib',
                  'vram_tier_slots'):
            v = [x.get(k) for x in sm if isinstance(x.get(k), (int, float))]
            if v:
                row[k + '_max'] = round(max(v), 3)
        row['box_pre_vram_used_gb'] = stat([cyc[c]['_box']['pre']['vram_used'] / 1e9 for c in row['cycles']])
        row['nvme2_read_gb_per_session'] = stat([cyc[c]['_box']['nvme2_read_gb'] for c in row['cycles']])
        row['nvme2_temp_c_max'] = max([(cyc[c]['_box']['post'].get('nvme2_temp_mc') or 0) / 1e3 for c in row['cycles']]
                                      or [None])
        row['session_summary_first'] = sm[0] if sm else None
        arms[arm] = row

    def med_of(arm, p, k='decode_tok_s'):
        s = arms.get(arm, {}).get('prompts', {}).get(p, {}).get(k)
        return s['median'] if s else None

    def ratio_rows(ours_arm, strata_arm, prompts, k='decode_tok_s', inv=False):
        rows = {}
        for p in prompts:
            o, s = med_of(ours_arm, p, k), med_of(strata_arm, p, k)
            rows[p] = {'ours': o, 'strata': s, 'ratio': round((s / o) if inv else (o / s), 3) if o and s else None}
        return rows

    P3 = ['S1', 'S2', 'P512']
    g = {}
    r = ratio_rows('ob', 'sb', P3)
    g['decode_iq2xs_nomtp'] = {'ours': 'ob', 'strata': 'sb (b)', 'rows': r, 'gate1': '>= 1.0x each',
                               'gate1_pass': all(x['ratio'] and x['ratio'] >= 1.0 for x in r.values()),
                               'gate2_geomean': geo([x['ratio'] for x in r.values()])}
    for arm, lab in (('op', 'planner choice'), ('oa', 'forced depth 3')):
        src = arm if arm in arms else None
        if arm == 'op' and a.op_equals_ob:
            src = 'ob'
        if src is None:
            continue
        r = ratio_rows(src, 'sa', P3)
        g['decode_iq2xs_mtp_' + ('planner' if arm == 'op' else 'depth3')] = {
            'ours': f'{arm} ({lab}; numbers from {src})', 'strata': 'sa (a)', 'rows': r, 'gate1': '>= 1.0x each',
            'gate1_pass': all(x['ratio'] and x['ratio'] >= 1.0 for x in r.values()),
            'gate2_geomean': geo([x['ratio'] for x in r.values()])}
    r = ratio_rows('oc', 'sc', ['P1chat76'] + P3)
    g['decode_q8_0'] = {'ours': 'oc', 'strata': 'sc (c)', 'rows': r, 'gate1': '>= 1.2x each',
                        'gate1_pass': all(x['ratio'] and x['ratio'] >= 1.2 for x in r.values()),
                        'gate2': '>= 1.5x', 'gate2_min': min([x['ratio'] for x in r.values() if x['ratio']] or [0])}
    r = {'vs_b': ratio_rows('ob', 'sb', ['P512'], 'prompt_tok_s')['P512'],
         'vs_a': ratio_rows('oa', 'sa', ['P512'], 'prompt_tok_s')['P512']}
    g['prefill_iq2xs_p512'] = {'metric': 'P512 prompt tok/s, ours / strata (ob vs b, oa vs a)',
                               'rows': r, 'gate1': '>= 1.0x', 'gate2': '>= 1.3x',
                               'gate1_pass': all(x['ratio'] and x['ratio'] >= 1.0 for x in r.values())}
    r = ratio_rows('oc', 'sc', ['P1chat76'], 'prompt_s')['P1chat76']
    g['prefill_q8_0_p1'] = {'metric': 'P1 76-token prompt time, ours / strata', 'row': r, 'gate1': '<= 1.0x',
                            'gate2': '<= 0.8x', 'gate1_pass': bool(r['ratio'] and r['ratio'] <= 1.0)}
    det = {}
    for arm in ('ob', 'oa', 'op', 'oc', 'od'):
        if arm in arms:
            det[arm] = {p: {'n': v.get('decode_tok_s', {}).get('n'), 'distinct_outputs': v['distinct_outputs'],
                            'distinct_logits': v.get('distinct_logits')} for p, v in arms[arm]['prompts'].items()}
    g['determinism'] = {'arms': det, 'gate1': '6 of 6 sessions identical ids and logits per prompt',
                        'gate1_pass': bool(det) and all(x['n'] and x['n'] >= 6 and x['distinct_outputs'] == 1 and
                                                        x['distinct_logits'] == 1 for d in det.values()
                                                        for x in d.values())}
    md = {}
    for p in P3:
        md[p] = [first_div(data['oa'][c][p]['ids'], data['ob'][c][p]['ids']) for c in measured
                 if 'oa' in data and 'ob' in data and c in data['oa'] and c in data['ob'] and p in data['oa'][c]]
    g['mtp_default_first_divergence'] = {'note': '-1 = identical 128 ids; per measured cycle, oa vs ob', 'rows': md}
    out = {'format': 'qwen4exp-gate-v1', 'measured_cycles': measured, 'flagged_cycles': flags,
           'failed_sessions': data.get('_failed', []), 'excluded_sessions': data.get('_excluded', []), 'gates': g,
           'arms': arms}
    if a.extra:
        out.update(json.load(open(a.extra)))
    with open(a.out, 'w') as f:
        json.dump(out, f, indent=1)
    for k, v in g.items():
        print(k, json.dumps({kk: vv for kk, vv in v.items() if kk != 'arms'})[:600])
    print('flagged', flags)


def main():
    ap = argparse.ArgumentParser(epilog=GATE_DOC)
    ap.add_argument('--runs')
    ap.add_argument('--out', required=True)
    ap.add_argument('--gate', help='gate.sh sessions.jsonl (see below)')
    ap.add_argument('--dumps', default='/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q11')
    ap.add_argument('--strata-runs', default=STRATA_RUNS)
    ap.add_argument('--strata-prefix', default='q11', help="Strata runs are <prefix>-<session>.jsonl (gate.sh's names)")
    ap.add_argument('--probe-gbps', default='iq2=2.59,q8=5.29',
                    help="ours' SSD reference per file: the engine reader at 6 readers (box-a2 README, SSD sweep)")
    ap.add_argument('--op-equals-ob', action='store_true',
                    help="the planner's MTP choice is off and its session was bitwise the plain one")
    ap.add_argument('--extra', help='JSON object merged into the gate output (exactness, KL, notes)')
    ap.add_argument('--exclude', help='session names left out of the gate, comma-separated (reported)')
    ap.add_argument('--prompt-len', type=int, default=76)
    ap.add_argument('--skip', type=int, default=32, help='decode steps excluded from the steady tail')
    ap.add_argument('--meta', help='JSON object merged into the output under "meta"')
    ap.add_argument('tags', nargs='*', default=['*'])
    a = ap.parse_args()
    if a.gate:
        return gate(a)
    if not a.runs:
        ap.error('--runs or --gate is required')
    tags = set()
    for g in a.tags:
        for p in glob.glob(os.path.join(a.runs, g + '.err')):
            tags.add(os.path.basename(p)[:-4])
    runs = []
    for tag in sorted(tags):
        is_llama = 'print_timing' in read(f'{a.runs}/{tag}.err') or 'llama' in tag or tag.startswith('ll-')
        runs.append(parse_llama(tag, a.runs) if is_llama else parse_ours(tag, a.runs, a.prompt_len, a.skip))
    groups = {}
    for r in runs:
        groups.setdefault(group_of(r['tag']), []).append(r)
    summary = {}
    keys = ['decode_tok_s', 'prompt_s', 'vram_hit_pct', 'ram_hit_pct', 'nvme_miss_pct', 'nvme_gbps_wall',
            'nvme_gbps_busy', 'decode_window_nvme_gbps', 'device_vram_peak_gb', 'device_used_peak_gb',
            'engine_vram_gb', 'pinned_gib', 'max_rss_gib_time', 'run_nvme_gb', 'load_s', 'nvme_temp_max_c',
            'min_mem_available_gib']
    for g, rs in sorted(groups.items()):
        ok = [r for r in rs if 'error' not in r]
        s = {'n': len(ok), 'errors': [r['tag'] + ': ' + r['error'] for r in rs if 'error' in r]}
        for k in keys:
            v = med([r.get(k) for r in ok])
            if v is not None:
                s[k + '_median'] = v
        st = [r['steady'] for r in ok if 'steady' in r]
        if st:
            for k in ['tok_s', 'vram_hit_pct', 'ram_hit_pct', 'nvme_miss_pct', 'nvme_gbps_step', 'nvme_gb_per_token',
                      'router_sync_s_per_token', 'expert_wait_s_per_token']:
                s['steady_' + k + '_median'] = med([x[k] for x in st])
        s['decode_tok_s_all'] = [round(r['decode_tok_s'], 4) for r in ok]
        summary[g] = s
    with open(a.out, 'w') as f:
        meta = json.load(open(a.meta)) if a.meta else {}
        json.dump({'format': 'qwen4exp-bench-v1', 'meta': meta, 'groups': summary, 'runs': runs}, f, indent=1)
    print(f"{'group':<18}{'n':>3}{'tok/s':>8}{'steady':>8}{'V%':>6}{'R%':>6}{'N%':>6}{'GB/s':>7}{'busy':>7}"
          f"{'win':>7}{'VRAMpk':>8}{'RSS':>6}")
    for g, s in summary.items():
        def fm(k, w=8, p=3):
            v = s.get(k)
            return f'{v:>{w}.{p}f}' if isinstance(v, (int, float)) else ' ' * (w - 1) + '-'
        print(f"{g:<18}{s['n']:>3}{fm('decode_tok_s_median')}{fm('steady_tok_s_median')}{fm('vram_hit_pct_median', 6, 1)}"
              f"{fm('ram_hit_pct_median', 6, 1)}{fm('nvme_miss_pct_median', 6, 1)}{fm('nvme_gbps_wall_median', 7, 2)}"
              f"{fm('nvme_gbps_busy_median', 7, 2)}{fm('decode_window_nvme_gbps_median', 7, 2)}"
              f"{fm('device_vram_peak_gb_median', 8, 2)}{fm('max_rss_gib_time_median', 6, 2)}"
              + ('  ERR ' + '; '.join(s['errors']) if s['errors'] else ''))


if __name__ == '__main__':
    main()
