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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--prompt-len', type=int, default=76)
    ap.add_argument('--skip', type=int, default=32, help='decode steps excluded from the steady tail')
    ap.add_argument('--meta', help='JSON object merged into the output under "meta"')
    ap.add_argument('tags', nargs='*', default=['*'])
    a = ap.parse_args()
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
