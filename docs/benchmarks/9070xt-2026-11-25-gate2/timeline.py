#!/usr/bin/env python3
"""Q12r: scoring copies of gate.sh's session logs after the 10:31 restart.

After the restart two copies of the harness ran at once (main's q12-finish unit and the resumed q12 agent's run3),
serialized by the GPU lock. So (1) some names ran twice and the later session overwrote the earlier one's
<name>.json / .err (ours) or was appended to the same Strata JSONL, and (2) a gate.sh that waited for the lock took
its "pre" box snapshot while the other copy's session held the GPU. The raw logs are left untouched; this writes:
  <out>/sessions*.jsonl   one entry per name: the session whose files survive (ours: the later one; Strata: the later
                          one, whose half of the JSONL goes to <out>/runs); pre/post re-taken from the snapshot at the
                          unit boundary when the logged one falls inside another unit (`fix` says which)
  <out>/runs/             symlinks to strata-data/runs/q12-*, with an appended JSONL split (q12-<name>.jsonl = the
                          later session, q12-<name>.first.jsonl = the earlier one)
  <out>/fixes.json        every change, and the dropped (overwritten) sessions
Unit windows come from the journal ("Started rocm-stage-q12-<name>.service", units-journal.tsv): the wrappers share
one lock, so a unit ends when the next one starts.
usage: timeline.py <dumps/q12> <out>
"""
import json
import os
import sys

D, OUT = sys.argv[1], sys.argv[2]
RUNS = '/home/prodrifterdk/.hermes/workspaces/strata-data/runs'
os.makedirs(f'{OUT}/runs', exist_ok=True)
units = sorted((float(t), n) for t, n in (l.split('\t') for l in open(f'{D}/units-journal.tsv').read().split('\n') if l))
win = {}
for i, (t, n) in enumerate(units):
    win.setdefault(n, []).append((t, units[i + 1][0] if i + 1 < len(units) else float('inf'), i))
files = ('sessions.jsonl', 'sessions-post.jsonl', 'sessions-attrib.jsonl')
ent = []
for f in files:
    for l in open(f'{D}/{f}'):
        s = json.loads(l)
        s['_file'] = f
        ent.append(s)
byname = {}
for s in ent:
    byname.setdefault(s['name'], []).append(s)
for n, ss in byname.items():   # sessions of one name ran in lock order: the k-th to end is the k-th unit
    ss.sort(key=lambda s: s['post']['t'])
    for s, w in zip(ss, win[f'q12-{n}']):
        s['_start'], s['_end'], s['_unit'] = w
# snapshots taken at a unit boundary: a valid post (taken right after its unit, before the next one started)
posts = {s['_unit']: s['post'] for s in ent if s['post']['t'] <= s['_end'] + 0.5}
fixes, dropped = [], []
keep = {}
for n, ss in byname.items():
    for s in ss[:-1]:
        dropped.append({'name': n, 'unit_start': s['_start'], 'file': s['_file'],
                        'why': 'ran twice (two harness copies); its files were overwritten / appended by the later run'})
    s = ss[-1]
    fx = []
    if not (s['_start'] - 5 <= s['pre']['t'] <= s['_start'] + 1):
        prev = posts.get(s['_unit'] - 1)
        if prev is not None:
            s['pre'] = prev
            fx.append('pre <- post snapshot of the unit before (logged pre was taken while waiting for the lock)')
        else:
            s['pre_invalid'] = True
            fx.append('pre taken while another unit (no snapshot) held the GPU: box pre values invalid')
    if s['post']['t'] > s['_end'] + 0.5:
        nxt = [x for x in ent if x.get('_unit') == s['_unit'] + 1 and x['pre']['t'] <= x['_start'] + 1
               and x['pre']['t'] >= s['_end'] - 5]
        if nxt:
            fx.append(f"post <- pre snapshot of {nxt[0]['name']} at the unit boundary (logged post was taken "
                      f"{s['post']['t'] - s['_end']:.0f} s into the next unit)")
            s['post'] = nxt[0]['pre']
        else:
            s['post_invalid'] = True
            fx.append('post taken inside the next unit: box post values invalid')
    if fx:
        fixes.append({'name': n, 'fixes': fx})
    keep.setdefault(s['_file'], []).append(s)
for f in files:
    with open(f'{OUT}/{f}', 'w') as o:
        for s in sorted(keep.get(f, []), key=lambda s: s['_start']):
            o.write(json.dumps({k: v for k, v in s.items() if not k.startswith('_')} | {'unit_start': s['_start']}) + '\n')
# Strata runs: symlinks; split a JSONL that holds two sessions (each starts with a 'start' record)
for fn in os.listdir(RUNS):
    if not fn.startswith('q12-'):
        continue
    dst = f'{OUT}/runs/{fn}'
    if os.path.lexists(dst):
        os.remove(dst)
    if fn.endswith('.jsonl'):
        lines = open(f'{RUNS}/{fn}').read().splitlines()
        cut = [i for i, l in enumerate(lines) if json.loads(l).get('kind') == 'start']
        if len(cut) > 1:
            open(dst, 'w').write('\n'.join(lines[cut[-1]:]) + '\n')
            open(dst[:-6] + '.first.jsonl', 'w').write('\n'.join(lines[:cut[-1]]) + '\n')
            fixes.append({'name': fn, 'fixes': [f'JSONL holds {len(cut)} sessions: scored the last, the first kept as '
                                                '.first.jsonl (its engine log was overwritten)']})
            continue
    os.symlink(f'{RUNS}/{fn}', dst)
json.dump({'fixes': fixes, 'dropped': dropped}, open(f'{OUT}/fixes.json', 'w'), indent=1)
for x in fixes:
    print(x['name'], '|', '; '.join(x['fixes']))
for x in dropped:
    print('dropped', x['name'], x['file'])
