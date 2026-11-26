#!/usr/bin/env python3
"""Lane x6: how well the resident tiers cover one 512-token prompt's routed experts.

Reads the Q4X_PREFILL_TRACE union lines of the chosen 512-token chunk (default: the last) from <name>.err:
'prefill trace union <l> <e><V|P|R|N><tokens> ...' (V in VRAM, P read by the predicted stream, R in the RAM arena,
N read on demand) and Strata's STRP profile (24-byte header, then u16 layer / expert pairs, best rank first).
Prints the measured split and what a resident set ranked by the profile would cover:
  static top-K: the K best-ranked pairs resident (Strata's rule: GPU cache + RAM copy, K = VRAM + RAM slots);
  arena = profile: VRAM as measured, the arena holding the best-ranked pairs (bounds: the VRAM experts outside the
  union are unknown; 'hi' assumes none of them is ranked, 'lo' that they take the best ranks).
usage: coverage.py <dumps/x6/name> <profile.bin> <vram_slots> <ram_slots> [--chunk N]
"""
import re
import struct
import sys


def main():
    base, prof = sys.argv[1], sys.argv[2]
    nv, nr = int(sys.argv[3]), int(sys.argv[4])
    pick = int(sys.argv[sys.argv.index('--chunk') + 1]) if '--chunk' in sys.argv else -1
    chunks, cur = [], None
    for line in open(base + '.err', errors='replace'):
        if 'prefill trace start' in line:
            cur = {}
        m = re.search(r'prefill trace union (\d+)(.*)$', line)
        if m and cur is not None:
            cur[int(m.group(1))] = m.group(2).split()
        m = re.search(r'prefill chunk (\d+) tokens', line)
        if m and cur is not None:
            if int(m.group(1)) == 512:
                chunks.append(cur)
            cur = None
    U = chunks[pick]
    union = {}   # (l, e) -> (code, tokens)
    for l, items in U.items():
        for x in items:
            m = re.match(r'(\d+)([VPRN])(\d+)$', x)
            union[(l, int(m.group(1)))] = (m.group(2), int(m.group(3)))
    d = open(prof, 'rb').read()
    ranked = [struct.unpack_from('<HH', d, 24 + 4 * i) for i in range((len(d) - 24) // 4)]
    rank = {p: i for i, p in enumerate(ranked)}
    n = len(union)
    split = {c: sum(1 for v in union.values() if v[0] == c) for c in 'VPRN'}
    print('union %d: VRAM %d, predicted stream %d, arena %d, demand %d -> reads %d' %
          (n, split['V'], split['P'], split['R'], split['N'], split['P'] + split['N']))
    for K in (nv + nr, 12985, 14366):
        top = set(ranked[:K])
        cov = sum(1 for p in union if p in top)
        print('static top-%d by profile: covers %d -> reads %d' % (K, cov, n - cov))
    vram_u = {p for p, v in union.items() if v[0] == 'V'}
    # arena = the nr best-ranked pairs not in VRAM
    for label, skip in (('hi', 0), ('lo', nv - len(vram_u))):
        arena = []
        skipped = 0
        for p in ranked:
            if p in vram_u:
                continue
            if p not in union and skipped < skip:   # 'lo': VRAM's non-union experts take the best ranks
                skipped += 1
                continue
            arena.append(p)
            if len(arena) >= nr:
                break
        a = set(arena)
        cov = len(vram_u) + sum(1 for p in union if p in a and p not in vram_u)
        print('VRAM as measured + arena = profile (%s): covers %d -> reads %d' % (label, cov, n - cov))
    # how the union's tokens per expert relate to the profile rank
    tok_hist = {}
    for p, (c, t) in union.items():
        b = 'top%d' % (nv + nr) if rank.get(p, 1 << 30) < nv + nr else 'rest'
        tok_hist.setdefault(b, [0, 0])
        tok_hist[b][0] += 1
        tok_hist[b][1] += t
    print('union by profile rank:', {k: {'experts': v[0], 'tokens': v[1]} for k, v in tok_hist.items()})


if __name__ == '__main__':
    main()
