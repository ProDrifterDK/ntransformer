#!/usr/bin/env python3
"""Lane y7: one line per prof.sh session: measured-pass decode tok/s, work / SSD wait ms, file MB/token per prompt,
P512 prompt seconds, prefetch precision, distinct outputs.
usage: table.py <dumps/y7> <name>...
"""
import json
import re
import sys


def main():
    d = sys.argv[1]
    print('name            S1 tok/s (work/wait/MB)     S2                          P512                        P512 prompt s  pf precision')
    for n in sys.argv[2:]:
        try:
            j = json.load(open(f'{d}/{n}.json'))
        except OSError:
            print(f'{n:14s} missing')
            continue
        cells = {}
        for r in j['runs']:
            if r['warmup']:
                continue
            cells[r['prompt']] = f"{r['decode_tok_s']:6.2f} ({r['work_ms']:4.1f}/{r['ssd_wait_ms']:4.1f}/{r['file_mb_per_token']:5.1f})"
            if r['prompt'] == 'P512':
                cells['pp'] = f"{r['prompt_s']:.3f}"
        m = re.search(r'precision ([0-9.]+) \(outside VRAM ([0-9.]+)', j.get('stats_line_last', ''))
        pf = f'{m.group(1)}/{m.group(2)}' if m else '-'
        print(f"{n:14s} {cells.get('S1', '-'):27s} {cells.get('S2', '-'):27s} {cells.get('P512', '-'):27s} {cells.get('pp', '-'):14s} {pf}")


if __name__ == '__main__':
    main()
