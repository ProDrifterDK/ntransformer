#!/usr/bin/env python3
"""y5: per-session summary of bench JSONs (+ VRAM monitor tsv). usage: show.py <name-glob>..."""
import glob
import json
import os
import sys

O = '/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y5/s'
for pat in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.join(O, pat + '.json'))):
        n = os.path.basename(f)[:-5]
        r = json.loads(open(f, 'rb').read().decode('utf-8', 'replace'))
        own = 0.0
        sysmax = 0.0
        other = 0.0   # sysfs minus our process, at our process's samples
        tsv = os.path.join(O, n + '.vram.tsv')
        sess = [json.loads(l) for l in open(os.path.join(os.path.dirname(O), 'sessions.jsonl')) if f'"name": "{n}"' in l]
        comm_want = os.path.basename(sess[-1]['bin'])[:15] if sess else 'ntransformer'
        if os.path.exists(tsv):
            for line in open(tsv):
                if line.startswith('#'):
                    continue
                c = line.rstrip('\n').split('\t')
                mine = 0.0
                for col in (c[2].split(' ') if len(c) > 2 else []):
                    head, gb = col.rsplit(':', 1)
                    comm = head.split(':', 1)[1] if ':' in head else head
                    if comm == comm_want:
                        mine = float(gb)
                if mine > 0:
                    own = max(own, mine)
                    sysmax = max(sysmax, float(c[1]))
                    other = max(other, float(c[1]) - mine)
        print(f"{n}: slots {r['vram_tier_slots']} ram {r['ram_tier_slots']} mtp {r['mtp_depth']} peak {r['device_used_peak_gb']}"
              f" engine {r['engine_vram_gb']} own_fdinfo_max {own:.3f} sysfs_max {sysmax:.3f} others_max {other:.3f}"
              f" own_at_tier {r.get('engine_own_at_tier_gb')} own_peak {r.get('engine_own_peak_gb')} others_at_tier {r.get('others_at_tier_gb')}")
        for x in r['runs']:
            print(f"   {x['prompt']:5s} p{x['pass']} {x['decode_tok_s']:7.3f} tok/s work {x['work_ms']:6.2f} ssd {x['ssd_wait_ms']:6.2f}"
                  f" file {x['file_mb_per_token']:6.2f} h2d {x['h2d_mb_per_token']:6.2f} hit {x['vram_hit']:.4f}"
                  f" swaps {x['swaps']:4d} prompt {x['prompt_s']:.3f}s acc {x.get('mtp_acceptance', '-')}"
                  f" gen {x['gen_hash']} lg {x['logits_hash']}")
