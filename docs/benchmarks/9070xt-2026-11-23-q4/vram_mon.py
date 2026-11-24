#!/usr/bin/env python3
"""Per-process VRAM on the RX 9070 XT (drm fdinfo, this user's processes) and the sysfs total, every
N seconds, for `duration` seconds. usage: vram_mon.py <out.tsv> <interval_s> <duration_s>"""
import glob
import os
import sys
import time

PDEV = '0000:03:00.0'
out, interval, duration = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
end = time.time() + duration
with open(out, 'w') as f:
    f.write('# time\tsysfs_used_gb\tpid:comm:vram_gb ...\n')
    while time.time() < end:
        per = {}
        for fd in glob.glob('/proc/[0-9]*/fdinfo/*'):
            try:
                txt = open(fd).read()
            except OSError:
                continue
            if PDEV not in txt or 'drm-memory-vram' not in txt:
                continue
            pid = fd.split('/')[2]
            cid = kib = None
            for line in txt.splitlines():
                if line.startswith('drm-client-id:'):
                    cid = line.split()[1]
                elif line.startswith('drm-memory-vram:'):
                    kib = int(line.split()[1])
            if kib is None:
                continue
            per.setdefault(pid, {})[cid] = kib   # one client counted once per process
        used = int(open(f'/sys/bus/pci/devices/{PDEV}/mem_info_vram_used').read()) / 1e9
        cols = []
        for pid, clients in sorted(per.items()):
            try:
                comm = open(f'/proc/{pid}/comm').read().strip()
            except OSError:
                comm = '?'
            gb = sum(clients.values()) * 1024 / 1e9
            if gb >= 0.01:
                cols.append(f'{pid}:{comm}:{gb:.3f}')
        f.write(f'{time.strftime("%H:%M:%S")}\t{used:.3f}\t' + ' '.join(cols) + '\n')
        f.flush()
        time.sleep(interval)
