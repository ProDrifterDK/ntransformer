#!/usr/bin/env python3
"""Lane x5: the profile sessions' table (measured pass of each bench session): P512 prompt s, GB read, VRAM / RAM /
SSD experts, SSD wait, router sync; decode tok/s S1 / S2 / P512 (or P1chat76 / S1 for Q8_0).
usage: proftable.py <label>=<session .err> ..."""
import re
import sys

for arg in sys.argv[1:]:
    label, path = arg.split("=", 1)
    txt = open(path, errors="replace").read()
    pre = re.findall(r"prefill chunk (\d+) tokens at 0: ([\d.]+) s .*?router sync ([\d.]+) s, SSD wait ([\d.]+) s.*?"
                     r"experts VRAM (\d+) RAM (\d+) SSD (\d+), read ([\d.]+) GB", txt)
    dec = re.findall(r"bench (\S+) pass 1: prompt ([\d.]+) s, decode ([\d.]+) tok/s", txt)
    tier = re.search(r"VRAM (\d+) slots = ([\d.]+) GB", txt)
    big = [p for p in pre if int(p[0]) >= 76]
    last = big[-1] if big else None
    row = [label, tier.group(1) if tier else "?"]
    if last:
        row += [f"T{last[0]} {last[1]} s", f"{last[7]} GB", f"V{last[4]} R{last[5]} S{last[6]}", f"wait {last[3]}",
                f"sync {last[2]}"]
    row += [f"{n} {d}" for n, _, d in dec]
    print(" | ".join(row))
