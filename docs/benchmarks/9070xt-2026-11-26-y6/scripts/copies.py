#!/usr/bin/env python3
# H2D copies vs kernels in decode steps: total copy time and bytes per token, and GPU idle that ends at a kernel
# whose start follows a copy's end within 15 us (the kernel waited on that copy).
import csv, sys, bisect, re
d = sys.argv[1]; skip = 8; NL = 48
ks = sorted(((int(r['Start_Timestamp']), int(r['End_Timestamp']), r['Kernel_Name']) for r in csv.DictReader(open(d + '/run_kernel_trace.csv'))))
cs = sorted(((int(r['Start_Timestamp']), int(r['End_Timestamp']), r['Direction'], int(r.get('Bytes') or r.get('Size') or 0))
             for r in csv.DictReader(open(d + '/run_memory_copy_trace.csv'))))
print('copy columns:', list(csv.DictReader(open(d + '/run_memory_copy_trace.csv')).fieldnames))
topk = [i for i, k in enumerate(ks) if 'k_router_topk' in k[2]]
steps = len(topk) // NL
b = [topk[st * NL + NL - 1] for st in range(steps)]
t0, t1 = ks[b[skip - 1]][1], ks[b[steps - 1]][1]
n = steps - skip
h2d = [c for c in cs if t0 <= c[0] < t1 and 'HOST_TO_DEVICE' in c[2]]
tot = sum(e - s for s, e, *_ in h2d) / 1e3
print(f'{n} tokens: H2D copies {len(h2d) / n:.1f}/token, busy {tot / n / 1e3:.2f} ms/token, bytes {sum(c[3] for c in h2d) / n / 1e6:.1f} MB/token')
sz = sorted(e - s for s, e, *_ in h2d)
print('  copy duration us p10/p50/p90:', [round(sz[int(len(sz) * q)] / 1e3, 1) for q in (0.1, 0.5, 0.9)])
ends = sorted(e for s, e, *_ in h2d)
wait = 0.0; cnt = 0; prev_end = None
for s, e, nm in ks:
    if not (t0 <= s < t1):
        prev_end = e; continue
    if prev_end is not None and s > prev_end + 1000:
        j = bisect.bisect_right(ends, s) - 1
        if j >= 0 and ends[j] > prev_end and s - ends[j] < 15000:
            wait += (s - prev_end) / 1e3; cnt += 1
    prev_end = max(prev_end or 0, e)
print(f'  GPU idle ending right after a copy: {wait / n / 1e3:.2f} ms/token ({cnt / n:.1f} gaps/token)')
