#!/usr/bin/env python3
"""Q11 MTP exactness in the default mode: first divergence of two --dump-logits files (plain vs MTP) and its margin.
usage: margin.py <plain.logits.f32> <mtp.logits.f32> <n_prompt> [vocab=248320]
Rows are the logits of every evaluated position: the prompt's, then one per committed token. Generated token k is
the argmax of row n_prompt - 1 + k. Prints the first row whose bytes differ, the first generated token that differs,
and at that row the top-1 minus top-2 logit gap of each run (the margin) and the two runs' logits of both tokens."""
import sys

import numpy as np

a_path, b_path, n_prompt = sys.argv[1], sys.argv[2], int(sys.argv[3])
V = int(sys.argv[4]) if len(sys.argv) > 4 else 248320
a = np.fromfile(a_path, dtype=np.float32).reshape(-1, V)
b = np.fromfile(b_path, dtype=np.float32).reshape(-1, V)
n = min(len(a), len(b))
diff_rows = [i for i in range(n) if a[i].tobytes() != b[i].tobytes()]
out = {'rows': [len(a), len(b)], 'first_byte_diff_row': diff_rows[0] if diff_rows else None,
       'rows_differing': len(diff_rows)}
ta, tb = a[:n].argmax(1), b[:n].argmax(1)
gen = [i for i in range(n_prompt - 1, n) if ta[i] != tb[i]]
if gen:
    i = gen[0]
    sa, sb = np.sort(a[i])[::-1], np.sort(b[i])[::-1]
    out.update({'first_token_diff': i - (n_prompt - 1), 'row': i, 'tok_plain': int(ta[i]), 'tok_mtp': int(tb[i]),
                'margin_plain': float(sa[0] - sa[1]), 'margin_mtp': float(sb[0] - sb[1]),
                'plain_logits_of_both': [float(a[i, ta[i]]), float(a[i, tb[i]])],
                'mtp_logits_of_both': [float(b[i, ta[i]]), float(b[i, tb[i]])],
                'max_abs_diff_at_first_byte_diff_row': float(np.abs(a[diff_rows[0]] - b[diff_rows[0]]).max())})
else:
    out['first_token_diff'] = None
print(out)
