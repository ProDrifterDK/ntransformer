"""Logit rel-L2 against the CPU oracle at the first prompt positions, per variant.
usage: early.py ORACLE_result_output.bin n_pos LABEL=FILE ..."""
import sys
import numpy as np

V = 248320
ref = np.memmap(sys.argv[1], dtype=np.float32, mode="r")
n = int(sys.argv[2])
R = ref[: n * V].reshape(n, V).astype(np.float64)
rows = []
for spec in sys.argv[3:]:
    lab, path = spec.split("=", 1)
    x = np.memmap(path, dtype=np.float32, mode="r")[: n * V].reshape(n, V).astype(np.float64)
    rel = np.linalg.norm(x - R, axis=1) / np.linalg.norm(R, axis=1)
    rows.append((lab, rel))
    print("%-8s" % lab, " ".join("%.4f" % v for v in rel[:16]), " | median(0..%d) %.4f" % (n, np.median(rel)))
