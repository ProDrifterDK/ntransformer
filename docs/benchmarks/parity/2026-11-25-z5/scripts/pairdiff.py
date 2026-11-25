"""Per-position comparison of two engine logits files of the same prompt (f32 rows of vocab).
usage: pairdiff.py A.logits.f32 B.logits.f32 [n_rows]
Prints, per position, rel-L2(A - B) / |B|, bitwise-equal flag and KL(A||B) for the first rows, then
the first position that differs and KL means over windows."""
import sys
import numpy as np

V = 248320
a = np.memmap(sys.argv[1], dtype=np.float32, mode="r")
b = np.memmap(sys.argv[2], dtype=np.float32, mode="r")
n = min(a.size, b.size) // V
if len(sys.argv) > 3:
    n = min(n, int(sys.argv[3]))
a = a[: n * V].reshape(n, V)
b = b[: n * V].reshape(n, V)


def lsm(x):
    x = x.astype(np.float64)
    m = x.max()
    return x - m - np.log(np.exp(x - m).sum())


first = None
kl = np.zeros(n)
rel = np.zeros(n)
for i in range(n):
    eq = np.array_equal(a[i].view(np.uint32), b[i].view(np.uint32))
    if not eq and first is None:
        first = i
    la, lb = lsm(a[i]), lsm(b[i])
    kl[i] = float((np.exp(la) * (la - lb)).sum())
    rel[i] = float(np.linalg.norm(a[i].astype(np.float64) - b[i]) / np.linalg.norm(b[i].astype(np.float64)))
print("rows", n, "first differing row", first)
for i in range(min(n, 24)):
    print("  pos %3d rel %.3e kl %.5f" % (i, rel[i], kl[i]))
for lo in range(0, n, 64):
    print("  win %3d-%3d kl mean %.5f rel median %.3e" % (lo, min(n, lo + 64), kl[lo:lo + 64].mean(), np.median(rel[lo:lo + 64])))
print("all: kl mean %.5f rel median %.3e" % (kl.mean(), np.median(rel)))
