#!/usr/bin/env python3
"""Check of qwen4exp_parity.py --kl on synthetic dumps (vocab 7) against a direct float64 computation.

Failure modes checked:
  K1 a direction swapped (KL(test||ref) vs KL(ref||test))     -> asymmetric fixture, both values compared
  K2 rows not normalized (logits used as log-probs)             -> fixture rows with different offsets
  K3 rows misaligned or the engine file's generated rows used  -> engine file has extra rows of garbage
  K4 TEST dir with other prompt ids accepted                    -> must raise
  K5 the gate passes a worse label / fails an equal one          -> labels better, worse, equal
  K6 non-finite test logits pass                                 -> NaN row must fail the gate
  K7 a label's set max taken from one prompt or one direction    -> two prompts, both maxima checked (fxw2)
usage: check_kl.py <repo>   (run with a python that has numpy)
"""
import json
import math
import os
import subprocess
import sys
import tempfile
from array import array

repo = sys.argv[1]
tool = os.path.join(repo, "tools", "qwen4exp_parity.py")
V = 7
tmp = tempfile.mkdtemp(prefix="q5-klcheck-")


def write_dir(path, prompt, rows):
    os.makedirs(path)
    json.dump({"prompt_ids": prompt, "gen_ids": [], "gen_pieces": []}, open(os.path.join(path, "tokens.json"), "w"))
    array("f", [v for r in rows for v in r]).tofile(open(os.path.join(path, "result_output.bin"), "wb"))


def lsm(r):
    m = max(r)
    s = math.log(sum(math.exp(v - m) for v in r))
    return [v - m - s for v in r]


def kl(a, b):  # KL(a || b) from logits
    la, lb = lsm(a), lsm(b)
    return sum(math.exp(x) * (x - y) for x, y in zip(la, lb))


prompt = [1, 2, 3]
ref = [[1.0, 2.0, 0.5, -1.0, 3.0, 0.0, 0.2], [5.0, 4.0, 4.5, 0.0, 0.0, 1.0, 2.0], [0.0] * 7]
good = [[r + 0.05 * ((i * 3 + j) % 5 - 2) + 10.0 * i for j, r in enumerate(row)] for i, row in enumerate(ref)]  # K2 offsets
bad = [[r + 0.6 * ((i * 3 + j) % 5 - 2) for j, r in enumerate(row)] for i, row in enumerate(ref)]
f32 = lambda rows: [list(array("f", r)) for r in rows]  # the files hold f32: compare against the stored values
ref, good, bad = f32(ref), f32(good), f32(bad)
write_dir(f"{tmp}/ref", prompt, ref)
write_dir(f"{tmp}/vk", prompt, bad)            # baseline
write_dir(f"{tmp}/other", [1, 2, 4], bad)      # K4
eng = f"{tmp}/eng.f32"                          # K3: two extra rows past the prompt
array("f", [v for r in good + [[1e30] * 7, [-5.0] * 7] for v in r]).tofile(open(eng, "wb"))
nan = f"{tmp}/nan.f32"
array("f", [v for r in ref[:2] + [[float("nan")] * 7] for v in r]).tofile(open(nan, "wb"))
equal = f"{tmp}/equal.f32"
array("f", [v for r in bad for v in r]).tofile(open(equal, "wb"))

fails = 0


def check(cond, what):
    global fails
    print(("ok   " if cond else "FAIL ") + what)
    fails += 0 if cond else 1


def run(*specs):
    out = f"{tmp}/kl.json"
    p = subprocess.run([sys.executable, tool, "--out", out, "--vocab", str(V), "--engine-sha", "x"]
                       + [a for s in specs for a in ("--kl", s)], capture_output=True, text=True)
    return p.returncode, (json.load(open(out)) if os.path.exists(out) and p.returncode in (0, 1) else None), p


rc, rep, _ = run(f"p:{tmp}/ref:{tmp}/vk:vulkan", f"p:{tmp}/ref:{eng}:ours", f"p:{tmp}/ref:{equal}:same")
e = {x["label"]: x for x in rep["entries"]}
want_tr = sum(kl(t, r) for t, r in zip(good, ref)) / 3
want_rt = sum(kl(r, t) for t, r in zip(good, ref)) / 3
check(abs(e["ours"]["kl_test_ref_mean"] - want_tr) < 1e-9, f"K1/K2/K3 KL(test||ref) {e['ours']['kl_test_ref_mean']:.9f} == {want_tr:.9f}")
check(abs(e["ours"]["kl_ref_test_mean"] - want_rt) < 1e-9, f"K1/K2/K3 KL(ref||test) {e['ours']['kl_ref_test_mean']:.9f} == {want_rt:.9f}")
check(abs(want_tr - want_rt) > 1e-6, "K1 fixture is asymmetric")
check(rep["gate"]["ours"]["pass"] and rep["gate"]["same"]["pass"], "K5 better and equal labels pass")
rc2, rep2, _ = run(f"p:{tmp}/ref:{eng}:vulkan", f"p:{tmp}/ref:{tmp}/vk:worse")
check(rc2 == 1 and not rep2["gate"]["worse"]["pass"], "K5 worse label fails (exit 1)")
rc3, _, p3 = run(f"p:{tmp}/ref:{tmp}/vk:vulkan", f"p:{tmp}/ref:{tmp}/other:x")
check(rc3 not in (0, 1) and "other prompt ids" in p3.stderr, "K4 other prompt ids refused")
rc4, rep4, _ = run(f"p:{tmp}/ref:{tmp}/vk:vulkan", f"p:{tmp}/ref:{nan}:nan")
check(rc4 == 1 and not rep4["gate"]["nan"]["pass"] and rep4["summary"]["nan"]["nonfinite"] == 7, "K6 NaN row fails")
# K7 (fxw2) the set max of a label is taken over every prompt's positions, per direction: the label's second
# prompt holds the larger per-position KL, and the two directions' maxima differ
rc5, rep5, _ = run(f"p:{tmp}/ref:{tmp}/vk:vulkan", f"p:{tmp}/ref:{eng}:ours", f"q:{tmp}/ref:{equal}:ours")
s5 = rep5["summary"]["ours"]
want_max_tr = max(kl(t, r) for t, r in zip(good + bad, ref + ref))
want_max_rt = max(kl(r, t) for t, r in zip(good + bad, ref + ref))
check(abs(s5["kl_test_ref_max"] - want_max_tr) < 1e-9 and abs(s5["kl_ref_test_max"] - want_max_rt) < 1e-9
      and abs(want_max_tr - want_max_rt) > 1e-6 and want_max_tr > max(kl(t, r) for t, r in zip(good, ref)),
      f"K7 set max over prompts, both directions {s5['kl_test_ref_max']:.9f} / {s5['kl_ref_test_max']:.9f}")
print("all ok" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
