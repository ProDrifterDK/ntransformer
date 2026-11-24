# IQ2_XS parity profile and Q2's S1 rescore (fx2, 2026-11-23)

Ruling (docs/QWEN4EXP.md, "Per-file floors"): IQ2_XS parity passes when our deviations stay within
llama.cpp CPU's own disagreement on the same file. Measurement, as Phase 2 did it on Q8_0: S1, 32
generated tokens, the oracle (llama.cpp e6d624b9a CPU build, `qwen4exp_dump`) at `-ub 512` and at
`-ub 1`, both through `oracle-run.sh ... --device none -t 6` (Q2's dumps `s1-iq2xs-oracle-cpu-g32x` and
`s1-iq2xs-oracle-cpu-ub1` under `qwen38-engine/dumps/`). `rescore.sh` reproduces every number here.

## The oracle against itself (`oracle-self-summary.txt`, `oracle-self-floor.json`)

- Inputs of layer 1 differ by `l_last-0` rel-L2 3.588e-7; the largest GEMV-class rel-L2 at layer 1 is
  5.457e-3 (`ffn_shexp_gated-1`): the forced single-GEMV bar for this file.
- Free-running router: 293/384 (token, layer) top-10 sets equal, 3 misses outside the 1e-3 escape (gaps
  1.199e-3, 1.320e-3, 1.602e-3).
- Drift: `l_last-47` 5.134e-2, logits 4.406e-2.
- S-set: prompt argmax flips at position 0 (ref margin 0.14778); first generated divergence at step 6
  (ref margin 0.04572). Self-disagreement floor 0.14778.

## Q2's S1 artifact under the IQ2_XS profile

Engine: Q2's build at 95bff223f455463c55d15f6831ae161e81bf6868 (the commit that produced
`s1-iq2-q2-fq1`, `s1-iq2-q2-fr1`, `s1-iq2-q2-fr2`; logits sha256 6016aeec93501ea8..., equal to the
chain through Q3/Q3b and to fx2's 914a3b6). The token report records it as `ntransformer_sha` (passed
with `--engine-sha`; the tool's own checkout is `tool_sha`).

| Row | ours | bar (IQ2_XS profile) | result |
|---|---|---|---|
| forced GEMV, 1316 tensors (`q2-forced-summary.txt`) | worst 3.721e-4 (`ffn_shexp_gated-17`) | 5.457e-3 | pass, 0 failing |
| forced router | 384/384 | 100 % | pass |
| free router (`q2-free-summary.txt`) | 295/384, 3 outside the escape | <= 3, >= 293/384 | pass |
| free `l_last-47` / logits | 5.748e-2 / 4.349e-2 | 6.418e-2 / 5.508e-2 (1.25x drift) | pass |
| S-set tokens (`s1-iq2xs-token-parity.json`) | prompt flip at position 0 (oracle margin 0.14778), first divergence step 6 (margin 0.04572), rerun byte-identical | within 0.14778 | ACCEPT |

Under the Q8_0 profile the same run is still rejected (prompt argmax must be equal at every position):
the Q8_0 rows are unchanged.
