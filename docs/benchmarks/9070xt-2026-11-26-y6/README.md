# y6 (Phase 3B wave 6): no-MTP decode S1 work part, the approximate HC mode, bench JSON

Box A2, 2026-11-26, branch `feature/q4x-p3w6-y` from d9228f3 (the wave-5 gate tree, binary `303361f0905fd46c`).
No timed number in this directory: `qwen38-engine/CLEAN_BOX` never existed during the lane. Every number below is a
correctness run or an untimed profile on a shared box (siblings x6 / s6 on the GPU lock, load average 6-12).

## 1. Approximate HC mode (`Q4X_HC_Q8=1`): fixed, KL reported

Root cause of the 12-token loop: the batched prompt's `hc_mix` (`q4x_prefill.h`) passed the mixer's type (Q8_0)
for the separate inject GEMM, but the mode keeps the inject rows BF16 (`HcMixWeights::inject_bf16`). Every prompt
row's inject came from BF16 bytes read as Q8_0 blocks. Decode steps used the right type, which is why the token path
(A1's measurements, made before the batched prefill existed) was fine. 420d79d reads them as BF16; df3f7cf sends the
mode's Q8_0 down/up through the FP16 GEMM in the prompt (as the BF16 mixer they replace), not through the
q8_0-activation GEMM that rounds the activations too.

| IQ2_XS, gate budgets, prompts.json (warm-up + 1 pass) | S1 distinct ids / 128 | S2 | P512 |
|---|---|---|---|
| d9228f3, `Q4X_HC_Q8=1` | 12 ("Based on the provided text, here is the translation:" repeated) | 3 | 3 |
| 420d79d | 30 | 47 | 90 |
| df3f7cf | 87 | 44 | 91 |
| exact default (g5 c1-ob) | 65 | 44 | 91 |

KL(ours || llama.cpp CPU) on Q5's KL set (IQ2_XS; prose, code, chat, spanish; 1,989 prompt positions; `kl-hc.sh`):

| | KL(test‖ref) | KL(ref‖test) | top1 |
|---|---|---|---|
| llama.cpp Vulkan | 0.009530 | 0.009869 | 0.9598 |
| exact default (g5 gate logits) | 0.009146 | 0.009263 | 0.9618 |
| `Q4X_HC_Q8=1`, batched prompt, 420d79d | 0.014725 | 0.014522 | 0.9598 |
| `Q4X_HC_Q8=1`, batched prompt, df3f7cf | **0.008613** | **0.008601** | 0.9653 |
| `Q4X_HC_Q8=1`, token path (`Q4X_PREFILL=0`) | 0.009975 | 0.010192 | 0.9618 |

Logits: `hermes-cold/qwen38-dumps/y6/kl/` (`SHA256.txt`; v4b = 420d79d's prompt path, v5b = df3f7cf's, v4t = the
token path). KL on this set is chaotic (z5): any arithmetic change moves it by +-0.001, so "below the exact default" is not a
quality claim. The mode stays opt-in and labelled approximate.

## 2. Bench JSON strings (8035a70)

`json_str` now passes well-formed UTF-8 (RFC 3629) and writes every other byte as `\ufffd`; the exact bytes stay in
`gen_ids`, which scoring and the determinism hashes already use. E2E: the Q8_0 S1 bench (its 128-token text ends in
`F0 9F 98`, an emoji cut after three bytes) loads with Python's strict reader; gen_hash `bbe9362a2d63b08f` = g5's.
`json_fuzz.sh`: 6,016 cases, 0 failures (d9228f3: 3,816; a mutant without the ED surrogate bound: 9).

## 3. S1 decode work part

Method (`dumps/y6/prof.sh`): IQ2_XS at the gate budgets (Q4X_VRAM_GB 9.95, device 14.34, RAM 9.87 GiB pinned,
Strata's profile), `--bench` with S1 alone, warm-up + 1 pass. The warm-up leaves every expert S1 touches in VRAM or
RAM, so the SSD wait is 0 and the step is the work part; the text is the gate's (`ef5e53c5`). Untimed: no clean box,
ionice idle, siblings on the lock. Each run records the `bonsai27b` llama-server's state before and after (asleep in
every run quoted here). Kernel-level traces: rocprofv3 `--kernel-trace` (`prof.sh ... 2`).

d9228f3 (`Q4X_STEP_LOG`, median of 120 decode steps): step 22.6 ms = router_sync 20.3 (the host waits for the GPU)
+ expert wait 1.2 + host gap 1.0 + dense issue 0.14. Kernel trace: 1,693 kernels per token, GPU busy 16.3 ms; every
kernel boundary costs 3-5 us under the profiler. During decode the shader clock sits at DPM level 1
(1.4-1.6 GHz; level 2 is 2.4 GHz, peaks 3.2) and the 64 MB cache cannot hold the dense weights (IQ4_XS alone
is 1.24 GB per token, wp3). Kernel timings move up to 2x between traces (unchanged kernels too: GPU sharing, probably the desktop's Vulkan
servers), so every
keep/drop decision below comes from the interleaved step A/B, not from a trace.

| lever (bits unchanged in all) | trace | step A/B | kept |
|---|---|---|---|
| K11+K9 (`k_hc_combine_rmsnorm`) loads in registers | 9.0 -> 3.4 us x 94 per token | part of v7 | yes (6e95925) |
| GDN beta + alpha as one BF16 pair launch | -36 launches per token | part of v7 | yes (a66bfc8) |
| `k_hc_up_fused` (split + BF16 up GEMV + gated mean in one launch) | 34.1 / 31.0 us against 20 us for the three | v4 (with it): no gain | dropped (c1eb59b) |
| F32 GEMV one row per CTA (router 512 x 2560) | noisy (9.6-17.5 us) | v8 vs v7: 42.98 / 43.26 against 43.77 / 43.69 tok/s | not committed |
| IQ4_XS GEMV U / R retune | scratch sweep: U1R1 best or within 3 % at every decode shape (`iq4xs-sweep.out`) | | not changed |

Step A/B, S1 alone (tok/s, work ms): d9228f3 42.58 / 23.3 and 42.81 / 23.2, interleaved with v7 (= a66bfc8)
43.95 / 22.6 and 43.77 / 22.7; v7 again 43.77 / 22.7 and 43.69 / 22.7. **v7: +2.7 %, work part -0.6 ms: 22.65 ms,
0.65 ms above the 22 ms row in this setting.** At the gate's S1 (g5: work 24.41 ms, SSD wait 18.32 ms, 23.20 tok/s
against Strata (b) 24.10) the same -0.6 ms projects to about 23.5 tok/s = 0.976x: still short, and still
untimed.

MTP rows (the planner's choice, depth 3, head given): bit-identical on both binaries (gen / logits hashes, acceptance
0.871 / 0.939 / 0.989 = g5's). S1 alone, warm, interleaved: d9228f3 53.44 / 56.11 tok/s, a66bfc8 54.62 / 54.94
(medians 54.78 both): not lower. With prompts.json the work part is equal (13.2 / 13.1 / 13.9 against
13.4 / 13.0 / 13.8 ms) and the tok/s difference follows the SSD wait (siblings reading the drive).

The SSD wait is the larger part of the gate's S1 step (18.3 of 43.1 ms, about 0.76 ms per SSD miss). Q10's
next-layer prefetch (`Q4X_PREFETCH=1`, bit-neutral: gen and logits hashes equal with it off and on, and equal to
g5's gate session) was turned off after Q10's old-box measurement (below 5 %). On Box A2, v7 at the gate budgets
with prompts.json (untimed pairs, siblings reading the drive):

| | S1 tok/s (SSD wait ms) | S2 | P512 |
|---|---|---|---|
| off, pair 1 / 2 | 23.07 (18.9) / 20.30 (24.7) | 17.65 / 16.49 | 17.58 / 17.47 |
| `Q4X_PREFETCH=1`, pair 1 / 2 | 24.09 (16.2) / 23.90 (16.5) | 17.70 / 17.49 | 18.79 / 17.28 |

Q8_0 (g5's q8set at the oc budgets, pinned 8.81 GiB, one untimed pair) goes the other way: off P1 4.77 / S1 4.53
/ S2 3.30 / P512 3.72 tok/s, on 4.11 / 4.14 / 2.68 / 3.34 (SSD wait per token up 156 -> 187 ms on P1: the
prefetch reads compete with the demand reads of its 1.7 MB+ experts on 6 readers). So the default stays off: Q10's
rule asks for a gain on both files, and Q8_0 loses 9-19 %. A per-plan default (on for small experts / 16 readers)
would need the timed IQ2_XS rows first; `gate.sh` carries them (obp, opp).

The 55 tier slots below Q11: Q11 cut the VRAM tier at `Q4X_DEVICE_MAX_GB - used`; since y5 the cut also leaves
`kPostTierBytes` = 0.12 GB for the engine's own growth after the tier (measured 0.054-0.064 GB; not attributed per
allocation, likely rocBLAS's lazy workspace / code objects at the first prompt GEMM and graph instantiation). Device use before the tier is 0.04 GB
lower than Q11's (5.93 against 5.97 GB), so the 0.08 GB net (55 slots of 1.45 MB) is that margin. Getting it back
means moving those allocations before the tier. That is worth about +0.5 % VRAM and is not done here.

## 4. Timed A/B, ready to run (`gate.sh`, `cycles.sh`, `score.py`)

g5's section-10 protocol: fresh process per session, warm-up + 1 measured pass, Strata first in every pair, pairs
reversed per cycle, ours pinned to the partner Strata session's RAM copy, CLEAN_BOX + bonsai27b asleep + memwait
before every session. Arms: sb, sa (Strata (b), (a)), ob / ob0 (this lane's final binary / d9228f3), op / op0 (the
planner's MTP choice), obp / opp (with `Q4X_PREFETCH=1`). Binaries: `dumps/y6/ntransformer-final` (a66bfc8's build,
`59e26fdd88a789b0`) and `dumps/y6/ntransformer-base` (d9228f3, `303361f0905fd46c`). About 33 min per cycle, 7 cycles:

    systemd-run --user --unit y6-gate --collect -p MemoryMax=14G bash docs/benchmarks/9070xt-2026-11-26-y6/cycles.sh 7
    python3 -I docs/benchmarks/9070xt-2026-11-26-y6/score.py > docs/benchmarks/9070xt-2026-11-26-y6/score.out

`score.py` was checked on g5's raw sessions mapped to these arm names: it reproduces g5's 0.963 / 1.195 / 1.006 and
1.086 / 2.232 / 1.294.

## 5. Correctness on the final tree (a66bfc8)

- HIP build: no warnings in the touched files (a first full build of the worktree prints glm5 / ds41 / streamer
  warnings in files this lane does not touch). CUDA (compile only): 0 warnings.
- `ctest -R "test_q4x|test_moe|test_quant"` on HIP: 20/20 (`ctest-hip-v7.out`).
- Exact shas (`acc-v7.out`, g5 accept.sh's configuration): Q8_0 S1 `Q4X_ACT_Q8=1` 12429824f2e34af5, IQ2_XS
  6016aeec93501ea8, token path 53cb28b3d00dbe34, Q8_0 default 04c6fe8e573c34db, IQ2_XS default S1 6a48508206a61cdc,
  P512 f76e267c85963417, planner MTP = plain (drafts 22/22), parity MTP = plain (9/12).
- Mutant: m3 (K11+K9's xn reassociated) fails test_q4x_hc_ple's three combine_mix checks (`hc-mutants.out`).
