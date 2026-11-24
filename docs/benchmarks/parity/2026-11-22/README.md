# qwen4exp parity against llama.cpp CPU, 2026-11-22 (T2.2)

Token parity (DESIGN.md 5.2, S set) and per-layer activation parity (5.3, S1) of the
ntransformer `qwen4exp` decode engine against llama.cpp on CPU.

- Engine: ntransformer `feature/qwen4exp` at `aae2147` (HIP build, RX 9070 XT, ROCm 10.2).
  Expert tiers: VRAM 8 GB (`Q4X_VRAM_GB=8`), pinned RAM 5 GiB (`Q4X_RAM_GB=5`).
- Oracle: llama.cpp `e6d624b9a`, CPU only (Ryzen 5 8600G, 6 threads), `tools/qwen4exp_oracle`.
- Model: `Qwen3.8-Flash-Next-Q8_0` (unsloth, 6 splits, sha256-verified).
- Prompts are token ids on both sides; greedy; 32 generated tokens; n_ctx 4096.

## Files

| File | Content |
|---|---|
| `report.json` | S set, both engine modes: prompt ids, both token streams, first divergence and the oracle's top-2 margin there, per-position top-5 logits (ours and the oracle's), sha256 of both runs' logits, git SHAs; plus the oracle's agreement with itself (`-ub 512` vs `-ub 1`, CPU vs Vulkan, Vulkan rerun) and the S-set `self_disagreement_floor` |
| `s1-compare-forced-*.txt` | S1 per-tensor compare with `Q4X_FORCE` (every op fed the oracle's inputs), failures and summary |
| `s1-compare-free-*.txt` | S1 free-running compare (excerpt: layers 0-3, every `l_last`, head) |
| `s1-compare-oracle-ub512-vs-ub1.txt` | the same compare between two llama.cpp runs that differ only in ubatch size |

## Results

S set (first divergence = index of the first differing generated token; margin = the
oracle's top-1 minus top-2 logit at that step):

| Prompt | ids | `Q4X_ACT_Q8=1` | default (f32 activations) | llama.cpp `-ub 1` vs `-ub 512` | llama.cpp Vulkan vs CPU (P1) |
|---|---|---|---|---|---|
| S1 "The quick brown fox jumps over the lazy" | 8 | 6 (margin 0.083) | 6 (0.083) | none | 4 (0.685) |
| S2 `def fibonacci(n):` + docstring | 15 | none | none | none | none |
| S3 chat template, capital of France | 20 | none | none | 15 (0.610) | none |
| S4 Spanish, capitals | 12 | none | none | none | none |
| S5 "The capital of France is" | 5 | 7 (0.014) | 2 (0.213) | 2 (0.213) | 2 (0.213) |

- Acceptance as written (first 16 tokens equal on all 5, later divergence only below a 0.05
  margin) is **not met** in either mode (S1, S5). llama.cpp does not meet it against itself
  either: changing only the ubatch size diverges on S3 at token 15 and on S5 at token 2.
- Determinism: two consecutive runs give byte-identical logits for all 10 prompt/mode pairs
  (sha256 in `report.json`); S1 with `Q4X_DUMP` on gives the same bytes as without.
- Prompt-position argmax equals the oracle's at every prompt position of every prompt.

S1 per tensor (DESIGN 5.3 table):

| Run | Result |
|---|---|
| forced, `Q4X_ACT_Q8=1` | 1307/1316 pass; the 9 failures are single Q8_0 activation rounding flips in hc_mix/FFN chains (rel-L2 1.3e-5 to 6.3e-5); router 384/384 |
| forced, default | 1146/1316 pass: every elementwise, norm, rope, softmax, conv, GDN, attention, router, `l_last` and logits tensor except `indexer_q`; 158 GEMV-class tensors exceed rel-L2 1e-2 (up to 3.0e-2): the oracle's own Q8_0 activation quantization, the same tensors pass at <= 6.3e-5 in the forced `Q4X_ACT_Q8=1` run; `indexer_q` x12 differs by the oracle's BF16 activation rounding (exact in the parity mode) |
| free-running, `Q4X_ACT_Q8=1` | layers 0-1 <= 3.5e-7 rel-L2; first failure `hc_mixed-2.dup1` 2.1e-4 (a Q8 rounding flip), router near-tie flips from layer 3 (p10-p11 gaps 7e-6, 2.6e-5); `l_last-47` 8.7e-2, logits 6.5e-2 |
| free-running, default | `l_last-47` 9.2e-2, logits 6.4e-2 |
| llama.cpp `-ub 512` vs `-ub 1` | first failure `hc_mixed-2.dup1` 2.1e-4, router 250/384, `l_last-47` 8.1e-2, logits 6.1e-2 |

The free-running drift of our engine equals llama.cpp's drift against itself. The per-op
checks (forced inputs) are the ones that can expose an engine bug; DESIGN 5.1 says the bar
cannot be stricter than llama.cpp's agreement with itself.

## Re-scored with the corrected table (P0, 2026-11-23)

The table above used DESIGN 5.3 as first written. DESIGN-v2b 7.2 corrected it (task P0;
the table now lives in `docs/QWEN4EXP.md`, "Parity tolerances", and in
`tools/qwen4exp_compare.py`). **`Q4X_ACT_Q8=1` is the parity mode and the gate in every task;
default-mode (f32 activation) compares are diagnostic only.** Same dumps, no engine or oracle
change; the forced rows are the `s1-q4x-fq8b` / `s1-q4x-fdefb` runs, on which the old tool
reproduces T2.2's 9 and 170 failures exactly. Output: `s1-rescore-p0.txt`.

| Run | Columns | Result |
|---|---|---|
| forced, `Q4X_ACT_Q8=1` | gate | **1316/1316 pass** (largest GEMV rel-L2 6.26e-5 <= 1e-4); router 384/384 |
| forced, default | diagnostic | 1304/1316: only the 12 `indexer_q` (BF16 activation rounding, exact in parity mode); largest GEMV rel-L2 3.04e-2 <= 5e-2 |
| free-running, `Q4X_ACT_Q8=1` | gate (`--free`) | **pass**: `l_last-47` 8.66e-2 <= 1.25 x 8.08e-2 = 1.01e-1, logits 6.46e-2 <= 1.25 x 6.06e-2 = 7.57e-2; router 255/384, 0 outside the p10-p11 < 1e-3 escape |
| free-running, default | diagnostic | `l_last-47` 9.20e-2, logits 6.36e-2, router 214/384; under the gate column it fails (the top-10 set of token 4 at layer 24 differs with p10-p11 = 1.33e-3) |
| llama.cpp `-ub 512` vs `-ub 1` | gate (`--free --rechunk`) | pass (1.0x of its own drift by construction); router 250/384, 0 outside the escape |

`s1-oracle-self-drift.json` is the `--json` report of the oracle `-ub 512` vs `-ub 1` compare,
trimmed to `l_last` and logits: the `--self-drift` input of the free-running gate.

## llama.cpp CPU vs Vulkan (P1, 2026-11-23)

The same pinned llama.cpp (`e6d624b9a`) built with Vulkan (SDK 1.4.357.1, out of tree, checkout
untouched; build in `tools/qwen4exp_oracle/README.md`), run by `qwen4exp_dump` on the RX 9070 XT
with `--device Vulkan0 -ngl 99 -ncmoe 48` (every routed expert on the CPU, the rest on the GPU),
`-t 6`, n_ctx 4096, `-ub 512`, the same S-set token ids, greedy, 32 tokens. The reference is the
CPU `-ub 512` run of the table above. `report.json` holds every pair under
`oracle_self_agreement` (labels `cpu-ub1`, `cpu-vulkan`, `vulkan-rerun`) and the resulting
`self_disagreement_floor`.

| Prompt | Vulkan vs CPU: first divergence | CPU top-2 there | Vulkan top-2 there | prompt argmax flips | prompt-pass logits rel-L2 (Vulkan / `-ub 1`) |
|---|---|---|---|---|---|
| S1 | 4 (CPU margin 0.685) | 271 13.394, 79420 12.709 | 1787 13.281, 271 12.103 | 0 | 5.94e-2 / 6.06e-2 |
| S2 | none (32/32) | | | 0 | 5.53e-2 / 5.42e-2 |
| S3 | none (32/32) | | | 0 | 4.60e-2 / 5.67e-2 |
| S4 | none (32/32) | | | 0 | 6.01e-2 / 5.08e-2 |
| S5 | 2 (CPU margin 0.213) | 11751 15.703, 561 15.490 | 561 15.964, 11751 15.524 | 0 | 7.55e-2 / 7.39e-2 |

- **S-set self-disagreement floor: 0.685** (was 0.610): the largest CPU top-2 margin at which two
  oracle runs disagreed, now S1 CPU vs Vulkan at token 4. Per comparison: `-ub 512` vs `-ub 1`
  0.610, CPU vs Vulkan 0.685. The Vulkan datum is not tighter than ub512/ub1 (DESIGN-v2b R8 does
  not trigger): same count of divergent prompts (2 of 5), the same S5 step, and prompt-pass
  logits drift of the same size (4.6e-2 to 7.5e-2 vs 5.1e-2 to 7.4e-2).
- At S1 token 4 Vulkan picks 1787, the CPU run's rank-3 token, 1.504 below the CPU top-1
  (`ref_gap_to_other_choice`). The CPU `-ub 1` run has 1787 at rank 2 there, and its top-1 logit
  is 2.05 lower than `-ub 512`'s. This step (right after `<|im_start|>`) is unstable in every
  oracle schedule.
- Prompt argmax: Vulkan never flips. The `-ub 1` run flips one prompt position (S3 pos 5, CPU
  margin 0.122): the oracle against itself fails the "prompt argmax equal at every position" part
  of the S-set rule that our engine meets.
- Determinism: a second Vulkan pass of all five prompts gave byte-identical `tokens.json`,
  `logits_top5.json` and `result_output.bin`.
- The patched dump tool with `--device none` reproduces `s5-oracle-cpu-g32` byte for byte
  (`tokens.json`, `logits_top5.json`, `result_output.bin`), so the CPU path is unchanged.
- Cost per Vulkan run: 2:09-3:15 wall (load 1.5-3 min from the NVMe), decode about 2 tok/s,
  peak RSS 13.4-14.0 GB (file-mapped model pages) inside the 14 GiB stage cap. VRAM (sysfs,
  all processes, 0.5 s sampler): 7.43-7.45 GB total in five runs (desktop and idle servers
  1.32 GB, so about 6.1 GB for llama.cpp, 1.0 GB of it the compute buffer), 8.42 GB in the
  first run (S5 a; no other GPU stage in its window; the extra 1 GB is not explained). All are
  within the 14.5 GB device limit. The sampler starts before the GPU lock is taken. The
  windows of S4 a and S1/S2/S4 b also covered other lanes' engine jobs queued ahead of ours
  (`rocm-stage-q2-*`, `rocm-stage-s4-*` in the user journal), so their peaks (13.9-14.98 GB) are
  not llama.cpp's.

## Regenerate

Paths: `M` = split 1 of the Q8_0 GGUF, `D=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps`
(oracle and engine dumps live there, never in the repo), `WT` = this worktree.
The scripts used are in `$D/sset-prompts/` (`run-oracle.sh`, `run-oracle-ub1.sh`,
`run-engine.sh`, `run-sset.sh`); the prompts' ids are in `$D/sset-prompts/s*.ids`.

1. Token ids (vocab only), for each prompt text `sN.txt`:
   `WRAP llama-tokenize -m $M -f sN.txt --ids --log-disable --device none -t 6`, with
   `WRAP` = `flock .../oracle.lock systemd-run --user --scope -q -p MemoryMax=14G -p MemorySwapMax=0 -- nice -n 10 ionice -c 3`.
2. Oracle, per prompt (about 4 min each):
   `WRAP qwen4exp_dump -m $M --ids <ids> --out sN-oracle-cpu-g32 --n-gen 32 --filter '<5.3 list>' --filter 'ffn_moe_probs-[0-9]+$' --device none -t 6`;
   S1 with the raw projections for `Q4X_FORCE`: add `--filter '(beta|alpha|Qcur_full|indexer_k_raw)-[0-9]+$'`,
   `--out s1-oracle-cpu-x --n-gen 1`. Self-agreement: the same with `-ub 1 --out sN-oracle-cpu-ub1`.
3. Engine, per prompt and mode, twice (never at the same time as an oracle run):
   `gpu-test.sh t22-<name> 1800 /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 Q4X_VRAM_GB=8 Q4X_RAM_GB=5 Q4X_ACT_Q8=<0|1> $WT/build-hip/ntransformer -m $M --token-ids <ids> -n 32 -t 0 --dump-logits $D/sN-q4x-<name>.logits.f32`.
   Per-layer dumps: add `Q4X_DUMP=$D/s1-q4x-<name>`; forced inputs: also `Q4X_FORCE=$D/s1-oracle-cpu-x` with `-n 1`.
4. This report:
   ```
   python3 tools/qwen4exp_parity.py --out A.json --mode Q4X_ACT_Q8=1 --run sN:$D/sN-oracle-cpu-g32:$D/sN-q4x-q8r1.logits.f32:$D/sN-q4x-q8r2.logits.f32 ...
   python3 tools/qwen4exp_parity.py --out B.json --mode default --run sN:...defr1...:...defr2... ...
   python3 tools/qwen4exp_parity.py --out report.json --merge A.json B.json --oracle-self sN:$D/sN-oracle-cpu-g32:$D/sN-oracle-cpu-ub1 ...
   python3 tools/qwen4exp_compare.py $D/s1-oracle-cpu-x $D/s1-q4x-<run> [--act-q8] [-q]
   python3 tools/qwen4exp_compare.py $D/s1-oracle-cpu-x $D/s1-oracle-cpu-ub1 --act-q8 --rechunk -q
   ```
5. Re-score (P0): `R=$D/s1-oracle-cpu-x`, `C="python3 tools/qwen4exp_compare.py"`,
   `SD=docs/benchmarks/parity/2026-11-22/s1-oracle-self-drift.json`:
   ```
   $C $R $D/s1-q4x-fq8b --act-q8 -q
   $C $R $D/s1-q4x-fdefb -q
   $C $R $D/s1-q4x-frq8 --act-q8 --free --self-drift $SD -q
   $C $R $D/s1-q4x-frdef --free -q
   $C $R $D/s1-oracle-cpu-ub1 --act-q8 --rechunk -q --json self.json   # trimmed to l_last/logits -> $SD
   ```
6. CPU vs Vulkan (P1): `$D/sset-prompts/run-oracle-vulkan.sh a s1 s2 s3 s4 s5` (each run through
   `STAGE_MEM=14G gpu-test-mem.sh ... /usr/bin/ionice -c 3 qwen4exp_dump ... --filter 'result_output$'
   --device Vulkan0 -ngl 99 -ncmoe 48 -t 6`), the same with `b` for the rerun, and
   `run-oracle-vulkan.sh cpucheck s5` for the CPU check. Then rewrite the oracle-self section of
   this report (the modes stay as they are):
   ```
   python3 tools/qwen4exp_parity.py --out report.json --update report.json \
       --oracle-self sN:$D/sN-oracle-cpu-g32:$D/sN-oracle-cpu-ub1:cpu-ub1 ... \
       --oracle-self sN:$D/sN-oracle-cpu-g32:$D/sN-oracle-vulkan-a:cpu-vulkan ... \
       --oracle-self sN:$D/sN-oracle-vulkan-a:$D/sN-oracle-vulkan-b:vulkan-rerun ...
   ```
