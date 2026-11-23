# qwen4exp L-set parity against llama.cpp CPU, 2026-11-23 (P2)

DESIGN-v2b task P2: a 2,333-token prompt that crosses the QSA threshold on the engine's
token-by-token path, in the parity mode `Q4X_ACT_Q8=1`, against llama.cpp on CPU. From
position 2051 on, a full-attention layer attends to the top 512 pools of 4 tokens instead of
every cell. Tolerances: `docs/QWEN4EXP.md`, "Parity tolerances".

- Engine: ntransformer `feature/q4x-p3-p02` at `1cae483` (HIP build, RX 9070 XT, ROCm 10.2).
  The prompt is fed one token per step. Settings: `Q4X_ACT_Q8=1`, expert tiers
  `Q4X_VRAM_GB=8` / `Q4X_RAM_GB=5`, n_ctx 4096.
- Oracle: llama.cpp `e6d624b9a`, CPU only (Ryzen 5 8600G, 6 threads), `tools/qwen4exp_oracle`
  dump tool, run once through `oracle-run.sh`.
- Model: `Qwen3.8-Flash-Next-Q8_0` (unsloth, 6 splits). Greedy decoding, token ids on both sides.

## Prompt

`tests/data/q4x_lset_l1.ids` (2,333 ids, sha256 `2058308113d62be1...`). It joins the sections
of the T0.4 routing-trace prompt (`docs/QWEN4EXP.md`, "Trace"), in this order:

1. English prose, 1,028 ids (`README.md` bytes 250-2850 at `6c342f4`)
2. `\n\n`
3. Spanish prose, 469 ids (Don Quijote I.1, public domain)
4. `\n\n`
5. Python code, 754 ids (`tools/qwen4exp_compare.py` bytes 0-2400 at `6c342f4`)
6. `\n\n`
7. The opening of the hand-written chat, 79 ids: the system turn, the first user turn and
   `<|im_start|>assistant\n`. The generated tokens are therefore the assistant's reply.

## Oracle schedule (deviation from the brief)

The brief asked for one oracle run at `-ub 1`. A pure `-ub 1` run of this prompt measured
10-13 s per token on this box. The full 2,341 steps would have taken about 6.5 h while holding
the GPU lock that every lane shares, so the run was stopped after about 65 tokens.

The run used instead:
- positions 0-2047 go in four `-ub 512` chunks;
- every position from 2048 on goes one token per `llama_process` call (`--ub1-from 2048`, added
  to the dump tool). This covers all 282 QSA positions (2051-2332) and the generated tokens.
- Wall time: 71.6 min, peak RSS 9.4 GB.

One-token calls in an `n_ubatch` 512 context are the `-ub 1` path bit for bit. S1 run with
`-ub 512 --ub1-from 0` reproduced T2.2's pure `-ub 1` dump byte for byte: all 1316 tensors,
the generated ids, and the top-5 logits at all 11 positions.

## Results

| Check (DESIGN-v2b P2) | Result |
|---|---|
| First 8 generated tokens equal to the oracle | **yes**: `[248068, 198, 760, 1156, 369, 9859, 3315, 781]` (`<think>\nThe user is asking whether they`). The oracle's top-2 margins are 18.5, 12.7, 9.0, 12.8, 3.2, 15.2, 1.38 and 6.7, so this continuation is not near a tie. |
| No NaN | **0** non-finite logits over 2,340 positions (free run); 0 over 2,333 (forced run) |
| QSA selection vs the oracle's `indexer_score`, positions 2051-2332, forced inputs | **3384/3384** (position, layer) top-512 pool sets equal on all 12 QSA layers |
| QSA selection, free-running (diagnostic) | 763/3384 equal. Sets differ by at most 3 pools at layer 3 and up to 34 at layer 39; the scores drift with the residual stream (`indexer_score` rel-L2 3.6e-3 at layer 3, 3.0e-2 at layer 47) |
| Per-op compare on the QSA layers, forced inputs (`l1-compare-forced.txt`) | **129/132** tensors pass. Every Q/K/V/Wo GEMV is bitwise equal to the oracle; `indexer_k_raw` is within 1.1e-7. Qcur, normed K, `indexer_q` and both attention outputs are within max-abs 5.5e-6 x max\|ref\|. The 3 exceptions are `indexer_score` at layers 3, 23 and 43 (see below) |
| Engine timing | prompt 970 s (0.416 s/token, 2.41 tok/s), decode 0.56 s/token |

Prompt-position argmax (free-running) differs from the oracle's at 105 of 2,333 positions. In
80 of the 105 our token is the oracle's own runner-up; the median oracle margin at a flip is
0.15 and the largest 2.27. The oracle disagrees with itself in the same region. The same prompt
at `-ub 256`, where every position takes the batched path, compared with the run above:
- positions 0-2047, batched on both sides: 0 flips;
- positions 2048-2332, batched against one-token calls: 9 flips, margins up to 2.23;
- ours (token by token against one-token calls) in 2048-2332: 12 flips, margins up to 1.34;
- the `-ub 256` run generated the same 8 tokens.

The S-set rule "prompt argmax equal at every position" therefore does not carry over to long
prompts: llama.cpp does not meet it against itself here.

### The three `indexer_score` exceptions

Each exception comes from a single pool, and every QSA row that sees that pool inherits its
error:

| Layer | Pool | Tokens of the pool | Max-abs score error | Bound (1e-5 x max\|ref\|) |
|---|---|---|---|---|
| 3 | 139 | 556-559 | 3.6e-4 | 1.3e-4 |
| 23 | 352 | 1408-1411 | 1.35e-3 | 1.7e-4 |
| 43 | 211 | 844-847 | 2.9e-4 | 1.7e-4 |

- Every other pool in the 12 layers is within 1.2e-4. Pools 512-582, which the oracle formed
  on the one-token path, are within 5.0e-5.
- All three pools were formed by the oracle inside a 512-token chunk, the part of this run that
  is not on the `-ub 1` path.
- The size of the error is consistent with a one-ulp F16 difference in one element of the
  pooled key, while the forced raw keys and every other op agree to f32 rounding.
- Our pooled keys follow the decode path (members read back from the F16 cache). The most
  likely cause is therefore the oracle's batched pooling. This is not proven: settling it needs
  a `-ub 1` oracle up to token 1411, or the batched-prefill rerun of the L set in Q8c.
- None of the three changes a selection: the forced sets are 3384/3384 equal.

## Files

| File | Content |
|---|---|
| `report.json` | Prompt sha, both token streams with the oracle's margins, the logits sha256 of our free run, the prompt-argmax flips (ours and the oracle's `-ub 256` self comparison), QSA selection per layer (forced and free-running), per-op results of the forced run, and the parity tool's per-position top-5 from position 2040 on |
| `l1-compare-forced.txt` | `qwen4exp_compare.py --act-q8 --rechunk --allow-missing` of the forced run, the 12 QSA layers in 4 parts |
| `l1-compare-free.txt` | the same compare on the free run (`indexer_score` only, `--free`: diagnostic) |

## Checks of the checks

- Mutation: in a scratch copy of the forced dump, the best and the worst pool scores of layer
  19 at position 2200 were swapped. The compare fails at `indexer_score-19` on both the values
  and the QSA rule (`QSA top-512 pools differ outside the near-tie escape at positions [2200]`,
  exit 1). The first form of the near-tie rule excused this swap, because the row's own large
  error widened the escape; it was replaced before this artifact was made.
- Regression: S1 at `Q4X_ACT_Q8=1`, 32 tokens, with `Q4X_DUMP` on, on this branch:
  - logits sha256 `12429824...`, equal to T2.2's;
  - all 1316 dump files byte-identical to T2.2's `s1-q4x-frq8`.
- `ctest -R test_q4x` on HIP: 7/7 pass.

## Regenerate

`D=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps`. The scripts are in
`$D/lset-prompts/`, and all dumps stay there, never in the repo.

1. Oracle: `run-oracle-ub1.sh`. It first runs the S1 `--ub1-from 0` check, then the L dump
   `l1-oracle-cpu`: `-ub 512 --ub1-from 2048 --n-gen 8`, filtered to `hc_mixed`,
   `Qcur_full`, `Qcur`, `Kcur`, `Vcur`, `indexer_k_raw`, `indexer_q`, `indexer_score`,
   `attn_pregate`, `attn_gated` and `attn_output` of layers 3, 7, ..., 47 (4.6 GB). It uses the
   dump tool built from this tree into `q4x-oracle-p02-build`. The oracle self comparison is
   `run-oracle-ub256.sh`.
2. Engine: `run-engine.sh free` runs 8 tokens with `--dump-logits` and
   `Q4X_DUMP_FILTER=^indexer_score-...`. `run-engine.sh forced` adds
   `Q4X_FORCE=$D/l1-oracle-cpu` with a dump filter on the QSA-layer op outputs.
3. Compare:
   - `python3 tools/qwen4exp_compare.py $D/l1-oracle-cpu $D/l1-q4x-forced --act-q8 --rechunk --allow-missing`
   - the same with `$D/l1-q4x-free --free`
   - `python3 tools/qwen4exp_parity.py --out p.json --mode Q4X_ACT_Q8=1 --first-equal 0 --late-margin 0.610 --run l1:$D/l1-oracle-cpu:$D/l1-q4x-free.logits.f32`

   This artifact ran the compare on 4 layer subsets in parallel, then merged the parts.
