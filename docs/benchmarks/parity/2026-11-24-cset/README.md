# P3 C-set: ubatch-invariant prefill logits (RX 9070 XT, 2026-11-24)

Row P3 of DESIGN-v2b (section 6, invariant I6 of DESIGN-v2: chunked = single-shot, bitwise). The
prefill chunk (`Q4X_PREFILL_CHUNK`) is set to 1, 3, 64, 2048 and 8192 on both model files. Every
prompt position's logits must be bit-for-bit equal across the five runs.

## Exact mode: `Q4X_PREFILL_EXACT=1`

Two things made Q8a/Q8b's batched prefill bits depend on the chunk:

1. hipBLAS/cuBLAS choose their GEMM kernel by shape. A dense GEMM has N = chunk tokens, and an
   expert GEMM has N = the tokens the chunk routes to that expert. Different chunks therefore pick
   different kernels, and a token's dot products get different rounding.
2. The prefill CPU share (Q8b, default 1) assigns lanes from each chunk's routing counts
   (experts routed by at most 8 of the chunk's tokens). The CPU lane rounds differently from the
   FP16 GPU path.

With `Q4X_PREFILL_EXACT=1` (default 0), every `PrefillGemm` call (FP16 GemmEx and the F32 SGEMM)
runs in column tiles of exactly `kPrefillExactTile` = 32 tokens. Full tiles read and write in place.
A partial last tile copies its rows into padded scratch, runs the same 32-token call with the same
ldc, and copies its rows back. Each call site therefore shows the library a single shape, whatever
the chunk. The CPU share is forced to 0.

The other per-chunk steps were already independent of the chunk:
- Attention (`k_attn` is documented and built bitwise independent of its query tile).
- The GDN scan (sequential per token), the norms and the router (per row).
- The ordered reduce (k order, I4) and the head (per row, decode kernels).

The new runs confirm this.

The default arithmetic is unchanged. The final binary with `Q4X_PREFILL_EXACT` unset runs the same
code path as before, and the parity hashes below are unchanged.

## Results (`cset.json`)

Budgets: `Q4X_VRAM_GB=8 Q4X_RAM_GB=5 Q4X_MISS_SPLIT=gpu Q4X_DEVICE_MAX_GB=14.45`, STAGE_MEM=16G,
`ionice -c 3`, `-n 1 -c 4096 -t 0`. The box was loaded (three fanout lanes, load average 7-16).
The binary is `aec13e3`. Each run streams `--dump-logits` through a fifo into `poshash.py`, which
records a sha256 per position, a sha256 of the whole stream and the count of non-finite values.

| File | Prompt | Chunk 8192 | 2048 | 64 | 3 | 1 |
|---|---|---|---|---|---|---|
| IQ2_XS (ISTA) | L1, 2,333 ids (past the QSA threshold 2051) | `2c5a707838ad1202` (1 chunk) | `2c5a707838ad1202` (2048 + 285) | `2c5a707838ad1202` (37 chunks) | `2c5a707838ad1202` (778) | `2c5a707838ad1202` (2,333) |
| Q8_0 | P512, 512 ids | `2a85b90365d3e855` (1 chunk) | `2a85b90365d3e855` (1 chunk) | `2a85b90365d3e855` (8 chunks) | `2a85b90365d3e855` (171) | `2a85b90365d3e855` (512) |
| IQ2_XS | S3, 20 positions (smoke) | | | | `1e8f4458e97939d5` (chunk 19 also) | `1e8f4458e97939d5` |

All values are finite. On Q8_0, chunks 2048 and 8192 are both single-shot because the prompt has
512 tokens. The 2048-vs-8192 split is exercised on IQ2_XS L1, where it also crosses the QSA
selection path (positions past 2051 run K23 + K20 per row).

The same exact-mode run repeats across processes: a second IQ2_XS L1 chunk-8192 process gives
`2c5a707838ad1202` again.

The check bites in two ways:
- Default arithmetic with the share forced off (`Q4X_PREFILL_CPU_SHARE=0`, no tiles), IQ2_XS S3:
  chunk 3 gives `eb979fec5ba7819c`, chunk 19 gives `ea3732c503f28dd6`, and they differ from
  position 0 (`smoke-default.json`).
- Mutant: the partial tile is called with N = its row count instead of 32 (in bounds). IQ2_XS S3
  chunk 19 then gives `3c9825058c4dbd73` and chunk 3 gives `eb979fec5ba7819c`, so
  `cset_compare.py` exits 1. The mutant was reverted, and the final binary is byte-identical to the
  one that produced the table.

Parity mode is unchanged. S1 with `Q4X_ACT_Q8=1` (token by token, `-n 32`) gives Q8_0
`12429824f2e34af5` and IQ2_XS `6016aeec93501ea8`.

## Cost (indicative only)

These numbers are not an interleaved A/B: one or two processes ran on a loaded box. On IQ2_XS L1
as a single chunk of 2,333 tokens, the prompt took:
- default arithmetic, share 0: 12.11 s;
- exact mode: 14.20 s and 14.94 s.

That is about 17-23 % slower. The cost comes from extra GEMM calls (32-token N) and the padding of
experts that few tokens route to. Exact mode is opt-in, so the default prefill speed is untouched.

## Reproduce

```
bash run.sh <name> <q8|iq2> <ids file> <binary> Q4X_PREFILL_EXACT=1 Q4X_PREFILL_CHUNK=<c> [budgets]
python3 cset_compare.py cset.json iq2-l1=<c8192.json>,<c2048.json>,... q8-p512=...
```

`run.sh` needs the box's `gpu-test-mem.sh` wrapper. `poshash.py` and `cset_compare.py` use only the
Python standard library.
