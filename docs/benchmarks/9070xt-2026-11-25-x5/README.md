# Lane x5 (Phase 3B wave 5): IQ2_XS P512 prefill, Box A2, 2026-11-25

Commits: 25fc040, 5781025, 617b72b, c144ab4 on `feature/q4x-p3w5-x` (from d0616d2). Final binary
`dumps/x5/ntransformer-x5f` (sha256 `2d0f51973b4d4fba`, c144ab4; x5e `fc64401cf71c4baf` = 617b72b); d0616d2's code is `dumps/q12/ntransformer-gate2` (`dfb06aa02777882d`, Q12's gate binary).

**Status: the timed gate was not run.** The clean-box flag (`qwen38-engine/CLEAN_BOX`) did not appear during the
lane. `cycles.sh` (cycle 0 + 6 cycles, Strata interleaved, the order flipped per cycle) is armed as unit
`x5-cycles` and waits for the flag before each session. Every number below comes from correctness and profile
sessions at `ionice -c 3`, n = 1, while other lanes used the box. Use them for attribution, not for the gate.

## Profile: where P512's time went (d0616d2, gate budgets)

One IQ2_XS session (prompts.json; a warm-up pass, then the measured pass). The P512 chunk took 5.9 s:
- 5.4 s of that was SSD wait. The drive read 15.0 GB with 6 readers.
- Router sync took 0.29 s. GPU compute is hidden under the SSD wait.
- The chunk touched 12,536 experts: 261 of 512 per layer. VRAM served 1,792, the RAM arena about 380, and the
  SSD the rest (about 10,360 reads, 9,118 of them next-layer prefetches).

VRAM holds 5,025 slots and the arena 7,239, so 12,264 in all. That is about the size of the prompt's union.

Cause: every prompt miss was admitted like a decode step's miss. It took a VRAM slot, the victim went down to the
arena, and that evicted an arena entry. The predicted prefetches also went into the admission part. This is an
LRU scan bigger than the cache, so each layer found almost nothing the earlier layers had left.

Strata, for comparison (`expert_source.cpp`, its session logs):
- Its prompt path borrows cache slots as a staging ring and leaves the RAM copy alone.
- Its reads go through Linux AIO at depth 256, and it merges windows that touch (consecutive experts of a role)
  into one request.
- Per request it reads 12.4 GB for P512 plus 128 decode tokens. Its counters do not split the prompt from the
  decode. A Strata session with `max_new 1` would measure the prompt alone; it was not run, because the flag
  never appeared.

## Changes and their effect (ionice idle, n = 1, IQ2_XS P512 measured pass)

| variant | tier | P512 prompt | read | VRAM / RAM / SSD experts | SSD wait | decode S1 / S2 / P512 |
|---|---|---|---|---|---|---|
| d0616d2 (6 readers, admission) | 5025 | 5.88 s | 15.01 GB | 1792 / 9498 / 1246 | 5.39 | 22.40 / 16.65 / 19.13 |
| + plan readers 16 (`Q4X_PREFILL_ADMIT=1`) | 5025 | 4.88 s | 15.01 GB | same | 4.35 | 22.46 / 16.79 / 19.38 |
| + stream batches | 5025 | 3.87 s | 11.86 GB | 2075 / 9470 / 991 | 3.43 | 21.85 / 16.35 / 18.57 |
| + merged reads (x5b) | 4679 | 2.90 s | 12.24 GB | 1931 / 9587 / 1018 | 2.38 | 20.83 / 15.72 / 17.94 |
| x5b with `Q4X_READ_MERGE_KB=0` | 4679 | 4.05 s | 12.27 GB | same | 3.58 | 20.39 / 15.58 / 17.53 |
| + predict-min 2 (x5c) | 5025 | 2.64 s | 10.70 GB | 2075 / 8927 / 1534 | 2.09 | 21.81 / 16.14 / 18.72 |
| keep 0 (x5d) | 5025 | 2.66 s | 10.70 GB | 2075 / 8927 / 1534 | 2.04 | 21.26 / 16.00 / 18.44 |
| keep 1 | 5025 | 2.69 s | 10.82 GB | 2020 / 8954 / 1562 | 2.10 | 21.49 / 16.45 / 18.93 |
| **keep 2 (the default, x5e)** | 5025 | 2.69 s | 10.89 GB | 2000 / 8962 / 1574 | 2.16 | 22.18 / 16.42 / 19.07 |
| keep 8 | 5025 | 2.83 s | 11.24 GB | 1848 / 9059 / 1629 | 2.21 | 22.30 / 16.62 / 19.64 |
| d0616d2 again (same hour as keep 0-8) | 5025 | 5.93 s | 15.01 GB | 1792 / 9498 / 1246 | 5.38 | 22.57 / 16.71 / 19.23 |

Notes on the table:
- "RAM" counts the arena hits plus the consumed prefetches.
- Other variants did not help:
  - 32 / 64 readers: 3.4 / 3.2 s unmerged, 3.5 s merged.
  - An arena profile part (`Q4X_RAM_PROFILE_PCT` 50 / 90): 3.80 / 3.54 s, and decode got much worse (S2 14.3 / 11.9).
  - predict-min 3: 2.61 s, but decode was lower in that session.
- The profile ranking hardly predicts this prompt. With 90 % of the arena profile-ranked, about 46 % of the
  profile experts were routed, while a random 51 % of experts are.
- Drive probe (`rdprobe`, scratch, O_DIRECT, busy box, 16 threads): one 516 KiB part per request 2.29 GB/s;
  2 parts merged 2.81; 4 parts 3.62; 8 parts 3.92 GB/s. 64 threads with single parts: 2.62 GB/s.

Expected gate position. 2.69 s is 190 tok/s. Q12's Strata medians were 198 (b) and 206 (a), so this is about
0.96x / 0.92x, before the clean box and normal I/O priority. **Not shown.**

## Q8_0 (P1chat76 + S1; ionice idle, n = 1)

| binary | P1 prompt | read | decode P1 / S1 |
|---|---|---|---|
| x5d (stream, keep 8) | 7.68 s | 39.1 GB | 4.46 / 3.63 |
| d0616d2 | 8.76 s | 45.9 GB | 4.72 / 3.84 |

Q12's Strata (c) P1 median was 9.66 s, so 7.68 s would be 0.80x, right at the 0.8 bound. Q8_0 decode after that
76-token prompt is 5 % lower than d0616d2's. Admitting the prompt's experts helped its decode: the VRAM tier is
only 1,196 slots, and the prompt reads 39 GB. On x5e (keep 2) P1 took 7.36 s with decode 4.35 / 3.58. With `Q4X_PREFILL_ADMIT=1` it took 8.09 s with decode
4.35 / 3.57: the same decode. So the stream batches are not the cause. Q12's attribution c133 showed the cause:
16 readers cost Q8_0 decode 5-8 % (4.46 / 3.60 against 4.70 / 3.93). c144ab4 gives experts above 3 MB (Q8_0) 6
readers again. Unmeasured at the lane's end: `prof11.sh` was queued.

Same hour and tier (4,852 slots), IQ2_XS: x5e took 2.73 s for P512, d0616d2 5.94 s. Decode S1 / S2 / P512 was
21.57 / 16.13 / 18.85 against 21.47 / 16.12 / 18.44.

## Correctness (`acc.sh`, ionice idle, Q12 accept.sh's configuration)

| check | result |
|---|---|
| parity Q8_0 S1 `Q4X_ACT_Q8=1` | `12429824f2e34af5` (recorded) |
| parity IQ2_XS S1 `Q4X_ACT_Q8=1` | `6016aeec93501ea8` (recorded) |
| Q8_0 default S1, x5 = d0616d2 | `8d9975f7ad2ca7e9` both |
| IQ2_XS default S1, x5 = d0616d2 = admit = tier 4 GB | `1ad33de3050e6c35` all four |
| IQ2_XS default P512 (1 token), x5 = d0616d2 = admit | `2cffeb09ff8cbadd` all three |

Generated text: over all 21 bench sessions of this lane (both binaries, every variant, tiers 4679-5025, warm-up and measured passes) each prompt has one gen_hash (IQ2_XS S1 / S2 / P512, Q8_0 P1chat76 / S1). The sha rows above are for the first binary (`ntransformer-x5`: readers + stream batches); `acc-x5d.out` re-runs them on the final code if the GPU queue allows. ctest
`test_q4x|test_moe|test_quant` on HIP: 20/20, at 25fc040 and again at 5781025. Mutants (each reverted):
- end_layer keeps staged experts in VRAM: caught (I3 scan).
- Stream RAM hits moved out of the arena: caught by four [stream] checks.
- Merges across gaps: caught by the [merge] gap check.

## Files

- `run.sh`: one session per arm (ours / d0616d2 / Strata).
- `cycles.sh`: the timed gate, which waits for the flag.
- `summarize.py`: medians, ratios and gate verdicts from the cycles.
- `acc.sh`: the sha checks.
- `prof*.sh`: the profile units above.
- `proftable.py`: this table, rebuilt from the session logs in `qwen38-engine/dumps/x5`.
