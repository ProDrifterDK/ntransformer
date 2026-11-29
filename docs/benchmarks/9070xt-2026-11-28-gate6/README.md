# g8: gate 6, DESIGN-v2b section 10 after wave 7, equal-RAM rule per session, Box A2, 2026-11-28/29

Lane g8 (Phase 3B wave 3, gate 6). This is the first full gate after the wave-7 merge. Every section-10 row was
measured again, including op and oh, which gate 5 skipped.

## Merge

Tree `feature/qwen4exp` at dd36ac8 (gate 5) plus two merges, both without conflicts:
- 55d5f7c `feature/q4x-p3w7-x` (x7: e47be0d, 32 SSD readers by default; docs 61c14cb).
- 87ac469 `feature/q4x-p3w7-y` (y7: 9a8d006 35bde10 b1b404e bcf4cb0, docs f7be897). y7 had already merged e47be0d
  (93d0343), so nothing came in twice.

The merged src, tests, include, tools, scripts and CMakeLists.txt equal y7's head bcf4cb0 (`git diff
feature/q4x-p3w7-y HEAD -- src tests include CMakeLists.txt tools scripts` is empty). With no merge resolution, there
is nothing for a merge mutant to bite, so this gate has none (gate 4 had two).

Binary: `build-hip/ntransformer` = `dumps/g8/ntransformer-g8`, sha256
`9da8305d545dee603bd3b0998d46aecca41ca7f05e9d36db512b2b7e1a3e73c1`. It differs from y7's `1bace0b8` only in the
embedded source paths (worktree `ntransformer-q4x` vs `ntransformer-q4x-p3w7-y`): the `strings` diff contains path
lines only.

Builds:
- `hip-build.sh`: rc 0, 0 warnings. The build was incremental: only wave 7's files and their tests rebuilt.
- `cuda-build.sh`: rc 0, compile only. Its only "warning" line is the container's no-driver notice.

## Result

| row (section 10) | gate 6 ratio | Gate 1 | Gate 2 |
|---|---|---|---|
| decode IQ2_XS no MTP vs (b), S1 / S2 / P512 | **1.028 / 1.336 / 1.005** | **pass** (gate 5: 0.985 / 1.350 / 0.874 MISS) | geomean 1.113 MISS (>= 1.3) |
| decode IQ2_XS planner MTP vs (a) | **0.953** / 2.195 / 1.038 | **MISS on S1** | geomean 1.295 MISS |
| decode IQ2_XS MTP depth 3 vs (a) | **0.950** / 2.185 / 1.034 | **MISS on S1** | geomean 1.290 MISS |
| decode Q8_0 vs (c), P1 / S1 / S2 / P512, equal RAM | 1.402 / 1.505 / 1.333 / 1.383 | pass (>= 1.2) | min 1.333 MISS (>= 1.5) |
| prefill IQ2_XS P512 vs (b) / (a) | **0.991 / 0.888** | **MISS** | MISS (>= 1.3) |
| prefill Q8_0 P1 time | 0.677 | pass | pass (<= 0.8) |
| determinism (ob oa op oc, 6 of 6) | 1 / 1 every arm and prompt | pass | pass |
| MTP exactness | parity-gpu A12 pass; default mode: oa = ob ids in all 18 requests, mtpdiv byte-identical | pass | pass |
| KL vs llama.cpp CPU | Q8_0 0.000099 / 0.000102, IQ2_XS 0.009146 / 0.009263 (Vulkan 0.011606 / 0.009530) | pass | pass |

Gate 1 is **missed on two rows**:
- IQ2_XS P512 prefill: 0.991 against (b), 0.888 against (a).
- The MTP decode row on S1: the planner's MTP gives 0.953, forced depth 3 gives 0.950.

The no-MTP decode row, which gate 5 missed on S1 and P512, passes on all three prompts. Gate 2 is met only by Q8_0
P1 prefill.

Medians, ranges and every arm are in `compare.md` / `compare.json` (gate 4, gate 5 and gate 6 row by row) and
`gate.json`.

## Window, box and drive

- CLEAN_BOX appeared at 2026-11-29 00:41:27. Main had rewritten the model files at 23:00-23:10
  (`dumps/rewrite-1128-2300.log`).
- Order of the window:
  1. drive probe gate6-start at 00:42;
  2. x7's timed.sh, 00:42-02:54, with its own probes;
  3. y7's timed.sh, 02:54-05:29, with its own probes;
  4. gate cycles 0-6, 05:29-07:27;
  5. post (split, best), 07:27-07:43;
  6. drive probe gate6-end at 07:43.
- Session counts:
  - 56 gate sessions, all rc 0.
  - 63 x7 lab sessions, one failed (rc 1: the hang below).
  - 63 y7 lab sessions, all rc 0.
  - 8 post sessions, all rc 0.
  - No duplicates. bonsai27b was inactive before and after every session.
- No cycle was flagged (gate 4's rule, `qwen4exp_bench.py --gate`), so the extra-cycle rule added none.
- **The desktop held more VRAM than in gate 5.** Before every session, sysfs showed 1.551-1.562 GB in use (gate 5:
  0.822, gate 4: 0.69). MemAvailable was 16.8-18.4 GiB. Our device cap counts the desktop, so our tiers were 9-10 %
  smaller than in gate 5: ob 5,282 slots (gate 5: 5,789), oa / op 4,625 (5,132), oc 1,246 (1,385), oh 5,839. Strata's
  tiers ignore the desktop and did not change (sb 6,588, sa 5,932, sc 1,541 slots in both gates). This explains why
  the MTP and Q8_0 absolute numbers fell against gate 5. For oa:
  - file MB/token: S1 40.3 -> 45.8, P512 62.4 -> 66.9;
  - VRAM hit: 0.768 -> 0.743 on S1;
  - decode: S1 32.76 -> 30.99 tok/s.
  The gated binary 2e21ae50 measured the same values tonight in both labs (oab 30.82, y7's oa 30.83), so the binary
  is not the cause. Device peaks: ob 14.318, oa 14.308, oc 14.142 GB.
- Equal RAM held in every measured gate session (`equal-ram.json`) and in every lab session of ours except the hung
  c4-oan, which wrote no JSON:
  - Strata (b) and (a) built 10.00 GiB, so ours ran at 9.87 (9.939 GiB pinned);
  - Strata (c) built 8.93-8.94 GiB, so ours ran at 8.80-8.81 (8.878 GiB pinned).

Drive probes (x6's `drive.sh`, random O_DIRECT reads, IQ2_XS shard 1, GB/s at 520 KiB with 8 / 16 / 32 / 64 / 128
threads; then 2068 KiB with 16 threads):

| probe | 520 KiB | 2068 KiB |
|---|---|---|
| gate 4 end, 11-27 05:39 | 2.20 / 3.23 / 2.26 / 2.24 / 2.24 | 3.72 |
| gate 5 start, 11-28 01:38 | 3.26 / 3.44 / 3.31 / 3.11 / 3.07 | 5.93 |
| gate 5 end, 11-28 03:26 | 3.26 / 3.43 / 3.30 / 3.10 / 3.07 | 5.90 |
| **gate6-start, 11-29 00:42** | 3.30 / 3.47 / 3.66 / 3.71 / 3.10 | 6.03 |
| x7-ab-start 00:42 / x7-ab-end 02:53 | 3.30 / 3.48 / 3.34 / 3.14 / 3.16 and 3.30 / 3.86 / 3.34 / 3.13 / 3.11 | 6.01 / 6.03 |
| y7-start 02:54 / y7-end 05:28 | 3.30 / 4.19 / 3.35 / 3.13 / 3.12 and 3.31 / 3.47 / 3.34 / 3.13 / 3.10 | 6.02 / 6.02 |
| **gate6-end, 11-29 07:43** | 3.30 / 3.90 / 3.41 / 3.75 / 3.65 | 6.02 |

The drive state matches gate 5's (fast) and held through the window. In-run rates:
- Strata: sb 1.15 / 1.50 / 1.63, sc 3.52 / 3.58 / 3.79 GB/s (gate 5: 1.11 / 1.51 / 1.59 and 3.55 / 3.62 / 3.80).
- Ours, ob while waiting: 4.84 / 4.36 / 4.61 (gate 5: 2.12 / 2.23 / 2.19). This is y7's decode prefetch: ob now
  reads 59.8 / 97.3 / 90.9 MB/token (gate 5: 34.2 / 59.9 / 56.0) while it waits 12.4 / 22.3 / 19.7 ms/token
  (16.1 / 26.9 / 25.5).

## Rows against gate 5 (`compare.md`)

- **No-MTP decode.** Ours: S1 24.94 -> 26.37, S2 19.21 -> 20.26, P512 19.34 -> 20.79 tok/s, on 9 % fewer VRAM slots.
  Strata (b): S1 25.33 -> 25.66, S2 14.23 -> 15.16, P512 22.13 -> 20.69 (P512 range 18.94-22.38). Ratios moved
  0.985 / 1.350 / 0.874 -> 1.028 / 1.336 / 1.005.
  - y7's prefetch default explains the gain: in y7's lab, yb / ob was 1.108 / 1.096 / 1.122, beyond noise.
  - The P512 row also moved because Strata's P512 median is lower tonight.
  - The geomean (1.113) stays below 1.3.
- **MTP decode (op, oa).** Ours fell about 4-5 % because of the tier, as shown above: S1 32.76 -> 30.99 (oa),
  P512 25.61 -> 24.53. Strata (a) S1 is 32.61 with a range of 24.66-37.66, the widest of any arm. The S1 row is
  0.95 (gate 5's depth-3 by-product 0.947; gate 4 1.173). y7 leaves MTP plans on the old reads, so wave 7 did not
  change these rows (ya / oa 1.007 / 1.010 / 1.006, noise).
- **P512 prefill.** Ours (ob) 215.76 -> 220.41 tok/s, (oa) 203.30 -> 207.75. Strata (b) 225.85 -> 222.43, (a) 238.60
  -> 233.87. Ratios 0.955 -> 0.991 (b) and 0.852 -> 0.888 (a): closer, still missed. x7's 32 readers gave +3.2 % (plain)
  and +4.1 % (MTP) in its lab, beyond noise. The remaining gap is prompt bytes (x7: about 9.5 GB ours vs 6.1 GB
  Strata).
- **Q8_0 decode.** 1.465 / 1.609 / 1.335 / 1.451 -> 1.402 / 1.505 / 1.333 / 1.383. Ours fell 1-6 % with the tier
  (1,385 -> 1,246 slots); Strata (c) was unchanged. Each row passes Gate 1; the minimum (S2) stays below Gate 2.
- **Q8_0 P1 prefill.** 6.00 -> 5.95 s, ratio 0.684 -> 0.677.
- **HC_Q8 (oh, labelled, not gated).** 1.273 / 1.260 / 1.012.

## The lanes' timed A/Bs (same window, the lanes' own scripts, unchanged)

Cycle 0 is discarded, cycles 1-6 are measured, and every pair runs Strata first with equal RAM. "Beyond noise" means
the ranges are disjoint (`lab-x7.json`, `lab-y7.json`, `lanes-acceptance.json`).

**x7** (`ab.sh`; new 19f8b7be = e47be0d vs base 2e21ae50):

| | new | base | Strata | new / base | new / Strata |
|---|---|---|---|---|---|
| P512 prompt tok/s, plain | 217.66 [216.52-218.38] | 211.01 [209.43-212.09] | (b) 226.40 [213.43-230.53] | **1.032, beyond noise** | **0.961** |
| P512 prompt tok/s, MTP | 208.48 [206.43-209.02] n5 | 200.18 [199.39-200.82] | (a) 220.78 [217.47-245.46] | **1.041, beyond noise** | **0.944** |
| Q8_0 P1chat76 prompt s | 5.621 | 5.607 | (c) 8.630 | 1.002 (noise) | 0.651 |
| decode plain S1 / S2 / P512 | 23.77 / 18.47 / 18.52 | 23.75 / 18.46 / 18.49 | | 1.001 / 1.001 / 1.001 (noise) | |
| decode MTP S1 / S2 / P512 | 30.86 / 24.53 / 24.35 | 30.82 / 24.53 / 24.34 | | 1.001 / 1.000 / 1.000 (noise) | |
| decode Q8_0 P1 / S1 | 5.16 / 4.80 | 5.19 / 4.81 | | 0.996 / 0.998 (noise) | |

x7's acceptance:
- P512 prompt >= Strata (b) and (a): **missed** (0.961 / 0.944 in the lab; 0.991 / 0.888 in the gate).
- No other row regressed beyond noise: **met**.

**y7** (`cycles.sh` / `ab.sh`; y7 1bace0b8 vs gated 2e21ae50, `score.py`):

| | S1 | S2 | P512 | geomean |
|---|---|---|---|---|
| yb / sb (y7 plain vs Strata (b)) | **1.026** | 1.265 | **1.100** | 1.126 |
| ob / sb (gated) | 0.926 | 1.153 | 0.981 | 1.016 |
| yb / ob | 1.108 beyond noise | 1.096 beyond noise | 1.122 beyond noise | |
| ya / oa (MTP depth 3) | 1.007 noise | 1.010 noise | 1.006 noise | |
| yc / oc (Q8_0; P1 1.014) | 1.010 noise | 1.012 noise | 1.011 noise | |

y7's acceptance:
- No-MTP S1 and P512 >= 1.0x Strata (b): **met** (1.026 / 1.100 in the lab; 1.028 / 1.005 in the gate).
- The geomean against the 1.3 row: 1.126 in the lab, 1.113 in the gate. Reported; it is below 1.3.
- MTP and Q8_0 rows not lower beyond noise: **met**.
- y7's P512 prompt yb / sb was 1.021.

## A hang found in the window: x7ab-c4-oan

- **What happened.** One x7 lab session hung: the x7 binary, IQ2_XS with MTP depth 3, gate budgets. After the
  measured pass's S1 prefill (the last log line) the engine stayed silent for 40 minutes, and the stage's 2400 s
  limit stopped it (rc 1).
- **State while hung** (`/proc`, sampled at 02:14):
  - The main thread was running in user space (state R; 29 min of user time, 4.5 min of system time).
  - All reader threads waited on futexes, and the HIP event thread waited in kfd_wait_on_events.
  - The GPU was 7 % busy (the desktop's load).
  - So the host was spinning in a wait the GPU or the readers never satisfy.
- **No backtrace.** `kernel.yama.ptrace_scope=1` refuses gdb attaching to a process it did not start, and perf is not
  installed.
- **Scope so far:**
  - The other 6 oan sessions ran normally, as did all 7 oab sessions (the gated binary, 16 readers) and the merged
    binary's 14 MTP gate sessions (oa, op).
  - The x7 binary differs from the gated one only in the reader count (16 -> 32).
- **Watchdog.** For the rest of the window `watchdog.sh` was armed: it stops one of our stages after 300 s of log
  silence while its main thread spins, and saves the /proc evidence first. It never fired (`dumps/g8/watchdog.out`).
- **Repro after the window.** `hang-repro.sh` runs the oa arm with gdb as the stage's main process, so the backtrace
  is allowed, and sends SIGINT after 120 s of silence. Its result: see "Hang repro" below.

### Hang repro (after the window; `hang-bt.txt`, `dumps/g8/hang/`)

Each session is the gate's oa arm: IQ2_XS, MTP depth 3, gate budgets, warm-up pass plus one measured pass, ionice
idle, about 43 s. It runs under gdb, and the watcher stops it at the first hang.

| binary | readers | sessions | hangs |
|---|---|---|---|
| self-test (a scratch bash busy loop in place of the engine) | - | 1 | 1: the watcher fired and gdb printed the backtrace, so a hang cannot pass unseen |
| merged / deployed 9da8305d | 32 (default) | 20 + 20 | **0** |
| x7 19f8b7be (gated code + 32 readers) | 32 (default) | 7 | **1** (session 7, P512 measured-pass decode) |
| x7 19f8b7be | `Q4X_READERS=16` | 20 | 0 |

Including the window, the x7 binary hung 2 times in 14 MTP sessions at 32 readers. The merged binary hung 0 times in
54 MTP sessions: 40 repro, 14 gate (oa, op). The gated binary (16 readers) ran 7 oab lab sessions plus gates 4 and 5
without a hang, and the x7 binary at 16 readers ran 20.

**Where it hangs** (gdb, thread 1):

    sched_yield
    rocr::AMD::BlitSdma<true,false>::AcquireWriteAddress
    BlitSdma::SubmitCommand / SubmitLinearCopyCommand
    GpuAgent::DmaCopyOnEngine
    hsa_amd_memory_async_copy_on_engine
    hipMemcpyAsync
    nt::moe::ExpertStore::Impl::enqueue_h2d
    ExpertStore::Impl::begin_layer
    nt::q4x::Engine::Impl::window_batched
    window_decode
    run_bench

The other threads:
- the two ROCr async-event threads wait in `hsaKmtWaitOnMultipleEvents` (ioctl);
- all 32 reader threads wait in `Reader::Impl::worker` (pthread_cond_wait).

What this shows:
- The host is blocked submitting an H2D copy, because ROCr's SDMA ring has no free space. The ring does not drain:
  the GPU is idle, and no read is outstanding.
- So the SDMA engine is stopped on a packet whose dependency signal never completes. The H2D copies' only
  device-side waits are `order_first_h2d`'s `cudaStreamWaitEvent(copy_stream, v.demote_done | r.fence)`. `demote()`
  makes the D2H stream wait on `r.fence`. Both events are recorded on the two copy streams.
- The call comes from the batched MTP verify window (Q7d). Its `begin_layer` covers up to T x 10 experts and uploads
  every RAM hit at once (`enqueue_h2d`, 3 parts each).

**Not proven:** why the engine stops. Every wait the store issues points to work submitted earlier (host order), so a
plain cycle in the engine's own ordering is not visible in the source. The remaining suspects are HIP/ROCr-side: the
reuse of a re-recorded event's signal (`r.fence` is recorded on both copy streams), or both streams sharing one SDMA
ring.

Next steps for the owner:
- Repeat the x7 repro with `HSA_ENABLE_SDMA=0` (blit kernels instead of SDMA). If it still hangs, ROCr's SDMA queue
  is not the cause.
- Bound the number of H2Ds one `begin_layer` enqueues.
- Give `demote` and `finish_h2d` separate events instead of reusing `r.fence`.

Why the merged binary did not hang is open too. Its store and reader carry y7's changes (promotion, prefetch cap,
worker pick rule), which alter the H2D pattern. 0 in 54 against 2 in 14 is suggestive (hypergeometric p ~ 0.04), not
proof.

## Correctness on the merged binary (before the window; `corr.sh`, `dumps/g8/corr.out`)

- **ctest** `-R "test_q4x|test_moe|test_quant"` on HIP: 20/20 (`dumps/g8/ctest.out`), and 20/20 again inside x7's
  acc.sh (`dumps/g8/acc-x7/ctest.out`).
- **The lanes' own correctness acceptance**, their scripts unchanged, on the merged binary:
  - x7 `acc.sh`: 8/8 checks pass.
    - C1 parity: Q8_0 `12429824f2e34af5`, IQ2_XS `6016aeec93501ea8`.
    - C2 IQ2_XS default: S1 `6a48508206a61cdc`, P512 `f76e267c85963417`.
    - C4 Q8_0 default: `04c6fe8e573c34db`.
    - C5: Q4X_READERS=16 and the prefill / read traces give the 32-reader bytes on S1 and P512.
  - y7 `acc.sh`: 9/9 checks pass.
    - C1, C2 and C4 as above.
    - C5: Q4X_PREFETCH=0, Q4X_PREFETCH_INFLIGHT=0 and Q4X_READ_CHUNK_KB=0 give the default S1 bytes, and parity with
      prefetch off equals parity.
    - The default IQ2_XS runs show y7's path active ("next-layer prefetch on (decode reads in flight <= 2"; 2,017-2,560
      requests promoted).
- **g6's `accept.sh`** A1-A15, every recorded sha unchanged: 41/41 pass (`dumps/g8/accept.out`). This covers:
  - parity, and the token path `53cb28b3d00dbe34`;
  - the Q8_0 and IQ2_XS defaults across tier sizes;
  - PREFILL_Q8=0, the old f16 path, and chunk invariance `8953ad935b0dfcb7`;
  - x5's read options (A10 now runs Q4X_READERS=6 against the default 32);
  - the planner's MTP (op = oa = plain; its log says "MTP depth 3: predicted") and MTP in parity-gpu;
  - HC_Q8 equal to y6's bytes, x6's rank windows and traces, and PREFILL_CANCEL=0.
- **KL** (`kl.sh run gate par`, gate budgets): all 12 logits files are byte-identical to gate 4's
  (`dumps/g6/kl/SHA256.txt`), so the KL values equal gate 4's. The Q8_0 parity set reads "FAIL vs vulkan", exactly as
  in gate 4; it is not the gated mode.
- **mtpdiv:** plain = planner MTP = forced depth 3, byte for byte, on S1 / S2 / P512 (135 / 142 / 639 rows). Drafts
  accepted 88/101, 92/98 and 87/88.
- **s6's serve E2E** (`serve-e2e.sh v1`):
  - check_recover ok; static 19/19 + 5/5; cache D2 / D3 / D4 pass.
  - chat A / B / C pass. D "fails" exactly as in s6 and gate 4: prompts below 512 tokens take no snapshot.
  - `fnvcmp.py`: 20 of 20 logits_fnv equal s6's run-v1.
- **Determinism with varied desktop VRAM** (det's `acc.sh`, 24 sessions, hog 0 / 300 / 150 / 450 / 75 / 600 MB):
  - Exactly 1 distinct (ids, logits) per prompt in all four groups, at 6 tier sizes per group: IQ2_XS 5,088-5,671,
    MTP 4,431-5,015, Q8_0 1,192-1,352, Q8_0 MTP 992-1,174.
  - Four cap flags (gate 4 had one): iq-off-c4 14.738 > 14.34, q8-off-c1 14.560 and q8-off-c2 14.556 > 14.20, and
    q8-on-c5 14.554 > 14.20. In each, other processes grew after the tier was placed: the box's VRAM after our exit
    was 0.43-0.86 GB above the hog's "held" value.
  - The engine's own peak stayed inside its share (cap minus others at tier) in all four: 12.935 <= 12.966, 12.525
    <= 12.594, 12.676 <= 12.749, 12.203 <= 12.274.

## Secondary, non-gating (post.sh; n = 1, pinned at the gate's median Strata copy)

| split | IQ2_XS S1 / S2 / P512, P512 prompt s | Q8_0 P1 / S1 / S2 / P512, P1 prompt s |
|---|---|---|
| gpu (gate medians) | 26.37 / 20.26 / 20.79, 2.32 | 5.01 / 4.74 / 3.66 / 3.97, 5.95 |
| hybrid | 26.31 / 20.26 / 21.51, 2.34 | 4.82 / 4.73 / 3.86 / 4.19, 5.88 |
| cpu | 25.91 / 20.43 / 19.78, 2.33 | 4.56 / 3.83 / 3.79 / 3.82, 5.88 |

Best inside the 16 GiB cap, 2 cycles:
- **Ours, MTP depth 3 + `Q4X_HC_Q8=1` (approximate):** S1 27.23 / 27.02, S2 22.17 / 22.08, P512 22.94 / 23.19;
  acceptance 0.70 / 0.95 / 0.99.
- **Strata (a) with `--prefill 512`:** S1 25.51 / 32.63, S2 12.23 / 11.16, P512 23.98 / 23.57, P512 prompt 214.6 /
  235.8 tok/s (`extra.json` "secondary").

## Deploy

After the gates (07:45:24):

    scripts/deploy.sh build-hip/ntransformer 9da8305d545dee603bd3b0998d46aecca41ca7f05e9d36db512b2b7e1a3e73c1

- `~/.local/lib/ntransformer/ntransformer` has sha256 `9da8305d...` (`ntransformer.sha256`).
- `ntransformer.prev` is the gate-4/5 binary `2e21ae50`.
- deploy.log records commit 294a08a (the harness commit; the binary's sources are 87ac469's).
- qwen38-ntransformer.service was inactive and qwen38.socket active, so the next request starts the gated binary.

## Budgets

- **Ours (gate):** `Q4X_VRAM_GB=9.95` (tier <= 9.27 GiB), `Q4X_DEVICE_MAX_GB` 14.34 (IQ2_XS) / 14.20 (Q8_0), pinned
  RAM by the equal-RAM rule (9.939 / 8.878 GiB), Strata's expert profile, `Q4X_PROFILE_OUT=none`, STAGE_MEM=16G,
  normal I/O priority.
- **Strata:** `--vram-reserve-mib 3072 --resident-budget-gib 10`.
- **Labs:** the lanes' own budgets, which are the gate's.
- **Correctness runs:** ionice idle; accept at `Q4X_RAM_GB=5`; KL, mtpdiv and det at the gate budgets.

## Deviations

1. The watchdog (`watchdog.sh`) was added at 02:22, mid-window, after the hang. It only stops a session that has
   already hung and saves its evidence; it never fired. Protocol, arms and budgets are unchanged.
2. x7's lab has n = 5 for oan (c4-oan hung). Its other arms have n = 6.
3. The desktop's VRAM was 0.73 GB above gate 5's, which shrank our tiers 9-10 % (see above). The gates ran as
   measured; nothing was re-run.
4. `score.py`'s lab and lanes parts and `build_extra.py` were rewritten for wave 7. `compare.py` compares gates 4, 5
   and 6. Gate 5 has no op / oh rows, so those cells print "-".

## Files

- Harness:
  - `corr.sh` (correctness runbook);
  - `timed.sh` (22 h CLEAN_BOX wait, probes, lab, gate, extra-cycle rule, post, finish);
  - `gate-cycles.sh` (gate 4's full arm order);
  - `gate.sh` (g7's, renamed);
  - `accept.sh`, `kl.sh`, `post.sh`, `serve-e2e.sh`, `fnvcmp.py` (g6's, renamed);
  - `memwait.sh`, `watchdog.sh`, `hang-repro.sh`;
  - `hang-bt.txt` (the captured hang: log tail, gdb thread list and backtraces, every repro run).
- Scoring: `finish.sh`, `score.py`, `build_extra.py`, `compare.py`.
- Results:
  - `gate.json`, `gate-summary.txt`, `gate2.json`, `equal-ram.json`;
  - `lab.json`, `lab-x7.json` / `.out`, `lab-y7.json` / `.out`, `lanes-acceptance.json`;
  - `extra.json`, `compare.md` / `.json`, `kl-q8.*`, `kl-iq2.*`, `score.out`.
- Raw data (not in the repo):
  - `qwen38-engine/dumps/g8/`: bench JSONs and logs, sessions*.jsonl, copy/, acc-x7/, acc-y7/, accept.out, kl/,
    serve-v1/, hang/, corr.out, timed.out, watchdog.out;
  - the lanes' A/Bs in `dumps/x7/ab` and `dumps/y7/ab`;
  - det's sessions in `dumps/det/g8-sessions.jsonl`;
  - Strata's runs in `strata-data/runs/{g8,x7ab,y7-ab}-*`;
  - the probes in `dumps/drive-{gate6,x7-ab,y7}-*.out`.
