# ROCm 10.2 vs ROCm 10.1 on MI355X: interconnect (RCCL)

This file lists only what differs between ROCm 10.1.0 (RCCL 2.30.7) and ROCm 10.2.0 (RCCL 2.32.3). It covers RCCL bandwidth, RCCL latency, the 2-node all_reduce check and the "why" runs. Summary: [`rocm10.2-vs-rocm10.1-summary.md`](rocm10.2-vs-rocm10.1-summary.md).

- Change = (10.2 − 10.1) / 10.1. For bandwidth, a negative change means 10.2 is slower. For latency (µs per call), a positive change means 10.2 is slower.
- Same scripts and settings on both versions (rccl-tests; latency: 1000 iterations + 100 warm-up, no data check, NUMA-bound ranks).
- ROCm 10.2: all 1-node tests ran on **node6101** on 2026-11-30 (EST). node6100 was held back for the 2-node tests.
- ROCm 10.1: node6100 and node6101 on 2026-10-27, "why" runs on node6100 on 2026-10-29 (EDT).
- Rows marked "different nodes" compare node6100 (10.1) with node6101 (10.2).
- **pending: 2-node tests not run yet** for ROCm 10.2 (§2, §4, §5, §6.2).

## Noise thresholds

| Test | Threshold | Where it comes from |
|---|---:|---|
| Bandwidth, 1 node (busbw at the top message size) | 5% | Two default runs on the same node and version (collective sweep vs config sweep) differ by up to 4.5% (all_gather N = 3, 10.2 node6101; 3.8% on 10.1 node6100). node6100 vs node6101 on 10.1 at N = 8: up to 2.6% (reduce). |
| Latency, 1 node, 64 B and larger | 10% | Three default runs per point: largest deviation from their median is 6.5% (10.2 node6101) and 4.8% (10.1 node6100). One run on 10.1 node6101 deviates 11.3% (reduce_scatter 1K, 6.9 vs 6.2 µs); the median removes it. Medians on node6100 vs node6101 (10.1): up to 2.0% at 64 B and larger (3.8% at all_reduce 8 B). ROCm 7.14 timed in both "why" runs (node6100, 2026-10-29; node6101, 2026-11-30): up to 2.0% at 1K–1M. |
| Latency, 1 node, 8 B | 20% | ROCm 7.14 in the two "why" runs differs 19.5% at sendrecv 8 B and 11.4% at broadcast 8 B. 10.1 node6100 default runs: 15.7% at sendrecv 8 B. |

No 8 B point changes by more than 20%.

## 1. RCCL bandwidth, 1 node (8 GPUs)

- Same node, N = 8, all 10 collectives, default settings. 10.1: node6101, `rccl_all_20261027_213232`, 2026-10-27 17:32 EDT ([`rocm-10.1/node6101/rccl.md`](rocm-10.1/node6101/rccl.md)). 10.2: node6101, `rccl_all_20261130_162705`, 2026-11-30 11:27 EST ([`rocm-10.2/node6101/rccl.md`](rocm-10.2/node6101/rccl.md)). **No change larger than noise.**
- N = 2–8 collective sweep and config sweep, different nodes. 10.1: node6100, `rccl_all_20261027_162340` and `rccl_tests_20261027_164323`, 2026-10-27 12:23 and 12:43 EDT ([`rocm-10.1/node6100/rccl.md`](rocm-10.1/node6100/rccl.md)). 10.2: node6101, `rccl_all_20261130_175253` and `rccl_tests_20261130_181248`, 2026-11-30 12:52 and 13:12 EST ([`rocm-10.2/node6100/rccl.md`](rocm-10.2/node6100/rccl.md); that file is stored under `node6100/` but the runs are on node6101).

Bus bandwidth at the top message size (8 GB), GB/s:

| test | ROCm 10.1 | ROCm 10.2 | change (%) |
|---|---:|---:|---:|
| gather, N = 5, default, different nodes | 70.02 | 75.83 | +8.3 |
| gather, N = 7, default, different nodes | 81.35 | 87.25 | +7.3 |

- gather ran once per version (collective sweep only), so its own repeat spread is not measured.
- No config-sweep row (`ring`, `tree`, `proto_simple`, `no_mscll`, default) changes by more than 5%.
- **Cause:** not known from these runs. There is no debug run for gather.

## 2. RCCL bandwidth, 2 nodes (16 GPUs)

pending: 2-node tests not run yet. ROCm 10.1 data: [`rocm-10.1/node6100/rccl_2node.md`](rocm-10.1/node6100/rccl_2node.md). ROCm 10.2 placeholder: [`rocm-10.2/node6100/rccl_2node.md`](rocm-10.2/node6100/rccl_2node.md).

## 3. RCCL latency, 1 node (8 GPUs)

Same node. 10.1: node6101, `logs/node6101/rocm10.1/rccl/lat_1node_20261027_213705`, 2026-10-27 17:37 EDT ([`rocm-10.1/node6101/rccl_lat_1node.md`](rocm-10.1/node6101/rccl_lat_1node.md)). 10.2: node6101, `logs/node6101/rocm10.2/rccl/lat_1node_20261130_163051`, 2026-11-30 11:30–11:39 EST ([`rocm-10.2/node6101/rccl_lat_1node.md`](rocm-10.2/node6101/rccl_lat_1node.md)). Time per call in µs, out-of-place.

### 3.1 Default setting (median of three default runs)

| test | ROCm 10.1 | ROCm 10.2 | change (%) |
|---|---:|---:|---:|
| all_reduce 64 B | 4.9 | 6.3 | +28.6 |
| all_reduce 1K | 5.0 | 6.2 | +24.0 |
| all_reduce 1M | 13.7 | 20.4 | +48.9 |
| all_reduce 4M | 27.6 | 37.1 | +34.4 |
| all_gather 1K | 5.0 | 5.9 | +18.0 |
| all_gather 8K | 5.0 | 6.0 | +20.0 |
| reduce_scatter 1K | 6.2 | 10.2 | +64.5 |
| reduce_scatter 8K | 6.2 | 10.3 | +66.1 |
| reduce_scatter 64K | 7.0 | 11.4 | +62.9 |
| reduce_scatter 1M | 8.8 | 12.5 | +42.0 |
| reduce_scatter 4M | 15.7 | 19.2 | +22.3 |
| broadcast 4M | 73.5 | 65.8 | -10.5 |
| alltoall 1K | 4.8 | 5.6 | +16.7 |
| alltoall 64K | 7.6 | 11.7 | +53.9 |
| alltoall 1M | 9.1 | 12.8 | +40.7 |
| alltoall 4M | 17.4 | 20.8 | +19.5 |

Causes (debug logs from the "why" runs, §6.1):

- **alltoall:** the implementation path changed. RCCL 2.32.3 (10.2) logs "AlltoAll impl selected: algo DDA-IPC" for 169 of rank 0's 218 calls. RCCL 2.30.7 (10.1) logs no implementation line for alltoall. That this path causes the slowdown is a deduction, not measured. With `RCCL_DDA_ENABLE=0`, 10.2 alltoall takes 10.4 µs at 64K and 15.6 µs at 1M, still slower than the 10.1 default (7.6 and 9.2 µs; "why" runs, different nodes). So turning DDA off does not restore 10.1.
- **all_reduce and all_gather:** both versions use the DDA-IPC path (all_reduce 205 calls, all_gather 169 calls on both). 10.2 prints new selection lines (`rcclSelectAllReduce`, "AR CE-registered disqualified"). The cause of the slowdown is not known from these runs.
- **reduce_scatter:** not known from these runs. Neither version has a debug run for reduce_scatter. With `RCCL_DDA_ENABLE=0` both versions give about the same time (1K / 64K / 1M: 14.0 / 14.8 / 16.1 µs on 10.1, 14.3 / 15.2 / 16.2 µs on 10.2; "why" runs, different nodes). So only the default path got slower.
- **broadcast 4M:** not known from these runs. The logged algorithm and protocol are the same on both versions (RING/LL up to 64K, RING/SIMPLE at 1M). 4M was not in the debug runs.

### 3.2 Forced settings (one run per setting): setting now takes effect

On 10.1, `NCCL_ALGO=Ring NCCL_PROTO=LL` and `NCCL_ALGO=Tree NCCL_PROTO=LL` give the same time as the default (within 0.3 µs) for all_reduce 64 B–4M, all_gather and reduce_scatter. On 10.2 they make these collectives much slower:

| test | ROCm 10.1 | ROCm 10.2 | change (%) |
|---|---:|---:|---:|
| all_reduce 64 B, Ring/LL | 4.9 | 16.5 | +236.7 |
| all_reduce 64 B, Tree/LL | 5.0 | 15.3 | +206.0 |
| all_reduce 1K, Ring/LL | 5.0 | 21.5 | +330.0 |
| all_reduce 1K, Tree/LL | 5.0 | 16.7 | +234.0 |
| all_reduce 8K, Ring/LL | 6.0 | 22.0 | +266.7 |
| all_reduce 8K, Tree/LL | 6.0 | 24.5 | +308.3 |
| all_reduce 64K, Ring/LL | 6.4 | 23.7 | +270.3 |
| all_reduce 64K, Tree/LL | 6.4 | 19.9 | +210.9 |
| all_reduce 1M, Ring/LL | 13.8 | 35.4 | +156.5 |
| all_reduce 1M, Tree/LL | 13.8 | 36.3 | +163.0 |
| all_reduce 4M, Ring/LL | 27.6 | 53.0 | +92.0 |
| all_reduce 4M, Tree/LL | 27.6 | 79.6 | +188.4 |
| all_gather 1K, Ring/LL | 5.1 | 8.8 | +72.5 |
| all_gather 1K, Tree/LL | 5.1 | 8.7 | +70.6 |
| all_gather 8K, Ring/LL | 5.0 | 8.8 | +76.0 |
| all_gather 8K, Tree/LL | 5.0 | 8.8 | +76.0 |
| all_gather 64K, Ring/LL | 6.3 | 10.5 | +66.7 |
| all_gather 64K, Tree/LL | 6.4 | 10.6 | +65.6 |
| all_gather 1M, Ring/LL | 7.8 | 15.6 | +100.0 |
| all_gather 1M, Tree/LL | 7.8 | 15.7 | +101.3 |
| all_gather 4M, Ring/LL | 16.0 | 22.0 | +37.5 |
| all_gather 4M, Tree/LL | 16.0 | 21.9 | +36.9 |
| reduce_scatter 1K, Ring/LL | 6.2 | 13.9 | +124.2 |
| reduce_scatter 1K, Tree/LL | 6.2 | 23.6 | +280.6 |
| reduce_scatter 8K, Ring/LL | 6.2 | 14.2 | +129.0 |
| reduce_scatter 8K, Tree/LL | 6.2 | 23.7 | +282.3 |
| reduce_scatter 64K, Ring/LL | 7.0 | 15.2 | +117.1 |
| reduce_scatter 64K, Tree/LL | 7.0 | 24.7 | +252.9 |
| reduce_scatter 1M, Ring/LL | 8.7 | 16.1 | +85.1 |
| reduce_scatter 1M, Tree/LL | 8.7 | 27.0 | +210.3 |
| reduce_scatter 4M, Ring/LL | 15.6 | 30.9 | +98.1 |
| reduce_scatter 4M, Tree/LL | 15.8 | 37.5 | +137.3 |

- Where the other forced-setting rows change by more than 10%, they change like the default rows in §3.1 (within 8.3 percentage points), so they are not repeated. This covers the `NCCL_PROTO=LL` rows of all_reduce, all_gather and reduce_scatter, all forced settings for alltoall, and broadcast 4M with Tree/LL.
- broadcast 4M with `NCCL_PROTO=LL` or Ring/LL does not change (35.7 → 36.0 µs, +0.8%; 35.8 → 35.8 µs, 0.0%), while the default got 10.5% faster (§3.1). With these two settings, 4M takes 49% of the default time on 10.1 and 55% on 10.2. Cause: not known from these runs (4M was not in the debug runs).
- **Cause, a deduction (not shown in a debug log):** on 10.2, setting `NCCL_ALGO` moves these collectives off the DDA-IPC path; on 10.1 it did not. Evidence: on 10.2, the Ring/LL times match the `RCCL_DDA_ENABLE=0` times of the same day's "why" run within 3% for all_gather (1K, 64K, 1M), reduce_scatter (1K, 64K, 1M) and all_reduce (64K, 1M). They do not match at all_reduce 1K (21.5 vs 16.7 µs). No debug run with `NCCL_ALGO` set exists on either version.
- Practical effect: on 10.1, forcing `NCCL_ALGO` cost nothing at these sizes. On 10.2 it makes them 37–330% slower than on 10.1.

## 4. RCCL latency, 2 nodes (each setting)

pending: 2-node tests not run yet. ROCm 10.1 data: [`rocm-10.1/node6100/rccl_lat.md`](rocm-10.1/node6100/rccl_lat.md). ROCm 10.2 placeholder: [`rocm-10.2/node6100/rccl_lat.md`](rocm-10.2/node6100/rccl_lat.md).

## 5. 2-node all_reduce correctness and chosen setting

pending: 2-node tests not run yet. No setting is chosen for ROCm 10.2 yet. ROCm 10.1 data: [`rocm-10.1/node6100/fix_check.md`](rocm-10.1/node6100/fix_check.md). ROCm 10.2 placeholder: [`rocm-10.2/node6100/fix_check.md`](rocm-10.2/node6100/fix_check.md).

## 6. "Why" runs

### 6.1 1 node

Same-day timing with and without `RCCL_DDA_ENABLE=0`, plus debug runs (rank 0, `NCCL_DEBUG=INFO`). 10.1: node6100, `logs/node6100/rocm10.1/rccl/why_1node_20261029_143522`, 2026-10-29 10:35 EDT ([`rocm-10.1/rccl-lat-1node-rocm10.1-why.md`](rocm-10.1/rccl-lat-1node-rocm10.1-why.md)). 10.2: node6101, `logs/node6101/rocm10.2/rccl/why_1node_20261130_191439`, 2026-11-30 14:14–14:20 EST ([`rocm-10.2/rccl-lat-1node-rocm10.2-why.md`](rocm-10.2/rccl-lat-1node-rocm10.2-why.md)). Different nodes. Threshold 10% (8 B: 20%), as for §3.

Timing, µs per call:

| test | ROCm 10.1 | ROCm 10.2 | change (%) |
|---|---:|---:|---:|
| all_reduce 1K, default, different nodes | 5.0 | 6.2 | +24.0 |
| all_reduce 1M, default, different nodes | 13.7 | 20.4 | +48.9 |
| all_gather 1K, default, different nodes | 5.0 | 6.0 | +20.0 |
| reduce_scatter 1K, default, different nodes | 6.3 | 10.2 | +61.9 |
| reduce_scatter 64K, default, different nodes | 7.1 | 11.4 | +60.6 |
| reduce_scatter 1M, default, different nodes | 8.9 | 12.4 | +39.3 |
| alltoall 1K, default, different nodes | 4.9 | 5.7 | +16.3 |
| alltoall 64K, default, different nodes | 7.6 | 11.7 | +53.9 |
| alltoall 1M, default, different nodes | 9.2 | 12.9 | +40.2 |
| all_gather 1K, `RCCL_DDA_ENABLE=0`, different nodes | 13.4 | 8.8 | -34.3 |
| all_gather 64K, `RCCL_DDA_ENABLE=0`, different nodes | 14.7 | 10.6 | -27.9 |
| all_gather 1M, `RCCL_DDA_ENABLE=0`, different nodes | 30.5 | 15.7 | -48.5 |

- The default rows agree with §3.1 (same node, other runs) in direction and size.
- **all_gather with DDA off is 28–49% faster on 10.2.** Cause: not known from these runs.

Debug logs, rank 0 (what differs):

| test | ROCm 10.1 | ROCm 10.2 | change |
|---|---|---|---|
| alltoall, implementation lines | none | DDA-IPC ×169, Direct ×49 | path changed |
| all_gather, the 49 zero-byte calls | "RCCL DIRECT ALLGATHER disabled on AINIC" ×49 | "AllGather impl selected: algo Direct" ×49 | message changed |
| all_reduce, selection lines | DDA-IPC ×205 | DDA-IPC ×205, plus `rcclSelectAllReduce` ×218 and "AR CE-registered disqualified" ×13 | new log lines |
| gfx950 tuning table | file `share/rccl/tuner/rccl_tuner_gfx950.csv`, 7 rows | built into `librccl` (`<embedded>/rccl_tuner_gfx950.csv`), 7 rows | source changed |

Channels (112 / 64 / 8), the all_reduce 8 B choice (TREE/LL) and the broadcast choices are the same on both versions.

### 6.2 2 nodes

pending: 2-node tests not run yet. ROCm 10.1 data: [`rocm-10.1/rccl-lat-2node-rocm10.1-why.md`](rocm-10.1/rccl-lat-2node-rocm10.1-why.md). ROCm 10.2 placeholder: [`rocm-10.2/rccl-lat-2node-rocm10.2-why.md`](rocm-10.2/rccl-lat-2node-rocm10.2-why.md).
