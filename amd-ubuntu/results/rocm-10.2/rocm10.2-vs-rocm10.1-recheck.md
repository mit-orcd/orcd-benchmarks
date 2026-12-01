# ROCm 10.2 vs ROCm 10.1 on MI355X: recheck of the differences

The recheck repeats, on one node and one day, every test that showed a difference in [`rocm10.2-vs-rocm10.1-summary.md`](rocm10.2-vs-rocm10.1-summary.md), [`-compute.md`](rocm10.2-vs-rocm10.1-compute.md) and [`-interconnect.md`](rocm10.2-vs-rocm10.1-interconnect.md). All values: [`recheck/recheck_data.md`](recheck/recheck_data.md) (CSV: [`recheck/recheck_data.csv`](recheck/recheck_data.csv)). Cause-run digests: [`recheck/causes_data.md`](recheck/causes_data.md).

## Summary

63 rows of the difference files were rechecked: **56 confirmed, 2 noise, 5 error.**

- **Confirmed (56):** RCCL 1-node latency, default setting (16 rows); RCCL 1-node latency with `NCCL_ALGO=Ring|Tree NCCL_PROTO=LL` (32 rows); RVS FP32 GEMM, N = 1–8 (8 rows).
- **Noise (2):** RCCL 1-node bandwidth, gather at N = 5 and N = 7.
- **Error (5):** hipBLASLt MX GEMM MXBF8 and MXFP4 (2 rows); rocHPL 4, 6 and 8 GPUs (3 rows). In both cases the 10.1 value came from node6100 and the 10.2 value from node6101. On node6101, 10.1 and 10.2 give the same result.
- **node6101 did not change:** 10.1 and 7.14 on node6101 now match their earlier node6101 results.
- **Causes measured:** the debug logs show the RCCL path that `NCCL_ALGO` forces on 10.2. The kernel trace shows a different hipBLASLt FP32 kernel on 10.2. Default reduce_scatter uses the same path on both versions; why it is slower is not known.

## Method

- node6101, 2026-12-01, 10:52–13:52 EST. Run dir: `logs/node6101/recheck/run_20261201_155251` (UTC in the name).
- Order: 10.1 run 1, 10.2 run 1, 10.1 run 2, 10.2 run 2, then ROCm 7.14 once (latency, bandwidth, RVS). Then the cause runs (`p2_rccl/`, `p2_blas/`). All 27 steps returned 0.
- Change (%): negative = 10.2 worse, positive = 10.2 better. Times: (10.1 − 10.2) / 10.1. Change uses the mean of the two runs.
- Gap: the larger of |run 1 − run 2| / mean for 10.1 and for 10.2.
- Verdict "real": both same-day pairs change in the same direction and |change| > max(gap, 2%). Otherwise "noise".
- Earlier change: the value in the difference files (10.2 on 2026-11-30 vs 10.1 on 2026-10-27).
- Decision: **confirmed** = verdict real, same direction, similar size. **noise** = verdict noise. **error** = the earlier number was wrong.

## 1. Results

### 1.1 RCCL latency, 1 node, default setting (µs per call)

| test | 10.1 runs | 10.2 runs | change | gap | verdict | earlier change | decision |
|---|---:|---:|---:|---:|---|---:|---|
| all_reduce 64 B | 4.9, 4.9 | 6.4, 6.4 | -30.6% | 0.0% | real | -28.6% | confirmed |
| all_reduce 1K | 5.0, 5.0 | 6.4, 6.2 | -26.0% | 3.2% | real | -24.0% | confirmed |
| all_reduce 1M | 13.7, 13.8 | 20.4, 20.4 | -48.4% | 0.7% | real | -48.9% | confirmed |
| all_reduce 4M | 27.6, 27.6 | 37.1, 37.1 | -34.4% | 0.0% | real | -34.4% | confirmed |
| all_gather 1K | 5.1, 5.1 | 5.9, 6.1 | -17.6% | 3.3% | real | -18.0% | confirmed |
| all_gather 8K | 5.0, 5.0 | 5.9, 6.2 | -21.0% | 5.0% | real | -20.0% | confirmed |
| reduce_scatter 1K | 6.2, 6.2 | 10.4, 10.3 | -66.9% | 1.0% | real | -64.5% | confirmed |
| reduce_scatter 8K | 6.3, 6.2 | 10.5, 10.3 | -66.4% | 1.9% | real | -66.1% | confirmed |
| reduce_scatter 64K | 7.1, 7.1 | 11.5, 11.4 | -61.3% | 0.9% | real | -62.9% | confirmed |
| reduce_scatter 1M | 8.7, 8.7 | 12.5, 12.5 | -43.7% | 0.0% | real | -42.0% | confirmed |
| reduce_scatter 4M | 15.8, 15.6 | 19.2, 19.1 | -22.0% | 1.3% | real | -22.3% | confirmed |
| broadcast 4M | 73.5, 73.3 | 65.8, 65.8 | +10.4% | 0.3% | real | +10.5% | confirmed |
| alltoall 1K | 4.8, 4.8 | 5.6, 5.7 | -17.7% | 1.8% | real | -16.7% | confirmed |
| alltoall 64K | 7.8, 7.7 | 11.7, 11.8 | -51.6% | 1.3% | real | -53.9% | confirmed |
| alltoall 1M | 9.2, 9.2 | 12.8, 12.9 | -39.7% | 0.8% | real | -40.7% | confirmed |
| alltoall 4M | 17.4, 17.3 | 20.7, 20.7 | -19.3% | 0.6% | real | -19.5% | confirmed |

The recheck also shows smaller real changes that the difference files list as "no change" (their threshold is 10%): broadcast 1M +8.4%, broadcast 8K +3.3%, broadcast 8 B -5.7%, all_reduce 8K -5.8%, sendrecv 64 B, 1K and 8K +3.5% to +5.7%. All other default rows not in the table are noise. Full list: [`recheck/recheck_data.md`](recheck/recheck_data.md).

### 1.2 RCCL latency, 1 node, forced settings (µs per call)

| test | 10.1 runs | 10.2 runs | change | gap | verdict | earlier change | decision |
|---|---:|---:|---:|---:|---|---:|---|
| all_reduce 64 B, Ring/LL | 4.9, 4.9 | 16.4, 16.7 | -237.8% | 1.8% | real | -236.7% | confirmed |
| all_reduce 64 B, Tree/LL | 4.9, 4.9 | 15.1, 15.8 | -215.3% | 4.5% | real | -206.0% | confirmed |
| all_reduce 1K, Ring/LL | 5.0, 4.9 | 21.8, 21.7 | -339.4% | 2.0% | real | -330.0% | confirmed |
| all_reduce 1K, Tree/LL | 5.0, 5.0 | 16.4, 17.0 | -234.0% | 3.6% | real | -234.0% | confirmed |
| all_reduce 8K, Ring/LL | 6.0, 5.9 | 22.1, 22.2 | -272.3% | 1.7% | real | -266.7% | confirmed |
| all_reduce 8K, Tree/LL | 6.0, 6.0 | 23.8, 24.5 | -302.5% | 2.9% | real | -308.3% | confirmed |
| all_reduce 64K, Ring/LL | 6.3, 6.4 | 23.5, 23.2 | -267.7% | 1.6% | real | -270.3% | confirmed |
| all_reduce 64K, Tree/LL | 6.3, 6.3 | 19.8, 20.0 | -215.9% | 1.0% | real | -210.9% | confirmed |
| all_reduce 1M, Ring/LL | 13.6, 13.7 | 35.4, 35.5 | -159.7% | 0.7% | real | -156.5% | confirmed |
| all_reduce 1M, Tree/LL | 13.3, 13.7 | 36.4, 36.3 | -169.3% | 3.0% | real | -163.0% | confirmed |
| all_reduce 4M, Ring/LL | 27.6, 27.6 | 53.1, 53.9 | -93.8% | 1.5% | real | -92.0% | confirmed |
| all_reduce 4M, Tree/LL | 27.6, 27.5 | 79.9, 79.9 | -190.0% | 0.4% | real | -188.4% | confirmed |
| all_gather 1K, Ring/LL | 5.1, 5.0 | 8.9, 8.9 | -76.2% | 2.0% | real | -72.5% | confirmed |
| all_gather 1K, Tree/LL | 5.1, 5.0 | 8.8, 8.8 | -74.3% | 2.0% | real | -70.6% | confirmed |
| all_gather 8K, Ring/LL | 5.0, 5.0 | 8.8, 8.8 | -76.0% | 0.0% | real | -76.0% | confirmed |
| all_gather 8K, Tree/LL | 5.0, 5.0 | 8.8, 8.8 | -76.0% | 0.0% | real | -76.0% | confirmed |
| all_gather 64K, Ring/LL | 6.4, 6.3 | 10.5, 10.5 | -65.4% | 1.6% | real | -66.7% | confirmed |
| all_gather 64K, Tree/LL | 6.3, 6.3 | 10.5, 10.4 | -65.9% | 1.0% | real | -65.6% | confirmed |
| all_gather 1M, Ring/LL | 7.8, 7.9 | 15.6, 15.7 | -99.4% | 1.3% | real | -100.0% | confirmed |
| all_gather 1M, Tree/LL | 7.9, 7.8 | 15.7, 15.6 | -99.4% | 1.3% | real | -101.3% | confirmed |
| all_gather 4M, Ring/LL | 16.1, 16.1 | 22.0, 22.0 | -36.6% | 0.0% | real | -37.5% | confirmed |
| all_gather 4M, Tree/LL | 16.1, 15.9 | 21.9, 21.9 | -36.9% | 1.3% | real | -36.9% | confirmed |
| reduce_scatter 1K, Ring/LL | 6.2, 6.2 | 13.9, 13.9 | -124.2% | 0.0% | real | -124.2% | confirmed |
| reduce_scatter 1K, Tree/LL | 6.2, 6.2 | 23.0, 23.2 | -272.6% | 0.9% | real | -280.6% | confirmed |
| reduce_scatter 8K, Ring/LL | 6.3, 6.4 | 14.2, 14.1 | -122.8% | 1.6% | real | -129.0% | confirmed |
| reduce_scatter 8K, Tree/LL | 6.3, 6.2 | 23.1, 23.4 | -272.0% | 1.6% | real | -282.3% | confirmed |
| reduce_scatter 64K, Ring/LL | 7.0, 7.1 | 15.0, 15.1 | -113.5% | 1.4% | real | -117.1% | confirmed |
| reduce_scatter 64K, Tree/LL | 7.0, 7.1 | 24.2, 24.4 | -244.7% | 1.4% | real | -252.9% | confirmed |
| reduce_scatter 1M, Ring/LL | 8.7, 8.7 | 16.3, 16.2 | -86.8% | 0.6% | real | -85.1% | confirmed |
| reduce_scatter 1M, Tree/LL | 8.7, 8.8 | 27.0, 27.0 | -208.6% | 1.1% | real | -210.3% | confirmed |
| reduce_scatter 4M, Ring/LL | 15.7, 15.7 | 31.2, 31.2 | -98.7% | 0.0% | real | -98.1% | confirmed |
| reduce_scatter 4M, Tree/LL | 15.6, 15.9 | 37.5, 37.4 | -137.8% | 1.9% | real | -137.3% | confirmed |

broadcast 4M with `NCCL_PROTO=LL` and Ring/LL stays noise (-0.7%, -0.6%), as in the difference file.

### 1.3 RCCL bandwidth, 1 node (busbw at 8 GB, GB/s)

| test | 10.1 runs | 10.2 runs | change | gap | verdict | earlier change | decision |
|---|---:|---:|---:|---:|---|---:|---|
| gather N = 5 | 70.12, 69.26 | 74.98, 70.76 | +4.6% | 5.8% | noise | +8.3% | noise |
| gather N = 7 | 87.46, 83.90 | 84.98, 87.16 | +0.5% | 4.2% | noise | +7.3% | noise |
| gather N = 8 | 423.84, 422.74 | 425.23, 430.04 | +1.0% | 1.1% | noise | +0.7% | no change (as before) |
| broadcast N = 5 | 39.42, 39.73 | 39.63, 39.41 | -0.1% | 0.8% | noise | – | no change (as before) |
| broadcast N = 7 | 39.54, 39.57 | 39.62, 39.55 | +0.1% | 0.2% | noise | – | no change (as before) |
| broadcast N = 8 | 389.09, 389.34 | 390.55, 390.06 | +0.3% | 0.1% | noise | +0.4% | no change (as before) |

The earlier gather values compared one run each, on different nodes (10.1 node6100, 10.2 node6101). The gather runs spread by up to 5.8% within one version.

### 1.4 RVS GEMM (aggregate TFLOPS)

| test | 10.1 runs | 10.2 runs | change | gap | verdict | earlier change | decision |
|---|---:|---:|---:|---:|---|---:|---|
| FP32, N = 1 | 154.6, 154.5 | 151.7, 151.8 | -1.8% | 0.1% | noise | -1.6% | confirmed |
| FP32, N = 2 | 308.3, 307.8 | 301.9, 302.1 | -2.0% | 0.1% | noise | -1.8% | confirmed |
| FP32, N = 3 | 461.5, 461.1 | 452.0, 451.9 | -2.0% | 0.1% | real | -2.0% | confirmed |
| FP32, N = 4 | 614.0, 613.9 | 601.8, 602.2 | -2.0% | 0.1% | noise | -2.2% | confirmed |
| FP32, N = 5 | 767.8, 767.7 | 752.5, 752.5 | -2.0% | 0.0% | noise | -2.3% | confirmed |
| FP32, N = 6 | 922.1, 921.9 | 904.5, 904.1 | -1.9% | 0.0% | noise | -2.1% | confirmed |
| FP32, N = 7 | 1,075.9, 1,075.6 | 1,055.3, 1,054.9 | -1.9% | 0.0% | noise | -2.0% | confirmed |
| FP32, N = 8 | 1,229.5, 1,229.3 | 1,205.3, 1,205.4 | -2.0% | 0.0% | noise | -1.9% | confirmed |
| FP16, N = 8 | 12,417.9, 12,437.6 | 12,506.4, 12,438.9 | +0.4% | 0.5% | noise | +0.2% | no change (as before) |

**FP32 is marked confirmed although the rule gives "noise" for 7 of 8 rows.** The rule needs |change| > 2%. The FP32 change is -1.8% to -2.0%, so it sits at the 2% floor. But it is the same in both same-day pairs, the gap is 0.15% or less, and it matches the earlier change. The kernel trace (§3.2) shows a different kernel on 10.2. So the change is real and small. The earlier N = 2–7 rows used 10.1 from node6100; on node6101, 10.1 gives the same values within 0.3%.

### 1.5 hipBLASLt MX GEMM, 8192³ (TFLOPS)

| test | 10.1 runs | 10.2 runs | change | gap | verdict | earlier change | decision |
|---|---:|---:|---:|---:|---|---:|---|
| MXBF8 (E5M2) | 2,052.25, 2,023.99 | 2,052.86, 2,041.12 | +0.4% | 1.4% | noise | -5.0% | error |
| MXFP4 (E2M1) | 3,268.85, 3,282.91 | 3,278.01, 3,286.64 | +0.2% | 0.4% | noise | -3.7% | error |
| MXFP8 (E4M3) | 2,050.95, 2,066.29 | 2,017.08, 2,034.47 | -1.6% | 0.9% | noise | -2.9% | no change (as before) |
| MXFP6 (E2M3) | 1,259.15, 1,252.66 | 1,259.58, 1,259.72 | +0.3% | 0.5% | noise | +0.1% | no change (as before) |
| MXBF6 (E3M2) | 1,255.69, 1,258.43 | 1,251.64, 1,259.29 | -0.1% | 0.6% | noise | +0.5% | no change (as before) |
| FP8 x FP4 | 2,222.40, 2,241.71 | 2,207.23, 2,241.34 | -0.3% | 1.5% | noise | +0.8% | no change (as before) |
| FP4 x FP8 | 2,257.17, 2,269.28 | 2,265.45, 2,262.00 | 0.0% | 0.5% | noise | -1.4% | no change (as before) |

All 7 cases pass the correctness check in all 4 runs.

**What was wrong (MXBF8, MXFP4):** the 10.1 values (2,113.7 and 3,376.5) are one run on node6100 on 2026-10-27. 10.1 on node6101 now is 3.6% and 3.0% lower. The 10.2 values (2,008.1 and 3,252.0) are one run on node6101; the two recheck runs are 1.6–2.2% (MXBF8) and 0.8–1.1% (MXFP4) higher. On the same node and day, the change is +0.4% and +0.2%.

### 1.6 rocHPL FP64 (TFLOPS)

| test | 10.1 runs | 10.2 runs | change | gap | verdict | earlier change | decision |
|---|---:|---:|---:|---:|---|---:|---|
| 4 GPUs | 244.1, 243.7 | 243.9, 244.1 | 0.0% | 0.2% | noise | -3.1% | error |
| 6 GPUs | 371.9, 371.9 | 370.0, 369.9 | -0.5% | 0.0% | noise | -3.6% | error |
| 8 GPUs | 500.6, 500.1 | 496.8, 496.4 | -0.7% | 0.1% | noise | -3.7% | error |

**What was wrong:** the 10.1 values (251.7, 384.2, 515.6) are from node6100. 10.1 on node6101 now gives 3.0–3.2% less. The 10.2 values of 2026-11-30 (243.9, 370.3, 496.4) repeat within 0.2%. So the earlier -3.1% to -3.7% was a node6100-vs-node6101 difference, not a version difference. The recheck cannot separate node from day for 10.1, because the 10.1 runs are on different days too.

## 2. node6101 now vs Oct 27

**No change found.** Same-node results of 10.1 and 7.14 repeat their earlier values.

| Test | 10.1 now vs Oct 27 (node6101) | 7.14 now vs old (node6101) |
|---|---|---|
| RCCL latency, 64 B and larger (132 rows) | 125 rows within ±3%, largest 5.9% (broadcast 1K, LL) | 123 rows within ±3%, largest 5.2% (alltoall 1M, LL) |
| RCCL latency, 8 B (12 rows) | largest 6.8% (broadcast 8 B, LL) | largest 25.0% (broadcast 8 B, LL); next 9.5% |
| RCCL bandwidth, N = 8 | +0.3%, +0.1% | within 1.7% (N = 5, 7, 8) |
| RVS FP32 N = 1, 8 and FP16 N = 8 | 0.0% to +0.3% | within 0.4% |

- 7.14 "old" runs on node6101: latency `lat_1node_20261014_222717`, RVS `sweep_20261002_080350`, bandwidth `rccl_all_20261002_103010`.
- The "10.1 now vs Oct 27" columns of MX GEMM (-3.6% to +1.0%) and rocHPL (-3.0% to -3.2%) compare node6101 now with node6100 on Oct 27. They show a node difference, not a change of node6101. The RVS FP32 rows N = 2–7 compare the same way and agree within 0.3%.
- The 8 B latency points vary more than larger sizes, as the difference files already state (threshold 20%). broadcast 8 B, LL on 7.14 (-25.0%) is above that.

Snapshot (`snapshot/` in the run dir):

| Item | Now | Earlier record | Same? |
|---|---|---|---|
| amdgpu driver | 6.19.14.31400100 | 6.19.14.31400100 (`results/rocm-10.2/node6101/versions.txt`, `results/rocm-10.1/node6100/versions.txt`) | yes |
| Kernel | 6.17.0-42-generic | 6.17.0-42-generic | yes |
| Uptime | 62 days, 19:36 at 2026-12-01 10:52 EST | – | no reboot since about 2026-09-29, so none between the compared runs |
| IFWI / boot firmware | 00175784 / 023.040.001.008.000001 (GPU 0–3 shown) | no earlier record | not comparable |
| Partition | SPX, NPS1 | no earlier record | not comparable |
| Power, clocks, XGMI, NUMA | recorded | no earlier record | not comparable |

The old run logs (`STATE.txt`, `versions.txt`) record only driver and kernel. Firmware, VBIOS, power, clocks, partition, XGMI and NUMA have no earlier snapshot, so they cannot be compared. The performance repeats above are the evidence that the node did not change.

## 3. Causes

### 3.1 RCCL (debug logs, `p2_rccl/`)

`NCCL_DEBUG=INFO`, all 8 ranks, 8 B–4 MB, 5 iterations. Counts below are lines in one rank's log.

**Forced settings (§1.2): path change measured.**

| Collective, setting | 10.1 (RCCL 2.30.7) | 10.2 (RCCL 2.32.3) |
|---|---|---|
| all_reduce, Ring/LL | "AllReduce impl selected: algo DDA-IPC" ×229; 8 B only: RING/LL | no DDA-IPC line; "Taking kernel-based collective path" ×242; RING/LL at every size |
| all_reduce, Tree/LL | DDA-IPC ×229; 8 B only: TREE/LL | TREE/LL at every size |
| all_gather, Ring/LL and Tree/LL | "AllGather impl selected: algo DDA-IPC" ×193 | "AllGather impl selected: algo Direct" ×242 |
| reduce_scatter, Ring/LL | "ReduceScatter impl selected: algo DDA-IPC" ×193 | RING/LL at every size |
| reduce_scatter, Tree/LL | DDA-IPC ×193 | RING/SIMPLE at every size; "Optimal algorithm is not found in collCostTable, Setting it a default" ×193 |

- **Measured:** on 10.2, setting `NCCL_ALGO` makes RCCL skip DDA-IPC. all_reduce and reduce_scatter run the ring or tree kernels; all_gather runs the Direct path. On 10.1, DDA-IPC is selected with or without the setting.
- **Measured:** on 10.2, Tree/LL reduce_scatter runs RING/SIMPLE, not TREE/LL.
- **Deduction:** the forced settings are slower on 10.2 because they leave DDA-IPC. Support: on 10.2 the Ring/LL times match the `RCCL_DDA_ENABLE=0` times of the 2026-11-30 "why" run within 3% at 8 of 9 compared points (interconnect §3.2).
- **Deduction:** Tree/LL reduce_scatter (23.0–37.5 µs) is slower than Ring/LL (13.9–31.2 µs) because it runs RING/SIMPLE. Not measured directly.

**Default reduce_scatter (§1.1): path did not change.** Both versions log "ReduceScatter impl selected: algo DDA-IPC" ×193, "RCCL DIRECT REDUCE-SCATTER disabled due to PXN being disabled" ×49 and the same 112 channels. **Cause of the -22% to -67% not known.** The logs show the same path and do not show why 10.2 is slower.

**Not in these debug runs:** default all_reduce, all_gather, alltoall and broadcast. Their causes stay as in the interconnect file: alltoall moved to DDA-IPC on 10.2 (measured 2026-10-29/11-30; that this causes the slowdown is a deduction); all_reduce, all_gather and broadcast 4M not known.

### 3.2 hipBLASLt FP32 (`p2_blas/`)

1 GPU, FP32, 8192³, transA = T, transB = N.

| | 10.1 (hipBLASLt 1.4.1) | 10.2 (hipBLASLt 1.5.0) |
|---|---|---|
| RVS FP32 with hipBLASLt log | 154.60 TFLOPS | 151.71 TFLOPS |
| hipBLASLt call (log) | R_32F, COMPUTE_32F, OP_T/OP_N, workspace 0 | same |
| Kernel in the RVS trace (rocprofv3) | `..._MT256x256x32_MI16x16x1_...`, 2,485 calls, mean 7.122 ms | `..._MT80x256x32_MI16x16x1_...`, 2,490 calls, mean 7.250 ms |
| hipblaslt-bench, 3 runs | 154.56, 154.49, 154.60 TFLOPS | 151.70, 151.70, 151.71 TFLOPS |
| hipblaslt-bench kernel | solution index 77123, MT256x256x32 (same as the RVS trace) | solution index 82381, MT80x256x32 (same as the RVS trace) |
| hipblaslt-bench, all 96 candidate solutions | first-ranked is the fastest (154.77) | first-ranked gives 151.95; the fastest (candidate [85]) gives 154.64 |

- **Measured:** RVS calls hipBLASLt the same way on both versions. hipBLASLt 1.5.0 picks a different kernel (tile MT80x256x32 instead of MT256x256x32). The kernel takes 1.8% longer per call (7.250 vs 7.122 ms). hipblaslt-bench gives the same -1.9% as RVS.
- **Measured:** hipBLASLt 1.5.0 contains a solution that reaches 154.64 TFLOPS for this shape, but its heuristic ranks the 151.95 TFLOPS solution first.
- **Deduction:** the FP32 drop is a kernel-selection change in hipBLASLt 1.5.0, not a hardware or node effect. Why the heuristic ranks MT80x256x32 first is not known.

### 3.3 MX GEMM and rocHPL

No cause run. The recheck shows no version difference on the same node (§1.5, §1.6), so there is nothing to explain.
