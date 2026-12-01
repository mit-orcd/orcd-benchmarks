# ROCm 10.2 vs ROCm 10.1 on MI355X: compute

This file lists only what differs between ROCm 10.1.0 and ROCm 10.2.0. It covers the hipBLASLt MX GEMM check, RVS GEMM throughput, the FP4 one-process-per-GPU test and rocHPL. Summary: [`rocm10.2-vs-rocm10.1-summary.md`](rocm10.2-vs-rocm10.1-summary.md).

- **Recheck (2026-12-01, node6101, 2 runs per version on the same day):** the repeat runs confirm the RVS FP32 change. The earlier MX GEMM (MXBF8, MXFP4) and rocHPL (4, 6, 8 GPUs) changes were errors: the 10.1 values came from node6100 and the 10.2 values from node6101. They are corrected below. Details: [`rocm10.2-vs-rocm10.1-recheck.md`](rocm10.2-vs-rocm10.1-recheck.md).
- Change = (10.2 − 10.1) / 10.1: negative = 10.2 worse (slower), positive = 10.2 better.
- Same scripts and settings on both versions. Only the ROCm user-space stack differs (versions: [summary](rocm10.2-vs-rocm10.1-summary.md#versions)).
- ROCm 10.2: all 1-node tests ran on **node6101** on 2026-11-30 (EST). node6100 was held back for the 2-node tests.
- ROCm 10.1: node6100 and node6101 on 2026-10-27 (EDT).
- Rows marked "different nodes" compare node6100 (10.1) with node6101 (10.2). Their noise level includes the node6100-vs-node6101 spread.

## Noise thresholds

| Test | Threshold | Where it comes from |
|---|---:|---|
| MX GEMM speed | 3.6% | Largest spread between two back-to-back runs with the same hipBLASLt (1.4.1): 7.14 vs 10.1 in the same 10.1 run, MXBF8. The 7.14 control run on node6100 (10.1 run) vs node6101 (10.2 run) differs by up to 2.8% (MXFP4). |
| RVS FP4, N = 1 | 2.6% | 10.1, node6100 vs node6101. |
| RVS FP4, N = 2–8 (one RVS process) | 20.3% | 7.14, node6100 vs node6101, N = 6. 10.1 differs 16.4% between the two nodes at N = 8. |
| RVS FP6 / BF6 | 1.3% / 0.4% | 10.1 nodes at N = 8 / 7.14 nodes at N = 7. |
| RVS FP8 / BF8 | 4.3% / 5.1% | 7.14 nodes at N = 2 / 10.1 nodes at N = 1. |
| RVS FP16 / BF16 | 5.0% / 4.1% | 7.14 nodes at N = 2 (both). |
| RVS FP32 / FP64 | 1.2% / 1.3% | 10.1 nodes at N = 1 (both). |
| FP4 one process per GPU | 2.6% | Same as RVS FP4, N = 1 (each process drives one GPU). |
| rocHPL | 2.0% | Two runs per point differ by at most 0.7% on both versions. Node spread taken from RVS FP64 (1.3%, 10.1 nodes at N = 1). 0.7% + 1.3% = 2.0%. The recheck shows the node6100-vs-node6101 spread is larger for the P = 2 grids (3.0–3.2%, §4.1). |

The RVS thresholds are the largest spread per precision from three sources: 10.1 node6100 vs node6101 (N = 1 and 8), 7.14 node6100 vs node6101 (N = 1–8, `results/node6100/rocm7.14/` and `results/node6101/rocm7.14/`), and the two 10.2 runs on node6101 (N = 1 and 8).

## 1. hipBLASLt MX GEMM check

**No change on the same node** (corrected). **Correctness: no change.** All 7 cases pass on both versions, with the same error values, and in all 4 recheck runs.

`hipblaslt-bench -v`, 1 GPU. Correctness check at 2048³, speed at 8192³, in TFLOPS. 10.1: node6100, 2026-10-27 11:09 EDT (`logs/node6100/rocm10.1/mx/mx_20261027_150934`). 10.2: node6101, 2026-11-30 11:40–11:43 EST (`logs/node6101/rocm10.2/mx/mx_20261130_164012`). Recheck: node6101, 2026-12-01. Data: [`rocm-10.1/node6100/mx_check.csv`](../rocm-10.1/node6100/mx_check.csv), [`rocm-10.2/node6101/mx_check.csv`](node6101/mx_check.csv), [`recheck/recheck_data.md`](recheck/recheck_data.md).

| test | ROCm 10.1 | ROCm 10.2 | change (%) | earlier (different nodes) |
|---|---:|---:|---:|---|
| MXBF8 (E5M2), 8192³, node6101, 2 runs each | 2,052.25, 2,023.99 | 2,052.86, 2,041.12 | +0.4 | 2,113.7 vs 2,008.1, -5.0 |
| MXFP4 (E2M1), 8192³, node6101, 2 runs each | 3,268.85, 3,282.91 | 3,278.01, 3,286.64 | +0.2 | 3,376.5 vs 3,252.0, -3.7 |

- **What was wrong:** the earlier 10.1 values are one run on node6100. 10.1 on node6101 is 3.6% (MXBF8) and 3.0% (MXFP4) lower. The earlier 10.2 values are one run; the recheck runs are 1.6–2.2% (MXBF8) and 0.8–1.1% (MXFP4) higher.
- No cause to explain: the versions do not differ on the same node.

## 2. RVS GEMM throughput

**Only FP32 changes. It is about 2% slower on 10.2 at every GPU count.** Two repeat runs per version on node6101 (2026-12-01) confirm this result.

RVS `gst` (hipBLASLt), level-5 sizes, 30 s per test, peak of the 3 s samples, aggregate TFLOPS.

- 10.1: node6101 N = 1 and 8, `sweep_20261027_210929`, 2026-10-27 17:09 EDT ([`rocm-10.1/node6101/rvs_tflops.md`](../rocm-10.1/node6101/rvs_tflops.md)). node6100 N = 1–8, `sweep_20261027_151258`, 2026-10-27 11:12 EDT ([`rocm-10.1/node6100/rvs_tflops.md`](../rocm-10.1/node6100/rvs_tflops.md)).
- 10.2: node6101 N = 1–8, `sweep_20261130_164338`, 2026-11-30 11:44–12:51 EST ([`rocm-10.2/node6101/rvs_tflops.md`](node6101/rvs_tflops.md)). Repeat: node6101 N = 1 and 8, `sweep_20261130_160933`, 11:09–11:26 EST ([`rocm-10.2/node6101/rvs_tflops.md`](node6101/rvs_tflops.md)).

| test | ROCm 10.1 | ROCm 10.2 | change (%) |
|---|---:|---:|---:|
| FP32, N = 1, node6101 | 154.3 | 151.8 | -1.6 |
| FP32, N = 8, node6101 | 1,229.4 | 1,206.0 | -1.9 |
| FP32, N = 2, different nodes | 307.2 | 301.6 | -1.8 |
| FP32, N = 3, different nodes | 461.2 | 452.2 | -2.0 |
| FP32, N = 4, different nodes | 615.7 | 602.3 | -2.2 |
| FP32, N = 5, different nodes | 770.3 | 752.8 | -2.3 |
| FP32, N = 6, different nodes | 923.9 | 904.3 | -2.1 |
| FP32, N = 7, different nodes | 1,076.8 | 1,055.1 | -2.0 |

- Recheck on node6101 (2 runs per version): -1.8% to -2.0% at N = 1–8, within-version gap 0.15% or less. 10.1 on node6101 gives the N = 2–7 values of node6100 within 0.3%. The recheck rule marks 7 of 8 rows "noise" only because the change does not exceed its 2% floor ([recheck §1.4](rocm10.2-vs-rocm10.1-recheck.md#14-rvs-gemm-aggregate-tflops)).
- FP32 threshold here: 1.2%. The two 10.2 runs of 2026-11-30 agree within 0.2% (N = 1: 151.6 and 151.8; N = 8: 1,205.7 and 1,206.0).
- ROCm 7.14 (hipBLASLt 1.4.1) gives 1,228.8 at N = 8 on node6101, the same as 10.1. The recheck 7.14 run repeats this within 0.4%.
- **Cause, measured** (1 GPU, 8192³, RVS with hipBLASLt log and rocprofv3 trace, plus hipblaslt-bench; [recheck §3.2](rocm10.2-vs-rocm10.1-recheck.md#32-hipblaslt-fp32-p2_blas)):
  - RVS calls hipBLASLt with the same arguments on both versions.
  - hipBLASLt 1.4.1 runs kernel tile MT256x256x32 (solution 77123), mean 7.122 ms per call. hipBLASLt 1.5.0 runs MT80x256x32 (solution 82381), mean 7.250 ms per call (1.8% longer).
  - hipblaslt-bench: 154.5–154.6 TFLOPS (10.1) vs 151.7 TFLOPS (10.2), the same -1.9% as RVS.
  - Among 96 candidate solutions, hipBLASLt 1.5.0 ranks a 151.95 TFLOPS solution first. Its fastest candidate gives 154.64 TFLOPS.
- **Deduction:** the drop comes from the kernel choice of hipBLASLt 1.5.0. Why its heuristic ranks MT80x256x32 first is not known.
- FP4 with one RVS process for N ≥ 2 GPUs changes by -20.0% to +11.8%. This is inside its 20.3% noise, so no row is listed. The one-process-per-GPU test (§3) is the stable FP4 number.

## 3. FP4 one-process-per-GPU test

No change larger than noise (threshold 2.6%).

Eight one-GPU RVS processes at once, with the FP4 conf of each version's RVS run. 10.1: node6100, 2026-10-27 17:09 EDT (`logs/node6100/rocm10.1/rvs/fp4_multiproc_20261027_210929`). 10.2: node6101, 2026-11-30 14:11 EST (`logs/node6101/rocm10.2/rvs/fp4_multiproc_20261130_191147`). Different nodes.

## 4. rocHPL

**No change on the same node** (corrected). Every run passes HPL's residual check on both versions (no correctness change).

Same rocHPL commit (d76d0c3), N, NB = 512 and process grids. 10.1: node6100, 2026-10-27 from 13:24 EDT (`logs/node6100/rocm10.1/rochpl/rochpl_20261027_172455`). 10.2: node6101, 2026-11-30 13:43–14:11 EST (`logs/node6101/rocm10.2/rochpl/rochpl_20261130_184321`). Recheck: node6101, 2026-12-01. Data: [`rocm-10.1/node6100/rochpl.csv`](../rocm-10.1/node6100/rochpl.csv), [`rocm-10.2/node6101/rochpl.csv`](node6101/rochpl.csv), [`recheck/recheck_data.md`](recheck/recheck_data.md).

### 4.1 1–8 GPUs

| test | ROCm 10.1 | ROCm 10.2 | change (%) | earlier (different nodes, faster of 2 runs) |
|---|---:|---:|---:|---|
| 4 GPUs, P×Q = 2×2, N = 327680, node6101, 2 runs each | 244.1, 243.7 | 243.9, 244.1 | 0.0 | 251.7 vs 243.9, -3.1 |
| 6 GPUs, P×Q = 2×3, N = 402432, node6101, 2 runs each | 371.9, 371.9 | 370.0, 369.9 | -0.5 | 384.2 vs 370.3, -3.6 |
| 8 GPUs, P×Q = 2×4, N = 462848, node6101, 2 runs each | 500.6, 500.1 | 496.8, 496.4 | -0.7 | 515.6 vs 496.4, -3.7 |

- **What was wrong:** the earlier 10.1 values are from node6100. On node6101, 10.1 gives 3.0–3.2% less. The 10.2 values of 2026-11-30 repeat within 0.2%. So the earlier change was a node6100-vs-node6101 difference on the P = 2 grids, not a version difference. The recheck cannot separate node from day for 10.1.
- The P = 1 grids (1, 2, 3, 5, 7 GPUs) were within the 2.0% threshold and were not rechecked.
- ROCm 7.14 on node6100 (`rochpl_20261020_204342`) gives 251.2, 383.9 and 515.4 at 4, 6 and 8 GPUs, within 0.2% of 10.1 on node6100.

### 4.2 16 GPUs (2 nodes)

pending: 2-node tests not run yet.
