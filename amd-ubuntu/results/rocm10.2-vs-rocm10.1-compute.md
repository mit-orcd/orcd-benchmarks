# ROCm 10.2 vs ROCm 10.1 on MI355X: compute

This file lists only what differs between ROCm 10.1.0 and ROCm 10.2.0. It covers the hipBLASLt MX GEMM check, RVS GEMM throughput, the FP4 one-process-per-GPU test and rocHPL. Summary: [`rocm10.2-vs-rocm10.1-summary.md`](rocm10.2-vs-rocm10.1-summary.md).

- Change = (10.2 − 10.1) / 10.1. For TFLOPS, a negative change means 10.2 is slower.
- Same scripts and settings on both versions. Only the ROCm user-space stack differs (versions: [summary](rocm10.2-vs-rocm10.1-summary.md#versions)).
- ROCm 10.2: all 1-node tests ran on **node6101** on 2026-11-30 (EST). node6100 was held back for the 2-node tests.
- ROCm 10.1: node6100 and node6101 on 2026-10-27 (EDT).
- Rows marked "different nodes" compare node6100 (10.1) with node6101 (10.2). For those rows the noise level includes the node6100-vs-node6101 spread.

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
| rocHPL | 2.0% | Two runs per point differ by at most 0.7% on both versions. No rocHPL run exists on node6101 for 10.1 or 7.14, so the node spread is taken from RVS FP64 (1.3%, 10.1 nodes at N = 1). 0.7% + 1.3% = 2.0%. |

The RVS thresholds are the largest spread per precision from three sources: 10.1 node6100 vs node6101 (N = 1 and 8), 7.14 node6100 vs node6101 (N = 1–8, `results/node6100/rocm7.14/` and `results/node6101/rocm7.14/`), and the two 10.2 runs on node6101 (N = 1 and 8).

## 1. hipBLASLt MX GEMM check

`hipblaslt-bench -v`, 1 GPU. Correctness check at 2048³, speed at 8192³, in TFLOPS. 10.1: node6100, 2026-10-27 11:09 EDT (`logs/node6100/rocm10.1/mx/mx_20261027_150934`). 10.2: node6101, 2026-11-30 11:40–11:43 EST (`logs/node6101/rocm10.2/mx/mx_20261130_164012`). Data: [`rocm-10.1/node6100/mx_check.csv`](rocm-10.1/node6100/mx_check.csv), [`rocm-10.2/node6101/mx_check.csv`](rocm-10.2/node6101/mx_check.csv).

**Correctness: no change.** All 7 cases pass on both versions, with the same error values.

| test | ROCm 10.1 | ROCm 10.2 | change (%) |
|---|---:|---:|---:|
| MXBF8 (E5M2), 8192³, different nodes | 2,113.7 | 2,008.1 | -5.0 |
| MXFP4 (E2M1), 8192³, different nodes | 3,376.5 | 3,252.0 | -3.7 |

- **MXBF8:** each run also timed ROCm 7.14 (hipBLASLt 1.4.1) on the same node. Against that 7.14 run, 10.1 was +3.6% and 10.2 is -2.1%, so the change stays (-5.5%) after the node is taken out.
- **MXFP4:** the 7.14 run also fell 2.8% from node6100 to node6101 (3,364.9 → 3,270.8). Against that 7.14 run, the change is -0.9%. Most of the -3.7% follows the node and day, not the version.
- **Cause:** not known from these runs. hipBLASLt changed from 1.4.1 to 1.5.0. Both versions report one solution ("Total solutions: 1"), and the logs do not name the kernel.

## 2. RVS GEMM throughput

RVS `gst` (hipBLASLt), level-5 sizes, 30 s per test, peak of the 3 s samples, aggregate TFLOPS.

- 10.1: node6101 N = 1 and 8, `sweep_20261027_210929`, 2026-10-27 17:09 EDT ([`rocm-10.1/node6101/rvs_tflops.md`](rocm-10.1/node6101/rvs_tflops.md)). node6100 N = 1–8, `sweep_20261027_151258`, 2026-10-27 11:12 EDT ([`rocm-10.1/node6100/rvs_tflops.md`](rocm-10.1/node6100/rvs_tflops.md)).
- 10.2: node6101 N = 1–8, `sweep_20261130_164338`, 2026-11-30 11:44–12:51 EST ([`rocm-10.2/node6100/rvs_tflops.md`](rocm-10.2/node6100/rvs_tflops.md); that file is stored under `node6100/` but the run is on node6101). A second, short run on node6101 (N = 1 and 8, `sweep_20261130_160933`, 11:09–11:26 EST, [`rocm-10.2/node6101/rvs_tflops.md`](rocm-10.2/node6101/rvs_tflops.md)) is used as the 10.2 repeat.

Only FP32 changes by more than its noise. It is slower at every GPU count.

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

- FP32 threshold: 1.2%. The two 10.2 runs agree within 0.2% (N = 1: 151.6 and 151.8; N = 8: 1,205.7 and 1,206.0).
- On node6101, ROCm 7.14 (hipBLASLt 1.4.1) gives 1,228.8 at N = 8, the same as 10.1. The drop shows only with the 10.2 stack.
- **Cause:** not known from these runs. hipBLASLt changed from 1.4.1 to 1.5.0, and RVS `gst` runs through hipBLASLt. The RVS logs do not name the kernel.
- FP4 with one RVS process for N ≥ 2 GPUs changes by -20.0% to +11.8%. This is inside its 20.3% noise, so no row is listed. The one-process-per-GPU test (§3) is the stable FP4 number.

## 3. FP4 one-process-per-GPU test

Eight one-GPU RVS processes at once, with the FP4 conf of each version's RVS run. 10.1: node6100, 2026-10-27 17:09 EDT (`logs/node6100/rocm10.1/rvs/fp4_multiproc_20261027_210929`). 10.2: node6101, 2026-11-30 14:11 EST (`logs/node6101/rocm10.2/rvs/fp4_multiproc_20261130_191147`). Different nodes.

No change larger than noise (threshold 2.6%).

## 4. rocHPL

Same rocHPL commit (d76d0c3), N, NB = 512 and process grids. Value = faster of 2 runs at the same N, in TFLOPS. Every run passes HPL's residual check on both versions (no correctness change). 10.1: node6100, 2026-10-27 from 13:24 EDT (`logs/node6100/rocm10.1/rochpl/rochpl_20261027_172455`). 10.2: node6101, 2026-11-30 13:43–14:11 EST (`logs/node6101/rocm10.2/rochpl/rochpl_20261130_184321`). Data: [`rocm-10.1/node6100/rochpl.csv`](rocm-10.1/node6100/rochpl.csv), [`rocm-10.2/node6101/rochpl.csv`](rocm-10.2/node6101/rochpl.csv).

### 4.1 1–8 GPUs

| test | ROCm 10.1 | ROCm 10.2 | change (%) |
|---|---:|---:|---:|
| 4 GPUs, P×Q = 2×2, N = 327680, different nodes | 251.7 | 243.9 | -3.1 |
| 6 GPUs, P×Q = 2×3, N = 402432, different nodes | 384.2 | 370.3 | -3.6 |
| 8 GPUs, P×Q = 2×4, N = 462848, different nodes | 515.6 | 496.4 | -3.7 |

- The three rows are the grids with P = 2. The P = 1 grids (1, 2, 3, 5, 7 GPUs) are within the 2.0% threshold.
- ROCm 7.14 on node6100 (`rochpl_20261020_204342`) gives 251.2, 383.9 and 515.4 at 4, 6 and 8 GPUs. That is within 0.2% of 10.1, so the node6100 baseline is stable across versions.
- **Cause:** not known from these runs. 10.2 ran only on node6101, and no 10.1 or 7.14 rocHPL run exists on node6101. A node difference and a version difference (rocBLAS 5.7.0 → 5.8.0, HIP, compiler) cannot be separated.

### 4.2 16 GPUs (2 nodes)

pending: 2-node tests not run yet.
