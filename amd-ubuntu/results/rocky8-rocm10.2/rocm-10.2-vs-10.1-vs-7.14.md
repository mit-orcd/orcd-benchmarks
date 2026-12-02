# Ubuntu 24.04: ROCm 10.2 vs ROCm 10.1 vs ROCm 7.14, plus Rocky 8 with ROCm 10.2, 1-node tests

All three ROCm versions run on Ubuntu 24.04 on the host OS, with the same scripts and settings. The ROCm 10.2 values are from node6101 (8 x MI355X), 2026-11-30, `results/rocm-10.2/node6101/`. The 10.1 and 7.14 values are from node6101 where node6101 has the run:
- 10.1: RVS N = 1 and 8, RCCL bandwidth N = 8 and RCCL latency, `results/rocm-10.1/node6101/`.
- 7.14: MX, RVS, RCCL bandwidth, RCCL latency and the default why run, `results/node6101/rocm7.14/` and the 7.14 rows of the 10.2 MX and why jobs.

The other old values are from node6100 (same hardware, Ubuntu 24.04), marked **†**. They are the 10.1 MX, RVS N = 2-7, RCCL bandwidth N = 2-7 and configs, FP4 per process, why runs and rocHPL, and the 7.14 rocHPL. All times are US Eastern (EDT in October, EST in November and December).

A change between the Ubuntu columns comes from the ROCm version. In a † comparison it also contains the node6100-vs-node6101 difference.

**Rocky 8 columns.** Every table also has a column for Rocky Linux 8.10 with ROCm 10.2 on node6100. These runs are Slurm jobs in the container `node6100-c1`, using builds made for Rocky 8 (`amd-software/rocky8`), on 2026-12-01 and 2026-12-02, with results in `results/rocky8-rocm10.2/node6100/`. Rocky 8 is compared with each of the three Ubuntu columns:
- vs Ubuntu 10.2: the same ROCm version, but a different OS and a different node (node6100 vs node6101).
- vs a † value (node6100): the same node, but a different OS and ROCm version.
- vs another node6101 value: the node, OS and ROCm version all differ.

More detail on Rocky 8 vs Ubuntu with ROCm 10.2 is in [`rocky8-vs-ubuntu.md`](rocky8-vs-ubuntu.md).

## Summary

- **MX GEMM check:** 7 of 7 cases PASS in all three runs.
  - Speed vs 7.14 (same job): same in 7 of 7 cases.
  - Speed vs 10.1 (†): same in 6 of 7 cases. MXBF8 is -5.0%, limit 3.1%.
- **RVS sweep:** vs 10.1, 69 of 72 rows same and 3 differ. vs 7.14, 67 same and 5 differ.
  - All differing rows except one are FP4 with 4 or more GPUs in one RVS process, from -20.0% to +12.5% in both directions.
  - The other is fp32 N = 5 vs 10.1 (†), -2.3% against a limit of 2.3%.
  - FP32 is 1.5-2.3% lower than both old versions at every N.
- **FP4:**
  - One process per GPU: same as 10.1 (†), 32,210 vs 32,818 TFLOP/s.
  - One process for 8 GPUs: +8.0% vs 10.1 (†), **better** (run-to-run variation, section 3).
  - No 7.14 run.
- **RCCL bandwidth:**
  - Default: vs 10.1, 70 of 70 same. vs 7.14, 70 of 70 same.
  - Configs: vs 10.1, 56 of 56 same. vs 7.14, 55 of 56 same; the exception is all_reduce `tree` N = 8, -28.6%.
- **RCCL latency, default:** vs 10.1, 23 of 36 points differ; vs 7.14, 32 of 36 differ.
  - vs 10.1, these points are slower:
    - all_reduce 64 B-8K, 1M and 4M (up to -48.9%)
    - reduce_scatter (-22.3% to -63.5%)
    - alltoall 1K, 64K, 1M and 4M (up to -53.9%)
    - all_gather 1K and 8K
    - broadcast 8 B
  - vs 10.1, broadcast 1M and 4M are faster (+8.2%, +10.5%), as are a few small sendrecv and broadcast points.
  - vs 7.14, all_gather and alltoall (except 64K) are faster (+9.2% to +41.2%).
  - vs 7.14, reduce_scatter, all_reduce, sendrecv up to 64K and broadcast up to 64K are slower (up to -68.9%).
- **Why runs:** the same pattern as the latency. With `RCCL_DDA_ENABLE=0`, 26 of 36 points are the same as 10.1 with DDA off (†).
- **rocHPL:** compared with node6100 (†) for both old versions.
  - 5 of 8 GPU counts are the same.
  - 4, 6 and 8 GPUs are slower (-2.9% to -3.7%).
  - No ROCm 10.1 or 7.14 rocHPL run exists on node6101.
- **Rocky 8 with ROCm 10.2 (node6100):**
  - **vs Ubuntu 10.2:** the same in most rows.
    - MX: 6 of 7 same (MXBF8 +4.3%).
    - RVS: 69 of 72 same; the 3 worse rows are FP4 with 4, 5 and 8 GPUs in one process, run-to-run variation.
    - RCCL bandwidth: 126 of 126 same.
  - **Default latency vs Ubuntu 10.2:** 15 of 36 points are worse, by 2.4-6.2% (sendrecv 8K-4M, all_reduce 1M and 4M, all_gather 64K and 4M, reduce_scatter 1K, 64K and 1M, alltoall 8K-4M). The other 21 are the same.
  - **rocHPL vs Ubuntu 10.2:** 7 of 8 GPU counts are better by 3.1-4.3%, and 1 GPU is the same. This is node6100 against node6101, and the node offset is not known.
  - **vs Ubuntu 10.1 and 7.14:** the same pattern as Ubuntu 10.2 against them. reduce_scatter and all_reduce are slower than both. all_gather and alltoall are faster than 7.14. alltoall is slower than 10.1.
    - Default latency points that differ: 25 of 36 vs 10.1 and 34 of 36 vs 7.14.
  - **rocHPL vs 10.1 and 7.14 (same node, node6100):** the P = 1 grids are better by 2.8-3.5%; the P = 2 grids are the same.
- **Causes (from the versions and logs):**
  - RCCL 2.32.3 runs alltoall on the DDA-IPC path, and RCCL 2.30.4 (7.14) has no DDA-IPC path (measured). This matches the faster all_gather and alltoall vs 7.14 and the slower alltoall vs 10.1 (deduction).
  - The cause of the slower reduce_scatter and all_reduce is not known.
  - FP32 is lower by the size of the hipBLASLt 1.5.0 kernel choice measured on node6101.

## Noise rule

Change = (10.2 − old) / old for throughput, and (old − 10.2) / old for time. "old" is the 10.1 or 7.14 value. Negative = ROCm 10.2 worse, positive = better.

**Noise level of a row** = run-to-run spread + 2%, at least 2%.
- The spread is |r1 − r2| / mean of the two ROCm 10.2 runs of the same test on node6101 (2026-12-01): `results/rocm-10.2/recheck/recheck_data.csv`, columns `10.2 r1` and `10.2 r2`.
- The verdict is "same within noise" when |change| is not larger than the noise level.
- Otherwise it is "better" (change positive, ROCm 10.2 better) or "worse" (change negative, ROCm 10.2 worse).
- $\color{red}{\textbf{better}}$ or $\color{red}{\textbf{worse}}$ in red: |change| > 10% for that comparison. (Red text renders on GitHub; other viewers show the `$\color{red}...$` code.)

**Rows without recheck data** (marked `*`) use 2% plus the largest spread of the same benchmark in the recheck file:

| benchmark | largest spread | noise level |
|---|---|---|
| RVS and the FP4 per-process test | 0.5% | 2.5% |
| RCCL bandwidth | 5.8% (gather N = 5) | 7.8% |
| RCCL latency, used for the `RCCL_DDA_ENABLE=0` rows | 5.8% (all_reduce 8 B) | 7.8% |
| rocHPL | 0.1% | 2.1% |

All MX and latency rows have recheck data. The default why-run rows use the latency spread of the same point.

**Rocky 8 comparisons.** Change = (Rocky 8 − Ubuntu) / Ubuntu for throughput, and (Ubuntu − Rocky 8) / Ubuntu for time. Positive = Rocky 8 better. The verdict and the red marking follow the same rules as for the Ubuntu columns. The limit depends on where the Ubuntu value was measured:
- **Ubuntu value on node6101** (no †; this includes every Ubuntu 10.2 value): the limit is the larger cross-node limit, shown as "‡ x%". It is the noise level plus the ROCm 7.14 node6100-vs-node6101 difference of the same test, as for † below. Where † and ‡ are equal, the column shows "†/‡ x%".
- **Ubuntu value marked † (node6100)**: the same node as Rocky 8, so the plain noise level is used.
- **Rows with no 7.14 value on both nodes** (FP4 per process, `RCCL_DDA_ENABLE=0`, rocHPL): the plain noise level is used for every comparison.

**† comparisons** (10.1 value from node6100) use a larger limit, shown as "† x%" in the noise column. The limit is the noise level plus |node6101 − node6100| / node6100 of ROCm 7.14 for the same test (7.14 runs on both nodes). The FP4 per-process, `RCCL_DDA_ENABLE=0` and rocHPL rows have no 7.14 value on both nodes. These rows use the plain noise level, so for them a change of a few percent can come from the node.

## Setup

| item | Ubuntu, ROCm 10.2 | Ubuntu, ROCm 10.1 | Ubuntu, ROCm 7.14 | Rocky 8, ROCm 10.2 |
|---|---|---|---|---|
| node / hardware | node6101, 8 x MI355X | node6101; † rows node6100 (8 x MI355X) | node6101; rocHPL node6100 | node6100, 8 x MI355X, 2 x EPYC 9575F |
| OS | Ubuntu 24.04.4 LTS, host OS (RVS log) | Ubuntu 24.04.4 LTS (node6101), 24.04.5 LTS (node6100) | Ubuntu 24.04.4 LTS (node6101), 24.04.5 LTS (node6100) | Rocky Linux 8.10, container `node6100-c1`, glibc 2.28 |
| launch | mpirun on the host, `NCCL_SOCKET_IFNAME=eno17695np0` | same | same | Slurm jobs in the container; mpirun on `localhost`, `NCCL_SOCKET_IFNAME=mv0` |
| kernel | 6.17.0-42-generic | 6.17.0-42-generic (node6100) | not recorded in the inputs | 6.17.0-42-generic |
| amdgpu driver | 6.19.14.31400100 | 6.19.14 (RVS log) | 6.19.14 (RVS log) | 6.19.14.31400100 |
| ROCm | 10.2.0 | 10.1.0 | 7.14.0 | 10.2.0 |
| HIP | 7.17.26434 | 7.16.26385 | 7.14.60850 | 7.17.26434 |
| RCCL | 2.32.3 | 2.30.7 | 2.30.4 | 2.32.3 |
| hipBLASLt | 1.5.0 | 1.4.1 | 1.4.1 | 1.5.0 |
| rocBLAS | 5.8.0 | 5.7.0 | 5.5.0 | 5.8.0 |
| device compiler | AMD clang 24.0.0git (bdc35841c97f) | AMD clang 24.0.0git (d6f6cb691863) | AMD clang 23.0.0git (46fcb339fb61, patched) | AMD clang 24.0.0git (bdc35841c97f) |
| Open MPI / UCX | 5.0.8 / 1.18.0 (`amd-software/openmpi`) | same build | same build | 5.0.8 / 1.18.0, Rocky 8 build (gcc 12.2.0) |
| rocHPL | d76d0c3 | d76d0c3 (node6100) | node6100 | d76d0c3, Rocky 8 build |
| dates (node6101) | 2026-11-30: latency 11:30, MX 11:40, RVS 11:43, RCCL bandwidth 12:52 and 13:12, rocHPL 13:43, FP4 14:11, why 14:14-14:19 EST | 2026-10-27: RVS 17:09, RCCL bandwidth 17:32, latency 17:37 EDT | RVS 2026-10-02 04:03 EDT; RCCL bandwidth 06:30 and 06:52; latency 2026-10-14 18:27 EDT; MX and why (default) 2026-11-30 11:40 and 14:16 EST | – |
| dates († node6100) | – | MX 2026-10-27 11:09 EDT; RVS 11:12; RCCL bandwidth 12:23; rocHPL 13:24; FP4 17:09; why 2026-10-29 10:35 | rocHPL 2026-10-20 16:43 EDT | node6100-c1: MX, RVS, RCCL bandwidth, FP4 2026-12-01 16:44-18:53 EST; rocHPL 2026-12-02 13:26-13:53; latency, why 13:53-14:01 |

Sources: `results/rocm-10.2/node6101/versions.txt` (sections `[rocm10.2]`, `[rocm7.14]`, `[host]`); `results/rocm-10.1/node6100/versions.txt` (section `[rocm10.1]`); "Operating System" and "amdgpu version" lines of the RVS logs; `results/rocky8-rocm10.2/node6100/setup.txt` and `versions.txt` (Rocky 8); run directory names (UTC) in `logs/node6100/rocky8-rocm10.2/`, `logs/node6101/rocm10.2/`, `logs/node6101/rocm10.1/`, `logs/node6101/rocm7.14/`, `logs/node6100/rocm10.1/` and `logs/node6100/rocm7.14/`.

## 1. hipBLASLt MX GEMM check

One GPU, `hipblaslt-bench`, 8192³, TFLOP/s. 10.2 and 7.14: `results/rocm-10.2/node6101/mx_check.csv` (both versions in the same job, 2026-11-30). 10.1 (†): `results/rocm-10.1/node6100/mx_check.csv` (2026-10-27).

| test | Ubuntu, 10.2 | Ubuntu, 10.1 | change vs 10.1 | Ubuntu, 7.14 | change vs 7.14 | noise level | verdict | Rocky 8, 10.2 | Rocky 8 vs U10.2 | Rocky 8 vs U10.1 | Rocky 8 vs U7.14 | Rocky 8 verdict |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| status, all 7 cases | PASS | PASS † | – | PASS | – | – | same | PASS | – | – | – | same (all PASS) |
| MXFP8 (E4M3), TFLOP/s | 2,023.2 | 2,083.6 † | -2.9% | 2,022.3 | +0.0% | 2.9%; †/‡ 3.8% | same within noise | 2,095.3 | +3.6% | +0.6% | +3.6% | same within noise |
| MXBF8 (E5M2), TFLOP/s | 2,008.1 | 2,113.7 † | -5.0% | 2,050.2 | -2.1% | 2.6%; †/‡ 3.1% | **worse** vs 10.1; same vs 7.14 | 2,094.4 | +4.3% | -0.9% | +2.2% | **better** vs U10.2; same vs U10.1; same vs U7.14 |
| MXFP6 (E2M3), TFLOP/s | 1,252.0 | 1,250.9 † | +0.1% | 1,257.7 | -0.5% | 2.0%; †/‡ 2.6% | same within noise | 1,254.0 | +0.2% | +0.2% | -0.3% | same within noise |
| MXBF6 (E3M2), TFLOP/s | 1,260.9 | 1,255.2 † | +0.5% | 1,255.3 | +0.4% | 2.6%; †/‡ 3.0% | same within noise | 1,252.5 | -0.7% | -0.2% | -0.2% | same within noise |
| MXFP4 (E2M1), TFLOP/s | 3,252.0 | 3,376.5 † | -3.7% | 3,270.8 | -0.6% | 2.3%; †/‡ 5.1% | same within noise | 3,386.4 | +4.1% | +0.3% | +3.5% | same within noise |
| FP8 x FP4, TFLOP/s | 2,228.1 | 2,209.6 † | +0.8% | 2,204.1 | +1.1% | 3.5%; †/‡ 5.2% | same within noise | 2,256.5 | +1.3% | +2.1% | +2.4% | same within noise |
| FP4 x FP8, TFLOP/s | 2,266.5 | 2,298.9 † | -1.4% | 2,261.2 | +0.2% | 2.2%; †/‡ 3.2% | same within noise | 2,288.7 | +1.0% | -0.4% | +1.2% | same within noise |

- The error values are the same in all three runs for every case.
- **MXBF8 vs 10.1 (†, -5.0%, limit 3.1%).** 2,008.1 vs 2,113.7. In the node6100 run of 2026-10-27, 10.1 and 7.14 (both hipBLASLt 1.4.1, different builds) differ by 3.6% at MXBF8 (2,113.7 vs 2,039.8). Against 7.14 in the same node6101 job, 10.2 is -2.1%, inside the limit. Deduction: the 10.1 value is high for this case; no cause is shown.
- **Rocky 8:** 7 of 7 PASS with the same error values. The only row that differs is MXBF8 vs Ubuntu 10.2 (+4.3%, limit 3.1%). Against Ubuntu 10.1 on the same node it is -0.9%.
- **MXFP4 vs 10.1 (†, -3.7%, limit 5.1%):** within the limit only because node6101 measured 3.4% less than node6100 on ROCm 7.14 for this case.

## 2. RVS gst GEMM sweep, aggregate TFLOP/s

10.2: `logs/node6101/rocm10.2/rvs/sweep_20261130_164338`. 10.1: N = 1 and 8 `logs/node6101/rocm10.1/rvs/sweep_20261027_210929`, N = 2-7 (†) `logs/node6100/rocm10.1/rvs/sweep_20261027_151258`. 7.14: `logs/node6101/rocm7.14/rvs/sweep_20261002_080350`.

| test | Ubuntu, 10.2 | Ubuntu, 10.1 | change vs 10.1 | Ubuntu, 7.14 | change vs 7.14 | noise level | verdict | Rocky 8, 10.2 | Rocky 8 vs U10.2 | Rocky 8 vs U10.1 | Rocky 8 vs U7.14 | Rocky 8 verdict |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| fp4, N=1 | 3,973.1 | 3,972.4 | +0.0% | 3,989.8 | -0.4% | 2.5% *; ‡ 4.7% | same within noise | 4,078.9 | +2.7% | +2.7% | +2.2% | same within noise |
| fp6, N=1 | 1,241.2 | 1,237.9 | +0.3% | 1,240.9 | +0.0% | 2.5% * | same within noise | 1,241.2 | +0.0% | +0.3% | +0.0% | same within noise |
| bf6, N=1 | 1,242.0 | 1,242.5 | -0.0% | 1,240.9 | +0.1% | 2.5% * | same within noise | 1,241.2 | -0.1% | -0.1% | +0.0% | same within noise |
| fp8, N=1 | 3,622.8 | 3,665.0 | -1.2% | 3,628.8 | -0.2% | 2.5% *; ‡ 5.8% | same within noise | 3,771.9 | +4.1% | +2.9% | +3.9% | same within noise |
| bf8, N=1 | 3,291.9 | 3,214.1 | +2.4% | 3,342.0 | -1.5% | 2.5% *; ‡ 3.6% | same within noise | 3,352.2 | +1.8% | +4.3% | +0.3% | same vs U10.2; **better** vs U10.1; same vs U7.14 |
| fp16, N=1 | 1,522.7 | 1,532.4 | -0.6% | 1,519.6 | +0.2% | 2.5% *; ‡ 5.7% | same within noise | 1,567.8 | +3.0% | +2.3% | +3.2% | same within noise |
| bf16, N=1 | 1,624.5 | 1,628.5 | -0.2% | 1,631.1 | -0.4% | 2.5% *; ‡ 4.9% | same within noise | 1,677.3 | +3.3% | +3.0% | +2.8% | same within noise |
| fp32, N=1 | 151.8 | 154.3 | -1.6% | 154.1 | -1.5% | 2.1%; ‡ 3.1% | same within noise | 150.0 | -1.2% | -2.8% | -2.7% | same within noise |
| fp64, N=1 | 77.7 | 77.4 | +0.4% | 77.2 | +0.7% | 2.5% *; ‡ 3.4% | same within noise | 76.8 | -1.2% | -0.8% | -0.5% | same within noise |
| fp4, N=2 | 7,866.0 | 8,101.9 † | -2.9% | 7,887.3 | -0.3% | 2.5% *; †/‡ 4.9% | same within noise | 8,036.5 | +2.2% | -0.8% | +1.9% | same within noise |
| fp6, N=2 | 2,479.2 | 2,482.6 † | -0.1% | 2,481.2 | -0.1% | 2.5% *; † 2.5% | same within noise | 2,483.0 | +0.2% | +0.0% | +0.1% | same within noise |
| bf6, N=2 | 2,480.8 | 2,477.8 † | +0.1% | 2,482.2 | -0.1% | 2.5% *; † 2.5% | same within noise | 2,484.2 | +0.1% | +0.3% | +0.1% | same within noise |
| fp8, N=2 | 7,194.8 | 7,392.7 † | -2.7% | 7,066.4 | +1.8% | 2.5% *; †/‡ 6.8% | same within noise | 7,448.6 | +3.5% | +0.8% | +5.4% | same within noise |
| bf8, N=2 | 6,392.9 | 6,695.4 † | -4.5% | 6,550.0 | -2.4% | 2.5% *; †/‡ 6.0% | same within noise | 6,714.6 | +5.0% | +0.3% | +2.5% | same within noise |
| fp16, N=2 | 3,002.0 | 3,149.4 † | -4.7% | 3,011.5 | -0.3% | 2.5% *; †/‡ 7.5% | same within noise | 3,163.0 | +5.4% | +0.4% | +5.0% | same within noise |
| bf16, N=2 | 3,225.1 | 3,347.3 † | -3.7% | 3,209.8 | +0.5% | 2.5% *; †/‡ 6.6% | same within noise | 3,351.4 | +3.9% | +0.1% | +4.4% | same within noise |
| fp32, N=2 | 301.6 | 307.2 † | -1.8% | 308.0 | -2.1% | 2.1%; †/‡ 2.4% | same within noise | 302.6 | +0.3% | -1.5% | -1.8% | same within noise |
| fp64, N=2 | 154.6 | 153.8 † | +0.5% | 154.2 | +0.2% | 2.5% *; †/‡ 2.8% | same within noise | 154.5 | -0.1% | +0.5% | +0.2% | same within noise |
| fp4, N=3 | 11,924.0 | 11,896.1 † | +0.2% | 11,947.0 | -0.2% | 2.5% *; †/‡ 5.5% | same within noise | 11,520.0 | -3.4% | -3.2% | -3.6% | same vs U10.2; **worse** vs U10.1; same vs U7.14 |
| fp6, N=3 | 3,718.8 | 3,723.3 † | -0.1% | 3,716.1 | +0.1% | 2.5% *; †/‡ 2.7% | same within noise | 3,723.5 | +0.1% | +0.0% | +0.2% | same within noise |
| bf6, N=3 | 3,722.0 | 3,724.7 † | -0.1% | 3,715.6 | +0.2% | 2.5% *; †/‡ 2.7% | same within noise | 3,721.9 | -0.0% | -0.1% | +0.2% | same within noise |
| fp8, N=3 | 10,835.0 | 11,246.0 † | -3.7% | 10,799.8 | +0.3% | 2.5% *; †/‡ 5.0% | same within noise | 11,169.2 | +3.1% | -0.7% | +3.4% | same within noise |
| bf8, N=3 | 9,736.8 | 10,097.6 † | -3.6% | 9,924.7 | -1.9% | 2.5% *; †/‡ 4.4% | same within noise | 10,139.6 | +4.1% | +0.4% | +2.2% | same within noise |
| fp16, N=3 | 4,617.1 | 4,743.2 † | -2.7% | 4,622.2 | -0.1% | 2.5% *; †/‡ 5.3% | same within noise | 4,744.8 | +2.8% | +0.0% | +2.7% | same within noise |
| bf16, N=3 | 4,865.1 | 5,043.3 † | -3.5% | 4,875.6 | -0.2% | 2.5% *; †/‡ 5.9% | same within noise | 5,060.1 | +4.0% | +0.3% | +3.8% | same within noise |
| fp32, N=3 | 452.2 | 461.2 † | -2.0% | 461.3 | -2.0% | 2.0%; † 2.0% | same within noise | 453.5 | +0.3% | -1.7% | -1.7% | same within noise |
| fp64, N=3 | 231.3 | 230.9 † | +0.2% | 230.9 | +0.2% | 2.5% *; † 2.5% | same within noise | 231.6 | +0.1% | +0.3% | +0.3% | same within noise |
| fp4, N=4 | 12,859.9 | 12,736.6 † | +1.0% | 13,590.0 | -5.4% | 2.5% *; †/‡ 3.2% | same vs 10.1; **worse** vs 7.14 | 12,190.5 | -5.2% | -4.3% | -10.3% | **worse** vs U10.2; **worse** vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| fp6, N=4 | 4,954.9 | 4,964.0 † | -0.2% | 4,956.9 | -0.0% | 2.5% *; †/‡ 2.6% | same within noise | 4,965.6 | +0.2% | +0.0% | +0.2% | same within noise |
| bf6, N=4 | 4,954.4 | 4,966.5 † | -0.2% | 4,958.2 | -0.1% | 2.5% *; †/‡ 2.6% | same within noise | 4,965.8 | +0.2% | -0.0% | +0.2% | same within noise |
| fp8, N=4 | 14,642.5 | 14,910.7 † | -1.8% | 14,498.9 | +1.0% | 2.5% *; †/‡ 5.0% | same within noise | 15,163.5 | +3.6% | +1.7% | +4.6% | same within noise |
| bf8, N=4 | 13,144.1 | 13,490.0 † | -2.6% | 13,228.4 | -0.6% | 2.5% *; †/‡ 4.3% | same within noise | 13,497.9 | +2.7% | +0.1% | +2.0% | same within noise |
| fp16, N=4 | 6,161.3 | 6,378.7 † | -3.4% | 6,135.7 | +0.4% | 2.5% *; †/‡ 6.1% | same within noise | 6,366.4 | +3.3% | -0.2% | +3.8% | same within noise |
| bf16, N=4 | 6,507.6 | 6,777.9 † | -4.0% | 6,535.1 | -0.4% | 2.5% *; †/‡ 6.2% | same within noise | 6,783.9 | +4.2% | +0.1% | +3.8% | same within noise |
| fp32, N=4 | 602.3 | 615.7 † | -2.2% | 614.1 | -1.9% | 2.1%; †/‡ 2.4% | same within noise | 604.9 | +0.4% | -1.8% | -1.5% | same within noise |
| fp64, N=4 | 307.9 | 308.2 † | -0.1% | 307.4 | +0.2% | 2.5% *; †/‡ 2.8% | same within noise | 308.8 | +0.3% | +0.2% | +0.5% | same within noise |
| fp4, N=5 | 15,201.5 | 13,890.3 † | +9.4% | 13,515.2 | +12.5% | 2.5% *; †/‡ 9.0% | **better** vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 12,937.2 | -14.9% | -6.9% | -4.3% | $\color{red}{\textbf{worse}}$ vs U10.2; **worse** vs U10.1; same vs U7.14 |
| fp6, N=5 | 6,196.9 | 6,207.8 † | -0.2% | 6,197.2 | -0.0% | 2.5% *; †/‡ 2.7% | same within noise | 6,206.8 | +0.2% | -0.0% | +0.2% | same within noise |
| bf6, N=5 | 6,196.0 | 6,205.1 † | -0.1% | 6,193.6 | +0.0% | 2.5% *; †/‡ 2.7% | same within noise | 6,204.8 | +0.1% | -0.0% | +0.2% | same within noise |
| fp8, N=5 | 18,417.9 | 18,838.9 † | -2.2% | 18,102.5 | +1.7% | 2.5% *; †/‡ 5.2% | same within noise | 18,887.9 | +2.6% | +0.3% | +4.3% | same within noise |
| bf8, N=5 | 16,574.5 | 16,919.0 † | -2.0% | 16,580.7 | -0.0% | 2.5% *; †/‡ 6.0% | same within noise | 16,973.7 | +2.4% | +0.3% | +2.4% | same within noise |
| fp16, N=5 | 7,720.4 | 7,956.2 † | -3.0% | 7,689.9 | +0.4% | 2.5% *; †/‡ 6.4% | same within noise | 7,981.6 | +3.4% | +0.3% | +3.8% | same within noise |
| bf16, N=5 | 8,164.0 | 8,480.2 † | -3.7% | 8,151.6 | +0.2% | 2.5% *; †/‡ 6.2% | same within noise | 8,487.2 | +4.0% | +0.1% | +4.1% | same within noise |
| fp32, N=5 | 752.8 | 770.3 † | -2.3% | 767.5 | -1.9% | 2.0%; †/‡ 2.3% | **worse** vs 10.1; same vs 7.14 | 755.8 | +0.4% | -1.9% | -1.5% | same within noise |
| fp64, N=5 | 384.8 | 385.3 † | -0.1% | 384.1 | +0.2% | 2.5% *; †/‡ 2.9% | same within noise | 386.4 | +0.4% | +0.3% | +0.6% | same within noise |
| fp4, N=6 | 15,320.8 | 16,288.6 † | -5.9% | 15,823.3 | -3.2% | 2.5% *; †/‡ 22.8% | same vs 10.1; **worse** vs 7.14 | 15,655.8 | +2.2% | -3.9% | -1.1% | same vs U10.2; **worse** vs U10.1; same vs U7.14 |
| fp6, N=6 | 7,437.4 | 7,442.3 † | -0.1% | 7,436.1 | +0.0% | 2.5% *; †/‡ 2.8% | same within noise | 7,444.2 | +0.1% | +0.0% | +0.1% | same within noise |
| bf6, N=6 | 7,418.2 | 7,437.1 † | -0.3% | 7,434.2 | -0.2% | 2.5% *; †/‡ 2.7% | same within noise | 7,444.5 | +0.4% | +0.1% | +0.1% | same within noise |
| fp8, N=6 | 22,053.9 | 22,820.8 † | -3.4% | 22,145.6 | -0.4% | 2.5% *; †/‡ 5.0% | same within noise | 22,818.7 | +3.5% | -0.0% | +3.0% | same within noise |
| bf8, N=6 | 19,648.6 | 20,438.7 † | -3.9% | 20,024.7 | -1.9% | 2.5% *; †/‡ 4.3% | same within noise | 20,399.1 | +3.8% | -0.2% | +1.9% | same within noise |
| fp16, N=6 | 9,373.9 | 9,593.6 † | -2.3% | 9,369.9 | +0.0% | 2.5% *; †/‡ 5.0% | same within noise | 9,601.0 | +2.4% | +0.1% | +2.5% | same within noise |
| bf16, N=6 | 9,893.7 | 10,156.0 † | -2.6% | 9,915.9 | -0.2% | 2.5% *; †/‡ 5.6% | same within noise | 10,219.5 | +3.3% | +0.6% | +3.1% | same within noise |
| fp32, N=6 | 904.3 | 923.9 † | -2.1% | 921.7 | -1.9% | 2.0%; †/‡ 2.2% | same within noise | 906.2 | +0.2% | -1.9% | -1.7% | same within noise |
| fp64, N=6 | 462.6 | 462.1 † | +0.1% | 461.5 | +0.2% | 2.5% *; †/‡ 2.7% | same within noise | 463.3 | +0.2% | +0.3% | +0.4% | same within noise |
| fp4, N=7 | 17,562.2 | 15,710.6 † | +11.8% | 16,653.5 | +5.5% | 2.5% *; †/‡ 12.3% | same vs 10.1; **better** vs 7.14 | 17,661.2 | +0.6% | +12.4% | +6.1% | same vs U10.2; $\color{red}{\textbf{better}}$ vs U10.1; same vs U7.14 |
| fp6, N=7 | 8,663.0 | 8,685.6 † | -0.3% | 8,631.8 | +0.4% | 2.5% *; †/‡ 3.1% | same within noise | 8,686.0 | +0.3% | +0.0% | +0.6% | same within noise |
| bf6, N=7 | 8,673.1 | 8,686.5 † | -0.2% | 8,679.1 | -0.1% | 2.5% *; †/‡ 2.9% | same within noise | 8,681.0 | +0.1% | -0.1% | +0.0% | same within noise |
| fp8, N=7 | 25,832.4 | 26,617.8 † | -3.0% | 25,822.6 | +0.0% | 2.5% *; †/‡ 4.1% | same within noise | 26,368.0 | +2.1% | -0.9% | +2.1% | same within noise |
| bf8, N=7 | 23,120.8 | 23,707.8 † | -2.5% | 23,343.7 | -1.0% | 2.5% *; †/‡ 4.2% | same within noise | 23,832.6 | +3.1% | +0.5% | +2.1% | same within noise |
| fp16, N=7 | 10,895.3 | 11,208.4 † | -2.8% | 10,895.0 | +0.0% | 2.5% *; †/‡ 5.7% | same within noise | 11,222.8 | +3.0% | +0.1% | +3.0% | same within noise |
| bf16, N=7 | 11,533.3 | 11,911.9 † | -3.2% | 11,601.6 | -0.6% | 2.5% *; †/‡ 5.2% | same within noise | 11,930.5 | +3.4% | +0.2% | +2.8% | same within noise |
| fp32, N=7 | 1,055.1 | 1,076.8 † | -2.0% | 1,075.8 | -1.9% | 2.0%; † 2.0% | same within noise | 1,056.5 | +0.1% | -1.9% | -1.8% | same within noise |
| fp64, N=7 | 539.6 | 538.5 † | +0.2% | 538.5 | +0.2% | 2.5% *; † 2.5% | same within noise | 540.1 | +0.1% | +0.3% | +0.3% | same within noise |
| fp4, N=8 | 17,620.8 | 22,012.5 | -20.0% | 17,099.5 | +3.0% | 2.5% *; ‡ 2.9% | $\color{red}{\textbf{worse}}$ vs 10.1; **better** vs 7.14 | 15,239.0 | -13.5% | -30.8% | -10.9% | $\color{red}{\textbf{worse}}$ vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| fp6, N=8 | 9,845.7 | 9,802.5 | +0.4% | 9,913.7 | -0.7% | 2.5% *; ‡ 2.6% | same within noise | 9,927.9 | +0.8% | +1.3% | +0.1% | same within noise |
| bf6, N=8 | 9,914.3 | 9,919.9 | -0.1% | 9,915.2 | -0.0% | 2.5% * | same within noise | 9,922.3 | +0.1% | +0.0% | +0.1% | same within noise |
| fp8, N=8 | 29,504.4 | 29,408.6 | +0.3% | 29,312.9 | +0.7% | 2.5% *; ‡ 5.7% | same within noise | 30,082.5 | +2.0% | +2.3% | +2.6% | same within noise |
| bf8, N=8 | 26,547.9 | 26,774.3 | -0.8% | 26,600.0 | -0.2% | 2.5% *; ‡ 5.0% | same within noise | 27,249.3 | +2.6% | +1.8% | +2.4% | same within noise |
| fp16, N=8 | 12,412.9 | 12,388.3 | +0.2% | 12,484.6 | -0.6% | 2.5%; ‡ 4.7% | same within noise | 12,740.2 | +2.6% | +2.8% | +2.0% | same within noise |
| bf16, N=8 | 13,120.8 | 13,120.5 | +0.0% | 13,200.5 | -0.6% | 2.5% *; ‡ 5.1% | same within noise | 13,580.4 | +3.5% | +3.5% | +2.9% | same within noise |
| fp32, N=8 | 1,206.0 | 1,229.4 | -1.9% | 1,228.8 | -1.9% | 2.0%; ‡ 2.2% | same within noise | 1,207.7 | +0.1% | -1.8% | -1.7% | same within noise |
| fp64, N=8 | 616.5 | 614.9 | +0.3% | 615.0 | +0.2% | 2.5% *; ‡ 2.7% | same within noise | 617.3 | +0.1% | +0.4% | +0.4% | same within noise |

What the versions and logs show:

- **FP4, N = 4-8 (one RVS process):** changes from -20.0% to +12.5%, in both directions. With several GPUs in one process the per-GPU FP4 values spread widely: in the node6101 FP4 test (section 3) one process for 8 GPUs gave 1,505-3,446 TFLOP/s per GPU. The sweep's 8-GPU value on 10.1 (22,012.5) is 25% above the 10.2 sweep value and 15% above the 10.2 one-process run (19,155). Deduction: run-to-run variation of the multi-GPU FP4 run, not a version effect. Section 3 gives the stable FP4 number.
- **Rocky 8:** of the 64 non-FP4 rows, only bf8 N = 1 differs (+4.3% vs 10.1).
  - FP4 with 3 or more GPUs in one process varies from -30.8% to +12.4% against the Ubuntu columns: the same run-to-run variation as in the Ubuntu columns.
  - Rocky 8 FP32 is 1.5-2.8% lower than 10.1 and 7.14 and within 1.2% of Ubuntu 10.2, the same hipBLASLt 1.5.0 offset.
- **Same-node rows (N = 1 and 8, all versions on node6101):** all are the same within noise except fp4 N = 8 vs 10.1 (-20.0%) and vs 7.14 (+3.0%).
- **fp32, N = 5, vs 10.1 (†, -2.3%, limit 2.3%):** at the limit. It is the same FP32 offset as at every other N (below).
- **FP32:** -1.5% to -2.3% vs 10.1 and -1.5% to -2.1% vs 7.14 at every N. Only fp32 N = 5 vs 10.1 is above its limit. The direction and size match the measured hipBLASLt 1.5.0 kernel choice. On node6101, hipBLASLt 1.5.0 runs tile MT80x256x32 (7.250 ms per call) and hipBLASLt 1.4.1 runs MT256x256x32 (7.122 ms) ([`../rocm-10.2/rocm10.2-vs-rocm10.1-compute.md`](../rocm-10.2/rocm10.2-vs-rocm10.1-compute.md)).

## 3. FP4, one RVS process per GPU (N = 8)

10.2: `logs/node6101/rocm10.2/rvs/fp4_multiproc_20261130_191147/summary.txt` (32,210 and 19,155). 10.1 (†): `logs/node6100/rocm10.1/rvs/fp4_multiproc_20261027_210929/summary.txt` (32,818 and 17,742).

| test | Ubuntu, 10.2 | Ubuntu, 10.1 | change vs 10.1 | Ubuntu, 7.14 | change vs 7.14 | noise level | verdict | Rocky 8, 10.2 | Rocky 8 vs U10.2 | Rocky 8 vs U10.1 | Rocky 8 vs U7.14 | Rocky 8 verdict |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| one process per GPU, sum of 8 GPUs | 32,210 | 32,818 † | -1.9% | not run | – | 2.5% * | same within noise | 32,826 | +1.9% | +0.0% | – | same within noise |
| one process per GPU, mean per GPU | 4,026 | 4,102 † | -1.9% | not run | – | 2.5% * | same within noise | 4,103 | +1.9% | +0.0% | – | same within noise |
| one process for 8 GPUs, sum | 19,155 | 17,742 † | +8.0% | not run | – | 2.5% * | **better** vs 10.1 | 18,465 | -3.6% | +4.1% | – | **worse** vs U10.2; **better** vs U10.1 |

- 7.14: not run. Neither `logs/node6101/rocm7.14/rvs/` nor `logs/node6100/rocm7.14/rvs/` has an `fp4_multiproc` run.
- One process per GPU is the same (-1.9%). Per GPU: 3,901-4,083 (10.2, node6101) and 4,034-4,161 (10.1, node6100) TFLOP/s.
- **Rocky 8:** one process per GPU gives 32,826 (4,034-4,174 per GPU), the same as all Ubuntu values. One process for 8 GPUs gives 18,465: -3.6% vs Ubuntu 10.2 and +4.1% vs 10.1, both run-to-run variation of this mode.
- **One process for 8 GPUs (+8.0%):** in this mode the per-GPU values on node6101 range from 1,505 to 3,446 TFLOP/s within one run, and the RVS sweep (section 2) gives 17,620.8 for the same 8 GPUs on 10.2. Deduction: run-to-run variation.

## 4. RCCL bandwidth, 1 node

Single-process rccl-tests, bus bandwidth at the largest size, GB/s.
- 10.2: `results/rocm-10.2/node6101/rccl.csv`.
- 10.1: N = 8 default `results/rocm-10.1/node6101/rccl.csv`; N = 2-7 and the configs (†) `results/rocm-10.1/node6100/rccl.csv`.
- 7.14: `results/node6101/rocm7.14/rccl.csv`.

For all_gather and all_reduce the value of the later run of each date is used.

Default settings:

| test | Ubuntu, 10.2 | Ubuntu, 10.1 | change vs 10.1 | Ubuntu, 7.14 | change vs 7.14 | noise level | verdict | Rocky 8, 10.2 | Rocky 8 vs U10.2 | Rocky 8 vs U10.1 | Rocky 8 vs U7.14 | Rocky 8 verdict |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| all_gather, N=2 | 59.66 | 59.73 † | -0.1% | 59.47 | +0.3% | 7.8% *; †/‡ 8.1% | same within noise | 59.88 | +0.4% | +0.3% | +0.7% | same within noise |
| all_gather, N=3 | 91.65 | 91.18 † | +0.5% | 91.38 | +0.3% | 7.8% *; †/‡ 11.6% | same within noise | 91.29 | -0.4% | +0.1% | -0.1% | same within noise |
| all_gather, N=4 | 168.08 | 167.23 † | +0.5% | 167.77 | +0.2% | 7.8% *; †/‡ 8.0% | same within noise | 167.30 | -0.5% | +0.0% | -0.3% | same within noise |
| all_gather, N=5 | 45.83 | 45.85 † | -0.0% | 46.05 | -0.5% | 7.8% *; †/‡ 8.1% | same within noise | 45.74 | -0.2% | -0.2% | -0.7% | same within noise |
| all_gather, N=6 | 44.50 | 44.62 † | -0.3% | 44.59 | -0.2% | 7.8% *; †/‡ 7.9% | same within noise | 44.47 | -0.1% | -0.3% | -0.3% | same within noise |
| all_gather, N=7 | 43.88 | 43.79 † | +0.2% | 43.62 | +0.6% | 7.8% *; †/‡ 8.2% | same within noise | 43.77 | -0.3% | -0.0% | +0.3% | same within noise |
| all_gather, N=8 | 389.86 | 388.04 | +0.5% | 389.68 | +0.0% | 7.8% *; ‡ 8.0% | same within noise | 388.90 | -0.2% | +0.2% | -0.2% | same within noise |
| all_reduce, N=2 | 59.79 | 59.50 † | +0.5% | 59.92 | -0.2% | 7.8% *; †/‡ 8.4% | same within noise | 59.59 | -0.3% | +0.2% | -0.6% | same within noise |
| all_reduce, N=3 | 91.47 | 91.65 † | -0.2% | 93.41 | -2.1% | 7.8% *; †/‡ 8.0% | same within noise | 91.39 | -0.1% | -0.3% | -2.2% | same within noise |
| all_reduce, N=4 | 169.45 | 169.28 † | +0.1% | 169.12 | +0.2% | 7.8% *; †/‡ 8.0% | same within noise | 169.10 | -0.2% | -0.1% | -0.0% | same within noise |
| all_reduce, N=5 | 46.90 | 46.92 † | -0.0% | 48.20 | -2.7% | 7.8% *; †/‡ 7.9% | same within noise | 46.84 | -0.1% | -0.2% | -2.8% | same within noise |
| all_reduce, N=6 | 46.54 | 46.99 † | -1.0% | 47.64 | -2.3% | 7.8% *; † 7.8% | same within noise | 46.47 | -0.2% | -1.1% | -2.5% | same within noise |
| all_reduce, N=7 | 46.45 | 46.78 † | -0.7% | 47.61 | -2.4% | 7.8% *; †/‡ 8.6% | same within noise | 46.63 | +0.4% | -0.3% | -2.1% | same within noise |
| all_reduce, N=8 | 393.27 | 395.97 | -0.7% | 398.02 | -1.2% | 7.8% *; ‡ 8.4% | same within noise | 396.04 | +0.7% | +0.0% | -0.5% | same within noise |
| alltoall, N=2 | 58.96 | 58.48 † | +0.8% | 59.14 | -0.3% | 7.8% *; †/‡ 8.6% | same within noise | 58.57 | -0.7% | +0.2% | -1.0% | same within noise |
| alltoall, N=3 | 113.31 | 112.86 † | +0.4% | 112.95 | +0.3% | 7.8% *; †/‡ 7.9% | same within noise | 112.78 | -0.5% | -0.1% | -0.2% | same within noise |
| alltoall, N=4 | 154.62 | 155.16 † | -0.3% | 154.81 | -0.1% | 7.8% *; †/‡ 7.9% | same within noise | 155.37 | +0.5% | +0.1% | +0.4% | same within noise |
| alltoall, N=5 | 61.45 | 61.38 † | +0.1% | 61.25 | +0.3% | 7.8% *; †/‡ 8.2% | same within noise | 61.32 | -0.2% | -0.1% | +0.1% | same within noise |
| alltoall, N=6 | 61.45 | 61.67 † | -0.4% | 61.48 | -0.0% | 7.8% *; † 7.8% | same within noise | 61.44 | -0.0% | -0.4% | -0.1% | same within noise |
| alltoall, N=7 | 61.80 | 61.81 † | -0.0% | 61.82 | -0.0% | 7.8% *; †/‡ 7.9% | same within noise | 61.84 | +0.1% | +0.0% | +0.0% | same within noise |
| alltoall, N=8 | 347.69 | 347.20 | +0.1% | 347.51 | +0.1% | 7.8% * | same within noise | 347.36 | -0.1% | +0.0% | -0.0% | same within noise |
| alltoallv, N=2 | 59.08 | 59.02 † | +0.1% | 59.06 | +0.0% | 7.8% *; †/‡ 8.4% | same within noise | 59.08 | +0.0% | +0.1% | +0.0% | same within noise |
| alltoallv, N=3 | 88.13 | 88.77 † | -0.7% | 87.84 | +0.3% | 7.8% *; † 7.8% | same within noise | 88.10 | -0.0% | -0.8% | +0.3% | same within noise |
| alltoallv, N=4 | 114.74 | 114.68 † | +0.1% | 113.87 | +0.8% | 7.8% *; † 7.8% | same within noise | 114.05 | -0.6% | -0.5% | +0.2% | same within noise |
| alltoallv, N=5 | 45.19 | 46.12 † | -2.0% | 45.17 | +0.0% | 7.8% *; †/‡ 8.3% | same within noise | 45.54 | +0.8% | -1.3% | +0.8% | same within noise |
| alltoallv, N=6 | 41.56 | 41.75 † | -0.5% | 41.60 | -0.1% | 7.8% *; †/‡ 8.2% | same within noise | 41.47 | -0.2% | -0.7% | -0.3% | same within noise |
| alltoallv, N=7 | 40.80 | 40.59 † | +0.5% | 40.78 | +0.0% | 7.8% *; †/‡ 8.6% | same within noise | 40.82 | +0.0% | +0.6% | +0.1% | same within noise |
| alltoallv, N=8 | 218.85 | 219.75 | -0.4% | 220.36 | -0.7% | 7.8% *; ‡ 8.8% | same within noise | 219.09 | +0.1% | -0.3% | -0.6% | same within noise |
| broadcast, N=2 | 61.94 | 62.14 † | -0.3% | 62.67 | -1.2% | 7.8% *; †/‡ 8.9% | same within noise | 62.05 | +0.2% | -0.1% | -1.0% | same within noise |
| broadcast, N=3 | 86.95 | 87.13 † | -0.2% | 87.41 | -0.5% | 7.8% *; †/‡ 8.0% | same within noise | 87.28 | +0.4% | +0.2% | -0.1% | same within noise |
| broadcast, N=4 | 176.08 | 175.99 † | +0.1% | 176.43 | -0.2% | 7.8% *; †/‡ 8.0% | same within noise | 176.45 | +0.2% | +0.3% | +0.0% | same within noise |
| broadcast, N=5 | 39.85 | 39.29 † | +1.4% | 40.00 | -0.4% | 2.6%; †/‡ 2.9% | same within noise | 39.91 | +0.2% | +1.6% | -0.2% | same within noise |
| broadcast, N=6 | 39.22 | 39.44 † | -0.6% | 39.09 | +0.3% | 7.8% *; †/‡ 8.9% | same within noise | 39.51 | +0.7% | +0.2% | +1.1% | same within noise |
| broadcast, N=7 | 39.45 | 39.53 † | -0.2% | 39.71 | -0.7% | 2.2%; †/‡ 2.3% | same within noise | 39.39 | -0.2% | -0.4% | -0.8% | same within noise |
| broadcast, N=8 | 390.21 | 388.66 | +0.4% | 389.74 | +0.1% | 2.1%; ‡ 2.3% | same within noise | 389.91 | -0.1% | +0.3% | +0.0% | same within noise |
| gather, N=2 | 61.45 | 61.75 † | -0.5% | 61.81 | -0.6% | 7.8% *; † 7.8% | same within noise | 61.47 | +0.0% | -0.5% | -0.6% | same within noise |
| gather, N=3 | 122.56 | 122.99 † | -0.3% | 122.71 | -0.1% | 7.8% *; †/‡ 7.9% | same within noise | 122.46 | -0.1% | -0.4% | -0.2% | same within noise |
| gather, N=4 | 182.41 | 181.98 † | +0.2% | 182.28 | +0.1% | 7.8% *; † 7.8% | same within noise | 182.30 | -0.1% | +0.2% | +0.0% | same within noise |
| gather, N=5 | 75.83 | 70.02 † | +8.3% | 70.73 | +7.2% | 7.8%; †/‡ 11.2% | same within noise | 73.64 | -2.9% | +5.2% | +4.1% | same within noise |
| gather, N=6 | 80.00 | 77.01 † | +3.9% | 76.16 | +5.0% | 7.8% *; †/‡ 9.1% | same within noise | 77.79 | -2.8% | +1.0% | +2.1% | same within noise |
| gather, N=7 | 87.25 | 81.35 † | +7.3% | 83.78 | +4.1% | 4.5%; †/‡ 8.6% | same within noise | 87.16 | -0.1% | +7.1% | +4.0% | same vs U10.2; **better** vs U10.1; same vs U7.14 |
| gather, N=8 | 424.87 | 422.10 | +0.7% | 422.82 | +0.5% | 3.1%; ‡ 3.6% | same within noise | 424.60 | -0.1% | +0.6% | +0.4% | same within noise |
| reduce, N=2 | 61.74 | 61.69 † | +0.1% | 61.78 | -0.1% | 7.8% *; †/‡ 8.3% | same within noise | 61.72 | -0.0% | +0.0% | -0.1% | same within noise |
| reduce, N=3 | 96.78 | 100.20 † | -3.4% | 100.65 | -3.8% | 7.8% *; † 7.8% | same within noise | 96.56 | -0.2% | -3.6% | -4.1% | same within noise |
| reduce, N=4 | 170.10 | 171.39 † | -0.8% | 170.02 | +0.0% | 7.8% *; †/‡ 8.1% | same within noise | 170.30 | +0.1% | -0.6% | +0.2% | same within noise |
| reduce, N=5 | 44.17 | 46.38 † | -4.8% | 45.84 | -3.6% | 7.8% *; †/‡ 8.9% | same within noise | 44.91 | +1.7% | -3.2% | -2.0% | same within noise |
| reduce, N=6 | 43.88 | 45.08 † | -2.7% | 45.59 | -3.8% | 7.8% *; †/‡ 8.2% | same within noise | 43.85 | -0.1% | -2.7% | -3.8% | same within noise |
| reduce, N=7 | 44.02 | 45.14 † | -2.5% | 45.56 | -3.4% | 7.8% *; †/‡ 8.9% | same within noise | 43.49 | -1.2% | -3.7% | -4.5% | same within noise |
| reduce, N=8 | 329.65 | 333.90 | -1.3% | 328.55 | +0.3% | 7.8% *; ‡ 9.8% | same within noise | 328.63 | -0.3% | -1.6% | +0.0% | same within noise |
| reduce_scatter, N=2 | 57.15 | 56.94 † | +0.4% | 57.60 | -0.8% | 7.8% *; †/‡ 9.0% | same within noise | 55.60 | -2.7% | -2.4% | -3.5% | same within noise |
| reduce_scatter, N=3 | 80.94 | 79.86 † | +1.4% | 81.91 | -1.2% | 7.8% *; † 7.8% | same within noise | 81.21 | +0.3% | +1.7% | -0.9% | same within noise |
| reduce_scatter, N=4 | 166.65 | 165.63 † | +0.6% | 166.27 | +0.2% | 7.8% *; †/‡ 8.0% | same within noise | 166.42 | -0.1% | +0.5% | +0.1% | same within noise |
| reduce_scatter, N=5 | 45.70 | 44.85 † | +1.9% | 46.71 | -2.2% | 7.8% *; †/‡ 8.5% | same within noise | 45.92 | +0.5% | +2.4% | -1.7% | same within noise |
| reduce_scatter, N=6 | 46.78 | 45.48 † | +2.9% | 47.56 | -1.6% | 7.8% *; †/‡ 7.9% | same within noise | 46.70 | -0.2% | +2.7% | -1.8% | same within noise |
| reduce_scatter, N=7 | 47.06 | 46.18 † | +1.9% | 47.78 | -1.5% | 7.8% *; †/‡ 8.2% | same within noise | 47.21 | +0.3% | +2.2% | -1.2% | same within noise |
| reduce_scatter, N=8 | 389.54 | 385.54 | +1.0% | 388.87 | +0.2% | 7.8% *; ‡ 7.9% | same within noise | 390.69 | +0.3% | +1.3% | +0.5% | same within noise |
| scatter, N=2 | 61.57 | 61.86 † | -0.5% | 62.13 | -0.9% | 7.8% *; †/‡ 8.1% | same within noise | 61.35 | -0.4% | -0.8% | -1.3% | same within noise |
| scatter, N=3 | 122.70 | 120.76 † | +1.6% | 122.31 | +0.3% | 7.8% *; †/‡ 7.9% | same within noise | 120.78 | -1.6% | +0.0% | -1.3% | same within noise |
| scatter, N=4 | 178.79 | 180.28 † | -0.8% | 180.30 | -0.8% | 7.8% *; † 7.8% | same within noise | 178.24 | -0.3% | -1.1% | -1.1% | same within noise |
| scatter, N=5 | 75.84 | 76.88 † | -1.4% | 75.73 | +0.1% | 7.8% *; †/‡ 8.5% | same within noise | 76.41 | +0.8% | -0.6% | +0.9% | same within noise |
| scatter, N=6 | 80.03 | 81.67 † | -2.0% | 79.89 | +0.2% | 7.8% *; †/‡ 8.2% | same within noise | 80.21 | +0.2% | -1.8% | +0.4% | same within noise |
| scatter, N=7 | 83.62 | 83.60 † | +0.0% | 84.22 | -0.7% | 7.8% *; †/‡ 8.7% | same within noise | 84.28 | +0.8% | +0.8% | +0.1% | same within noise |
| scatter, N=8 | 397.56 | 396.75 | +0.2% | 396.11 | +0.4% | 7.8% *; ‡ 7.9% | same within noise | 398.31 | +0.2% | +0.4% | +0.6% | same within noise |
| sendrecv, N=2 | 58.83 | 58.99 † | -0.3% | 58.43 | +0.7% | 7.8% *; †/‡ 7.9% | same within noise | 58.38 | -0.8% | -1.0% | -0.1% | same within noise |
| sendrecv, N=3 | 60.53 | 60.77 † | -0.4% | 60.52 | +0.0% | 7.8% *; †/‡ 8.2% | same within noise | 60.70 | +0.3% | -0.1% | +0.3% | same within noise |
| sendrecv, N=4 | 60.63 | 60.62 † | +0.0% | 60.86 | -0.4% | 7.8% *; †/‡ 8.0% | same within noise | 60.62 | -0.0% | +0.0% | -0.4% | same within noise |
| sendrecv, N=5 | 60.66 | 60.86 † | -0.3% | 60.14 | +0.9% | 7.8% *; †/‡ 8.3% | same within noise | 60.45 | -0.3% | -0.7% | +0.5% | same within noise |
| sendrecv, N=6 | 60.58 | 60.62 † | -0.1% | 60.59 | -0.0% | 7.8% *; †/‡ 8.2% | same within noise | 60.29 | -0.5% | -0.5% | -0.5% | same within noise |
| sendrecv, N=7 | 60.80 | 60.54 † | +0.4% | 60.40 | +0.7% | 7.8% *; †/‡ 7.9% | same within noise | 60.46 | -0.6% | -0.1% | +0.1% | same within noise |
| sendrecv, N=8 | 60.64 | 60.13 | +0.8% | 60.51 | +0.2% | 7.8% *; ‡ 8.1% | same within noise | 60.33 | -0.5% | +0.3% | -0.3% | same within noise |

Config sweep (all_gather, all_reduce):

| test | Ubuntu, 10.2 | Ubuntu, 10.1 | change vs 10.1 | Ubuntu, 7.14 | change vs 7.14 | noise level | verdict | Rocky 8, 10.2 | Rocky 8 vs U10.2 | Rocky 8 vs U10.1 | Rocky 8 vs U7.14 | Rocky 8 verdict |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| all_gather, no_mscll, N=2 | 59.60 | 59.29 † | +0.5% | 59.43 | +0.3% | 7.8% *; †/‡ 7.9% | same within noise | 59.57 | -0.1% | +0.5% | +0.2% | same within noise |
| all_gather, no_mscll, N=3 | 88.64 | 91.22 † | -2.8% | 88.50 | +0.2% | 7.8% *; †/‡ 8.7% | same within noise | 91.35 | +3.1% | +0.1% | +3.2% | same within noise |
| all_gather, no_mscll, N=4 | 167.26 | 167.68 † | -0.3% | 167.31 | -0.0% | 7.8% *; † 7.8% | same within noise | 167.45 | +0.1% | -0.1% | +0.1% | same within noise |
| all_gather, no_mscll, N=5 | 45.75 | 45.89 † | -0.3% | 46.20 | -1.0% | 7.8% *; †/‡ 8.1% | same within noise | 45.91 | +0.3% | +0.0% | -0.6% | same within noise |
| all_gather, no_mscll, N=6 | 44.49 | 44.42 † | +0.2% | 44.55 | -0.1% | 7.8% *; † 7.8% | same within noise | 44.49 | +0.0% | +0.2% | -0.1% | same within noise |
| all_gather, no_mscll, N=7 | 43.70 | 43.70 † | +0.0% | 43.50 | +0.5% | 7.8% *; †/‡ 8.9% | same within noise | 43.73 | +0.1% | +0.1% | +0.5% | same within noise |
| all_gather, no_mscll, N=8 | 389.82 | 390.37 † | -0.1% | 390.57 | -0.2% | 7.8% *; †/‡ 8.0% | same within noise | 388.59 | -0.3% | -0.5% | -0.5% | same within noise |
| all_gather, proto_simple, N=2 | 59.42 | 59.28 † | +0.2% | 59.50 | -0.1% | 7.8% *; †/‡ 8.0% | same within noise | 59.58 | +0.3% | +0.5% | +0.1% | same within noise |
| all_gather, proto_simple, N=3 | 87.44 | 91.04 † | -4.0% | 88.25 | -0.9% | 7.8% *; †/‡ 11.1% | same within noise | 91.33 | +4.4% | +0.3% | +3.5% | same within noise |
| all_gather, proto_simple, N=4 | 168.02 | 167.81 † | +0.1% | 167.44 | +0.3% | 7.8% *; † 7.8% | same within noise | 167.08 | -0.6% | -0.4% | -0.2% | same within noise |
| all_gather, proto_simple, N=5 | 45.94 | 45.93 † | +0.0% | 45.74 | +0.4% | 7.8% *; †/‡ 8.2% | same within noise | 45.89 | -0.1% | -0.1% | +0.3% | same within noise |
| all_gather, proto_simple, N=6 | 44.19 | 44.45 † | -0.6% | 44.61 | -0.9% | 7.8% *; †/‡ 8.0% | same within noise | 44.21 | +0.0% | -0.5% | -0.9% | same within noise |
| all_gather, proto_simple, N=7 | 43.70 | 43.61 † | +0.2% | 43.75 | -0.1% | 7.8% *; †/‡ 8.0% | same within noise | 43.74 | +0.1% | +0.3% | -0.0% | same within noise |
| all_gather, proto_simple, N=8 | 389.68 | 388.73 † | +0.2% | 389.22 | +0.1% | 7.8% *; †/‡ 8.0% | same within noise | 387.92 | -0.5% | -0.2% | -0.3% | same within noise |
| all_gather, ring, N=2 | 59.60 | 59.19 † | +0.7% | 59.90 | -0.5% | 7.8% *; †/‡ 8.2% | same within noise | 59.86 | +0.4% | +1.1% | -0.1% | same within noise |
| all_gather, ring, N=3 | 87.81 | 91.18 † | -3.7% | 91.40 | -3.9% | 7.8% *; †/‡ 12.2% | same within noise | 87.97 | +0.2% | -3.5% | -3.8% | same within noise |
| all_gather, ring, N=4 | 167.26 | 167.36 † | -0.1% | 166.83 | +0.3% | 7.8% *; †/‡ 8.1% | same within noise | 167.28 | +0.0% | -0.0% | +0.3% | same within noise |
| all_gather, ring, N=5 | 45.62 | 45.92 † | -0.7% | 46.32 | -1.5% | 7.8% *; †/‡ 8.5% | same within noise | 45.83 | +0.5% | -0.2% | -1.1% | same within noise |
| all_gather, ring, N=6 | 44.20 | 44.55 † | -0.8% | 44.41 | -0.5% | 7.8% *; †/‡ 7.9% | same within noise | 44.23 | +0.1% | -0.7% | -0.4% | same within noise |
| all_gather, ring, N=7 | 43.63 | 43.70 † | -0.2% | 43.59 | +0.1% | 7.8% *; †/‡ 8.1% | same within noise | 43.74 | +0.3% | +0.1% | +0.3% | same within noise |
| all_gather, ring, N=8 | 389.39 | 389.05 † | +0.1% | 390.26 | -0.2% | 7.8% *; †/‡ 8.2% | same within noise | 387.31 | -0.5% | -0.4% | -0.8% | same within noise |
| all_gather, tree, N=2 | 59.83 | 59.68 † | +0.3% | 59.72 | +0.2% | 7.8% *; †/‡ 8.1% | same within noise | 59.86 | +0.1% | +0.3% | +0.2% | same within noise |
| all_gather, tree, N=3 | 88.42 | 88.20 † | +0.2% | 88.00 | +0.5% | 7.8% *; †/‡ 8.8% | same within noise | 91.29 | +3.2% | +3.5% | +3.7% | same within noise |
| all_gather, tree, N=4 | 167.08 | 167.74 † | -0.4% | 167.40 | -0.2% | 7.8% *; †/‡ 7.9% | same within noise | 167.14 | +0.0% | -0.4% | -0.2% | same within noise |
| all_gather, tree, N=5 | 45.71 | 45.91 † | -0.4% | 46.18 | -1.0% | 7.8% *; †/‡ 8.2% | same within noise | 45.76 | +0.1% | -0.3% | -0.9% | same within noise |
| all_gather, tree, N=6 | 44.26 | 44.40 † | -0.3% | 44.37 | -0.2% | 7.8% *; †/‡ 8.0% | same within noise | 44.31 | +0.1% | -0.2% | -0.1% | same within noise |
| all_gather, tree, N=7 | 43.59 | 43.65 † | -0.1% | 43.63 | -0.1% | 7.8% *; †/‡ 8.7% | same within noise | 43.69 | +0.2% | +0.1% | +0.1% | same within noise |
| all_gather, tree, N=8 | 388.43 | 390.29 † | -0.5% | 387.85 | +0.1% | 7.8% *; †/‡ 8.2% | same within noise | 387.66 | -0.2% | -0.7% | -0.0% | same within noise |
| all_reduce, no_mscll, N=2 | 59.56 | 59.51 † | +0.1% | 59.86 | -0.5% | 7.8% *; †/‡ 8.1% | same within noise | 59.87 | +0.5% | +0.6% | +0.0% | same within noise |
| all_reduce, no_mscll, N=3 | 91.08 | 92.01 † | -1.0% | 93.67 | -2.8% | 7.8% *; † 7.8% | same within noise | 91.28 | +0.2% | -0.8% | -2.6% | same within noise |
| all_reduce, no_mscll, N=4 | 168.95 | 168.98 † | -0.0% | 168.74 | +0.1% | 7.8% *; †/‡ 7.9% | same within noise | 168.84 | -0.1% | -0.1% | +0.1% | same within noise |
| all_reduce, no_mscll, N=5 | 46.76 | 47.18 † | -0.9% | 48.00 | -2.6% | 7.8% *; †/‡ 8.4% | same within noise | 47.04 | +0.6% | -0.3% | -2.0% | same within noise |
| all_reduce, no_mscll, N=6 | 46.50 | 46.58 † | -0.2% | 47.53 | -2.2% | 7.8% *; †/‡ 8.1% | same within noise | 46.55 | +0.1% | -0.1% | -2.1% | same within noise |
| all_reduce, no_mscll, N=7 | 46.55 | 46.60 † | -0.1% | 47.58 | -2.2% | 7.8% *; †/‡ 8.4% | same within noise | 46.72 | +0.4% | +0.3% | -1.8% | same within noise |
| all_reduce, no_mscll, N=8 | 393.22 | 396.33 † | -0.8% | 395.98 | -0.7% | 7.8% *; †/‡ 8.0% | same within noise | 396.21 | +0.8% | -0.0% | +0.1% | same within noise |
| all_reduce, proto_simple, N=2 | 59.77 | 59.51 † | +0.4% | 59.67 | +0.2% | 7.8% *; †/‡ 8.0% | same within noise | 59.56 | -0.4% | +0.1% | -0.2% | same within noise |
| all_reduce, proto_simple, N=3 | 91.35 | 91.65 † | -0.3% | 93.66 | -2.5% | 7.8% *; †/‡ 7.9% | same within noise | 91.15 | -0.2% | -0.5% | -2.7% | same within noise |
| all_reduce, proto_simple, N=4 | 169.42 | 169.24 † | +0.1% | 168.78 | +0.4% | 7.8% *; †/‡ 7.9% | same within noise | 169.07 | -0.2% | -0.1% | +0.2% | same within noise |
| all_reduce, proto_simple, N=5 | 46.80 | 47.12 † | -0.7% | 47.98 | -2.5% | 7.8% *; †/‡ 8.4% | same within noise | 46.70 | -0.2% | -0.9% | -2.7% | same within noise |
| all_reduce, proto_simple, N=6 | 46.54 | 46.63 † | -0.2% | 47.68 | -2.4% | 7.8% *; †/‡ 7.9% | same within noise | 46.46 | -0.2% | -0.4% | -2.6% | same within noise |
| all_reduce, proto_simple, N=7 | 46.50 | 46.63 † | -0.3% | 47.61 | -2.3% | 7.8% *; †/‡ 8.7% | same within noise | 46.62 | +0.3% | -0.0% | -2.1% | same within noise |
| all_reduce, proto_simple, N=8 | 395.67 | 396.14 † | -0.1% | 397.43 | -0.4% | 7.8% *; †/‡ 7.9% | same within noise | 395.49 | -0.0% | -0.2% | -0.5% | same within noise |
| all_reduce, ring, N=2 | 59.48 | 59.48 † | +0.0% | 59.82 | -0.6% | 7.8% *; †/‡ 8.2% | same within noise | 59.51 | +0.1% | +0.1% | -0.5% | same within noise |
| all_reduce, ring, N=3 | 91.08 | 91.68 † | -0.7% | 93.70 | -2.8% | 7.8% *; †/‡ 7.9% | same within noise | 91.31 | +0.3% | -0.4% | -2.6% | same within noise |
| all_reduce, ring, N=4 | 168.67 | 169.11 † | -0.3% | 168.87 | -0.1% | 7.8% *; † 7.8% | same within noise | 169.22 | +0.3% | +0.1% | +0.2% | same within noise |
| all_reduce, ring, N=5 | 46.73 | 47.23 † | -1.1% | 48.48 | -3.6% | 7.8% *; †/‡ 8.4% | same within noise | 46.86 | +0.3% | -0.8% | -3.3% | same within noise |
| all_reduce, ring, N=6 | 46.53 | 46.74 † | -0.4% | 47.54 | -2.1% | 7.8% *; †/‡ 8.3% | same within noise | 46.47 | -0.1% | -0.6% | -2.3% | same within noise |
| all_reduce, ring, N=7 | 46.50 | 46.75 † | -0.5% | 47.51 | -2.1% | 7.8% *; †/‡ 8.4% | same within noise | 46.74 | +0.5% | -0.0% | -1.6% | same within noise |
| all_reduce, ring, N=8 | 395.66 | 396.50 † | -0.2% | 394.45 | +0.3% | 7.8% *; †/‡ 8.3% | same within noise | 395.64 | -0.0% | -0.2% | +0.3% | same within noise |
| all_reduce, tree, N=2 | 28.23 | 28.17 † | +0.2% | 28.25 | -0.1% | 7.8% *; †/‡ 10.5% | same within noise | 28.40 | +0.6% | +0.8% | +0.5% | same within noise |
| all_reduce, tree, N=3 | 24.95 | 25.04 † | -0.4% | 25.99 | -4.0% | 7.8% *; †/‡ 11.2% | same within noise | 25.01 | +0.2% | -0.1% | -3.8% | same within noise |
| all_reduce, tree, N=4 | 63.33 | 62.89 † | +0.7% | 62.35 | +1.6% | 7.8% *; †/‡ 8.1% | same within noise | 62.12 | -1.9% | -1.2% | -0.4% | same within noise |
| all_reduce, tree, N=5 | 14.94 | 15.18 † | -1.6% | 15.04 | -0.7% | 7.8% *; †/‡ 8.3% | same within noise | 15.00 | +0.4% | -1.2% | -0.3% | same within noise |
| all_reduce, tree, N=6 | 15.85 | 15.39 † | +3.0% | 15.45 | +2.6% | 7.8% *; †/‡ 8.3% | same within noise | 15.49 | -2.3% | +0.6% | +0.3% | same within noise |
| all_reduce, tree, N=7 | 15.99 | 15.99 † | +0.0% | 15.95 | +0.3% | 7.8% *; †/‡ 9.0% | same within noise | 16.00 | +0.1% | +0.1% | +0.3% | same within noise |
| all_reduce, tree, N=8 | 123.07 | 120.30 † | +2.3% | 172.45 | -28.6% | 7.8% *; †/‡ 8.8% | same vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 122.60 | -0.4% | +1.9% | -28.9% | same vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |

- **gather, N = 5-7:** 10.2 is +3.9% to +8.3% vs both old versions, inside the 7.8% limit (gather at N = 5 has the largest spread in the recheck file, 5.8%).
- **Rocky 8:** the same as Ubuntu 10.2 in all 126 rows. Against 10.1 only gather N = 7 differs (+7.1%, limit 4.5%), and against 7.14 only all_reduce `tree` N = 8 (-28.9%).
- **all_reduce `tree`, N = 8, vs 7.14 (-28.6%):** 123.07 vs 172.45 GB/s. 10.1 (†) gave 120.30, so the drop came with ROCm 10.1 and stays in 10.2. The cause is not known.

## 5. RCCL latency, 1 node

8 MPI ranks, µs per call, out-of-place. Default = mean of 3 default runs. All three versions on node6101:
- 10.2: `logs/node6101/rocm10.2/rccl/lat_1node_20261130_163051`
- 10.1: `logs/node6101/rocm10.1/rccl/lat_1node_20261027_213705`
- 7.14: `logs/node6101/rocm7.14/rccl/lat_1node_20261014_222717`

Default settings:

| test | Ubuntu, 10.2 | Ubuntu, 10.1 | change vs 10.1 | Ubuntu, 7.14 | change vs 7.14 | noise level | verdict | Rocky 8, 10.2 | Rocky 8 vs U10.2 | Rocky 8 vs U10.1 | Rocky 8 vs U7.14 | Rocky 8 verdict |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| sendrecv 8 | 7.1 | 7.0 | -1.4% | 6.2 | -14.5% | 3.4% | same vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 7.2 | -1.4% | -2.9% | -16.1% | same vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| sendrecv 64 | 8.1 | 8.4 | +3.6% | 6.2 | -30.6% | 2.0%; ‡ 3.6% | **better** vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 8.1 | +0.0% | +3.6% | -30.6% | same vs U10.2; **better** vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| sendrecv 1K | 8.2 | 8.4 | +2.4% | 6.4 | -28.1% | 3.2%; ‡ 4.7% | same vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 8.3 | -1.2% | +1.2% | -29.7% | same vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| sendrecv 8K | 9.8 | 10.3 | +4.9% | 8.6 | -14.0% | 3.0% | **better** vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 10.1 | -3.1% | +1.9% | -17.4% | **worse** vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| sendrecv 64K | 14.0 | 14.0 | +0.0% | 13.4 | -4.5% | 2.7% | same vs 10.1; **worse** vs 7.14 | 14.4 | -2.9% | -2.9% | -7.5% | **worse** vs U10.2; **worse** vs U10.1; **worse** vs U7.14 |
| sendrecv 1M | 29.9 | 30.1 | +0.7% | 29.5 | -1.4% | 2.0%; ‡ 2.3% | same within noise | 31.0 | -3.7% | -3.0% | -5.1% | **worse** vs U10.2; **worse** vs U10.1; **worse** vs U7.14 |
| sendrecv 4M | 91.5 | 91.8 | +0.3% | 91.2 | -0.3% | 2.1%; ‡ 2.2% | same within noise | 95.1 | -3.9% | -3.6% | -4.3% | **worse** vs U10.2; **worse** vs U10.1; **worse** vs U7.14 |
| all_reduce 8 | 15.3 | 15.4 | +0.6% | 14.5 | -5.5% | 7.8%; ‡ 12.1% | same within noise | 15.7 | -2.6% | -1.9% | -8.3% | same within noise |
| all_reduce 64 | 6.4 | 4.9 | -30.6% | 5.0 | -28.0% | 2.0%; ‡ 4.0% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 6.3 | +1.6% | -28.6% | -26.0% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_reduce 1K | 6.3 | 5.0 | -26.0% | 5.0 | -26.0% | 5.2% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 6.3 | +0.0% | -26.0% | -26.0% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_reduce 8K | 6.4 | 6.0 | -6.7% | 6.1 | -4.9% | 2.0% | **worse** vs 10.1; **worse** vs 7.14 | 6.5 | -1.6% | -8.3% | -6.6% | same vs U10.2; **worse** vs U10.1; **worse** vs U7.14 |
| all_reduce 64K | 6.5 | 6.4 | -1.6% | 6.5 | +0.0% | 6.6% | same within noise | 6.6 | -1.5% | -3.1% | -1.5% | same within noise |
| all_reduce 1M | 20.4 | 13.7 | -48.9% | 17.4 | -17.2% | 2.0% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 21.4 | -4.9% | -56.2% | -23.0% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_reduce 4M | 37.1 | 27.6 | -34.4% | 35.2 | -5.4% | 2.0% | $\color{red}{\textbf{worse}}$ vs 10.1; **worse** vs 7.14 | 38.7 | -4.3% | -40.2% | -9.9% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; **worse** vs U7.14 |
| all_gather 1K | 6.0 | 5.1 | -17.6% | 7.8 | +23.1% | 5.3%; ‡ 6.6% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 5.9 | +1.7% | -15.7% | +24.4% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| all_gather 8K | 6.0 | 5.0 | -20.0% | 7.9 | +24.1% | 7.0% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 5.8 | +3.3% | -16.0% | +26.6% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| all_gather 64K | 6.4 | 6.3 | -1.6% | 9.0 | +28.9% | 3.6%; ‡ 4.7% | same vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 6.8 | -6.2% | -7.9% | +24.4% | **worse** vs U10.2; **worse** vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| all_gather 1M | 7.8 | 7.8 | +0.0% | 11.8 | +33.9% | 2.0% | same vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 7.9 | -1.3% | -1.3% | +33.1% | same vs U10.2; same vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| all_gather 4M | 16.1 | 16.0 | -0.6% | 27.4 | +41.2% | 2.0% | same vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 16.5 | -2.5% | -3.1% | +39.8% | **worse** vs U10.2; **worse** vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| reduce_scatter 1K | 10.2 | 6.4 | -59.4% | 6.1 | -67.2% | 3.0% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 10.8 | -5.9% | -68.8% | -77.0% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| reduce_scatter 8K | 10.3 | 6.3 | -63.5% | 6.1 | -68.9% | 3.9%; ‡ 5.6% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 10.8 | -4.9% | -71.4% | -77.0% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| reduce_scatter 64K | 11.4 | 7.0 | -62.9% | 7.0 | -62.9% | 2.9%; ‡ 4.3% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 11.9 | -4.4% | -70.0% | -70.0% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| reduce_scatter 1M | 12.5 | 8.8 | -42.0% | 8.7 | -43.7% | 2.0% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 12.8 | -2.4% | -45.5% | -47.1% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| reduce_scatter 4M | 19.2 | 15.7 | -22.3% | 16.1 | -19.3% | 2.5%; ‡ 3.8% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 19.8 | -3.1% | -26.1% | -23.0% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| broadcast 8 | 6.5 | 6.1 | -6.6% | 5.6 | -16.1% | 2.0%; ‡ 10.2% | **worse** vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 6.6 | -1.5% | -8.2% | -17.9% | same vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| broadcast 64 | 7.7 | 7.8 | +1.3% | 5.7 | -35.1% | 2.0%; ‡ 5.4% | same vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 7.9 | -2.6% | -1.3% | -38.6% | same vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| broadcast 1K | 7.6 | 7.8 | +2.6% | 5.7 | -33.3% | 2.0%; ‡ 5.4% | **better** vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 7.8 | -2.6% | +0.0% | -36.8% | same vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| broadcast 8K | 9.0 | 9.2 | +2.2% | 7.6 | -18.4% | 2.0%; ‡ 4.6% | **better** vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 8.9 | +1.1% | +3.3% | -17.1% | same vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| broadcast 64K | 15.8 | 15.5 | -1.9% | 15.0 | -5.3% | 2.0%; ‡ 3.3% | same vs 10.1; **worse** vs 7.14 | 15.7 | +0.6% | -1.3% | -4.7% | same vs U10.2; same vs U10.1; **worse** vs U7.14 |
| broadcast 1M | 39.0 | 42.5 | +8.2% | 41.7 | +6.5% | 2.3% | **better** vs 10.1; **better** vs 7.14 | 39.2 | -0.5% | +7.8% | +6.0% | same vs U10.2; **better** vs U10.1; **better** vs U7.14 |
| broadcast 4M | 65.8 | 73.5 | +10.5% | 72.5 | +9.2% | 2.0%; ‡ 2.1% | $\color{red}{\textbf{better}}$ vs 10.1; **better** vs 7.14 | 66.3 | -0.8% | +9.8% | +8.6% | same vs U10.2; **better** vs U10.1; **better** vs U7.14 |
| alltoall 1K | 5.6 | 4.8 | -16.7% | 7.7 | +27.3% | 3.8%; ‡ 5.1% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 5.7 | -1.8% | -18.8% | +26.0% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| alltoall 8K | 6.8 | 6.7 | -1.5% | 9.9 | +31.3% | 2.0%; ‡ 3.0% | same vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 7.2 | -5.9% | -7.5% | +27.3% | **worse** vs U10.2; **worse** vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| alltoall 64K | 11.7 | 7.6 | -53.9% | 10.4 | -12.5% | 2.9% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 12.3 | -5.1% | -61.8% | -18.3% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| alltoall 1M | 12.8 | 9.1 | -40.7% | 14.1 | +9.2% | 2.8%; ‡ 3.5% | $\color{red}{\textbf{worse}}$ vs 10.1; **better** vs 7.14 | 13.5 | -5.5% | -48.4% | +4.3% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; **better** vs U7.14 |
| alltoall 4M | 20.8 | 17.4 | -19.5% | 30.7 | +32.2% | 2.0%; ‡ 3.0% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 21.5 | -3.4% | -23.6% | +30.0% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |

Forced settings (one run each):

| test | Ubuntu, 10.2 | Ubuntu, 10.1 | change vs 10.1 | Ubuntu, 7.14 | change vs 7.14 | noise level | verdict | Rocky 8, 10.2 | Rocky 8 vs U10.2 | Rocky 8 vs U10.1 | Rocky 8 vs U7.14 | Rocky 8 verdict |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| sendrecv 8, LL | 7.1 | 6.9 | -2.9% | 6.2 | -14.5% | 2.0%; ‡ 3.6% | **worse** vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 7.4 | -4.2% | -7.2% | -19.4% | **worse** vs U10.2; **worse** vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| sendrecv 64, LL | 8.1 | 8.3 | +2.4% | 6.2 | -30.6% | 4.5%; ‡ 9.1% | same vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 8.0 | +1.2% | +3.6% | -29.0% | same vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| sendrecv 1K, LL | 8.0 | 8.3 | +3.6% | 6.5 | -23.1% | 3.2%; ‡ 7.6% | **better** vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 8.5 | -6.2% | -2.4% | -30.8% | same vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| sendrecv 8K, LL | 9.9 | 10.3 | +3.9% | 8.6 | -15.1% | 2.0% | **better** vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 10.1 | -2.0% | +1.9% | -17.4% | same vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| sendrecv 64K, LL | 14.0 | 13.8 | -1.4% | 13.3 | -5.3% | 2.0%; ‡ 3.5% | same vs 10.1; **worse** vs 7.14 | 14.5 | -3.6% | -5.1% | -9.0% | **worse** vs U10.2; **worse** vs U10.1; **worse** vs U7.14 |
| sendrecv 1M, LL | 29.8 | 30.0 | +0.7% | 29.5 | -1.0% | 2.0%; ‡ 2.3% | same within noise | 31.0 | -4.0% | -3.3% | -5.1% | **worse** vs U10.2; **worse** vs U10.1; **worse** vs U7.14 |
| sendrecv 4M, LL | 91.4 | 91.8 | +0.4% | 91.3 | -0.1% | 2.1%; ‡ 2.2% | same within noise | 94.8 | -3.7% | -3.3% | -3.8% | **worse** vs U10.2; **worse** vs U10.1; **worse** vs U7.14 |
| all_reduce 8, LL | 15.2 | 16.1 | +5.6% | 14.2 | -7.0% | 4.6%; ‡ 9.8% | **better** vs 10.1; **worse** vs 7.14 | 16.3 | -7.2% | -1.2% | -14.8% | same vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_reduce 64, LL | 6.6 | 4.9 | -34.7% | 5.0 | -32.0% | 3.6% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 6.6 | +0.0% | -34.7% | -32.0% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_reduce 1K, LL | 6.4 | 4.9 | -30.6% | 5.0 | -28.0% | 6.7%; ‡ 8.7% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 6.6 | -3.1% | -34.7% | -32.0% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_reduce 8K, LL | 6.4 | 5.9 | -8.5% | 6.1 | -4.9% | 6.6%; ‡ 8.2% | **worse** vs 10.1; same vs 7.14 | 6.4 | +0.0% | -8.5% | -4.9% | same vs U10.2; **worse** vs U10.1; same vs U7.14 |
| all_reduce 64K, LL | 6.8 | 6.3 | -7.9% | 6.5 | -4.6% | 5.1% | **worse** vs 10.1; same vs 7.14 | 6.6 | +2.9% | -4.8% | -1.5% | same within noise |
| all_reduce 1M, LL | 20.4 | 13.8 | -47.8% | 17.4 | -17.2% | 2.0%; ‡ 2.6% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 21.9 | -7.4% | -58.7% | -25.9% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_reduce 4M, LL | 37.1 | 27.6 | -34.4% | 35.4 | -4.8% | 2.3%; ‡ 2.6% | $\color{red}{\textbf{worse}}$ vs 10.1; **worse** vs 7.14 | 38.8 | -4.6% | -40.6% | -9.6% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; **worse** vs U7.14 |
| all_gather 1K, LL | 6.2 | 5.1 | -21.6% | 7.7 | +19.5% | 7.0%; ‡ 9.5% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 6.1 | +1.6% | -19.6% | +20.8% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| all_gather 8K, LL | 6.1 | 5.1 | -19.6% | 7.8 | +21.8% | 3.7%; ‡ 6.2% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 5.8 | +4.9% | -13.7% | +25.6% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| all_gather 64K, LL | 6.4 | 6.3 | -1.6% | 8.8 | +27.3% | 2.0%; ‡ 3.1% | same vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 7.0 | -9.4% | -11.1% | +20.5% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| all_gather 1M, LL | 7.8 | 7.8 | +0.0% | 11.8 | +33.9% | 2.0% | same vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 7.8 | +0.0% | +0.0% | +33.9% | same vs U10.2; same vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| all_gather 4M, LL | 16.2 | 16.0 | -1.2% | 27.3 | +40.7% | 2.6%; ‡ 3.0% | same vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 16.9 | -4.3% | -5.6% | +38.1% | **worse** vs U10.2; **worse** vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| reduce_scatter 1K, LL | 10.3 | 6.1 | -68.9% | 5.9 | -74.6% | 3.0%; ‡ 4.7% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 10.6 | -2.9% | -73.8% | -79.7% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| reduce_scatter 8K, LL | 10.4 | 6.2 | -67.7% | 6.1 | -70.5% | 2.0%; ‡ 3.7% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 10.6 | -1.9% | -71.0% | -73.8% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| reduce_scatter 64K, LL | 11.4 | 7.0 | -62.9% | 7.1 | -60.6% | 2.9%; ‡ 4.3% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 11.8 | -3.5% | -68.6% | -66.2% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| reduce_scatter 1M, LL | 12.4 | 8.8 | -40.9% | 8.7 | -42.5% | 2.8%; ‡ 3.9% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 12.8 | -3.2% | -45.5% | -47.1% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| reduce_scatter 4M, LL | 19.2 | 15.6 | -23.1% | 15.9 | -20.8% | 3.0%; ‡ 4.2% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 19.7 | -2.6% | -26.3% | -23.9% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| broadcast 8, LL | 6.5 | 6.6 | +1.5% | 5.6 | -16.1% | 3.6% | same vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 6.8 | -4.6% | -3.0% | -21.4% | **worse** vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| broadcast 64, LL | 7.8 | 7.6 | -2.6% | 5.7 | -36.8% | 3.3%; ‡ 5.0% | same vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 8.0 | -2.6% | -5.3% | -40.4% | same vs U10.2; **worse** vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| broadcast 1K, LL | 7.8 | 7.6 | -2.6% | 5.8 | -34.5% | 4.7%; ‡ 6.4% | same vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 7.9 | -1.3% | -3.9% | -36.2% | same vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| broadcast 8K, LL | 9.0 | 8.9 | -1.1% | 7.6 | -18.4% | 2.0%; ‡ 3.3% | same vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 9.1 | -1.1% | -2.2% | -19.7% | same vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| broadcast 64K, LL | 15.8 | 15.5 | -1.9% | 15.1 | -4.6% | 2.6%; ‡ 3.3% | same vs 10.1; **worse** vs 7.14 | 15.8 | +0.0% | -1.9% | -4.6% | same vs U10.2; same vs U10.1; **worse** vs U7.14 |
| broadcast 1M, LL | 20.3 | 20.3 | +0.0% | 19.8 | -2.5% | 2.0%; ‡ 3.0% | same vs 10.1; **worse** vs 7.14 | 20.6 | -1.5% | -1.5% | -4.0% | same vs U10.2; same vs U10.1; **worse** vs U7.14 |
| broadcast 4M, LL | 36.0 | 35.7 | -0.8% | 35.9 | -0.3% | 2.6% | same within noise | 37.0 | -2.8% | -3.6% | -3.1% | **worse** vs U10.2; **worse** vs U10.1; **worse** vs U7.14 |
| alltoall 1K, LL | 6.0 | 4.8 | -25.0% | 7.6 | +21.1% | 2.0%; ‡ 3.3% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 5.8 | +3.3% | -20.8% | +23.7% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| alltoall 8K, LL | 6.8 | 6.8 | +0.0% | 9.9 | +31.3% | 4.9%; ‡ 5.9% | same vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 7.4 | -8.8% | -8.8% | +25.3% | **worse** vs U10.2; **worse** vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| alltoall 64K, LL | 11.8 | 7.6 | -55.3% | 10.3 | -14.6% | 2.0%; ‡ 3.9% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 12.2 | -3.4% | -60.5% | -18.4% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| alltoall 1M, LL | 12.8 | 9.3 | -37.6% | 13.5 | +5.2% | 2.0%; ‡ 4.9% | $\color{red}{\textbf{worse}}$ vs 10.1; **better** vs 7.14 | 13.4 | -4.7% | -44.1% | +0.7% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; same vs U7.14 |
| alltoall 4M, LL | 20.8 | 17.4 | -19.5% | 30.8 | +32.5% | 2.5%; ‡ 4.5% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 21.8 | -4.8% | -25.3% | +29.2% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| sendrecv 8, Ring/LL | 7.2 | 6.9 | -4.3% | 6.3 | -14.3% | 2.0% | **worse** vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 18.2 | -152.8% | -163.8% | -188.9% | $\color{red}{\textbf{worse}}$ vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| sendrecv 64, Ring/LL | 8.2 | 8.6 | +4.7% | 6.1 | -34.4% | 3.3%; ‡ 8.0% | **better** vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 7.3 | +11.0% | +15.1% | -19.7% | $\color{red}{\textbf{better}}$ vs U10.2; $\color{red}{\textbf{better}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| sendrecv 1K, Ring/LL | 8.1 | 8.7 | +6.9% | 6.4 | -26.6% | 4.5%; ‡ 9.0% | **better** vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 7.6 | +6.2% | +12.6% | -18.7% | same vs U10.2; $\color{red}{\textbf{better}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| sendrecv 8K, Ring/LL | 9.8 | 10.4 | +5.8% | 8.6 | -14.0% | 3.0%; ‡ 4.1% | **better** vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 20.9 | -113.3% | -101.0% | -143.0% | $\color{red}{\textbf{worse}}$ vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| sendrecv 64K, Ring/LL | 14.0 | 13.9 | -0.7% | 13.3 | -5.3% | 2.0%; ‡ 4.2% | same vs 10.1; **worse** vs 7.14 | 24.9 | -77.9% | -79.1% | -87.2% | $\color{red}{\textbf{worse}}$ vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| sendrecv 1M, Ring/LL | 29.8 | 30.0 | +0.7% | 29.5 | -1.0% | 2.0%; ‡ 2.3% | same within noise | 63.3 | -112.4% | -111.0% | -114.6% | $\color{red}{\textbf{worse}}$ vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| sendrecv 4M, Ring/LL | 91.3 | 91.7 | +0.4% | 91.2 | -0.1% | 2.0%; ‡ 2.2% | same within noise | 192.0 | -110.3% | -109.4% | -110.5% | $\color{red}{\textbf{worse}}$ vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_reduce 8, Ring/LL | 14.1 | 13.6 | -3.7% | 12.4 | -13.7% | 2.7%; ‡ 6.6% | **worse** vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 14.3 | -1.4% | -5.1% | -15.3% | same vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_reduce 64, Ring/LL | 16.5 | 4.9 | -236.7% | 5.0 | -230.0% | 3.8% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 16.5 | +0.0% | -236.7% | -230.0% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_reduce 1K, Ring/LL | 21.5 | 5.0 | -330.0% | 5.1 | -321.6% | 2.5%; ‡ 4.5% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 22.2 | -3.3% | -344.0% | -335.3% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_reduce 8K, Ring/LL | 22.0 | 6.0 | -266.7% | 6.2 | -254.8% | 2.5% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 22.7 | -3.2% | -278.3% | -266.1% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_reduce 64K, Ring/LL | 23.7 | 6.4 | -270.3% | 6.5 | -264.6% | 3.3%; ‡ 4.8% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 24.3 | -2.5% | -279.7% | -273.8% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_reduce 1M, Ring/LL | 35.4 | 13.8 | -156.5% | 17.5 | -102.3% | 2.3% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 37.0 | -4.5% | -168.1% | -111.4% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_reduce 4M, Ring/LL | 53.0 | 27.6 | -92.0% | 35.3 | -50.1% | 3.5% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 55.4 | -4.5% | -100.7% | -56.9% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_gather 1K, Ring/LL | 8.8 | 5.1 | -72.5% | 7.7 | -14.3% | 2.0%; ‡ 3.3% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 9.0 | -2.3% | -76.5% | -16.9% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_gather 8K, Ring/LL | 8.8 | 5.0 | -76.0% | 7.8 | -12.8% | 2.0%; ‡ 3.3% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 9.2 | -4.5% | -84.0% | -17.9% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_gather 64K, Ring/LL | 10.5 | 6.3 | -66.7% | 8.8 | -19.3% | 2.0%; ‡ 6.3% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 10.8 | -2.9% | -71.4% | -22.7% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_gather 1M, Ring/LL | 15.6 | 7.8 | -100.0% | 11.7 | -33.3% | 2.6% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 16.4 | -5.1% | -110.3% | -40.2% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_gather 4M, Ring/LL | 22.0 | 16.0 | -37.5% | 27.4 | +19.7% | 2.0%; ‡ 3.1% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 22.7 | -3.2% | -41.9% | +17.2% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| reduce_scatter 1K, Ring/LL | 13.9 | 6.2 | -124.2% | 6.0 | -131.7% | 2.0% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 14.6 | -5.0% | -135.5% | -143.3% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| reduce_scatter 8K, Ring/LL | 14.2 | 6.2 | -129.0% | 6.0 | -136.7% | 2.7%; ‡ 5.9% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 15.2 | -7.0% | -145.2% | -153.3% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| reduce_scatter 64K, Ring/LL | 15.2 | 7.0 | -117.1% | 7.0 | -117.1% | 2.7%; ‡ 4.1% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 15.9 | -4.6% | -127.1% | -127.1% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| reduce_scatter 1M, Ring/LL | 16.1 | 8.7 | -85.1% | 8.7 | -85.1% | 2.6% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 16.6 | -3.1% | -90.8% | -90.8% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| reduce_scatter 4M, Ring/LL | 30.9 | 15.6 | -98.1% | 16.0 | -93.1% | 2.0%; ‡ 3.3% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 32.2 | -4.2% | -106.4% | -101.3% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| broadcast 8, Ring/LL | 6.5 | 6.1 | -6.6% | 5.6 | -16.1% | 3.6%; ‡ 8.7% | **worse** vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 6.6 | -1.5% | -8.2% | -17.9% | same vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| broadcast 64, Ring/LL | 7.8 | 7.7 | -1.3% | 5.8 | -34.5% | 5.8%; ‡ 9.4% | same vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 7.9 | -1.3% | -2.6% | -36.2% | same vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| broadcast 1K, Ring/LL | 7.7 | 7.8 | +1.3% | 5.8 | -32.8% | 2.0%; ‡ 3.8% | same vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 7.9 | -2.6% | -1.3% | -36.2% | same vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| broadcast 8K, Ring/LL | 8.9 | 9.2 | +3.3% | 7.7 | -15.6% | 4.2%; ‡ 5.5% | same vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 9.3 | -4.5% | -1.1% | -20.8% | same vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| broadcast 64K, Ring/LL | 15.9 | 15.4 | -3.2% | 15.1 | -5.3% | 2.0%; ‡ 2.7% | **worse** vs 10.1; **worse** vs 7.14 | 15.9 | +0.0% | -3.2% | -5.3% | same vs U10.2; **worse** vs U10.1; **worse** vs U7.14 |
| broadcast 1M, Ring/LL | 20.2 | 20.1 | -0.5% | 19.7 | -2.5% | 3.0%; ‡ 3.5% | same within noise | 20.5 | -1.5% | -2.0% | -4.1% | same vs U10.2; same vs U10.1; **worse** vs U7.14 |
| broadcast 4M, Ring/LL | 35.8 | 35.8 | +0.0% | 35.8 | +0.0% | 2.8%; ‡ 3.4% | same within noise | 36.6 | -2.2% | -2.2% | -2.2% | same within noise |
| alltoall 1K, Ring/LL | 5.6 | 4.7 | -19.1% | 7.6 | +26.3% | 7.2%; ‡ 8.5% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 5.7 | -1.8% | -21.3% | +25.0% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| alltoall 8K, Ring/LL | 6.7 | 6.4 | -4.7% | 9.9 | +32.3% | 3.5%; ‡ 7.7% | **worse** vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 7.3 | -9.0% | -14.1% | +26.3% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| alltoall 64K, Ring/LL | 11.7 | 7.5 | -56.0% | 10.2 | -14.7% | 2.9%; ‡ 3.9% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 12.4 | -6.0% | -65.3% | -21.6% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| alltoall 1M, Ring/LL | 12.8 | 9.1 | -40.7% | 14.2 | +9.9% | 2.8%; ‡ 5.0% | $\color{red}{\textbf{worse}}$ vs 10.1; **better** vs 7.14 | 13.7 | -7.0% | -50.5% | +3.5% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; same vs U7.14 |
| alltoall 4M, Ring/LL | 20.7 | 17.3 | -19.7% | 30.5 | +32.1% | 2.5%; ‡ 3.5% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 21.6 | -4.3% | -24.9% | +29.2% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| sendrecv 8, Tree/LL | 7.6 | 6.9 | -10.1% | 6.3 | -20.6% | 2.0%; ‡ 3.6% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 7.5 | +1.3% | -8.7% | -19.0% | same vs U10.2; **worse** vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| sendrecv 64, Tree/LL | 8.1 | 8.3 | +2.4% | 6.3 | -28.6% | 2.0%; ‡ 3.6% | **better** vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 8.4 | -3.7% | -1.2% | -33.3% | **worse** vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| sendrecv 1K, Tree/LL | 8.0 | 8.4 | +4.8% | 6.5 | -23.1% | 3.2% | **better** vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 8.0 | +0.0% | +4.8% | -23.1% | same vs U10.2; **better** vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| sendrecv 8K, Tree/LL | 9.8 | 10.3 | +4.9% | 8.6 | -14.0% | 2.0%; ‡ 3.1% | **better** vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 10.2 | -4.1% | +1.0% | -18.6% | **worse** vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| sendrecv 64K, Tree/LL | 13.9 | 13.9 | +0.0% | 13.4 | -3.7% | 2.7%; ‡ 3.4% | same vs 10.1; **worse** vs 7.14 | 14.3 | -2.9% | -2.9% | -6.7% | same vs U10.2; same vs U10.1; **worse** vs U7.14 |
| sendrecv 1M, Tree/LL | 29.9 | 30.0 | +0.3% | 29.5 | -1.4% | 2.3%; ‡ 2.6% | same within noise | 31.3 | -4.7% | -4.3% | -6.1% | **worse** vs U10.2; **worse** vs U10.1; **worse** vs U7.14 |
| sendrecv 4M, Tree/LL | 91.5 | 91.6 | +0.1% | 91.2 | -0.3% | 2.2%; ‡ 2.4% | same within noise | 95.5 | -4.4% | -4.3% | -4.7% | **worse** vs U10.2; **worse** vs U10.1; **worse** vs U7.14 |
| all_reduce 8, Tree/LL | 15.5 | 15.8 | +1.9% | 14.9 | -4.0% | 5.2%; ‡ 10.9% | same within noise | 16.2 | -4.5% | -2.5% | -8.7% | same within noise |
| all_reduce 64, Tree/LL | 15.3 | 5.0 | -206.0% | 5.0 | -206.0% | 6.5% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 16.3 | -6.5% | -226.0% | -226.0% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_reduce 1K, Tree/LL | 16.7 | 5.0 | -234.0% | 5.1 | -227.5% | 5.6%; ‡ 9.7% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 17.7 | -6.0% | -254.0% | -247.1% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_reduce 8K, Tree/LL | 24.5 | 6.0 | -308.3% | 6.2 | -295.2% | 4.9%; ‡ 6.5% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 24.9 | -1.6% | -315.0% | -301.6% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_reduce 64K, Tree/LL | 19.9 | 6.4 | -210.9% | 6.5 | -206.2% | 3.0%; ‡ 4.5% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 21.0 | -5.5% | -228.1% | -223.1% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_reduce 1M, Tree/LL | 36.3 | 13.8 | -163.0% | 17.4 | -108.6% | 2.3% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 37.5 | -3.3% | -171.7% | -115.5% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_reduce 4M, Tree/LL | 79.6 | 27.6 | -188.4% | 35.4 | -124.9% | 2.0%; ‡ 2.6% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 83.5 | -4.9% | -202.5% | -135.9% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_gather 1K, Tree/LL | 8.7 | 5.1 | -70.6% | 7.8 | -11.5% | 2.0%; ‡ 3.3% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 9.2 | -5.7% | -80.4% | -17.9% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_gather 8K, Tree/LL | 8.8 | 5.0 | -76.0% | 7.8 | -12.8% | 2.0% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 9.0 | -2.3% | -80.0% | -15.4% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_gather 64K, Tree/LL | 10.6 | 6.4 | -65.6% | 9.0 | -17.8% | 3.0%; ‡ 4.1% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 11.1 | -4.7% | -73.4% | -23.3% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_gather 1M, Tree/LL | 15.7 | 7.8 | -101.3% | 11.8 | -33.1% | 2.6%; ‡ 3.5% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 16.0 | -1.9% | -105.1% | -35.6% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_gather 4M, Tree/LL | 21.9 | 16.0 | -36.9% | 26.8 | +18.3% | 2.0%; ‡ 3.8% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 22.6 | -3.2% | -41.3% | +15.7% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| reduce_scatter 1K, Tree/LL | 23.6 | 6.2 | -280.6% | 6.2 | -280.6% | 2.9%; ‡ 6.2% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 25.5 | -8.1% | -311.3% | -311.3% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| reduce_scatter 8K, Tree/LL | 23.7 | 6.2 | -282.3% | 6.1 | -288.5% | 3.3% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 25.1 | -5.9% | -304.8% | -311.5% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| reduce_scatter 64K, Tree/LL | 24.7 | 7.0 | -252.9% | 7.1 | -247.9% | 2.8% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 25.6 | -3.6% | -265.7% | -260.6% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| reduce_scatter 1M, Tree/LL | 27.0 | 8.7 | -210.3% | 8.6 | -214.0% | 2.0%; ‡ 3.1% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 27.8 | -3.0% | -219.5% | -223.3% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| reduce_scatter 4M, Tree/LL | 37.5 | 15.8 | -137.3% | 16.3 | -130.1% | 2.3%; ‡ 4.8% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 38.9 | -3.7% | -146.2% | -138.7% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| broadcast 8, Tree/LL | 9.4 | 9.2 | -2.2% | 8.4 | -11.9% | 3.1%; ‡ 4.3% | same vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 9.7 | -3.2% | -5.4% | -15.5% | same vs U10.2; **worse** vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| broadcast 64, Tree/LL | 9.2 | 9.7 | +5.2% | 8.2 | -12.2% | 2.0%; ‡ 3.2% | **better** vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 9.5 | -3.3% | +2.1% | -15.9% | **worse** vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| broadcast 1K, Tree/LL | 9.2 | 9.7 | +5.2% | 8.2 | -12.2% | 3.1%; ‡ 4.3% | **better** vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 9.4 | -2.2% | +3.1% | -14.6% | same vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| broadcast 8K, Tree/LL | 9.9 | 10.2 | +2.9% | 8.9 | -11.2% | 3.0%; ‡ 4.1% | same vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 10.2 | -3.0% | +0.0% | -14.6% | same vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| broadcast 64K, Tree/LL | 26.4 | 26.4 | +0.0% | 25.4 | -3.9% | 2.4%; ‡ 2.8% | same vs 10.1; **worse** vs 7.14 | 27.0 | -2.3% | -2.3% | -6.3% | same vs U10.2; same vs U10.1; **worse** vs U7.14 |
| broadcast 1M, Tree/LL | 39.0 | 42.5 | +8.2% | 41.7 | +6.5% | 2.3%; ‡ 2.5% | **better** vs 10.1; **better** vs 7.14 | 39.6 | -1.5% | +6.8% | +5.0% | same vs U10.2; **better** vs U10.1; **better** vs U7.14 |
| broadcast 4M, Tree/LL | 65.9 | 73.6 | +10.5% | 72.6 | +9.2% | 2.2%; ‡ 2.3% | $\color{red}{\textbf{better}}$ vs 10.1; **better** vs 7.14 | 67.3 | -2.1% | +8.6% | +7.3% | same vs U10.2; **better** vs U10.1; **better** vs U7.14 |
| alltoall 1K, Tree/LL | 5.4 | 4.8 | -12.5% | 7.5 | +28.0% | 3.8%; ‡ 5.1% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 6.0 | -11.1% | -25.0% | +20.0% | $\color{red}{\textbf{worse}}$ vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| alltoall 8K, Tree/LL | 6.7 | 6.7 | +0.0% | 9.7 | +30.9% | 2.0%; ‡ 5.0% | same vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 7.0 | -4.5% | -4.5% | +27.8% | same vs U10.2; same vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| alltoall 64K, Tree/LL | 11.6 | 7.8 | -48.7% | 10.5 | -10.5% | 2.0% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 12.1 | -4.3% | -55.1% | -15.2% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| alltoall 1M, Tree/LL | 12.8 | 9.1 | -40.7% | 14.0 | +8.6% | 2.8% | $\color{red}{\textbf{worse}}$ vs 10.1; **better** vs 7.14 | 13.2 | -3.1% | -45.1% | +5.7% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; **better** vs U7.14 |
| alltoall 4M, Tree/LL | 20.8 | 17.4 | -19.5% | 30.8 | +32.5% | 2.0%; ‡ 3.0% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 21.4 | -2.9% | -23.0% | +30.5% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |

What the versions and logs show:

- **alltoall:**
  - vs 10.1: slower at 1K, 64K, 1M and 4M (up to -53.9%), the same at 8K.
  - vs 7.14: faster at 1K, 8K, 1M and 4M, slower at 64K.
  - RCCL 2.32.3 logs "AlltoAll impl selected: algo DDA-IPC" for 169 calls (section 6). RCCL 2.30.7 (10.1) logs no implementation line for alltoall ([`../rocm-10.2/rocm10.2-vs-rocm10.1-interconnect.md`](../rocm-10.2/rocm10.2-vs-rocm10.1-interconnect.md)).
  - That the DDA-IPC path causes the changes is a deduction.
- **all_gather (vs 7.14 faster by 23.1-41.2%; vs 10.1 slower at 1K and 8K, -17.6% and -20.0%):**
  - 10.1 and 10.2 both run all_gather on DDA-IPC (169 calls). RCCL 2.30.4 (7.14) prints no DDA-IPC line. Deduction: DDA-IPC gives the gain vs 7.14.
  - Why 10.2 is slower than 10.1 at 1K and 8K is not known.
- **all_reduce (slower than both at 64 B-8K, 1M and 4M, up to -48.9%) and reduce_scatter (slower than both, -19.3% to -68.9%):** 10.1 and 10.2 both log DDA-IPC for these collectives, and 10.2 prints new selection lines (`rcclSelectAllReduce`). The cause of the slowdown is not known.
- **sendrecv and broadcast up to 64K, vs 7.14 (slower by up to 35.1%):** no DDA-IPC is involved, and the logged broadcast algorithm (RING/LL, RING/SIMPLE) is the same. The node6101 analysis points to a higher fixed cost per call in RCCL 2.32.3 or HIP 7.17 (deduction, not measured) ([`../rocm-10.2/node6101/rccl_why_1node_short.md`](../rocm-10.2/node6101/rccl_why_1node_short.md)).
- **broadcast 1M and 4M (faster than both, +6.5% to +10.5%):** the node6101 recheck runs confirm the gain. The cause is not known.
- **Rocky 8, default:**
  - Against Ubuntu 10.2, 15 of 36 points are slower by 2.4-6.2% and 21 are the same.
  - Against 10.1 and 7.14 the Rocky 8 changes have the same direction as the Ubuntu 10.2 changes, a few percent larger: 25 of 36 points differ vs 10.1 and 34 of 36 vs 7.14.
  - Forced settings: vs Ubuntu 10.2, 24 of the 45 all_reduce, all_gather and reduce_scatter rows are worse by 2.3-9.4%, and the rest are the same. Ring/LL sendrecv on Rocky 8 is 2 times slower than every Ubuntu column (for example 4M: 192.0 µs vs 91.3-91.9 µs); the cause is not known ([`rocky8-vs-ubuntu.md`](rocky8-vs-ubuntu.md#5-rccl-latency-1-node)).
- **Forced settings:** vs 10.1, 77 of 108 rows differ; vs 7.14, 96 of 108. On ROCm 10.2, `NCCL_ALGO=Ring|Tree NCCL_PROTO=LL` turns DDA-IPC off for all_reduce, all_gather and reduce_scatter, which then take up to several times the default time (measured on node6101, [`../rocm-10.2/rocm10.2-vs-rocm10.1-interconnect.md`](../rocm-10.2/rocm10.2-vs-rocm10.1-interconnect.md)).

## 6. 1-node "why" runs

Timing in µs per call, one run each.
- 10.2: `logs/node6101/rocm10.2/rccl/why_1node_20261130_191439` (timing in `rccl_2node_why1n_default_20261130_191812`, `rccl_2node_why1n_nodda_20261130_191934`).
- 10.1 (†): `rccl_2node_why1n_default_20261029_143851`, `rccl_2node_why1n_nodda_20261029_144011` in `logs/node6100/rocm10.1/rccl/`.
- 7.14 (default only): `logs/node6101/rocm7.14/rccl/rccl_2node_why1n_default_20261130_191640`, run in the same job as the 10.2 why run.

### 6.1 Debug runs (rank 0)

| test | Ubuntu, 10.2 | Ubuntu, 10.1 | Ubuntu, 7.14 | Rocky 8, 10.2 |
|---|---|---|---|---|
| all_reduce on DDA-IPC | 205 calls | 205 calls | no DDA-IPC line | 205 calls |
| all_gather on DDA-IPC | 169 calls | 169 calls | no DDA-IPC line | 169 calls |
| alltoall on DDA-IPC | 169 calls | no implementation line | no DDA-IPC line | 169 calls |

Rocky 8: `logs/node6100/rocky8-rocm10.2/rccl/why_1node_20261202_185926/digest.txt`. Sources: 10.2, count of "impl selected: algo DDA-IPC" lines over the rank logs in `logs/node6101/rocm10.2/rccl/why_1node_20261130_191439/debug_10.2/`; 10.1 from [`../rocm-10.2/rocm10.2-vs-rocm10.1-interconnect.md`](../rocm-10.2/rocm10.2-vs-rocm10.1-interconnect.md); 7.14 from [`../rocm-10.2/node6101/rccl_why_1node_short.md`](../rocm-10.2/node6101/rccl_why_1node_short.md) (node6101, RCCL 2.30.4).

### 6.2 Timing, default

| test | Ubuntu, 10.2 | Ubuntu, 10.1 | change vs 10.1 | Ubuntu, 7.14 | change vs 7.14 | noise level | verdict | Rocky 8, 10.2 | Rocky 8 vs U10.2 | Rocky 8 vs U10.1 | Rocky 8 vs U7.14 | Rocky 8 verdict |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| sendrecv 8, default | 7.09 | 6.95 † | -2.0% | 6.15 | -15.3% | 3.4%; †/‡ 23.9% | same vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 7.36 | -3.8% | -5.9% | -19.7% | same vs U10.2; **worse** vs U10.1; same vs U7.14 |
| sendrecv 64, default | 7.94 | 8.42 † | +5.7% | 6.26 | -26.8% | 2.0%; †/‡ 2.8% | **better** vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 8.16 | -2.8% | +3.1% | -30.4% | **worse** vs U10.2; **better** vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| sendrecv 1K, default | 8.11 | 8.44 † | +3.9% | 6.51 | -24.6% | 3.2%; †/‡ 3.5% | **better** vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 8.13 | -0.2% | +3.7% | -24.9% | same vs U10.2; **better** vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| sendrecv 8K, default | 9.78 | 10.39 † | +5.9% | 8.63 | -13.3% | 3.0%; †/‡ 3.1% | **better** vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 10.12 | -3.5% | +2.6% | -17.3% | **worse** vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| sendrecv 64K, default | 13.92 | 13.94 † | +0.1% | 13.44 | -3.6% | 2.7%; †/‡ 3.0% | same vs 10.1; **worse** vs 7.14 | 14.12 | -1.4% | -1.3% | -5.1% | same vs U10.2; same vs U10.1; **worse** vs U7.14 |
| sendrecv 1M, default | 29.85 | 30.06 † | +0.7% | 29.54 | -1.0% | 2.0%; †/‡ 2.2% | same within noise | 31.30 | -4.9% | -4.1% | -6.0% | **worse** vs U10.2; **worse** vs U10.1; **worse** vs U7.14 |
| sendrecv 4M, default | 91.34 | 91.76 † | +0.5% | 91.11 | -0.3% | 2.1%; †/‡ 2.6% | same within noise | 95.72 | -4.8% | -4.3% | -5.1% | **worse** vs U10.2; **worse** vs U10.1; **worse** vs U7.14 |
| all_reduce 8, default | 15.00 | 15.25 † | +1.6% | 14.78 | -1.5% | 7.8%; †/‡ 9.0% | same within noise | 15.86 | -5.7% | -4.0% | -7.3% | same within noise |
| all_reduce 64, default | 6.32 | 4.88 † | -29.5% | 4.92 | -28.5% | 2.0%; †/‡ 3.4% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 6.00 | +5.1% | -23.0% | -22.0% | **better** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_reduce 1K, default | 6.19 | 4.98 † | -24.3% | 5.00 | -23.8% | 5.2%; †/‡ 7.9% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 6.56 | -6.0% | -31.7% | -31.2% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_reduce 8K, default | 6.38 | 6.04 † | -5.6% | 6.06 | -5.3% | 2.0%; †/‡ 5.1% | **worse** vs 10.1; **worse** vs 7.14 | 6.31 | +1.1% | -4.5% | -4.1% | same vs U10.2; **worse** vs U10.1; same vs U7.14 |
| all_reduce 64K, default | 6.52 | 6.34 † | -2.8% | 6.52 | +0.0% | 6.6%; †/‡ 8.0% | same within noise | 6.67 | -2.3% | -5.2% | -2.3% | same within noise |
| all_reduce 1M, default | 20.40 | 13.74 † | -48.5% | 17.35 | -17.6% | 2.0%; †/‡ 2.5% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 21.25 | -4.2% | -54.7% | -22.5% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_reduce 4M, default | 37.10 | 27.60 † | -34.4% | 35.11 | -5.7% | 2.0%; †/‡ 2.2% | $\color{red}{\textbf{worse}}$ vs 10.1; **worse** vs 7.14 | 38.73 | -4.4% | -40.3% | -10.3% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| all_gather 1K, default | 6.01 | 5.01 † | -20.0% | 7.78 | +22.8% | 5.3%; †/‡ 5.4% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 5.84 | +2.8% | -16.6% | +24.9% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| all_gather 8K, default | 5.98 | 4.96 † | -20.6% | 7.91 | +24.4% | 7.0%; †/‡ 7.1% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 5.69 | +4.8% | -14.7% | +28.1% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| all_gather 64K, default | 6.52 | 6.29 † | -3.7% | 8.94 | +27.1% | 3.6%; †/‡ 4.2% | same vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 6.64 | -1.8% | -5.6% | +25.7% | same vs U10.2; **worse** vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| all_gather 1M, default | 7.79 | 7.89 † | +1.3% | 11.78 | +33.9% | 2.0%; †/‡ 2.4% | same vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 8.08 | -3.7% | -2.4% | +31.4% | **worse** vs U10.2; **worse** vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| all_gather 4M, default | 16.10 | 15.93 † | -1.1% | 27.24 | +40.9% | 2.0%; †/‡ 2.5% | same vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 16.31 | -1.3% | -2.4% | +40.1% | same vs U10.2; **worse** vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| reduce_scatter 1K, default | 10.23 | 6.29 † | -62.6% | 6.01 | -70.2% | 3.0%; †/‡ 4.0% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 10.80 | -5.6% | -71.7% | -79.7% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| reduce_scatter 8K, default | 10.30 | 6.33 † | -62.7% | 6.09 | -69.1% | 3.9%; †/‡ 4.4% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 10.83 | -5.1% | -71.1% | -77.8% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| reduce_scatter 64K, default | 11.38 | 7.10 † | -60.3% | 7.10 | -60.3% | 2.9%; † 2.9% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 11.91 | -4.7% | -67.7% | -67.7% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| reduce_scatter 1M, default | 12.40 | 8.88 † | -39.6% | 8.73 | -42.0% | 2.0%; †/‡ 2.8% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 12.92 | -4.2% | -45.5% | -48.0% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| reduce_scatter 4M, default | 19.17 | 15.71 † | -22.0% | 15.95 | -20.2% | 2.5%; †/‡ 3.2% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 20.16 | -5.2% | -28.3% | -26.4% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| broadcast 8, default | 6.47 | 6.13 † | -5.5% | 6.22 | -4.0% | 2.0%; †/‡ 12.9% | same vs 10.1; **worse** vs 7.14 | 6.46 | +0.2% | -5.4% | -3.9% | same vs U10.2; **worse** vs U10.1; same vs U7.14 |
| broadcast 64, default | 7.56 | 7.80 † | +3.1% | 5.73 | -31.9% | 2.0%; †/‡ 2.3% | **better** vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 7.84 | -3.7% | -0.5% | -36.8% | **worse** vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| broadcast 1K, default | 7.61 | 7.71 † | +1.3% | 5.75 | -32.3% | 2.0%; †/‡ 2.9% | same vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 8.03 | -5.5% | -4.2% | -39.7% | **worse** vs U10.2; **worse** vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| broadcast 8K, default | 8.83 | 9.12 † | +3.2% | 7.76 | -13.8% | 2.0%; †/‡ 3.4% | same vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 9.16 | -3.7% | -0.4% | -18.0% | **worse** vs U10.2; same vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| broadcast 64K, default | 15.79 | 15.60 † | -1.2% | 15.22 | -3.7% | 2.0%; †/‡ 3.3% | same vs 10.1; **worse** vs 7.14 | 15.74 | +0.3% | -0.9% | -3.4% | same vs U10.2; same vs U10.1; **worse** vs U7.14 |
| broadcast 1M, default | 38.96 | 42.44 † | +8.2% | 41.74 | +6.7% | 2.3%; †/‡ 2.4% | **better** vs 10.1; **better** vs 7.14 | 38.96 | +0.0% | +8.2% | +6.7% | same vs U10.2; **better** vs U10.1; **better** vs U7.14 |
| broadcast 4M, default | 65.72 | 73.29 † | +10.3% | 72.53 | +9.4% | 2.0%; †/‡ 2.1% | $\color{red}{\textbf{better}}$ vs 10.1; **better** vs 7.14 | 65.89 | -0.3% | +10.1% | +9.2% | same vs U10.2; $\color{red}{\textbf{better}}$ vs U10.1; **better** vs U7.14 |
| alltoall 1K, default | 5.70 | 4.88 † | -16.8% | 7.43 | +23.3% | 3.8%; †/‡ 4.6% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 5.60 | +1.8% | -14.8% | +24.6% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| alltoall 8K, default | 6.80 | 6.86 † | +0.9% | 9.76 | +30.3% | 2.0%; †/‡ 2.2% | same vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 7.45 | -9.6% | -8.6% | +23.7% | **worse** vs U10.2; **worse** vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |
| alltoall 64K, default | 11.69 | 7.56 † | -54.6% | 10.39 | -12.5% | 2.9%; †/‡ 3.1% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{worse}}$ vs 7.14 | 12.27 | -5.0% | -62.3% | -18.1% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{worse}}$ vs U7.14 |
| alltoall 1M, default | 12.88 | 9.22 † | -39.7% | 14.12 | +8.8% | 2.8%; †/‡ 3.9% | $\color{red}{\textbf{worse}}$ vs 10.1; **better** vs 7.14 | 13.64 | -5.9% | -47.9% | +3.4% | **worse** vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; same vs U7.14 |
| alltoall 4M, default | 20.78 | 17.32 † | -20.0% | 30.68 | +32.3% | 2.0%; †/‡ 4.1% | $\color{red}{\textbf{worse}}$ vs 10.1; $\color{red}{\textbf{better}}$ vs 7.14 | 21.43 | -3.1% | -23.7% | +30.1% | same vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1; $\color{red}{\textbf{better}}$ vs U7.14 |

### 6.3 Timing, `RCCL_DDA_ENABLE=0`

| test | Ubuntu, 10.2 | Ubuntu, 10.1 | change vs 10.1 | Ubuntu, 7.14 | change vs 7.14 | noise level | verdict | Rocky 8, 10.2 | Rocky 8 vs U10.2 | Rocky 8 vs U10.1 | Rocky 8 vs U7.14 | Rocky 8 verdict |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| sendrecv 8, RCCL_DDA_ENABLE=0 | 7.30 | 7.31 † | +0.1% | not run | – | 7.8% * | same within noise | 7.70 | -5.5% | -5.3% | – | same within noise |
| sendrecv 64, RCCL_DDA_ENABLE=0 | 7.92 | 8.47 † | +6.5% | not run | – | 7.8% * | same within noise | 8.38 | -5.8% | +1.1% | – | same within noise |
| sendrecv 1K, RCCL_DDA_ENABLE=0 | 7.94 | 8.53 † | +6.9% | not run | – | 7.8% * | same within noise | 8.04 | -1.3% | +5.7% | – | same within noise |
| sendrecv 8K, RCCL_DDA_ENABLE=0 | 9.69 | 10.40 † | +6.8% | not run | – | 7.8% * | same within noise | 10.41 | -7.4% | -0.1% | – | same within noise |
| sendrecv 64K, RCCL_DDA_ENABLE=0 | 13.81 | 13.94 † | +0.9% | not run | – | 7.8% * | same within noise | 14.44 | -4.6% | -3.6% | – | same within noise |
| sendrecv 1M, RCCL_DDA_ENABLE=0 | 29.83 | 30.02 † | +0.6% | not run | – | 7.8% * | same within noise | 31.05 | -4.1% | -3.4% | – | same within noise |
| sendrecv 4M, RCCL_DDA_ENABLE=0 | 91.47 | 91.83 † | +0.4% | not run | – | 7.8% * | same within noise | 95.12 | -4.0% | -3.6% | – | same within noise |
| all_reduce 8, RCCL_DDA_ENABLE=0 | 15.47 | 16.55 † | +6.5% | not run | – | 7.8% * | same within noise | 15.54 | -0.5% | +6.1% | – | same within noise |
| all_reduce 64, RCCL_DDA_ENABLE=0 | 15.23 | 16.56 † | +8.0% | not run | – | 7.8% * | **better** vs 10.1 | 15.28 | -0.3% | +7.7% | – | same within noise |
| all_reduce 1K, RCCL_DDA_ENABLE=0 | 16.72 | 18.12 † | +7.7% | not run | – | 7.8% * | same within noise | 16.95 | -1.4% | +6.5% | – | same within noise |
| all_reduce 8K, RCCL_DDA_ENABLE=0 | 24.31 | 24.22 † | -0.4% | not run | – | 7.8% * | same within noise | 25.23 | -3.8% | -4.2% | – | same within noise |
| all_reduce 64K, RCCL_DDA_ENABLE=0 | 23.93 | 23.39 † | -2.3% | not run | – | 7.8% * | same within noise | 26.84 | -12.2% | -14.7% | – | $\color{red}{\textbf{worse}}$ vs U10.2; $\color{red}{\textbf{worse}}$ vs U10.1 |
| all_reduce 1M, RCCL_DDA_ENABLE=0 | 35.53 | 35.13 † | -1.1% | not run | – | 7.8% * | same within noise | 37.11 | -4.4% | -5.6% | – | same within noise |
| all_reduce 4M, RCCL_DDA_ENABLE=0 | 63.92 | 75.64 † | +15.5% | not run | – | 7.8% * | $\color{red}{\textbf{better}}$ vs 10.1 | 66.85 | -4.6% | +11.6% | – | same vs U10.2; $\color{red}{\textbf{better}}$ vs U10.1 |
| all_gather 1K, RCCL_DDA_ENABLE=0 | 8.83 | 13.42 † | +34.2% | not run | – | 7.8% * | $\color{red}{\textbf{better}}$ vs 10.1 | 8.92 | -1.0% | +33.5% | – | same vs U10.2; $\color{red}{\textbf{better}}$ vs U10.1 |
| all_gather 8K, RCCL_DDA_ENABLE=0 | 9.00 | 13.76 † | +34.6% | not run | – | 7.8% * | $\color{red}{\textbf{better}}$ vs 10.1 | 8.93 | +0.8% | +35.1% | – | same vs U10.2; $\color{red}{\textbf{better}}$ vs U10.1 |
| all_gather 64K, RCCL_DDA_ENABLE=0 | 10.58 | 14.73 † | +28.2% | not run | – | 7.8% * | $\color{red}{\textbf{better}}$ vs 10.1 | 10.85 | -2.6% | +26.3% | – | same vs U10.2; $\color{red}{\textbf{better}}$ vs U10.1 |
| all_gather 1M, RCCL_DDA_ENABLE=0 | 15.69 | 30.48 † | +48.5% | not run | – | 7.8% * | $\color{red}{\textbf{better}}$ vs 10.1 | 15.82 | -0.8% | +48.1% | – | same vs U10.2; $\color{red}{\textbf{better}}$ vs U10.1 |
| all_gather 4M, RCCL_DDA_ENABLE=0 | 21.88 | 38.61 † | +43.3% | not run | – | 7.8% * | $\color{red}{\textbf{better}}$ vs 10.1 | 22.27 | -1.8% | +42.3% | – | same vs U10.2; $\color{red}{\textbf{better}}$ vs U10.1 |
| reduce_scatter 1K, RCCL_DDA_ENABLE=0 | 14.28 | 14.00 † | -2.0% | not run | – | 7.8% * | same within noise | 14.79 | -3.6% | -5.6% | – | same within noise |
| reduce_scatter 8K, RCCL_DDA_ENABLE=0 | 14.60 | 14.20 † | -2.8% | not run | – | 7.8% * | same within noise | 14.77 | -1.2% | -4.0% | – | same within noise |
| reduce_scatter 64K, RCCL_DDA_ENABLE=0 | 15.24 | 14.75 † | -3.3% | not run | – | 7.8% * | same within noise | 15.88 | -4.2% | -7.7% | – | same within noise |
| reduce_scatter 1M, RCCL_DDA_ENABLE=0 | 16.19 | 16.11 † | -0.5% | not run | – | 7.8% * | same within noise | 17.02 | -5.1% | -5.6% | – | same within noise |
| reduce_scatter 4M, RCCL_DDA_ENABLE=0 | 30.98 | 30.96 † | -0.1% | not run | – | 7.8% * | same within noise | 32.36 | -4.5% | -4.5% | – | same within noise |
| broadcast 8, RCCL_DDA_ENABLE=0 | 6.51 | 7.76 † | +16.1% | not run | – | 7.8% * | $\color{red}{\textbf{better}}$ vs 10.1 | 6.42 | +1.4% | +17.3% | – | same vs U10.2; $\color{red}{\textbf{better}}$ vs U10.1 |
| broadcast 64, RCCL_DDA_ENABLE=0 | 7.91 | 8.16 † | +3.1% | not run | – | 7.8% * | same within noise | 8.00 | -1.1% | +2.0% | – | same within noise |
| broadcast 1K, RCCL_DDA_ENABLE=0 | 8.00 | 7.95 † | -0.6% | not run | – | 7.8% * | same within noise | 7.59 | +5.1% | +4.5% | – | same within noise |
| broadcast 8K, RCCL_DDA_ENABLE=0 | 9.24 | 9.30 † | +0.6% | not run | – | 7.8% * | same within noise | 9.37 | -1.4% | -0.8% | – | same within noise |
| broadcast 64K, RCCL_DDA_ENABLE=0 | 15.67 | 15.57 † | -0.6% | not run | – | 7.8% * | same within noise | 16.01 | -2.2% | -2.8% | – | same within noise |
| broadcast 1M, RCCL_DDA_ENABLE=0 | 39.25 | 42.64 † | +8.0% | not run | – | 7.8% * | **better** vs 10.1 | 39.03 | +0.6% | +8.5% | – | same vs U10.2; **better** vs U10.1 |
| broadcast 4M, RCCL_DDA_ENABLE=0 | 66.00 | 73.48 † | +10.2% | not run | – | 7.8% * | $\color{red}{\textbf{better}}$ vs 10.1 | 66.45 | -0.7% | +9.6% | – | same vs U10.2; **better** vs U10.1 |
| alltoall 1K, RCCL_DDA_ENABLE=0 | 8.66 | 9.20 † | +5.9% | not run | – | 7.8% * | same within noise | 9.35 | -8.0% | -1.6% | – | **worse** vs U10.2; same vs U10.1 |
| alltoall 8K, RCCL_DDA_ENABLE=0 | 8.69 | 9.21 † | +5.6% | not run | – | 7.8% * | same within noise | 9.27 | -6.7% | -0.7% | – | same within noise |
| alltoall 64K, RCCL_DDA_ENABLE=0 | 10.40 | 11.16 † | +6.8% | not run | – | 7.8% * | same within noise | 11.03 | -6.1% | +1.2% | – | same within noise |
| alltoall 1M, RCCL_DDA_ENABLE=0 | 15.60 | 15.65 † | +0.3% | not run | – | 7.8% * | same within noise | 16.08 | -3.1% | -2.7% | – | same within noise |
| alltoall 4M, RCCL_DDA_ENABLE=0 | 21.92 | 22.55 † | +2.8% | not run | – | 7.8% * | same within noise | 22.84 | -4.2% | -1.3% | – | same within noise |

- 7.14 with `RCCL_DDA_ENABLE=0`: not run. 7.14 has no DDA path; the 2026-11-30 why job timed 7.14 with default settings only.
- Default timing shows the same pattern as section 5: 22 of 36 points differ vs 10.1 (†) and 32 of 36 vs 7.14.
- **Rocky 8:**
  - Default why timing vs Ubuntu 10.2: 18 of 36 points worse (up to -6.0%), 1 better, 17 same.
  - With DDA off vs Ubuntu 10.2: 34 of 36 same. all_reduce 64K is -12.2% and one other point is worse.
  - With DDA off vs 10.1 (same node): 26 of 36 same, the same count as Ubuntu 10.2.
- **With DDA off:** 26 of 36 points are the same as 10.1 with DDA off (†). The 10 that differ are all faster:
  - all_gather at all sizes, +28.2% to +48.5%
  - broadcast 8 B, 1M and 4M, +8.0% to +16.1%
  - all_reduce 64 B and 4M, +8.0% and +15.5%

  The cause of these changes is not known. DDA off does not bring 10.2 to the 10.1 default time for all_reduce or reduce_scatter (for example reduce_scatter 1K: 14.28 vs 6.29 µs).

## 7. rocHPL FP64

1 node, NB = 512, 75% of GPU memory, same N and P x Q in all three runs. 10.2: `logs/node6101/rocm10.2/rochpl/rochpl_20261130_184321`. 10.1 (†): `rochpl_20261027_172455` and 7.14 (†): `rochpl_20261020_204342`, both on node6100. All runs pass the residual check.

| test | Ubuntu, 10.2 | Ubuntu, 10.1 | change vs 10.1 | Ubuntu, 7.14 | change vs 7.14 | noise level | verdict | Rocky 8, 10.2 | Rocky 8 vs U10.2 | Rocky 8 vs U10.1 | Rocky 8 vs U7.14 | Rocky 8 verdict |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| 1 GPU | 60.9 | 60.1 † | +1.3% | 60.1 † | +1.3% | 2.1% * | same within noise | 62.2 | +2.1% | +3.5% | +3.5% | same vs U10.2; **better** vs U10.1; **better** vs U7.14 |
| 2 GPUs | 123.3 | 124.4 † | -0.9% | 124.1 † | -0.6% | 2.1% * | same within noise | 128.5 | +4.2% | +3.3% | +3.5% | **better** vs U10.2; **better** vs U10.1; **better** vs U7.14 |
| 3 GPUs | 187.2 | 188.6 † | -0.7% | 188.6 † | -0.7% | 2.1% * | same within noise | 195.2 | +4.3% | +3.5% | +3.5% | **better** vs U10.2; **better** vs U10.1; **better** vs U7.14 |
| 4 GPUs | 243.9 | 251.7 † | -3.1% | 251.2 † | -2.9% | 2.1% | **worse** vs 10.1; **worse** vs 7.14 | 253.5 | +3.9% | +0.7% | +0.9% | **better** vs U10.2; same vs U10.1; same vs U7.14 |
| 5 GPUs | 315.3 | 318.6 † | -1.0% | 318.6 † | -1.0% | 2.1% * | same within noise | 328.3 | +4.1% | +3.0% | +3.0% | **better** vs U10.2; **better** vs U10.1; **better** vs U7.14 |
| 6 GPUs | 370.3 | 384.2 † | -3.6% | 383.9 † | -3.5% | 2.0% | **worse** vs 10.1; **worse** vs 7.14 | 385.5 | +4.1% | +0.3% | +0.4% | **better** vs U10.2; same vs U10.1; same vs U7.14 |
| 7 GPUs | 443.2 | 448.3 † | -1.1% | 448.1 † | -1.1% | 2.1% * | same within noise | 460.8 | +4.0% | +2.8% | +2.8% | **better** vs U10.2; **better** vs U10.1; **better** vs U7.14 |
| 8 GPUs | 496.4 | 515.6 † | -3.7% | 515.4 † | -3.7% | 2.1% | **worse** vs 10.1; **worse** vs 7.14 | 512.0 | +3.1% | -0.7% | -0.7% | **better** vs U10.2; same vs U10.1; same vs U7.14 |

What the versions and logs show:

- The rows that differ are exactly the P = 2 grids (2 x 2, 2 x 3, 2 x 4): -2.9% to -3.7% vs both old runs. The P = 1 grids (1 x 1, 1 x 2, 1 x 3, 1 x 5, 1 x 7) are the same within 1.3%.
- 10.1 and 7.14 give the same values within 0.5% at every GPU count, with rocBLAS 5.7.0 and 5.5.0.
- Different in the 10.2 run: rocBLAS 5.8.0 and the node. Same: rocHPL source d76d0c3, the Ubuntu Open MPI and UCX builds.
- **Rocky 8 (node6100):**
  - vs Ubuntu 10.1 and 7.14 on the same node, the P = 1 grids (1, 2, 3, 5, 7 GPUs) are better by 2.8-3.5% and the P = 2 grids are the same within 0.9%. Different in the Rocky 8 run: rocBLAS 5.8.0, the rocHPL, Open MPI and UCX builds (gcc 12.2.0), and the OS.
  - vs Ubuntu 10.2 (node6101), 7 of 8 counts are better by 3.1-4.3%. That comparison contains an unknown node offset.
- All rocHPL rows compare node6101 with node6100, and no rocHPL run exists on both nodes with the same ROCm and OS, so the node offset is not known. Deduction: the -2.9% to -3.7% can come from the node, from rocBLAS 5.8.0, or from both. Why only the P = 2 grids differ is not known.
