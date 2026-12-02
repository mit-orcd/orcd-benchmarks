# node6100: Rocky Linux 8 with ROCm 10.2 vs Ubuntu 24.04 with ROCm 10.1 and ROCm 7.14

Same node (node6100), same hardware, same 1-node tests. The OS and the ROCm user-space stack differ between the three runs. Rocky 8 / 10.2: container `node6100-c1`, 2026-12-01 and 2026-12-02, `results/rocky8-rocm10.2/node6100/`. Ubuntu / 10.1: 2026-10-27 and 2026-10-29, `results/rocm-10.1/node6100/`. Ubuntu / 7.14: 2026-10-02 to 2026-10-29, `results/node6100/rocm7.14/`. All times are US Eastern (EDT in October, EST in December).

A change in this file can come from the OS, from the ROCm version, or from both. The OS effect alone on ROCm 10.2 (node6100 Rocky 8 vs node6101 Ubuntu) is in [`rocky8-vs-ubuntu.md`](rocky8-vs-ubuntu.md).

## Summary

- **MX GEMM check:** 7 of 7 cases PASS in all three runs. Speed: same as 10.1 in 7 of 7 cases; same as 7.14 in 6 of 7 (MXBF8 +2.7%, limit 2.6%).
- **RVS sweep:** vs 10.1, 65 of 72 rows same, 7 differ. vs 7.14, 67 same, 5 differ. All differing rows except one are FP4 with 3 or more GPUs in one RVS process (-19.4% to +19.1%). The other is fp8 N = 1, +3.9% vs 10.1. FP32 is 1.5-1.9% lower than both, inside the 2.0-2.1% limit.
- **FP4, one process per GPU:** same as 10.1 (32,826 vs 32,818 TFLOP/s). One process for 8 GPUs: +4.1% vs 10.1, differs. No 7.14 run.
- **RCCL bandwidth:** default, vs 10.1 69 of 70 same (gather N = 7 +7.1%), vs 7.14 70 of 70 same. Configs: vs 10.1 56 of 56 same, vs 7.14 55 of 56 (all_reduce `tree` N = 8, -28.2%).
- **RCCL latency, default:** vs 10.1, 27 of 36 points differ; vs 7.14, 35 of 36 differ. vs 10.1 most all_reduce, all_gather, reduce_scatter and alltoall points are slower (up to -72.0%), sendrecv 64K-4M and broadcast 8 B are slower by 3.1-7.7%, broadcast 1M and 4M are faster (+7.9%, +9.9%). vs 7.14 all_gather and alltoall (except 64K) are faster (+4.0% to +39.7%); reduce_scatter, all_reduce, sendrecv and broadcast up to 64K are slower (up to -79.6%).
- **Why runs:** the same pattern as the latency. With `RCCL_DDA_ENABLE=0`, 26 of 36 points are the same as 10.1 with DDA off.
- **rocHPL:** vs both 10.1 and 7.14, 5 of 8 differ, all faster (+2.8% to +3.5%): the P = 1 grids (1, 2, 3, 5, 7 GPUs). The P = 2 grids (4, 6, 8 GPUs) are the same within 0.9%.
- **Causes (from the versions and logs):** RCCL 2.32.3 runs alltoall on the DDA-IPC path, and RCCL 2.30.4 (7.14) has no DDA-IPC path (measured). This matches the faster all_gather and alltoall vs 7.14 and the slower alltoall vs 10.1 (deduction). The cause of the slower reduce_scatter and all_reduce is not known. FP32 is lower by the size of the hipBLASLt 1.5.0 kernel choice measured on node6101. Rocky 8 adds 2.6-6.4% to many latency points ([`rocky8-vs-ubuntu.md`](rocky8-vs-ubuntu.md#5-rccl-latency-1-node)).

## Noise rule

Change = (Rocky 8 10.2 − old) / old for throughput, and (old − Rocky 8 10.2) / old for time. "old" is the Ubuntu 10.1 or Ubuntu 7.14 value. Negative = Rocky 8 10.2 worse, positive = better.

Noise level of a row = run-to-run spread + 2%, at least 2%. The spread is |r1 − r2| / mean of the two ROCm 10.2 runs of the same test on node6101 (2026-12-01): `results/rocm-10.2/recheck/recheck_data.csv`, columns `10.2 r1` and `10.2 r2`. A row differs when |change| is larger than its noise level. The same noise level is used for both comparisons of a row.

Rows without recheck data (marked `*`) use 2% + the largest spread of the same benchmark in the recheck file: RVS and the FP4 per-process test 0.5% → 2.5%; RCCL bandwidth 5.8% (gather N = 5) → 7.8%; RCCL latency 5.8% (all_reduce 8 B) → 7.8% (used for the `RCCL_DDA_ENABLE=0` rows); rocHPL 0.1% → 2.1%. All MX and latency rows have recheck data; the default why-run rows use the latency spread of the same point.

## Setup

| item | Rocky 8, ROCm 10.2 | Ubuntu, ROCm 10.1 | Ubuntu, ROCm 7.14 |
|---|---|---|---|
| node / hardware | node6100, 8 x MI355X, 2 x EPYC 9575F | same | same |
| OS | Rocky Linux 8.10, container `node6100-c1` | Ubuntu 24.04.5 LTS, host OS | Ubuntu 24.04.5 LTS, host OS |
| glibc | 2.28 | not recorded in the inputs | not recorded in the inputs |
| launch | Slurm jobs in the container; mpirun on `localhost`, `NCCL_SOCKET_IFNAME=mv0` | host OS; mpirun on `node6100.inband`, `NCCL_SOCKET_IFNAME=eno17695np0` | host OS; mpirun on `node6100.inband`, `NCCL_SOCKET_IFNAME=eno17695np0` |
| kernel | 6.17.0-42-generic | 6.17.0-42-generic | not recorded in the inputs |
| amdgpu driver | 6.19.14.31400100 | 6.19.14.31400100 | 6.19.14 (RVS log) |
| ROCm | 10.2.0 | 10.1.0 | 7.14.0 |
| HIP | 7.17.26434 | 7.16.26385 | 7.14.60850 |
| RCCL | 2.32.3 | 2.30.7 | 2.30.4 |
| hipBLASLt | 1.5.0 (git 8faffed0f) | 1.4.1 (git 39d8d603) | 1.4.1 (git cd957402) |
| rocBLAS | 5.8.0 | 5.7.0 | 5.5.0 |
| device compiler | AMD clang 24.0.0git (bdc35841c97f) | AMD clang 24.0.0git (d6f6cb691863) | AMD clang 23.0.0git (46fcb339fb61, patched) |
| RVS | c82e4aeb, Rocky 8 build | c82e4aeb, Ubuntu build | not recorded in the inputs |
| Open MPI / UCX | 5.0.8 / 1.18.0, Rocky 8 build (gcc 12.2.0) | 5.0.8 / 1.18.0, Ubuntu build | Ubuntu build (`amd-software/openmpi`), version not recorded |
| rocHPL | d76d0c3, Rocky 8 build | d76d0c3, Ubuntu build | not recorded in the inputs |
| dates | MX, RVS, RCCL bandwidth, FP4: 2026-12-01 16:44-18:53 EST. rocHPL: 2026-12-02 13:26-13:53. Latency, why: 2026-12-02 13:53-14:01 | MX 2026-10-27 11:09 EDT; RVS 11:12; RCCL bandwidth 12:23; latency 13:15; rocHPL 13:24; FP4 17:09. Why: 2026-10-29 10:35 | RVS 2026-10-02 09:55 EDT; RCCL bandwidth 2026-10-02 12:18; latency 2026-10-14 18:27; rocHPL 2026-10-20 16:43; why (default only) 2026-10-29 10:37; MX (7.14 rows of the 10.1 run) 2026-10-27 11:09 |

Sources: `results/rocky8-rocm10.2/node6100/setup.txt`, `versions.txt`; `results/rocm-10.1/node6100/versions.txt` (sections `[rocm10.1]`, `[rocm7.14]`, `[host]`); "Operating System" and "amdgpu version" lines of the RVS logs; "hipBLASLt git version" lines of the MX logs; headers of the RCCL logs; run directory names (UTC) in `logs/node6100/rocm10.1/` and `logs/node6100/rocm7.14/`.

## 1. hipBLASLt MX GEMM check

One GPU, `hipblaslt-bench`, 8192³, TFLOP/s. Ubuntu 10.1 and 7.14 rows: `results/rocm-10.1/node6100/mx_check.csv` (both versions in the same run, 2026-10-27).

| test | Rocky 8, 10.2 | Ubuntu, 10.1 | change vs 10.1 | Ubuntu, 7.14 | change vs 7.14 | noise level | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| status, all 7 cases | PASS | PASS | – | PASS | – | – | same |
| MXFP8 (E4M3), TFLOP/s | 2,095.3 | 2,083.6 | +0.6% | 2,040.0 | +2.7% | 2.9% | same within noise |
| MXBF8 (E5M2), TFLOP/s | 2,094.4 | 2,113.7 | -0.9% | 2,039.8 | +2.7% | 2.6% | same vs 10.1; **differs** vs 7.14 |
| MXFP6 (E2M3), TFLOP/s | 1,254.0 | 1,250.9 | +0.3% | 1,250.8 | +0.3% | 2.0% | same within noise |
| MXBF6 (E3M2), TFLOP/s | 1,252.5 | 1,255.2 | -0.2% | 1,250.6 | +0.2% | 2.6% | same within noise |
| MXFP4 (E2M1), TFLOP/s | 3,386.4 | 3,376.5 | +0.3% | 3,364.9 | +0.6% | 2.3% | same within noise |
| FP8 x FP4, TFLOP/s | 2,256.5 | 2,209.6 | +2.1% | 2,241.2 | +0.7% | 3.5% | same within noise |
| FP4 x FP8, TFLOP/s | 2,288.7 | 2,298.9 | -0.4% | 2,285.0 | +0.2% | 2.2% | same within noise |

- The error values are the same in all three runs for every case.
- **MXBF8 vs 7.14 (+2.7%, limit 2.6%).** In the same Ubuntu run, 10.1 and 7.14 (both hipBLASLt 1.4.1, different builds) differ by 3.6% at MXBF8 (2,113.7 vs 2,039.8). Deduction: this row is at the edge of the run-to-run spread; no cause is shown.

## 2. RVS gst GEMM sweep, aggregate TFLOP/s

Ubuntu 10.1: `logs/node6100/rocm10.1/rvs/sweep_20261027_151258`. Ubuntu 7.14: `logs/node6100/rocm7.14/rvs/sweep_20261002_135504`.

| test | Rocky 8, 10.2 | Ubuntu, 10.1 | change vs 10.1 | Ubuntu, 7.14 | change vs 7.14 | noise level | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| fp4, N=1 | 4,078.9 | 4,079.9 | -0.0% | 4,079.3 | -0.0% | 2.5% * | same within noise |
| fp6, N=1 | 1,241.2 | 1,238.0 | +0.3% | 1,240.5 | +0.1% | 2.5% * | same within noise |
| bf6, N=1 | 1,241.2 | 1,240.4 | +0.1% | 1,240.9 | +0.0% | 2.5% * | same within noise |
| fp8, N=1 | 3,771.9 | 3,628.8 | +3.9% | 3,752.6 | +0.5% | 2.5% * | **differs** vs 10.1; same vs 7.14 |
| bf8, N=1 | 3,352.2 | 3,388.3 | -1.1% | 3,377.9 | -0.8% | 2.5% * | same within noise |
| fp16, N=1 | 1,567.8 | 1,582.0 | -0.9% | 1,570.5 | -0.2% | 2.5% * | same within noise |
| bf16, N=1 | 1,677.3 | 1,668.6 | +0.5% | 1,670.7 | +0.4% | 2.5% * | same within noise |
| fp32, N=1 | 150.0 | 152.5 | -1.6% | 152.6 | -1.7% | 2.1% | same within noise |
| fp64, N=1 | 76.8 | 76.5 | +0.4% | 76.5 | +0.4% | 2.5% * | same within noise |
| fp4, N=2 | 8,036.5 | 8,101.9 | -0.8% | 8,081.9 | -0.6% | 2.5% * | same within noise |
| fp6, N=2 | 2,483.0 | 2,482.6 | +0.0% | 2,481.0 | +0.1% | 2.5% * | same within noise |
| bf6, N=2 | 2,484.2 | 2,477.8 | +0.3% | 2,481.6 | +0.1% | 2.5% * | same within noise |
| fp8, N=2 | 7,448.6 | 7,392.7 | +0.8% | 7,380.9 | +0.9% | 2.5% * | same within noise |
| bf8, N=2 | 6,714.6 | 6,695.4 | +0.3% | 6,787.2 | -1.1% | 2.5% * | same within noise |
| fp16, N=2 | 3,163.0 | 3,149.4 | +0.4% | 3,171.3 | -0.3% | 2.5% * | same within noise |
| bf16, N=2 | 3,351.4 | 3,347.3 | +0.1% | 3,345.9 | +0.2% | 2.5% * | same within noise |
| fp32, N=2 | 302.6 | 307.2 | -1.5% | 307.2 | -1.5% | 2.1% | same within noise |
| fp64, N=2 | 154.5 | 153.8 | +0.4% | 153.8 | +0.5% | 2.5% * | same within noise |
| fp4, N=3 | 11,520.0 | 11,896.1 | -3.2% | 11,603.3 | -0.7% | 2.5% * | **differs** vs 10.1; same vs 7.14 |
| fp6, N=3 | 3,723.5 | 3,723.3 | +0.0% | 3,722.4 | +0.0% | 2.5% * | same within noise |
| bf6, N=3 | 3,721.9 | 3,724.7 | -0.1% | 3,724.7 | -0.1% | 2.5% * | same within noise |
| fp8, N=3 | 11,169.2 | 11,246.0 | -0.7% | 11,071.2 | +0.9% | 2.5% * | same within noise |
| bf8, N=3 | 10,139.6 | 10,097.6 | +0.4% | 10,113.6 | +0.3% | 2.5% * | same within noise |
| fp16, N=3 | 4,744.8 | 4,743.2 | +0.0% | 4,754.2 | -0.2% | 2.5% * | same within noise |
| bf16, N=3 | 5,060.1 | 5,043.3 | +0.3% | 5,049.1 | +0.2% | 2.5% * | same within noise |
| fp32, N=3 | 453.5 | 461.2 | -1.7% | 461.1 | -1.6% | 2.0% | same within noise |
| fp64, N=3 | 231.6 | 230.9 | +0.3% | 230.8 | +0.3% | 2.5% * | same within noise |
| fp4, N=4 | 12,190.5 | 12,736.6 | -4.3% | 13,688.1 | -10.9% | 2.5% * | **differs** vs 10.1; **differs** vs 7.14 |
| fp6, N=4 | 4,965.6 | 4,964.0 | +0.0% | 4,964.1 | +0.0% | 2.5% * | same within noise |
| bf6, N=4 | 4,965.8 | 4,966.5 | -0.0% | 4,963.2 | +0.1% | 2.5% * | same within noise |
| fp8, N=4 | 15,163.5 | 14,910.7 | +1.7% | 14,873.5 | +1.9% | 2.5% * | same within noise |
| bf8, N=4 | 13,497.9 | 13,490.0 | +0.1% | 13,465.5 | +0.2% | 2.5% * | same within noise |
| fp16, N=4 | 6,366.4 | 6,378.7 | -0.2% | 6,366.5 | -0.0% | 2.5% * | same within noise |
| bf16, N=4 | 6,783.9 | 6,777.9 | +0.1% | 6,785.9 | -0.0% | 2.5% * | same within noise |
| fp32, N=4 | 604.9 | 615.7 | -1.8% | 615.7 | -1.7% | 2.1% | same within noise |
| fp64, N=4 | 308.8 | 308.2 | +0.2% | 308.2 | +0.2% | 2.5% * | same within noise |
| fp4, N=5 | 12,937.2 | 13,890.3 | -6.9% | 14,462.2 | -10.5% | 2.5% * | **differs** vs 10.1; **differs** vs 7.14 |
| fp6, N=5 | 6,206.8 | 6,207.8 | -0.0% | 6,206.8 | -0.0% | 2.5% * | same within noise |
| bf6, N=5 | 6,204.8 | 6,205.1 | -0.0% | 6,205.0 | -0.0% | 2.5% * | same within noise |
| fp8, N=5 | 18,887.9 | 18,838.9 | +0.3% | 18,599.1 | +1.6% | 2.5% * | same within noise |
| bf8, N=5 | 16,973.7 | 16,919.0 | +0.3% | 17,182.0 | -1.2% | 2.5% * | same within noise |
| fp16, N=5 | 7,981.6 | 7,956.2 | +0.3% | 8,004.4 | -0.3% | 2.5% * | same within noise |
| bf16, N=5 | 8,487.2 | 8,480.2 | +0.1% | 8,462.2 | +0.3% | 2.5% * | same within noise |
| fp32, N=5 | 755.8 | 770.3 | -1.9% | 769.8 | -1.8% | 2.0% | same within noise |
| fp64, N=5 | 386.4 | 385.3 | +0.3% | 385.6 | +0.2% | 2.5% * | same within noise |
| fp4, N=6 | 15,655.8 | 16,288.6 | -3.9% | 13,150.1 | +19.1% | 2.5% * | **differs** vs 10.1; **differs** vs 7.14 |
| fp6, N=6 | 7,444.2 | 7,442.3 | +0.0% | 7,415.8 | +0.4% | 2.5% * | same within noise |
| bf6, N=6 | 7,444.5 | 7,437.1 | +0.1% | 7,420.6 | +0.3% | 2.5% * | same within noise |
| fp8, N=6 | 22,818.7 | 22,820.8 | -0.0% | 22,712.5 | +0.5% | 2.5% * | same within noise |
| bf8, N=6 | 20,399.1 | 20,438.7 | -0.2% | 20,383.6 | +0.1% | 2.5% * | same within noise |
| fp16, N=6 | 9,601.0 | 9,593.6 | +0.1% | 9,609.3 | -0.1% | 2.5% * | same within noise |
| bf16, N=6 | 10,219.5 | 10,156.0 | +0.6% | 10,231.7 | -0.1% | 2.5% * | same within noise |
| fp32, N=6 | 906.2 | 923.9 | -1.9% | 923.6 | -1.9% | 2.0% | same within noise |
| fp64, N=6 | 463.3 | 462.1 | +0.3% | 462.4 | +0.2% | 2.5% * | same within noise |
| fp4, N=7 | 17,661.2 | 15,710.6 | +12.4% | 15,167.1 | +16.4% | 2.5% * | **differs** vs 10.1; **differs** vs 7.14 |
| fp6, N=7 | 8,686.0 | 8,685.6 | +0.0% | 8,685.1 | +0.0% | 2.5% * | same within noise |
| bf6, N=7 | 8,681.0 | 8,686.5 | -0.1% | 8,646.7 | +0.4% | 2.5% * | same within noise |
| fp8, N=7 | 26,368.0 | 26,617.8 | -0.9% | 26,236.5 | +0.5% | 2.5% * | same within noise |
| bf8, N=7 | 23,832.6 | 23,707.8 | +0.5% | 23,751.3 | +0.3% | 2.5% * | same within noise |
| fp16, N=7 | 11,222.8 | 11,208.4 | +0.1% | 11,250.2 | -0.2% | 2.5% * | same within noise |
| bf16, N=7 | 11,930.5 | 11,911.9 | +0.2% | 11,924.7 | +0.0% | 2.5% * | same within noise |
| fp32, N=7 | 1,056.5 | 1,076.8 | -1.9% | 1,076.3 | -1.8% | 2.0% | same within noise |
| fp64, N=7 | 540.1 | 538.5 | +0.3% | 538.7 | +0.3% | 2.5% * | same within noise |
| fp4, N=8 | 15,239.0 | 18,913.5 | -19.4% | 17,027.5 | -10.5% | 2.5% * | **differs** vs 10.1; **differs** vs 7.14 |
| fp6, N=8 | 9,927.9 | 9,930.5 | -0.0% | 9,925.1 | +0.0% | 2.5% * | same within noise |
| bf6, N=8 | 9,922.3 | 9,925.1 | -0.0% | 9,914.4 | +0.1% | 2.5% * | same within noise |
| fp8, N=8 | 30,082.5 | 30,170.3 | -0.3% | 30,278.5 | -0.6% | 2.5% * | same within noise |
| bf8, N=8 | 27,249.3 | 27,065.9 | +0.7% | 27,282.0 | -0.1% | 2.5% * | same within noise |
| fp16, N=8 | 12,740.2 | 12,716.6 | +0.2% | 12,764.0 | -0.2% | 2.5% | same within noise |
| bf16, N=8 | 13,580.4 | 13,549.2 | +0.2% | 13,558.4 | +0.2% | 2.5% * | same within noise |
| fp32, N=8 | 1,207.7 | 1,230.7 | -1.9% | 1,230.9 | -1.9% | 2.0% | same within noise |
| fp64, N=8 | 617.3 | 616.2 | +0.2% | 616.1 | +0.2% | 2.5% * | same within noise |

What the versions and logs show:

- **FP4, N = 3-8 (one RVS process):** changes from -19.4% to +19.1%, in both directions and for both old versions. With several GPUs in one process, the per-GPU FP4 values spread up to 62.7% on Rocky 8 (`rocky8-rocm10.2.md` section 2). On Rocky 8 the same 8-GPU run gave 15,239.0 in the sweep and 18,465 later the same day. Deduction: run-to-run variation of the multi-GPU FP4 run, not a version or OS effect. Section 3 gives the stable FP4 number.
- **fp8, N = 1, vs 10.1 (+3.9%):** 3,771.9 vs 3,628.8. 7.14 gave 3,752.6 (+0.5%). The other fp8 rows are the same within noise. The cause is not known.
- **FP32 (not a "differs" row):** -1.5% to -1.9% vs 10.1 and vs 7.14 at every N, inside the 2.0-2.1% limit. The direction and size match the measured hipBLASLt 1.5.0 kernel choice: on node6101, hipBLASLt 1.5.0 runs tile MT80x256x32 (7.250 ms per call), hipBLASLt 1.4.1 runs MT256x256x32 (7.122 ms) ([`../rocm-10.2/rocm10.2-vs-rocm10.1-compute.md`](../rocm-10.2/rocm10.2-vs-rocm10.1-compute.md)). Deduction: the same kernel choice applies on node6100; it was not profiled here.

## 3. FP4, one RVS process per GPU (N = 8)

Rocky 8: `logs/node6100/rocky8-rocm10.2/rvs/fp4_multiproc_20261201_235056` (values from the raw logs, the script summary shows 0; see [`rocky8-rocm10.2.md`](rocky8-rocm10.2.md#3-fp4-one-rvs-process-per-gpu)). Ubuntu 10.1: `logs/node6100/rocm10.1/rvs/fp4_multiproc_20261027_210929/summary.txt` (32,818 and 17,742).

| test | Rocky 8, 10.2 | Ubuntu, 10.1 | change vs 10.1 | Ubuntu, 7.14 | change vs 7.14 | noise level | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| one process per GPU, sum of 8 GPUs | 32,826 | 32,818 | +0.0% | not run | – | 2.5% * | same within noise |
| one process per GPU, mean per GPU | 4,103 | 4,102 | +0.0% | not run | – | 2.5% * | same within noise |
| one process for 8 GPUs, sum | 18,465 | 17,742 | +4.1% | not run | – | 2.5% * | **differs** vs 10.1 |

- 7.14: not run. `logs/node6100/rocm7.14/rvs/` has no `fp4_multiproc` run.
- One process per GPU is the same (+0.0%). Per GPU: 4,034.4-4,174.4 (Rocky 8, 10.2) and 4,034-4,161 (Ubuntu, 10.1) TFLOP/s.
- **One process for 8 GPUs (+4.1%, differs):** the same run varies more than this on one node (Rocky 8: 15,239.0 in the sweep, 18,465 here). Deduction: run-to-run variation.

## 4. RCCL bandwidth, 1 node

Single-process rccl-tests, bus bandwidth at the largest size, GB/s. Ubuntu 10.1: `results/rocm-10.1/node6100/rccl.csv`. Ubuntu 7.14: `results/node6100/rocm7.14/rccl.csv`. For all_gather and all_reduce the value of the later run of each date is used.

Default settings:

| test | Rocky 8, 10.2 | Ubuntu, 10.1 | change vs 10.1 | Ubuntu, 7.14 | change vs 7.14 | noise level | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| all_gather, N=2 | 59.88 | 59.73 | +0.3% | 59.32 | +0.9% | 7.8% * | same within noise |
| all_gather, N=3 | 91.29 | 91.18 | +0.1% | 88.01 | +3.7% | 7.8% * | same within noise |
| all_gather, N=4 | 167.30 | 167.23 | +0.0% | 167.49 | -0.1% | 7.8% * | same within noise |
| all_gather, N=5 | 45.74 | 45.85 | -0.2% | 45.90 | -0.3% | 7.8% * | same within noise |
| all_gather, N=6 | 44.47 | 44.62 | -0.3% | 44.54 | -0.2% | 7.8% * | same within noise |
| all_gather, N=7 | 43.77 | 43.79 | -0.0% | 43.81 | -0.1% | 7.8% * | same within noise |
| all_gather, N=8 | 388.90 | 389.32 | -0.1% | 388.97 | -0.0% | 7.8% * | same within noise |
| all_reduce, N=2 | 59.59 | 59.50 | +0.2% | 59.56 | +0.1% | 7.8% * | same within noise |
| all_reduce, N=3 | 91.39 | 91.65 | -0.3% | 93.62 | -2.4% | 7.8% * | same within noise |
| all_reduce, N=4 | 169.10 | 169.28 | -0.1% | 168.80 | +0.2% | 7.8% * | same within noise |
| all_reduce, N=5 | 46.84 | 46.92 | -0.2% | 48.15 | -2.7% | 7.8% * | same within noise |
| all_reduce, N=6 | 46.47 | 46.99 | -1.1% | 47.65 | -2.5% | 7.8% * | same within noise |
| all_reduce, N=7 | 46.63 | 46.78 | -0.3% | 47.99 | -2.8% | 7.8% * | same within noise |
| all_reduce, N=8 | 396.04 | 396.62 | -0.1% | 395.84 | +0.1% | 7.8% * | same within noise |
| alltoall, N=2 | 58.57 | 58.48 | +0.2% | 58.68 | -0.2% | 7.8% * | same within noise |
| alltoall, N=3 | 112.78 | 112.86 | -0.1% | 112.84 | -0.1% | 7.8% * | same within noise |
| alltoall, N=4 | 155.37 | 155.16 | +0.1% | 154.98 | +0.3% | 7.8% * | same within noise |
| alltoall, N=5 | 61.32 | 61.38 | -0.1% | 61.52 | -0.3% | 7.8% * | same within noise |
| alltoall, N=6 | 61.44 | 61.67 | -0.4% | 61.51 | -0.1% | 7.8% * | same within noise |
| alltoall, N=7 | 61.84 | 61.81 | +0.0% | 61.78 | +0.1% | 7.8% * | same within noise |
| alltoall, N=8 | 347.36 | 347.09 | +0.1% | 347.64 | -0.1% | 7.8% * | same within noise |
| alltoallv, N=2 | 59.08 | 59.02 | +0.1% | 58.72 | +0.6% | 7.8% * | same within noise |
| alltoallv, N=3 | 88.10 | 88.77 | -0.8% | 87.80 | +0.3% | 7.8% * | same within noise |
| alltoallv, N=4 | 114.05 | 114.68 | -0.5% | 113.88 | +0.1% | 7.8% * | same within noise |
| alltoallv, N=5 | 45.54 | 46.12 | -1.3% | 45.40 | +0.3% | 7.8% * | same within noise |
| alltoallv, N=6 | 41.47 | 41.75 | -0.7% | 41.76 | -0.7% | 7.8% * | same within noise |
| alltoallv, N=7 | 40.82 | 40.59 | +0.6% | 41.12 | -0.7% | 7.8% * | same within noise |
| alltoallv, N=8 | 219.09 | 217.77 | +0.6% | 218.12 | +0.4% | 7.8% * | same within noise |
| broadcast, N=2 | 62.05 | 62.14 | -0.1% | 62.00 | +0.1% | 7.8% * | same within noise |
| broadcast, N=3 | 87.28 | 87.13 | +0.2% | 87.26 | +0.0% | 7.8% * | same within noise |
| broadcast, N=4 | 176.45 | 175.99 | +0.3% | 176.85 | -0.2% | 7.8% * | same within noise |
| broadcast, N=5 | 39.91 | 39.29 | +1.6% | 39.89 | +0.1% | 2.6% | same within noise |
| broadcast, N=6 | 39.51 | 39.44 | +0.2% | 39.54 | -0.1% | 7.8% * | same within noise |
| broadcast, N=7 | 39.39 | 39.53 | -0.4% | 39.66 | -0.7% | 2.2% | same within noise |
| broadcast, N=8 | 389.91 | 388.29 | +0.4% | 389.15 | +0.2% | 2.1% | same within noise |
| gather, N=2 | 61.47 | 61.75 | -0.5% | 61.81 | -0.6% | 7.8% * | same within noise |
| gather, N=3 | 122.46 | 122.99 | -0.4% | 122.63 | -0.1% | 7.8% * | same within noise |
| gather, N=4 | 182.30 | 181.98 | +0.2% | 182.22 | +0.0% | 7.8% * | same within noise |
| gather, N=5 | 73.64 | 70.02 | +5.2% | 73.20 | +0.6% | 7.8% | same within noise |
| gather, N=6 | 77.79 | 77.01 | +1.0% | 75.21 | +3.4% | 7.8% * | same within noise |
| gather, N=7 | 87.16 | 81.35 | +7.1% | 87.37 | -0.2% | 4.5% | **differs** vs 10.1; same vs 7.14 |
| gather, N=8 | 424.60 | 424.73 | -0.0% | 424.81 | -0.0% | 3.1% | same within noise |
| reduce, N=2 | 61.72 | 61.69 | +0.0% | 61.50 | +0.4% | 7.8% * | same within noise |
| reduce, N=3 | 96.56 | 100.20 | -3.6% | 100.63 | -4.0% | 7.8% * | same within noise |
| reduce, N=4 | 170.30 | 171.39 | -0.6% | 170.56 | -0.2% | 7.8% * | same within noise |
| reduce, N=5 | 44.91 | 46.38 | -3.2% | 46.35 | -3.1% | 7.8% * | same within noise |
| reduce, N=6 | 43.85 | 45.08 | -2.7% | 45.77 | -4.2% | 7.8% * | same within noise |
| reduce, N=7 | 43.49 | 45.14 | -3.7% | 46.07 | -5.6% | 7.8% * | same within noise |
| reduce, N=8 | 328.63 | 325.42 | +1.0% | 322.01 | +2.1% | 7.8% * | same within noise |
| reduce_scatter, N=2 | 55.60 | 56.94 | -2.4% | 56.93 | -2.3% | 7.8% * | same within noise |
| reduce_scatter, N=3 | 81.21 | 79.86 | +1.7% | 81.91 | -0.9% | 7.8% * | same within noise |
| reduce_scatter, N=4 | 166.42 | 165.63 | +0.5% | 166.58 | -0.1% | 7.8% * | same within noise |
| reduce_scatter, N=5 | 45.92 | 44.85 | +2.4% | 46.39 | -1.0% | 7.8% * | same within noise |
| reduce_scatter, N=6 | 46.70 | 45.48 | +2.7% | 47.50 | -1.7% | 7.8% * | same within noise |
| reduce_scatter, N=7 | 47.21 | 46.18 | +2.2% | 47.98 | -1.6% | 7.8% * | same within noise |
| reduce_scatter, N=8 | 390.69 | 387.27 | +0.9% | 388.43 | +0.6% | 7.8% * | same within noise |
| scatter, N=2 | 61.35 | 61.86 | -0.8% | 61.94 | -1.0% | 7.8% * | same within noise |
| scatter, N=3 | 120.78 | 120.76 | +0.0% | 122.23 | -1.2% | 7.8% * | same within noise |
| scatter, N=4 | 178.24 | 180.28 | -1.1% | 180.23 | -1.1% | 7.8% * | same within noise |
| scatter, N=5 | 76.41 | 76.88 | -0.6% | 76.26 | +0.2% | 7.8% * | same within noise |
| scatter, N=6 | 80.21 | 81.67 | -1.8% | 80.23 | -0.0% | 7.8% * | same within noise |
| scatter, N=7 | 84.28 | 83.60 | +0.8% | 83.51 | +0.9% | 7.8% * | same within noise |
| scatter, N=8 | 398.31 | 400.20 | -0.5% | 395.62 | +0.7% | 7.8% * | same within noise |
| sendrecv, N=2 | 58.38 | 58.99 | -1.0% | 58.47 | -0.2% | 7.8% * | same within noise |
| sendrecv, N=3 | 60.70 | 60.77 | -0.1% | 60.79 | -0.1% | 7.8% * | same within noise |
| sendrecv, N=4 | 60.62 | 60.62 | +0.0% | 60.98 | -0.6% | 7.8% * | same within noise |
| sendrecv, N=5 | 60.45 | 60.86 | -0.7% | 60.47 | -0.0% | 7.8% * | same within noise |
| sendrecv, N=6 | 60.29 | 60.62 | -0.5% | 60.32 | -0.0% | 7.8% * | same within noise |
| sendrecv, N=7 | 60.46 | 60.54 | -0.1% | 60.44 | +0.0% | 7.8% * | same within noise |
| sendrecv, N=8 | 60.33 | 60.32 | +0.0% | 60.34 | -0.0% | 7.8% * | same within noise |

Config sweep (all_gather, all_reduce):

| test | Rocky 8, 10.2 | Ubuntu, 10.1 | change vs 10.1 | Ubuntu, 7.14 | change vs 7.14 | noise level | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| all_gather, no_mscll, N=2 | 59.57 | 59.29 | +0.5% | 59.51 | +0.1% | 7.8% * | same within noise |
| all_gather, no_mscll, N=3 | 91.35 | 91.22 | +0.1% | 87.67 | +4.2% | 7.8% * | same within noise |
| all_gather, no_mscll, N=4 | 167.45 | 167.68 | -0.1% | 167.38 | +0.0% | 7.8% * | same within noise |
| all_gather, no_mscll, N=5 | 45.91 | 45.89 | +0.0% | 46.05 | -0.3% | 7.8% * | same within noise |
| all_gather, no_mscll, N=6 | 44.49 | 44.42 | +0.2% | 44.55 | -0.1% | 7.8% * | same within noise |
| all_gather, no_mscll, N=7 | 43.73 | 43.70 | +0.1% | 43.98 | -0.6% | 7.8% * | same within noise |
| all_gather, no_mscll, N=8 | 388.59 | 390.37 | -0.5% | 389.67 | -0.3% | 7.8% * | same within noise |
| all_gather, proto_simple, N=2 | 59.58 | 59.28 | +0.5% | 59.40 | +0.3% | 7.8% * | same within noise |
| all_gather, proto_simple, N=3 | 91.33 | 91.04 | +0.3% | 91.28 | +0.1% | 7.8% * | same within noise |
| all_gather, proto_simple, N=4 | 167.08 | 167.81 | -0.4% | 167.45 | -0.2% | 7.8% * | same within noise |
| all_gather, proto_simple, N=5 | 45.89 | 45.93 | -0.1% | 45.93 | -0.1% | 7.8% * | same within noise |
| all_gather, proto_simple, N=6 | 44.21 | 44.45 | -0.5% | 44.51 | -0.7% | 7.8% * | same within noise |
| all_gather, proto_simple, N=7 | 43.74 | 43.61 | +0.3% | 43.65 | +0.2% | 7.8% * | same within noise |
| all_gather, proto_simple, N=8 | 387.92 | 388.73 | -0.2% | 390.11 | -0.6% | 7.8% * | same within noise |
| all_gather, ring, N=2 | 59.86 | 59.19 | +1.1% | 59.66 | +0.3% | 7.8% * | same within noise |
| all_gather, ring, N=3 | 87.97 | 91.18 | -3.5% | 87.52 | +0.5% | 7.8% * | same within noise |
| all_gather, ring, N=4 | 167.28 | 167.36 | -0.0% | 167.28 | +0.0% | 7.8% * | same within noise |
| all_gather, ring, N=5 | 45.83 | 45.92 | -0.2% | 45.98 | -0.3% | 7.8% * | same within noise |
| all_gather, ring, N=6 | 44.23 | 44.55 | -0.7% | 44.44 | -0.5% | 7.8% * | same within noise |
| all_gather, ring, N=7 | 43.74 | 43.70 | +0.1% | 43.70 | +0.1% | 7.8% * | same within noise |
| all_gather, ring, N=8 | 387.31 | 389.05 | -0.4% | 388.80 | -0.4% | 7.8% * | same within noise |
| all_gather, tree, N=2 | 59.86 | 59.68 | +0.3% | 59.52 | +0.6% | 7.8% * | same within noise |
| all_gather, tree, N=3 | 91.29 | 88.20 | +3.5% | 87.14 | +4.8% | 7.8% * | same within noise |
| all_gather, tree, N=4 | 167.14 | 167.74 | -0.4% | 167.53 | -0.2% | 7.8% * | same within noise |
| all_gather, tree, N=5 | 45.76 | 45.91 | -0.3% | 46.00 | -0.5% | 7.8% * | same within noise |
| all_gather, tree, N=6 | 44.31 | 44.40 | -0.2% | 44.47 | -0.4% | 7.8% * | same within noise |
| all_gather, tree, N=7 | 43.69 | 43.65 | +0.1% | 44.01 | -0.7% | 7.8% * | same within noise |
| all_gather, tree, N=8 | 387.66 | 390.29 | -0.7% | 389.34 | -0.4% | 7.8% * | same within noise |
| all_reduce, no_mscll, N=2 | 59.87 | 59.51 | +0.6% | 59.67 | +0.3% | 7.8% * | same within noise |
| all_reduce, no_mscll, N=3 | 91.28 | 92.01 | -0.8% | 93.67 | -2.6% | 7.8% * | same within noise |
| all_reduce, no_mscll, N=4 | 168.84 | 168.98 | -0.1% | 168.95 | -0.1% | 7.8% * | same within noise |
| all_reduce, no_mscll, N=5 | 47.04 | 47.18 | -0.3% | 48.29 | -2.6% | 7.8% * | same within noise |
| all_reduce, no_mscll, N=6 | 46.55 | 46.58 | -0.1% | 47.67 | -2.3% | 7.8% * | same within noise |
| all_reduce, no_mscll, N=7 | 46.72 | 46.60 | +0.3% | 47.86 | -2.4% | 7.8% * | same within noise |
| all_reduce, no_mscll, N=8 | 396.21 | 396.33 | -0.0% | 396.93 | -0.2% | 7.8% * | same within noise |
| all_reduce, proto_simple, N=2 | 59.56 | 59.51 | +0.1% | 59.55 | +0.0% | 7.8% * | same within noise |
| all_reduce, proto_simple, N=3 | 91.15 | 91.65 | -0.5% | 93.61 | -2.6% | 7.8% * | same within noise |
| all_reduce, proto_simple, N=4 | 169.07 | 169.24 | -0.1% | 168.97 | +0.1% | 7.8% * | same within noise |
| all_reduce, proto_simple, N=5 | 46.70 | 47.12 | -0.9% | 48.28 | -3.3% | 7.8% * | same within noise |
| all_reduce, proto_simple, N=6 | 46.46 | 46.63 | -0.4% | 47.75 | -2.7% | 7.8% * | same within noise |
| all_reduce, proto_simple, N=7 | 46.62 | 46.63 | -0.0% | 48.04 | -3.0% | 7.8% * | same within noise |
| all_reduce, proto_simple, N=8 | 395.49 | 396.14 | -0.2% | 397.20 | -0.4% | 7.8% * | same within noise |
| all_reduce, ring, N=2 | 59.51 | 59.48 | +0.1% | 59.58 | -0.1% | 7.8% * | same within noise |
| all_reduce, ring, N=3 | 91.31 | 91.68 | -0.4% | 93.56 | -2.4% | 7.8% * | same within noise |
| all_reduce, ring, N=4 | 169.22 | 169.11 | +0.1% | 168.92 | +0.2% | 7.8% * | same within noise |
| all_reduce, ring, N=5 | 46.86 | 47.23 | -0.8% | 48.19 | -2.8% | 7.8% * | same within noise |
| all_reduce, ring, N=6 | 46.47 | 46.74 | -0.6% | 47.76 | -2.7% | 7.8% * | same within noise |
| all_reduce, ring, N=7 | 46.74 | 46.75 | -0.0% | 47.79 | -2.2% | 7.8% * | same within noise |
| all_reduce, ring, N=8 | 395.64 | 396.50 | -0.2% | 396.27 | -0.2% | 7.8% * | same within noise |
| all_reduce, tree, N=2 | 28.40 | 28.17 | +0.8% | 27.52 | +3.2% | 7.8% * | same within noise |
| all_reduce, tree, N=3 | 25.01 | 25.04 | -0.1% | 25.13 | -0.5% | 7.8% * | same within noise |
| all_reduce, tree, N=4 | 62.12 | 62.89 | -1.2% | 62.52 | -0.6% | 7.8% * | same within noise |
| all_reduce, tree, N=5 | 15.00 | 15.18 | -1.2% | 14.96 | +0.3% | 7.8% * | same within noise |
| all_reduce, tree, N=6 | 15.49 | 15.39 | +0.6% | 15.52 | -0.2% | 7.8% * | same within noise |
| all_reduce, tree, N=7 | 16.00 | 15.99 | +0.1% | 16.14 | -0.9% | 7.8% * | same within noise |
| all_reduce, tree, N=8 | 122.60 | 120.30 | +1.9% | 170.81 | -28.2% | 7.8% * | same vs 10.1; **differs** vs 7.14 |

- **gather, N = 7, vs 10.1 (+7.1%, limit 4.5%):** 87.16 vs 81.35 GB/s; 7.14 gave 87.37. gather at N = 5 has the largest spread in the recheck file (5.8%). The cause is not known.
- **all_reduce `tree`, N = 8, vs 7.14 (-28.2%):** 122.60 vs 170.81 GB/s. 10.1 gave 120.30, so the drop came with ROCm 10.1 and stays in 10.2. The cause is not known.

## 5. RCCL latency, 1 node

8 MPI ranks, µs per call, out-of-place. Default = mean of 3 default runs. Ubuntu 10.1: `logs/node6100/rocm10.1/rccl/lat_1node_20261027_171559`. Ubuntu 7.14: `logs/node6100/rocm7.14/rccl/lat_1node_20261014_222719`.

Default settings:

| test | Rocky 8, 10.2 | Ubuntu, 10.1 | change vs 10.1 | Ubuntu, 7.14 | change vs 7.14 | noise level | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| sendrecv 8 | 7.2 | 7.3 | +1.4% | 6.2 | -17.3% | 3.4% | same vs 10.1; **differs** vs 7.14 |
| sendrecv 64 | 8.1 | 8.4 | +3.6% | 6.3 | -29.8% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| sendrecv 1K | 8.3 | 8.5 | +2.0% | 6.5 | -27.0% | 3.2% | same vs 10.1; **differs** vs 7.14 |
| sendrecv 8K | 10.1 | 10.4 | +2.6% | 8.6 | -17.4% | 3.0% | same vs 10.1; **differs** vs 7.14 |
| sendrecv 64K | 14.4 | 13.9 | -3.1% | 13.4 | -7.2% | 2.7% | **differs** vs 10.1; **differs** vs 7.14 |
| sendrecv 1M | 31.0 | 30.0 | -3.4% | 29.6 | -5.0% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| sendrecv 4M | 95.1 | 91.7 | -3.7% | 91.3 | -4.2% | 2.1% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 8 | 15.7 | 15.9 | +1.3% | 13.9 | -12.9% | 7.8% | same vs 10.1; **differs** vs 7.14 |
| all_reduce 64 | 6.3 | 5.0 | -26.8% | 4.9 | -27.7% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 1K | 6.3 | 5.1 | -25.0% | 5.0 | -27.5% | 5.2% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 8K | 6.5 | 6.1 | -6.6% | 6.1 | -6.0% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 64K | 6.6 | 6.4 | -3.6% | 6.5 | -2.1% | 6.6% | same within noise |
| all_reduce 1M | 21.4 | 13.8 | -55.7% | 17.4 | -23.2% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 4M | 38.7 | 27.6 | -39.9% | 35.2 | -10.0% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| all_gather 1K | 5.9 | 5.1 | -16.4% | 7.7 | +23.7% | 5.3% | **differs** vs 10.1; **differs** vs 7.14 |
| all_gather 8K | 5.8 | 5.0 | -15.9% | 7.9 | +25.8% | 7.0% | **differs** vs 10.1; **differs** vs 7.14 |
| all_gather 64K | 6.8 | 6.4 | -6.3% | 8.9 | +23.7% | 3.6% | **differs** vs 10.1; **differs** vs 7.14 |
| all_gather 1M | 7.9 | 7.8 | -0.9% | 11.8 | +33.1% | 2.0% | same vs 10.1; **differs** vs 7.14 |
| all_gather 4M | 16.5 | 16.0 | -3.1% | 27.4 | +39.7% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| reduce_scatter 1K | 10.8 | 6.3 | -70.9% | 6.1 | -77.5% | 3.0% | **differs** vs 10.1; **differs** vs 7.14 |
| reduce_scatter 8K | 10.8 | 6.3 | -72.0% | 6.0 | -79.6% | 3.9% | **differs** vs 10.1; **differs** vs 7.14 |
| reduce_scatter 64K | 11.9 | 7.0 | -69.2% | 7.1 | -68.4% | 2.9% | **differs** vs 10.1; **differs** vs 7.14 |
| reduce_scatter 1M | 12.8 | 8.8 | -45.5% | 8.7 | -47.1% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| reduce_scatter 4M | 19.8 | 15.8 | -25.6% | 15.9 | -24.3% | 2.5% | **differs** vs 10.1; **differs** vs 7.14 |
| broadcast 8 | 6.6 | 6.1 | -7.7% | 6.1 | -8.2% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| broadcast 64 | 7.9 | 7.7 | -1.7% | 5.9 | -34.1% | 2.0% | same vs 10.1; **differs** vs 7.14 |
| broadcast 1K | 7.8 | 7.7 | -1.3% | 5.9 | -32.8% | 2.0% | same vs 10.1; **differs** vs 7.14 |
| broadcast 8K | 8.9 | 9.2 | +2.9% | 7.8 | -14.1% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| broadcast 64K | 15.7 | 15.6 | -1.1% | 15.2 | -3.7% | 2.0% | same vs 10.1; **differs** vs 7.14 |
| broadcast 1M | 39.2 | 42.6 | +7.9% | 41.7 | +5.9% | 2.3% | **differs** vs 10.1; **differs** vs 7.14 |
| broadcast 4M | 66.3 | 73.6 | +9.9% | 72.6 | +8.7% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| alltoall 1K | 5.7 | 4.8 | -18.6% | 7.6 | +24.6% | 3.8% | **differs** vs 10.1; **differs** vs 7.14 |
| alltoall 8K | 7.2 | 6.7 | -7.5% | 9.8 | +26.5% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| alltoall 64K | 12.3 | 7.6 | -60.7% | 10.4 | -17.9% | 2.9% | **differs** vs 10.1; **differs** vs 7.14 |
| alltoall 1M | 13.5 | 9.2 | -46.4% | 14.0 | +4.0% | 2.8% | **differs** vs 10.1; **differs** vs 7.14 |
| alltoall 4M | 21.5 | 17.3 | -24.0% | 30.4 | +29.2% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |

Forced settings (one run each):

| test | Rocky 8, 10.2 | Ubuntu, 10.1 | change vs 10.1 | Ubuntu, 7.14 | change vs 7.14 | noise level | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| sendrecv 8, LL | 7.4 | 7.3 | -1.4% | 6.3 | -17.5% | 2.0% | same vs 10.1; **differs** vs 7.14 |
| sendrecv 64, LL | 8.0 | 8.6 | +7.0% | 6.5 | -23.1% | 4.5% | **differs** vs 10.1; **differs** vs 7.14 |
| sendrecv 1K, LL | 8.5 | 8.6 | +1.2% | 6.8 | -25.0% | 3.2% | same vs 10.1; **differs** vs 7.14 |
| sendrecv 8K, LL | 10.1 | 10.4 | +2.9% | 8.6 | -17.4% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| sendrecv 64K, LL | 14.5 | 14.0 | -3.6% | 13.5 | -7.4% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| sendrecv 1M, LL | 31.0 | 30.1 | -3.0% | 29.6 | -4.7% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| sendrecv 4M, LL | 94.8 | 91.8 | -3.3% | 91.4 | -3.7% | 2.1% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 8, LL | 16.3 | 15.9 | -2.5% | 13.5 | -20.7% | 4.6% | same vs 10.1; **differs** vs 7.14 |
| all_reduce 64, LL | 6.6 | 5.0 | -32.0% | 5.0 | -32.0% | 3.6% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 1K, LL | 6.6 | 5.0 | -32.0% | 5.1 | -29.4% | 6.7% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 8K, LL | 6.4 | 5.9 | -8.5% | 6.2 | -3.2% | 6.6% | **differs** vs 10.1; same vs 7.14 |
| all_reduce 64K, LL | 6.6 | 6.3 | -4.8% | 6.5 | -1.5% | 5.1% | same within noise |
| all_reduce 1M, LL | 21.9 | 13.8 | -58.7% | 17.5 | -25.1% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 4M, LL | 38.8 | 27.6 | -40.6% | 35.3 | -9.9% | 2.3% | **differs** vs 10.1; **differs** vs 7.14 |
| all_gather 1K, LL | 6.1 | 5.2 | -17.3% | 7.9 | +22.8% | 7.0% | **differs** vs 10.1; **differs** vs 7.14 |
| all_gather 8K, LL | 5.8 | 5.2 | -11.5% | 8.0 | +27.5% | 3.7% | **differs** vs 10.1; **differs** vs 7.14 |
| all_gather 64K, LL | 7.0 | 6.4 | -9.4% | 8.9 | +21.3% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| all_gather 1M, LL | 7.8 | 7.8 | +0.0% | 11.8 | +33.9% | 2.0% | same vs 10.1; **differs** vs 7.14 |
| all_gather 4M, LL | 16.9 | 16.0 | -5.6% | 27.4 | +38.3% | 2.6% | **differs** vs 10.1; **differs** vs 7.14 |
| reduce_scatter 1K, LL | 10.6 | 6.2 | -71.0% | 6.0 | -76.7% | 3.0% | **differs** vs 10.1; **differs** vs 7.14 |
| reduce_scatter 8K, LL | 10.6 | 6.3 | -68.3% | 6.0 | -76.7% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| reduce_scatter 64K, LL | 11.8 | 7.0 | -68.6% | 7.0 | -68.6% | 2.9% | **differs** vs 10.1; **differs** vs 7.14 |
| reduce_scatter 1M, LL | 12.8 | 8.8 | -45.5% | 8.8 | -45.5% | 2.8% | **differs** vs 10.1; **differs** vs 7.14 |
| reduce_scatter 4M, LL | 19.7 | 15.7 | -25.5% | 16.1 | -22.4% | 3.0% | **differs** vs 10.1; **differs** vs 7.14 |
| broadcast 8, LL | 6.8 | 7.6 | +10.5% | 5.6 | -21.4% | 3.6% | **differs** vs 10.1; **differs** vs 7.14 |
| broadcast 64, LL | 8.0 | 7.8 | -2.6% | 5.8 | -37.9% | 3.3% | same vs 10.1; **differs** vs 7.14 |
| broadcast 1K, LL | 7.9 | 7.8 | -1.3% | 5.9 | -33.9% | 4.7% | same vs 10.1; **differs** vs 7.14 |
| broadcast 8K, LL | 9.1 | 9.1 | +0.0% | 7.7 | -18.2% | 2.0% | same vs 10.1; **differs** vs 7.14 |
| broadcast 64K, LL | 15.8 | 15.6 | -1.3% | 15.2 | -3.9% | 2.6% | same vs 10.1; **differs** vs 7.14 |
| broadcast 1M, LL | 20.6 | 20.1 | -2.5% | 19.6 | -5.1% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| broadcast 4M, LL | 37.0 | 35.8 | -3.4% | 35.9 | -3.1% | 2.6% | **differs** vs 10.1; **differs** vs 7.14 |
| alltoall 1K, LL | 5.8 | 4.9 | -18.4% | 7.5 | +22.7% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| alltoall 8K, LL | 7.4 | 6.8 | -8.8% | 9.8 | +24.5% | 4.9% | **differs** vs 10.1; **differs** vs 7.14 |
| alltoall 64K, LL | 12.2 | 7.6 | -60.5% | 10.5 | -16.2% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| alltoall 1M, LL | 13.4 | 9.2 | -45.7% | 13.9 | +3.6% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| alltoall 4M, LL | 21.8 | 17.4 | -25.3% | 30.2 | +27.8% | 2.5% | **differs** vs 10.1; **differs** vs 7.14 |
| sendrecv 8, Ring/LL | 18.2 | 6.9 | -163.8% | 6.3 | -188.9% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| sendrecv 64, Ring/LL | 7.3 | 8.4 | +13.1% | 6.4 | -14.1% | 3.3% | **differs** vs 10.1; **differs** vs 7.14 |
| sendrecv 1K, Ring/LL | 7.6 | 8.5 | +10.6% | 6.7 | -13.4% | 4.5% | **differs** vs 10.1; **differs** vs 7.14 |
| sendrecv 8K, Ring/LL | 20.9 | 10.5 | -99.0% | 8.7 | -140.2% | 3.0% | **differs** vs 10.1; **differs** vs 7.14 |
| sendrecv 64K, Ring/LL | 24.9 | 13.9 | -79.1% | 13.6 | -83.1% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| sendrecv 1M, Ring/LL | 63.3 | 30.1 | -110.3% | 29.6 | -113.9% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| sendrecv 4M, Ring/LL | 192.0 | 91.9 | -108.9% | 91.4 | -110.1% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 8, Ring/LL | 14.3 | 13.8 | -3.6% | 12.9 | -10.9% | 2.7% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 64, Ring/LL | 16.5 | 4.8 | -243.8% | 5.0 | -230.0% | 3.8% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 1K, Ring/LL | 22.2 | 5.0 | -344.0% | 5.0 | -344.0% | 2.5% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 8K, Ring/LL | 22.7 | 5.8 | -291.4% | 6.2 | -266.1% | 2.5% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 64K, Ring/LL | 24.3 | 6.3 | -285.7% | 6.6 | -268.2% | 3.3% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 1M, Ring/LL | 37.0 | 13.7 | -170.1% | 17.5 | -111.4% | 2.3% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 4M, Ring/LL | 55.4 | 27.6 | -100.7% | 35.3 | -56.9% | 3.5% | **differs** vs 10.1; **differs** vs 7.14 |
| all_gather 1K, Ring/LL | 9.0 | 5.0 | -80.0% | 7.8 | -15.4% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| all_gather 8K, Ring/LL | 9.2 | 5.0 | -84.0% | 7.9 | -16.5% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| all_gather 64K, Ring/LL | 10.8 | 6.2 | -74.2% | 9.2 | -17.4% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| all_gather 1M, Ring/LL | 16.4 | 7.9 | -107.6% | 11.7 | -40.2% | 2.6% | **differs** vs 10.1; **differs** vs 7.14 |
| all_gather 4M, Ring/LL | 22.7 | 16.0 | -41.9% | 27.1 | +16.2% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| reduce_scatter 1K, Ring/LL | 14.6 | 5.9 | -147.5% | 6.0 | -143.3% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| reduce_scatter 8K, Ring/LL | 15.2 | 6.0 | -153.3% | 6.2 | -145.2% | 2.7% | **differs** vs 10.1; **differs** vs 7.14 |
| reduce_scatter 64K, Ring/LL | 15.9 | 6.9 | -130.4% | 7.1 | -123.9% | 2.7% | **differs** vs 10.1; **differs** vs 7.14 |
| reduce_scatter 1M, Ring/LL | 16.6 | 8.7 | -90.8% | 8.7 | -90.8% | 2.6% | **differs** vs 10.1; **differs** vs 7.14 |
| reduce_scatter 4M, Ring/LL | 32.2 | 15.6 | -106.4% | 15.8 | -103.8% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| broadcast 8, Ring/LL | 6.6 | 6.2 | -6.5% | 5.9 | -11.9% | 3.6% | **differs** vs 10.1; **differs** vs 7.14 |
| broadcast 64, Ring/LL | 7.9 | 7.8 | -1.3% | 5.6 | -41.1% | 5.8% | same vs 10.1; **differs** vs 7.14 |
| broadcast 1K, Ring/LL | 7.9 | 7.8 | -1.3% | 5.7 | -38.6% | 2.0% | same vs 10.1; **differs** vs 7.14 |
| broadcast 8K, Ring/LL | 9.3 | 9.3 | +0.0% | 7.6 | -22.4% | 4.2% | same vs 10.1; **differs** vs 7.14 |
| broadcast 64K, Ring/LL | 15.9 | 15.4 | -3.2% | 15.0 | -6.0% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| broadcast 1M, Ring/LL | 20.5 | 20.1 | -2.0% | 19.8 | -3.5% | 3.0% | same vs 10.1; **differs** vs 7.14 |
| broadcast 4M, Ring/LL | 36.6 | 35.9 | -1.9% | 36.0 | -1.7% | 2.8% | same within noise |
| alltoall 1K, Ring/LL | 5.7 | 4.8 | -18.8% | 7.5 | +24.0% | 7.2% | **differs** vs 10.1; **differs** vs 7.14 |
| alltoall 8K, Ring/LL | 7.3 | 6.7 | -9.0% | 9.5 | +23.2% | 3.5% | **differs** vs 10.1; **differs** vs 7.14 |
| alltoall 64K, Ring/LL | 12.4 | 7.7 | -61.0% | 10.3 | -20.4% | 2.9% | **differs** vs 10.1; **differs** vs 7.14 |
| alltoall 1M, Ring/LL | 13.7 | 9.2 | -48.9% | 13.9 | +1.4% | 2.8% | **differs** vs 10.1; same vs 7.14 |
| alltoall 4M, Ring/LL | 21.6 | 17.3 | -24.9% | 30.2 | +28.5% | 2.5% | **differs** vs 10.1; **differs** vs 7.14 |
| sendrecv 8, Tree/LL | 7.5 | 7.2 | -4.2% | 6.2 | -21.0% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| sendrecv 64, Tree/LL | 8.4 | 8.3 | -1.2% | 6.4 | -31.2% | 2.0% | same vs 10.1; **differs** vs 7.14 |
| sendrecv 1K, Tree/LL | 8.0 | 8.4 | +4.8% | 6.5 | -23.1% | 3.2% | **differs** vs 10.1; **differs** vs 7.14 |
| sendrecv 8K, Tree/LL | 10.2 | 10.4 | +1.9% | 8.7 | -17.2% | 2.0% | same vs 10.1; **differs** vs 7.14 |
| sendrecv 64K, Tree/LL | 14.3 | 13.9 | -2.9% | 13.5 | -5.9% | 2.7% | **differs** vs 10.1; **differs** vs 7.14 |
| sendrecv 1M, Tree/LL | 31.3 | 30.0 | -4.3% | 29.6 | -5.7% | 2.3% | **differs** vs 10.1; **differs** vs 7.14 |
| sendrecv 4M, Tree/LL | 95.5 | 91.7 | -4.1% | 91.4 | -4.5% | 2.2% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 8, Tree/LL | 16.2 | 15.9 | -1.9% | 14.1 | -14.9% | 5.2% | same vs 10.1; **differs** vs 7.14 |
| all_reduce 64, Tree/LL | 16.3 | 4.9 | -232.7% | 5.0 | -226.0% | 6.5% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 1K, Tree/LL | 17.7 | 4.9 | -261.2% | 4.9 | -261.2% | 5.6% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 8K, Tree/LL | 24.9 | 6.0 | -315.0% | 6.1 | -308.2% | 4.9% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 64K, Tree/LL | 21.0 | 6.4 | -228.1% | 6.6 | -218.2% | 3.0% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 1M, Tree/LL | 37.5 | 13.8 | -171.7% | 17.4 | -115.5% | 2.3% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 4M, Tree/LL | 83.5 | 27.6 | -202.5% | 35.2 | -137.2% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| all_gather 1K, Tree/LL | 9.2 | 5.0 | -84.0% | 7.7 | -19.5% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| all_gather 8K, Tree/LL | 9.0 | 5.0 | -80.0% | 7.8 | -15.4% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| all_gather 64K, Tree/LL | 11.1 | 6.3 | -76.2% | 9.1 | -22.0% | 3.0% | **differs** vs 10.1; **differs** vs 7.14 |
| all_gather 1M, Tree/LL | 16.0 | 7.8 | -105.1% | 11.7 | -36.8% | 2.6% | **differs** vs 10.1; **differs** vs 7.14 |
| all_gather 4M, Tree/LL | 22.6 | 16.1 | -40.4% | 27.3 | +17.2% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| reduce_scatter 1K, Tree/LL | 25.5 | 6.0 | -325.0% | 6.0 | -325.0% | 2.9% | **differs** vs 10.1; **differs** vs 7.14 |
| reduce_scatter 8K, Tree/LL | 25.1 | 6.2 | -304.8% | 6.1 | -311.5% | 3.3% | **differs** vs 10.1; **differs** vs 7.14 |
| reduce_scatter 64K, Tree/LL | 25.6 | 7.0 | -265.7% | 7.1 | -260.6% | 2.8% | **differs** vs 10.1; **differs** vs 7.14 |
| reduce_scatter 1M, Tree/LL | 27.8 | 8.6 | -223.3% | 8.7 | -219.5% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| reduce_scatter 4M, Tree/LL | 38.9 | 15.7 | -147.8% | 15.9 | -144.7% | 2.3% | **differs** vs 10.1; **differs** vs 7.14 |
| broadcast 8, Tree/LL | 9.7 | 9.3 | -4.3% | 8.5 | -14.1% | 3.1% | **differs** vs 10.1; **differs** vs 7.14 |
| broadcast 64, Tree/LL | 9.5 | 9.7 | +2.1% | 8.3 | -14.5% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| broadcast 1K, Tree/LL | 9.4 | 9.8 | +4.1% | 8.3 | -13.3% | 3.1% | **differs** vs 10.1; **differs** vs 7.14 |
| broadcast 8K, Tree/LL | 10.2 | 10.4 | +1.9% | 9.0 | -13.3% | 3.0% | same vs 10.1; **differs** vs 7.14 |
| broadcast 64K, Tree/LL | 27.0 | 26.3 | -2.7% | 25.5 | -5.9% | 2.4% | **differs** vs 10.1; **differs** vs 7.14 |
| broadcast 1M, Tree/LL | 39.6 | 42.5 | +6.8% | 41.6 | +4.8% | 2.3% | **differs** vs 10.1; **differs** vs 7.14 |
| broadcast 4M, Tree/LL | 67.3 | 73.5 | +8.4% | 72.5 | +7.2% | 2.2% | **differs** vs 10.1; **differs** vs 7.14 |
| alltoall 1K, Tree/LL | 6.0 | 4.7 | -27.7% | 7.6 | +21.1% | 3.8% | **differs** vs 10.1; **differs** vs 7.14 |
| alltoall 8K, Tree/LL | 7.0 | 6.7 | -4.5% | 10.0 | +30.0% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| alltoall 64K, Tree/LL | 12.1 | 7.5 | -61.3% | 10.5 | -15.2% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| alltoall 1M, Tree/LL | 13.2 | 9.3 | -41.9% | 14.0 | +5.7% | 2.8% | **differs** vs 10.1; **differs** vs 7.14 |
| alltoall 4M, Tree/LL | 21.4 | 17.4 | -23.0% | 30.5 | +29.8% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |

What the versions and logs show:

- **alltoall (vs 10.1 slower at all sizes, up to -60.7%; vs 7.14 faster at 1K, 8K, 1M, 4M, slower at 64K):** RCCL 2.32.3 logs "AlltoAll impl selected: algo DDA-IPC" for 169 of rank 0's calls on Rocky 8 (section 6). RCCL 2.30.7 (10.1) logs no implementation line for alltoall ([`../rocm-10.2/rocm10.2-vs-rocm10.1-interconnect.md`](../rocm-10.2/rocm10.2-vs-rocm10.1-interconnect.md)). That the DDA-IPC path causes the changes is a deduction.
- **all_gather (vs 7.14 faster by 23.7-39.7%; vs 10.1 slower at 1K-64K and 4M):** 10.1 and 10.2 both run all_gather on DDA-IPC (169 calls). RCCL 2.30.4 (7.14) prints no DDA-IPC line. Deduction: DDA-IPC gives the gain vs 7.14. Why 10.2 is slower than 10.1 is not known.
- **all_reduce (slower than both, up to -55.7%) and reduce_scatter (slower than both, -24.3% to -79.6%):** 10.1 and 10.2 both log DDA-IPC for these collectives; 10.2 prints new selection lines (`rcclSelectAllReduce`). The cause of the slowdown is not known.
- **sendrecv and broadcast up to 64K, vs 7.14 (slower by up to 34.1%):** no DDA-IPC is involved, and the logged broadcast algorithm (RING/LL, RING/SIMPLE) is the same. On node6101 the Ubuntu analysis points to a higher fixed cost per call in RCCL 2.32.3 or HIP 7.17 (deduction, not measured) ([`../rocm-10.2/node6101/rccl_why_1node_short.md`](../rocm-10.2/node6101/rccl_why_1node_short.md)).
- **broadcast 1M and 4M (faster than both, +5.9% to +9.9%):** the Ubuntu comparison of ROCm 10.2 vs 10.1 shows the same gain (broadcast 4M +10.5%, confirmed by the node6101 recheck runs). The cause is not known.
- **Forced settings:** vs 10.1 90 of 108 rows differ, vs 7.14 104 of 108. On ROCm 10.2, `NCCL_ALGO=Ring|Tree NCCL_PROTO=LL` turn DDA-IPC off for all_reduce, all_gather and reduce_scatter, which then take up to several times the default time (measured on node6101, [`../rocm-10.2/rocm10.2-vs-rocm10.1-interconnect.md`](../rocm-10.2/rocm10.2-vs-rocm10.1-interconnect.md)). Ring/LL sendrecv on Rocky 8 is about 2 times slower than on Ubuntu with ROCm 10.2 ([`rocky8-vs-ubuntu.md`](rocky8-vs-ubuntu.md#5-rccl-latency-1-node)); the cause is not known.
- **OS share:** on ROCm 10.2, Rocky 8 is 2.6-6.4% slower than Ubuntu at 18 of 36 default points ([`rocky8-vs-ubuntu.md`](rocky8-vs-ubuntu.md#5-rccl-latency-1-node)). Deduction: changes above about 10% in this section come mainly from the ROCm version.

## 6. 1-node "why" runs

Timing in µs per call, one run each. Rocky 8, 10.2: `logs/node6100/rocky8-rocm10.2/rccl/why_1node_20261202_185926`. Ubuntu, 10.1: `rccl_2node_why1n_default_20261029_143851`, `rccl_2node_why1n_nodda_20261029_144011` in `logs/node6100/rocm10.1/rccl/`. Ubuntu, 7.14: `logs/node6100/rocm7.14/rccl/rccl_2node_why1n_default_20261029_143719` (default only).

### 6.1 Debug runs (rank 0)

| test | Rocky 8, 10.2 | Ubuntu, 10.1 | Ubuntu, 7.14 |
|---|---|---|---|
| all_reduce on DDA-IPC | 205 calls | 205 calls | no DDA-IPC line |
| all_gather on DDA-IPC | 169 calls | 169 calls | no DDA-IPC line |
| alltoall on DDA-IPC | 169 calls | no implementation line | no DDA-IPC line |

Sources: Rocky 8 `digest.txt`; 10.1 from [`../rocm-10.2/rocm10.2-vs-rocm10.1-interconnect.md`](../rocm-10.2/rocm10.2-vs-rocm10.1-interconnect.md); 7.14 from [`../rocm-10.2/node6101/rccl_why_1node_short.md`](../rocm-10.2/node6101/rccl_why_1node_short.md) (node6101, RCCL 2.30.4). The 7.14 debug log on node6100 was not checked for this file.

### 6.2 Timing, default

| test | Rocky 8, 10.2 | Ubuntu, 10.1 | change vs 10.1 | Ubuntu, 7.14 | change vs 7.14 | noise level | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| sendrecv 8, default | 7.36 | 6.95 | -5.9% | 7.74 | +4.9% | 3.4% | **differs** vs 10.1; **differs** vs 7.14 |
| sendrecv 64, default | 8.16 | 8.42 | +3.1% | 6.31 | -29.3% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| sendrecv 1K, default | 8.13 | 8.44 | +3.7% | 6.49 | -25.3% | 3.2% | **differs** vs 10.1; **differs** vs 7.14 |
| sendrecv 8K, default | 10.12 | 10.39 | +2.6% | 8.64 | -17.1% | 3.0% | same vs 10.1; **differs** vs 7.14 |
| sendrecv 64K, default | 14.12 | 13.94 | -1.3% | 13.40 | -5.4% | 2.7% | same vs 10.1; **differs** vs 7.14 |
| sendrecv 1M, default | 31.30 | 30.06 | -4.1% | 29.60 | -5.7% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| sendrecv 4M, default | 95.72 | 91.76 | -4.3% | 91.58 | -4.5% | 2.1% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 8, default | 15.86 | 15.25 | -4.0% | 14.61 | -8.6% | 7.8% | same vs 10.1; **differs** vs 7.14 |
| all_reduce 64, default | 6.00 | 4.88 | -23.0% | 4.85 | -23.7% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 1K, default | 6.56 | 4.98 | -31.7% | 4.87 | -34.7% | 5.2% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 8K, default | 6.31 | 6.04 | -4.5% | 5.88 | -7.3% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 64K, default | 6.67 | 6.34 | -5.2% | 6.43 | -3.7% | 6.6% | same within noise |
| all_reduce 1M, default | 21.25 | 13.74 | -54.7% | 17.44 | -21.8% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| all_reduce 4M, default | 38.73 | 27.60 | -40.3% | 35.19 | -10.1% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| all_gather 1K, default | 5.84 | 5.01 | -16.6% | 7.77 | +24.8% | 5.3% | **differs** vs 10.1; **differs** vs 7.14 |
| all_gather 8K, default | 5.69 | 4.96 | -14.7% | 7.90 | +28.0% | 7.0% | **differs** vs 10.1; **differs** vs 7.14 |
| all_gather 64K, default | 6.64 | 6.29 | -5.6% | 8.99 | +26.1% | 3.6% | **differs** vs 10.1; **differs** vs 7.14 |
| all_gather 1M, default | 8.08 | 7.89 | -2.4% | 11.73 | +31.1% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| all_gather 4M, default | 16.31 | 15.93 | -2.4% | 27.38 | +40.4% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| reduce_scatter 1K, default | 10.80 | 6.29 | -71.7% | 6.07 | -77.9% | 3.0% | **differs** vs 10.1; **differs** vs 7.14 |
| reduce_scatter 8K, default | 10.83 | 6.33 | -71.1% | 6.06 | -78.7% | 3.9% | **differs** vs 10.1; **differs** vs 7.14 |
| reduce_scatter 64K, default | 11.91 | 7.10 | -67.7% | 7.10 | -67.7% | 2.9% | **differs** vs 10.1; **differs** vs 7.14 |
| reduce_scatter 1M, default | 12.92 | 8.88 | -45.5% | 8.80 | -46.8% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| reduce_scatter 4M, default | 20.16 | 15.71 | -28.3% | 15.84 | -27.3% | 2.5% | **differs** vs 10.1; **differs** vs 7.14 |
| broadcast 8, default | 6.46 | 6.13 | -5.4% | 6.98 | +7.4% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| broadcast 64, default | 7.84 | 7.80 | -0.5% | 5.75 | -36.3% | 2.0% | same vs 10.1; **differs** vs 7.14 |
| broadcast 1K, default | 8.03 | 7.71 | -4.2% | 5.80 | -38.4% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| broadcast 8K, default | 9.16 | 9.12 | -0.4% | 7.65 | -19.7% | 2.0% | same vs 10.1; **differs** vs 7.14 |
| broadcast 64K, default | 15.74 | 15.60 | -0.9% | 15.03 | -4.7% | 2.0% | same vs 10.1; **differs** vs 7.14 |
| broadcast 1M, default | 38.96 | 42.44 | +8.2% | 41.70 | +6.6% | 2.3% | **differs** vs 10.1; **differs** vs 7.14 |
| broadcast 4M, default | 65.89 | 73.29 | +10.1% | 72.57 | +9.2% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| alltoall 1K, default | 5.60 | 4.88 | -14.8% | 7.49 | +25.2% | 3.8% | **differs** vs 10.1; **differs** vs 7.14 |
| alltoall 8K, default | 7.45 | 6.86 | -8.6% | 9.74 | +23.5% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |
| alltoall 64K, default | 12.27 | 7.56 | -62.3% | 10.41 | -17.9% | 2.9% | **differs** vs 10.1; **differs** vs 7.14 |
| alltoall 1M, default | 13.64 | 9.22 | -47.9% | 13.97 | +2.4% | 2.8% | **differs** vs 10.1; same vs 7.14 |
| alltoall 4M, default | 21.43 | 17.32 | -23.7% | 31.34 | +31.6% | 2.0% | **differs** vs 10.1; **differs** vs 7.14 |

### 6.3 Timing, `RCCL_DDA_ENABLE=0`

| test | Rocky 8, 10.2 | Ubuntu, 10.1 | change vs 10.1 | Ubuntu, 7.14 | change vs 7.14 | noise level | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| sendrecv 8, RCCL_DDA_ENABLE=0 | 7.70 | 7.31 | -5.3% | not run | – | 7.8% * | same within noise |
| sendrecv 64, RCCL_DDA_ENABLE=0 | 8.38 | 8.47 | +1.1% | not run | – | 7.8% * | same within noise |
| sendrecv 1K, RCCL_DDA_ENABLE=0 | 8.04 | 8.53 | +5.7% | not run | – | 7.8% * | same within noise |
| sendrecv 8K, RCCL_DDA_ENABLE=0 | 10.41 | 10.40 | -0.1% | not run | – | 7.8% * | same within noise |
| sendrecv 64K, RCCL_DDA_ENABLE=0 | 14.44 | 13.94 | -3.6% | not run | – | 7.8% * | same within noise |
| sendrecv 1M, RCCL_DDA_ENABLE=0 | 31.05 | 30.02 | -3.4% | not run | – | 7.8% * | same within noise |
| sendrecv 4M, RCCL_DDA_ENABLE=0 | 95.12 | 91.83 | -3.6% | not run | – | 7.8% * | same within noise |
| all_reduce 8, RCCL_DDA_ENABLE=0 | 15.54 | 16.55 | +6.1% | not run | – | 7.8% * | same within noise |
| all_reduce 64, RCCL_DDA_ENABLE=0 | 15.28 | 16.56 | +7.7% | not run | – | 7.8% * | same within noise |
| all_reduce 1K, RCCL_DDA_ENABLE=0 | 16.95 | 18.12 | +6.5% | not run | – | 7.8% * | same within noise |
| all_reduce 8K, RCCL_DDA_ENABLE=0 | 25.23 | 24.22 | -4.2% | not run | – | 7.8% * | same within noise |
| all_reduce 64K, RCCL_DDA_ENABLE=0 | 26.84 | 23.39 | -14.7% | not run | – | 7.8% * | **differs** vs 10.1 |
| all_reduce 1M, RCCL_DDA_ENABLE=0 | 37.11 | 35.13 | -5.6% | not run | – | 7.8% * | same within noise |
| all_reduce 4M, RCCL_DDA_ENABLE=0 | 66.85 | 75.64 | +11.6% | not run | – | 7.8% * | **differs** vs 10.1 |
| all_gather 1K, RCCL_DDA_ENABLE=0 | 8.92 | 13.42 | +33.5% | not run | – | 7.8% * | **differs** vs 10.1 |
| all_gather 8K, RCCL_DDA_ENABLE=0 | 8.93 | 13.76 | +35.1% | not run | – | 7.8% * | **differs** vs 10.1 |
| all_gather 64K, RCCL_DDA_ENABLE=0 | 10.85 | 14.73 | +26.3% | not run | – | 7.8% * | **differs** vs 10.1 |
| all_gather 1M, RCCL_DDA_ENABLE=0 | 15.82 | 30.48 | +48.1% | not run | – | 7.8% * | **differs** vs 10.1 |
| all_gather 4M, RCCL_DDA_ENABLE=0 | 22.27 | 38.61 | +42.3% | not run | – | 7.8% * | **differs** vs 10.1 |
| reduce_scatter 1K, RCCL_DDA_ENABLE=0 | 14.79 | 14.00 | -5.6% | not run | – | 7.8% * | same within noise |
| reduce_scatter 8K, RCCL_DDA_ENABLE=0 | 14.77 | 14.20 | -4.0% | not run | – | 7.8% * | same within noise |
| reduce_scatter 64K, RCCL_DDA_ENABLE=0 | 15.88 | 14.75 | -7.7% | not run | – | 7.8% * | same within noise |
| reduce_scatter 1M, RCCL_DDA_ENABLE=0 | 17.02 | 16.11 | -5.6% | not run | – | 7.8% * | same within noise |
| reduce_scatter 4M, RCCL_DDA_ENABLE=0 | 32.36 | 30.96 | -4.5% | not run | – | 7.8% * | same within noise |
| broadcast 8, RCCL_DDA_ENABLE=0 | 6.42 | 7.76 | +17.3% | not run | – | 7.8% * | **differs** vs 10.1 |
| broadcast 64, RCCL_DDA_ENABLE=0 | 8.00 | 8.16 | +2.0% | not run | – | 7.8% * | same within noise |
| broadcast 1K, RCCL_DDA_ENABLE=0 | 7.59 | 7.95 | +4.5% | not run | – | 7.8% * | same within noise |
| broadcast 8K, RCCL_DDA_ENABLE=0 | 9.37 | 9.30 | -0.8% | not run | – | 7.8% * | same within noise |
| broadcast 64K, RCCL_DDA_ENABLE=0 | 16.01 | 15.57 | -2.8% | not run | – | 7.8% * | same within noise |
| broadcast 1M, RCCL_DDA_ENABLE=0 | 39.03 | 42.64 | +8.5% | not run | – | 7.8% * | **differs** vs 10.1 |
| broadcast 4M, RCCL_DDA_ENABLE=0 | 66.45 | 73.48 | +9.6% | not run | – | 7.8% * | **differs** vs 10.1 |
| alltoall 1K, RCCL_DDA_ENABLE=0 | 9.35 | 9.20 | -1.6% | not run | – | 7.8% * | same within noise |
| alltoall 8K, RCCL_DDA_ENABLE=0 | 9.27 | 9.21 | -0.7% | not run | – | 7.8% * | same within noise |
| alltoall 64K, RCCL_DDA_ENABLE=0 | 11.03 | 11.16 | +1.2% | not run | – | 7.8% * | same within noise |
| alltoall 1M, RCCL_DDA_ENABLE=0 | 16.08 | 15.65 | -2.7% | not run | – | 7.8% * | same within noise |
| alltoall 4M, RCCL_DDA_ENABLE=0 | 22.84 | 22.55 | -1.3% | not run | – | 7.8% * | same within noise |

- 7.14 with `RCCL_DDA_ENABLE=0`: not run. 7.14 has no DDA path; the 2026-10-29 why run timed 7.14 with default settings only.
- Default timing shows the same pattern as section 5 (29 of 36 differ vs 10.1, 34 of 36 vs 7.14).
- With DDA off, 26 of 36 points are the same as 10.1 with DDA off. all_gather is 26.3-48.1% faster than 10.1 with DDA off. broadcast 8 B, 1M and 4M are faster (+8.5% to +17.3%). all_reduce 64K is slower (-14.7%), all_reduce 4M faster (+11.6%). The cause of these changes is not known. DDA off does not bring 10.2 to the 10.1 default time for all_reduce or reduce_scatter (for example reduce_scatter 1K: 14.79 vs 6.29 µs).

## 7. rocHPL FP64

1 node, NB = 512, 75% of GPU memory, same N and P x Q in all three runs. Ubuntu 10.1: `rochpl_20261027_172455`. Ubuntu 7.14: `rochpl_20261020_204342`. All runs pass the residual check.

| test | Rocky 8, 10.2 | Ubuntu, 10.1 | change vs 10.1 | Ubuntu, 7.14 | change vs 7.14 | noise level | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| 1 GPU | 62.2 | 60.1 | +3.5% | 60.1 | +3.5% | 2.1% * | **differs** vs 10.1; **differs** vs 7.14 |
| 2 GPUs | 128.5 | 124.4 | +3.3% | 124.1 | +3.5% | 2.1% * | **differs** vs 10.1; **differs** vs 7.14 |
| 3 GPUs | 195.2 | 188.6 | +3.5% | 188.6 | +3.5% | 2.1% * | **differs** vs 10.1; **differs** vs 7.14 |
| 4 GPUs | 253.5 | 251.7 | +0.7% | 251.2 | +0.9% | 2.1% | same within noise |
| 5 GPUs | 328.3 | 318.6 | +3.0% | 318.6 | +3.0% | 2.1% * | **differs** vs 10.1; **differs** vs 7.14 |
| 6 GPUs | 385.5 | 384.2 | +0.3% | 383.9 | +0.4% | 2.0% | same within noise |
| 7 GPUs | 460.8 | 448.3 | +2.8% | 448.1 | +2.8% | 2.1% * | **differs** vs 10.1; **differs** vs 7.14 |
| 8 GPUs | 512.0 | 515.6 | -0.7% | 515.4 | -0.7% | 2.1% | same within noise |

What the versions and logs show:

- The rows that differ are exactly the P = 1 grids (1 x 1, 1 x 2, 1 x 3, 1 x 5, 1 x 7): +2.8% to +3.5% vs both old runs. The P = 2 grids (2 x 2, 2 x 3, 2 x 4) are the same within 0.9%.
- 10.1 and 7.14 give the same values within 0.5% at every GPU count, with rocBLAS 5.7.0 and 5.5.0.
- Different in the Rocky 8 run: rocBLAS 5.8.0, the rocHPL, Open MPI and UCX builds (gcc 12.2.0), and the OS. Same: rocHPL source d76d0c3 and `UCX_TLS=self,sm,rocm` (10.1 and Rocky 8 logs).
- On ROCm 10.2, Rocky 8 node6100 is also 2.1-4.3% faster than Ubuntu node6101 at all 8 GPU counts ([`rocky8-vs-ubuntu.md`](rocky8-vs-ubuntu.md#7-rochpl-fp64)). Why only the P = 1 grids gain on node6100 is not known.
