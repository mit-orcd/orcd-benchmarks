# ROCm 10.2, Rocky Linux 8, 1 node: node6100-c1 vs node6101-c1, node6102-c1 and node6103-c1

All four nodes are Rocky Linux 8.10 containers in Slurm (`node6100-c1`, `node6101-c1`, `node6102-c1`, `node6103-c1`), each with 8 x MI355X. All use the same ROCm 10.2 Rocky 8 builds (`amd-software/rocky8`) and the same 1-node tests (driver script `rocky8-rocm10.2/run_1node_rocky8.sh`). Reference: node6100-c1, 2026-12-01 and 2026-12-02, results `results/rocky8-rocm10.2/node6100/`, logs `logs/node6100/rocky8-rocm10.2/` (details in [`rocky8-rocm10.2.md`](rocky8-rocm10.2.md)). node6101-c1: 2026-12-11, results `results/rocky8-rocm10.2/node6101/`, logs `logs/node6101/rocky8-rocm10.2/`. node6102-c1: 2026-12-10, results `results/rocky8-rocm10.2/node6102/`, logs `logs/node6102/rocky8-rocm10.2/`. node6103-c1: 2026-12-10, results `results/rocky8-rocm10.2/node6103/`, logs `logs/node6103/rocky8-rocm10.2/`. The nodes have the same hardware model but different physical GPUs. All times are US Eastern (EST).

The run of node6101-c1 on 2026-12-04 had no GPU access and is not used (archived in `logs/node6101/invalid-20261204/`). The 2-node tests are in [`rocky8-rocm10.2.md`](rocky8-rocm10.2.md).

## Summary

- **Stages:** all 7 stages ran with rc=0 on node6101-c1, node6102-c1 and node6103-c1 in one chain run each (`driver/CHAIN.txt`). node6101-c1: Slurm job 32536099, 2026-12-11 20:12-23:11 EST. node6102-c1 and node6103-c1: 2026-12-10 10:34-13:34 EST. No stage failed.
- **MX GEMM check:** 7 of 7 cases PASS on all four nodes, with the same error values. node6101-c1: 5 of 7 same within noise, MXFP8 -4.3%, MXFP4 -3.0%. node6102-c1: 6 of 7 same, MXFP8 -3.3%. node6103-c1: 5 of 7 same, MXFP8 -3.0%, MXBF8 -2.9%.
- **RVS sweep:** 66 of 72 rows same within noise on node6102-c1 and node6103-c1, 46 of 72 on node6101-c1. The rows outside noise are FP4 with 3-8 GPUs in one RVS process (node6101-c1 -12.4% to +14.8%, node6102-c1 -13.0% to +31.7%, node6103-c1 -23.9% to +9.1%) and fp8 N = 6 on node6103-c1 (-2.8%). On node6101-c1 also 21 fp8, bf8, fp16 and bf16 rows are worse by 2.53-6.0% (bf16 at every N, fp8 N = 1-6). fp6, bf6, fp32 and fp64 are same within noise at every N on all three nodes; bf8, fp16 and bf16 on node6102-c1 and node6103-c1.
- **FP4, one process per GPU:** sum -2.0% (node6101-c1), -0.8% (node6102-c1) and -0.4% (node6103-c1), same within noise. One process for 8 GPUs: -15.1%, -8.9% and -22.5%.
- **rocHPL:** node6103-c1 8 of 8 same within noise. node6102-c1 6 of 8 same; 6 and 7 GPUs -2.8% and -3.1%. node6101-c1 is lower in every row: 1 GPU -1.8% (same within noise), 2-8 GPUs -2.7% to -3.8% (8 GPUs: 498.0 vs 512.0 TFLOP/s).
- **RCCL bandwidth:** node6101-c1 120 of 126 rows same within noise, node6102-c1 123 of 126, node6103-c1 119 of 126. The rows outside noise (-8.4% to -18.3%) are single points; the peak bus bandwidth of the same runs is within 1.0% of node6100-c1.
- **RCCL latency:** node6101-c1, node6102-c1 and node6103-c1 are faster than node6100-c1 in most rows. Default: 16 (node6101-c1), 20 (node6102-c1) and 17 (node6103-c1) of 36 rows better by 2.0-6.5%. node6101-c1 also has 5 default rows worse (all_reduce 64 B-8K, all_gather 1K and 8K, -3.1% to -14.1%); one of its three default runs is slower at these small sizes. Forced settings: 75, 82 and 73 of 108 rows outside noise. `NCCL_ALGO=Ring NCCL_PROTO=LL` sendrecv is 43.8-61.5% faster on all three nodes at 8 B and 8K-4M: on node6101-c1, node6102-c1 and node6103-c1 it takes the default time, on node6100-c1 1.7-2.5 times the default time.
- **Why runs:** the debug digests are identical on all four nodes (same RCCL algorithm choices). Timing, default: 18 (node6101-c1), 23 (node6102-c1) and 17 (node6103-c1) of 36 rows outside noise, mostly better. `RCCL_DDA_ENABLE=0`: 34, 34 and 35 of 36 same within noise.
- **Setup:** same OS, glibc, kernel, CPU, NUMA layout, GPU mode, IFWI, ROCm 10.2 library files and Rocky 8 builds. node6101-c1 has the same amdgpu driver (6.19.14.31400100), PSP_SOSDRV and VCN firmware and RAS ECC block state as node6100-c1. Different: amdgpu driver (7.2.3.31700000 on node6102-c1 and node6103-c1), PSP_SOSDRV and VCN firmware, RAS ECC block state, and the place of `libxpmem.so.0` (same file; node6101-c1, node6102-c1 and node6103-c1 use the copy in `amd-software/rocky8/deps/lib64/`).
- **Decision:** all three nodes are normal: all stages pass, and most rows are the same within noise as node6100-c1. On node6101-c1 the following GEMM and rocHPL rows are lower than on node6100-c1 and outside noise: MXFP8 -4.3%, MXFP4 -3.0%, RVS fp8, bf8, fp16 and bf16 -2.53% to -6.0% in 21 rows, rocHPL -2.7% to -3.8% at 2-8 GPUs. These changes are small (at most 6.0%), but they are outside noise; the cause is not known. Rows outside noise with |change| > 10%: node6101-c1 19 rows, node6102-c1 13 rows, node6103-c1 17 rows (RVS FP4 with several GPUs in one process, FP4 one process for 8 GPUs on node6101-c1 and node6103-c1, single RCCL bandwidth points, Ring/LL sendrecv and alltoall 1K latency, all_reduce and all_gather small-size latency, all_reduce 64K with `RCCL_DDA_ENABLE=0`). In 18 of these rows (Ring/LL sendrecv, all_reduce 64K with DDA off) node6100-c1 is the slower node. The FP4 rows vary between two runs on one node. The bandwidth rows are drops at the largest size only. The other rows are single-run latency points or come from one slow default run.

## Noise rule

Change = (node − node6100-c1) / node6100-c1 for throughput, and (node6100-c1 − node) / node6100-c1 for time. Positive = the node is better than node6100-c1, negative = worse.

Noise level of a row = run-to-run spread + 2%, at least 2%. The spread is |r1 − r2| / mean of the two ROCm 10.2 runs of the same test on one node (2026-12-01): `results/rocm-10.2/recheck/recheck_data.csv`, columns `10.2 r1` and `10.2 r2`. Verdict: "same within noise" when |change| is not larger than the noise level for every node; otherwise the verdict names each node outside noise with "better" (change positive) or "worse" (change negative). $\color{red}{\textbf{better}}$ or $\color{red}{\textbf{worse}}$ in red: |change| > 10%. (Red text renders on GitHub; other viewers show the `$\color{red}...$` code.)

Where a row has no recheck data (marked `*` in the tables), the noise level is 2% + the largest spread of the same benchmark in the recheck file:

| benchmark | rows with recheck data | largest spread | noise level for rows without data |
|---|---|---:|---:|
| MX GEMM | all 7 cases | 1.5% (FP8 x FP4) | 3.5% (not used) |
| RVS | fp32 N = 1-8, fp16 N = 8 | 0.5% (fp16 N = 8) | 2.5% |
| FP4 per-process test | none (RVS benchmark) | 0.5% (RVS) | 2.5% |
| rocHPL | 4, 6, 8 GPUs | 0.1% | 2.1% |
| RCCL bandwidth | gather and broadcast, N = 5, 7, 8 (default) | 5.8% (gather N = 5) | 7.8% |
| RCCL latency | all 36 points of default, LL, Ring/LL, Tree/LL | 5.8% (all_reduce 8 B, default) | 7.8% (not used) |
| why runs | default rows use the latency spread of the same point | 5.8% (latency) | 7.8% (`RCCL_DDA_ENABLE=0` rows) |

## Setup

| item | node6100-c1 | node6101-c1 | node6102-c1 | node6103-c1 | same? |
|---|---|---|---|---|---|
| OS | Rocky Linux 8.10 (Green Obsidian) container | same | same | same | same |
| glibc | 2.28 | 2.28 | 2.28 | 2.28 | same |
| kernel | 6.17.0-42-generic | 6.17.0-42-generic | 6.17.0-42-generic | 6.17.0-42-generic | same |
| amdgpu driver | 6.19.14.31400100 | 6.19.14.31400100 | 7.2.3.31700000 | 7.2.3.31700000 | differs (node6102-c1, node6103-c1) |
| Slurm jobs | 31240088, 31361571, 31361666 | 32536099 | 32523154 | 32523155 | – |
| snapshot (`setup.txt`) | job 31361666, 2026-12-02 13:53 EST | 2026-12-11 20:14 EST | 2026-12-10 10:36 EST | 2026-12-10 10:36 EST | – |
| CPU / memory limits | none: nproc 256, cpuset 0-255, `cpu.max` max, `memory.max` max | same | same | same | same |
| CPU | 2 x EPYC 9575F, 256 logical CPUs | same | same | same | same |
| NUMA | 2 nodes; CPUs 0-63,128-191 / 64-127,192-255; 1,160,439 / 1,161,080 MB | same CPU lists; 1,160,395 / 1,161,124 MB | same | same CPU lists; 1,160,395 / 1,161,125 MB | same CPU lists; node6101-c1 and node6103-c1 sizes differ by 44-45 MB |
| free memory at snapshot | 1,101,930 / 1,102,447 MB | 1,101,849 / 1,101,172 MB | 1,116,332 / 1,117,072 MB | 1,117,961 / 1,118,957 MB | differs at snapshot time |
| network seen by the job | `lo`, `mv0` 10.1.61.64/16 | `lo`, `mv0` 10.1.61.80/16 | `lo`, `mv0` 10.1.61.96/16 | `lo`, `mv0` 10.1.61.112/16 | same interfaces, different addresses |
| RCCL network (1-node MPI runs) | "Failed to open libionic.so[.1]", "NET/IB : No device found", "Using network Socket" | "NET/IB : No device found", "Using network Socket"; no libionic line | same as node6101-c1 | same as node6101-c1 | same network (Socket); the libionic message only on node6100-c1 |
| RCCL transport inside the node | P2P/IPC (1,744 lines in the Ring/LL sendrecv info log) | P2P/IPC (1,744 lines) | P2P/IPC (1,744 lines) | P2P/IPC (1,744 lines) | same |
| MPI launch | mpirun on `localhost`, `NCCL_SOCKET_IFNAME=mv0`, `UCX_TLS=self,sm,rocm` | same | same | same | same |
| `libxpmem.so.0` (needed by the Rocky 8 Open MPI / UCX build) | in the container image, `/usr/lib64` (rpm libxpmem-2604.0.2-1) | not in the image. The copy in `amd-software/rocky8/deps/lib64/libxpmem.so.0` (made 2026-12-10 11:07 EST) was used for the whole run | not in the image. A copy of the node6100-c1 file was put in `amd-software/rocky8/deps/lib64/libxpmem.so.0` (`libxpmem.README`) at 2026-12-10 11:07 EST, during the RVS stage and before the MPI stages (latency started 12:47 EST) | same as node6102-c1 | same file, different place |
| GPUs | 8 x MI355X (gfx950), SPX / NPS1, 1400 W, all XGMI links up | same | same | same | same |
| GPU firmware (GPU 0) | IFWI 00175784, boot 023.040.001.008.000001, PSP_SOSDRV 00.45.00.2F, VCN 09.10.D0.00 | same | IFWI and boot same; PSP_SOSDRV 00.45.00.34, VCN 09.10.D0.21 | same as node6102-c1 | IFWI same; PSP_SOSDRV and VCN differ (node6102-c1, node6103-c1) |
| other GPU firmware (GPU 0) | TA_RAS 1B.45.00.0A, TA_XGMI 20.00.00.14, PM 04.86.16.03, PLDM_BUNDLE 01.26.00.04, CP_MEC 44, RLC 43, SDMA 14 | same | same | same | same |
| RAS ECC block state (GPU 0) | ATHUB, PCIE_BIF, HDP, DF, SMN, MP0, MP1 ENABLED | same | these 7 blocks DISABLED | these 7 blocks DISABLED | differs (node6102-c1, node6103-c1); UMC, SDMA, GFX, MMHUB, XGMI_WAFL ENABLED on all |
| board (GPU 0) | model 102-G36216-0C, FRU 113-AMDG362160C93-100-300000243 | same | model same, FRU 113-AMDG362160C91-100-300000243 | model same, FRU 113-AMDG362160C91-100-300000243 | FRU ID differs (node6102-c1, node6103-c1) |
| XGMI read/write counters at snapshot | 3.0-67.3 TB per GPU pair | 22.20-533.7 GB per GPU pair | 0-35.0 MB per GPU pair | 0-35.0 MB per GPU pair | differs |
| ROCm libraries | `amd-software/rocm-10.2.0`: HIP 7.17.26434, RCCL 2.32.3, hipBLASLt 1.5.0, rocBLAS 5.8.0, AMD clang 24.0.0git (bdc35841c97f) | same | same | same | same |
| Rocky 8 builds | RVS c82e4aeb, Open MPI 5.0.8 / UCX 1.18.0, rccl-tests `build-rocm10.2-rocky8` and `build-mpi-rocm10.2-rocky8`, rocHPL d76d0c3 `build-rocm10.2-rocky8` | same files | same files | same files | same |

- `versions.txt` of the four nodes differs only in the driver line. node6100-c1 and node6101-c1 have the same `versions.txt`.
- The XGMI counters count traffic since they were last reset. Deduction: on node6102-c1 and node6103-c1 they were reset shortly before the runs (for example by the driver load). On node6101-c1 they are larger than on node6102-c1 and node6103-c1 and smaller than on node6100-c1. This does not enter the results.

Sources: `results/rocky8-rocm10.2/node6100/`, `node6101/`, `node6102/` and `node6103/` (`setup.txt`, `versions.txt`); `amd-software/rocky8/deps/lib64/libxpmem.README`; `driver/CHAIN.txt` of each node; RCCL info logs `nccl_info_sendrecv.p8.log` in `rccl/rccl_2node_lat1n_ringll_*` of each node.

## 1. hipBLASLt MX GEMM check

One GPU, `hipblaslt-bench`, check at 2048³ and timing at 8192³, TFLOP/s = GFLOP/s / 1000. node6100-c1: 2026-12-01 16:44-16:46 EST. node6101-c1: 2026-12-11 20:14-20:18 EST, `mx/mx_20261212_011434/`. node6102-c1: 2026-12-10 10:36-10:40 EST, `mx/mx_20261210_153640/`. node6103-c1: 2026-12-10 10:36-10:40 EST, `mx/mx_20261210_153641/`. Source: `mx_check.csv` of each node.

| test | node6100-c1 | node6101-c1 | change | node6102-c1 | change | node6103-c1 | change | noise level | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| status, all 7 cases | PASS | PASS | – | PASS | – | PASS | – | – | same |
| MXFP8 (E4M3), TFLOP/s | 2,095.3 | 2,004.2 | -4.3% | 2,025.6 | -3.3% | 2,032.7 | -3.0% | 2.9% | node6101-c1 **worse**, node6102-c1 **worse**, node6103-c1 **worse** |
| MXBF8 (E5M2), TFLOP/s | 2,094.4 | 2,059.2 | -1.7% | 2,047.5 | -2.2% | 2,034.5 | -2.9% | 2.6% | node6103-c1 **worse** |
| MXFP6 (E2M3), TFLOP/s | 1,254.0 | 1,253.6 | -0.0% | 1,252.9 | -0.1% | 1,253.9 | -0.0% | 2.0% | same within noise |
| MXBF6 (E3M2), TFLOP/s | 1,252.5 | 1,260.4 | +0.6% | 1,257.0 | +0.4% | 1,252.6 | +0.0% | 2.6% | same within noise |
| MXFP4 (E2M1), TFLOP/s | 3,386.4 | 3,283.9 | -3.0% | 3,400.1 | +0.4% | 3,377.7 | -0.3% | 2.3% | node6101-c1 **worse** |
| FP8 x FP4, TFLOP/s | 2,256.5 | 2,224.2 | -1.4% | 2,277.7 | +0.9% | 2,250.9 | -0.2% | 3.5% | same within noise |
| FP4 x FP8, TFLOP/s | 2,288.7 | 2,304.9 | +0.7% | 2,321.1 | +1.4% | 2,300.3 | +0.5% | 2.2% | same within noise |

- The error values are the same on all four nodes for every case (for example MXFP4 0.00401659).
- **MXFP8 (both nodes) and MXBF8 (node6103-c1) are worse by 2.9-3.3%,** just above the noise levels of 2.9% and 2.6%. The library and the benchmark binary are the same files on all nodes, and the test runs on one GPU without MPI. The RVS fp8 and bf8 rows at N = 1 use the same library and are same within noise on these two nodes (-1.1% to -1.9%, section 2). Differences of the setup that can enter a one-GPU GEMM: the physical GPU, the amdgpu driver and the PSP firmware. Which one causes the change is not known.
- **node6101-c1: MXFP8 -4.3% (2,004.2 vs 2,095.3 TFLOP/s) and MXFP4 -3.0% (3,283.9 vs 3,386.4 TFLOP/s).** node6101-c1 has the same amdgpu driver, PSP firmware and `versions.txt` as node6100-c1. The RVS rows of node6101-c1 are also lower (fp8 N = 1: -6.0%, section 2). Deduction: the driver and firmware versions do not cause the lower GEMM throughput on node6101-c1. The physical GPUs differ. The cause is not known.

## 2. RVS gst GEMM sweep, aggregate TFLOP/s

RVS `gst` module, 8192 x 8192 x 16384, 30 s per run, all N GPUs in one RVS process. node6100-c1: 2026-12-01 16:46-17:56 EST. node6101-c1: 2026-12-11 20:18-21:30 EST, `rvs/sweep_20261212_011839/`. node6102-c1: 2026-12-10 10:40-11:51 EST, `rvs/sweep_20261210_154058/`. node6103-c1: 2026-12-10 10:40-11:51 EST, `rvs/sweep_20261210_154057/`. Source: `rvs_tflops.csv` of each node. All 72 runs report results on each node.

| test | node6100-c1 | node6101-c1 | change | node6102-c1 | change | node6103-c1 | change | noise level | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| fp4, N=1 | 4,078.9 | 3,988.1 | -2.2% | 4,077.1 | -0.0% | 4,051.3 | -0.7% | 2.5% * | same within noise |
| fp6, N=1 | 1,241.2 | 1,241.7 | +0.0% | 1,238.1 | -0.3% | 1,240.3 | -0.1% | 2.5% * | same within noise |
| bf6, N=1 | 1,241.2 | 1,241.4 | +0.0% | 1,238.1 | -0.3% | 1,239.8 | -0.1% | 2.5% * | same within noise |
| fp8, N=1 | 3,771.9 | 3,544.4 | -6.0% | 3,727.2 | -1.2% | 3,702.1 | -1.9% | 2.5% * | node6101-c1 **worse** |
| bf8, N=1 | 3,352.2 | 3,331.8 | -0.6% | 3,314.8 | -1.1% | 3,307.1 | -1.3% | 2.5% * | same within noise |
| fp16, N=1 | 1,567.8 | 1,523.9 | -2.8% | 1,584.3 | +1.0% | 1,587.2 | +1.2% | 2.5% * | node6101-c1 **worse** |
| bf16, N=1 | 1,677.3 | 1,630.3 | -2.8% | 1,683.6 | +0.4% | 1,682.1 | +0.3% | 2.5% * | node6101-c1 **worse** |
| fp32, N=1 | 150.0 | 151.7 | +1.1% | 150.7 | +0.5% | 151.1 | +0.7% | 2.1% | same within noise |
| fp64, N=1 | 76.8 | 77.4 | +0.8% | 77.2 | +0.6% | 77.1 | +0.5% | 2.5% * | same within noise |
| fp4, N=2 | 8,036.5 | 7,891.2 | -1.8% | 8,166.7 | +1.6% | 8,207.2 | +2.1% | 2.5% * | same within noise |
| fp6, N=2 | 2,483.0 | 2,481.1 | -0.1% | 2,476.8 | -0.3% | 2,477.1 | -0.2% | 2.5% * | same within noise |
| bf6, N=2 | 2,484.2 | 2,481.1 | -0.1% | 2,476.5 | -0.3% | 2,478.9 | -0.2% | 2.5% * | same within noise |
| fp8, N=2 | 7,448.6 | 7,128.1 | -4.3% | 7,518.3 | +0.9% | 7,513.1 | +0.9% | 2.5% * | node6101-c1 **worse** |
| bf8, N=2 | 6,714.6 | 6,540.1 | -2.6% | 6,694.3 | -0.3% | 6,735.7 | +0.3% | 2.5% * | node6101-c1 **worse** |
| fp16, N=2 | 3,163.0 | 3,010.3 | -4.8% | 3,191.9 | +0.9% | 3,207.6 | +1.4% | 2.5% * | node6101-c1 **worse** |
| bf16, N=2 | 3,351.4 | 3,228.8 | -3.7% | 3,383.8 | +1.0% | 3,388.9 | +1.1% | 2.5% * | node6101-c1 **worse** |
| fp32, N=2 | 302.6 | 301.9 | -0.2% | 300.7 | -0.6% | 301.7 | -0.3% | 2.1% | same within noise |
| fp64, N=2 | 154.5 | 154.6 | +0.0% | 154.0 | -0.3% | 154.3 | -0.1% | 2.5% * | same within noise |
| fp4, N=3 | 11,520.0 | 11,960.4 | +3.8% | 12,183.6 | +5.8% | 12,014.0 | +4.3% | 2.5% * | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| fp6, N=3 | 3,723.5 | 3,723.1 | -0.0% | 3,716.4 | -0.2% | 3,718.7 | -0.1% | 2.5% * | same within noise |
| bf6, N=3 | 3,721.9 | 3,718.9 | -0.1% | 3,715.8 | -0.2% | 3,715.3 | -0.2% | 2.5% * | same within noise |
| fp8, N=3 | 11,169.2 | 10,865.1 | -2.7% | 11,047.9 | -1.1% | 11,335.9 | +1.5% | 2.5% * | node6101-c1 **worse** |
| bf8, N=3 | 10,139.6 | 9,949.8 | -1.9% | 10,191.2 | +0.5% | 10,237.7 | +1.0% | 2.5% * | same within noise |
| fp16, N=3 | 4,744.8 | 4,603.8 | -3.0% | 4,738.6 | -0.1% | 4,811.6 | +1.4% | 2.5% * | node6101-c1 **worse** |
| bf16, N=3 | 5,060.1 | 4,871.3 | -3.7% | 5,072.4 | +0.2% | 5,113.0 | +1.0% | 2.5% * | node6101-c1 **worse** |
| fp32, N=3 | 453.5 | 452.5 | -0.2% | 451.1 | -0.5% | 452.9 | -0.1% | 2.0% | same within noise |
| fp64, N=3 | 231.6 | 231.6 | +0.0% | 231.0 | -0.3% | 231.6 | +0.0% | 2.5% * | same within noise |
| fp4, N=4 | 12,190.5 | 12,922.3 | +6.0% | 13,279.9 | +8.9% | 13,064.9 | +7.2% | 2.5% * | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| fp6, N=4 | 4,965.6 | 4,957.7 | -0.2% | 4,953.7 | -0.2% | 4,961.1 | -0.1% | 2.5% * | same within noise |
| bf6, N=4 | 4,965.8 | 4,956.8 | -0.2% | 4,952.2 | -0.3% | 4,959.3 | -0.1% | 2.5% * | same within noise |
| fp8, N=4 | 15,163.5 | 14,591.6 | -3.8% | 14,982.3 | -1.2% | 14,793.7 | -2.4% | 2.5% * | node6101-c1 **worse** |
| bf8, N=4 | 13,497.9 | 13,294.7 | -1.5% | 13,503.0 | +0.0% | 13,638.2 | +1.0% | 2.5% * | same within noise |
| fp16, N=4 | 6,366.4 | 6,197.3 | -2.7% | 6,354.3 | -0.2% | 6,391.9 | +0.4% | 2.5% * | node6101-c1 **worse** |
| bf16, N=4 | 6,783.9 | 6,517.8 | -3.9% | 6,754.4 | -0.4% | 6,785.4 | +0.0% | 2.5% * | node6101-c1 **worse** |
| fp32, N=4 | 604.9 | 602.2 | -0.5% | 601.0 | -0.7% | 603.2 | -0.3% | 2.1% | same within noise |
| fp64, N=4 | 308.8 | 308.2 | -0.2% | 307.6 | -0.4% | 308.6 | -0.0% | 2.5% * | same within noise |
| fp4, N=5 | 12,937.2 | 14,857.7 | +14.8% | 15,087.6 | +16.6% | 14,109.6 | +9.1% | 2.5% * | node6101-c1 $\color{red}{\textbf{better}}$, node6102-c1 $\color{red}{\textbf{better}}$, node6103-c1 **better** |
| fp6, N=5 | 6,206.8 | 6,195.4 | -0.2% | 6,195.7 | -0.2% | 6,200.6 | -0.1% | 2.5% * | same within noise |
| bf6, N=5 | 6,204.8 | 6,195.7 | -0.1% | 6,193.6 | -0.2% | 6,199.2 | -0.1% | 2.5% * | same within noise |
| fp8, N=5 | 18,887.9 | 18,208.7 | -3.6% | 18,922.0 | +0.2% | 18,807.6 | -0.4% | 2.5% * | node6101-c1 **worse** |
| bf8, N=5 | 16,973.7 | 16,672.0 | -1.8% | 16,767.6 | -1.2% | 16,993.9 | +0.1% | 2.5% * | same within noise |
| fp16, N=5 | 7,981.6 | 7,717.4 | -3.3% | 7,954.9 | -0.3% | 7,987.8 | +0.1% | 2.5% * | node6101-c1 **worse** |
| bf16, N=5 | 8,487.2 | 8,214.2 | -3.2% | 8,478.0 | -0.1% | 8,466.0 | -0.3% | 2.5% * | node6101-c1 **worse** |
| fp32, N=5 | 755.8 | 753.3 | -0.3% | 752.0 | -0.5% | 754.3 | -0.2% | 2.0% | same within noise |
| fp64, N=5 | 386.4 | 385.3 | -0.3% | 384.6 | -0.5% | 386.0 | -0.1% | 2.5% * | same within noise |
| fp4, N=6 | 15,655.8 | 13,718.2 | -12.4% | 14,133.5 | -9.7% | 13,243.5 | -15.4% | 2.5% * | node6101-c1 $\color{red}{\textbf{worse}}$, node6102-c1 **worse**, node6103-c1 $\color{red}{\textbf{worse}}$ |
| fp6, N=6 | 7,444.2 | 7,437.4 | -0.1% | 7,438.4 | -0.1% | 7,443.0 | -0.0% | 2.5% * | same within noise |
| bf6, N=6 | 7,444.5 | 7,439.6 | -0.1% | 7,436.5 | -0.1% | 7,438.6 | -0.1% | 2.5% * | same within noise |
| fp8, N=6 | 22,818.7 | 22,111.0 | -3.1% | 22,389.8 | -1.9% | 22,177.9 | -2.8% | 2.5% * | node6101-c1 **worse**, node6103-c1 **worse** |
| bf8, N=6 | 20,399.1 | 19,960.5 | -2.2% | 20,195.0 | -1.0% | 20,484.2 | +0.4% | 2.5% * | same within noise |
| fp16, N=6 | 9,601.0 | 9,377.3 | -2.3% | 9,534.5 | -0.7% | 9,539.3 | -0.6% | 2.5% * | same within noise |
| bf16, N=6 | 10,219.5 | 9,961.1 | -2.53% | 10,104.2 | -1.1% | 10,154.5 | -0.6% | 2.5% * | node6101-c1 **worse** |
| fp32, N=6 | 906.2 | 904.2 | -0.2% | 901.8 | -0.5% | 904.6 | -0.2% | 2.0% | same within noise |
| fp64, N=6 | 463.3 | 461.9 | -0.3% | 460.7 | -0.6% | 462.6 | -0.2% | 2.5% * | same within noise |
| fp4, N=7 | 17,661.2 | 17,866.8 | +1.2% | 15,371.3 | -13.0% | 13,436.4 | -23.9% | 2.5% * | node6102-c1 $\color{red}{\textbf{worse}}$, node6103-c1 $\color{red}{\textbf{worse}}$ |
| fp6, N=7 | 8,686.0 | 8,676.0 | -0.1% | 8,681.0 | -0.1% | 8,679.1 | -0.1% | 2.5% * | same within noise |
| bf6, N=7 | 8,681.0 | 8,639.3 | -0.5% | 8,674.0 | -0.1% | 8,676.8 | -0.0% | 2.5% * | same within noise |
| fp8, N=7 | 26,368.0 | 26,079.3 | -1.1% | 25,974.2 | -1.5% | 26,445.7 | +0.3% | 2.5% * | same within noise |
| bf8, N=7 | 23,832.6 | 23,291.0 | -2.3% | 23,763.2 | -0.3% | 23,450.8 | -1.6% | 2.5% * | same within noise |
| fp16, N=7 | 11,222.8 | 10,906.1 | -2.8% | 11,041.8 | -1.6% | 11,160.9 | -0.6% | 2.5% * | node6101-c1 **worse** |
| bf16, N=7 | 11,930.5 | 11,603.7 | -2.7% | 11,801.1 | -1.1% | 11,867.0 | -0.5% | 2.5% * | node6101-c1 **worse** |
| fp32, N=7 | 1,056.5 | 1,055.2 | -0.1% | 1,053.5 | -0.3% | 1,055.7 | -0.1% | 2.0% | same within noise |
| fp64, N=7 | 540.1 | 539.4 | -0.1% | 538.8 | -0.2% | 540.5 | +0.1% | 2.5% * | same within noise |
| fp4, N=8 | 15,239.0 | 17,262.3 | +13.3% | 20,065.8 | +31.7% | 15,563.4 | +2.1% | 2.5% * | node6101-c1 $\color{red}{\textbf{better}}$, node6102-c1 $\color{red}{\textbf{better}}$ |
| fp6, N=8 | 9,927.9 | 9,917.2 | -0.1% | 9,920.1 | -0.1% | 9,923.3 | -0.0% | 2.5% * | same within noise |
| bf6, N=8 | 9,922.3 | 9,922.1 | -0.0% | 9,915.5 | -0.1% | 9,918.2 | -0.0% | 2.5% * | same within noise |
| fp8, N=8 | 30,082.5 | 29,571.0 | -1.7% | 30,052.3 | -0.1% | 30,183.0 | +0.3% | 2.5% * | same within noise |
| bf8, N=8 | 27,249.3 | 26,605.0 | -2.4% | 26,963.8 | -1.0% | 27,085.2 | -0.6% | 2.5% * | same within noise |
| fp16, N=8 | 12,740.2 | 12,487.1 | -2.0% | 12,698.2 | -0.3% | 12,713.6 | -0.2% | 2.5% | same within noise |
| bf16, N=8 | 13,580.4 | 13,221.8 | -2.6% | 13,505.8 | -0.5% | 13,534.4 | -0.3% | 2.5% * | node6101-c1 **worse** |
| fp32, N=8 | 1,207.7 | 1,205.7 | -0.2% | 1,204.6 | -0.3% | 1,207.2 | -0.0% | 2.0% | same within noise |
| fp64, N=8 | 617.3 | 616.3 | -0.2% | 615.6 | -0.3% | 616.6 | -0.1% | 2.5% * | same within noise |

Rows outside noise:

- **fp4, N = 3-8.** With several GPUs in one RVS process the per-GPU FP4 values spread widely on all four nodes (from N = 3 on node6100-c1, 14.3%; from N = 4 on node6101-c1, node6102-c1 and node6103-c1, 29.0%, 26.8% and 30.9%; RVS script spread). At N = 8 the spread is 45.1% (node6100-c1), 51.7% (node6101-c1), 58.2% (node6102-c1) and 52.1% (node6103-c1) (node6102-c1 N = 8: 1,393.7-3,331.9 TFLOP/s per GPU). The aggregate of the same run changes between two runs on one node: N = 8 in the sweep vs the FP4 test of section 3 gives 15,239.0 / 18,465 on node6100-c1, 17,262.3 / 15,683 on node6101-c1, 20,065.8 / 16,823 on node6102-c1 and 15,563.4 / 14,304 on node6103-c1. With one process per GPU all four nodes are same within noise (section 3). Deduction: the FP4 changes are run-to-run variation of several GPUs in one RVS process, not a property of a node.
- **fp8, N = 6, node6103-c1 (-2.8%).** 0.3 percentage points above the 2.5% limit. fp8 at all other N is same within noise on node6103-c1 (-2.4% to +1.5%).
- **node6101-c1, fp8, bf8, fp16 and bf16 (21 rows, -2.53% to -6.0%).** bf16 is worse at every N (-2.53% to -3.9%), fp8 at N = 1-6 (-2.7% to -6.0%), fp16 at N = 1-5 and 7 (-2.7% to -4.8%), bf8 at N = 2 (-2.6%). The other 43 non-FP4 rows are same within noise; 35 of them are also lower than node6100-c1. fp6, bf6, fp32 and fp64 are same within noise at every N. This is the same direction as the MX GEMM check (section 1) and rocHPL (section 4) on node6101-c1. The cause is not known.

## 3. FP4, one RVS process per GPU (N = 8)

Same FP4 config as the sweep (`8x_fp4.conf`), 8 GPUs. node6100-c1: 2026-12-01 18:50-18:53 EST, `rvs/fp4_multiproc_20261201_235056/`. node6101-c1: 2026-12-11 23:05-23:07 EST, `rvs/fp4_multiproc_20261212_040518/`. node6102-c1: 2026-12-10 13:27-13:30 EST, `rvs/fp4_multiproc_20261210_182733/`. node6103-c1: 2026-12-10 13:27-13:29 EST, `rvs/fp4_multiproc_20261210_182714/`.

The script summary (`summary.txt`) shows `GPUs=0 sum=0` on node6100-c1 and node6103-c1. This is the parser error described in [`rocky8-rocm10.2.md`](rocky8-rocm10.2.md#3-fp4-one-rvs-process-per-gpu) (the RVS timestamp has a leading space, for example `[ 15662.145577]`). All values below are the highest `GFLOPS` value per GPU in the raw logs. On node6101-c1 and node6102-c1 the script summary works, and the same rule gives its values exactly (node6101-c1: 32,164 and 15,683; node6102-c1: 32,548 and 16,823). All 16 RVS runs on each node report `met: TRUE`.

| test | node6100-c1 | node6101-c1 | change | node6102-c1 | change | node6103-c1 | change | noise level | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| one process per GPU, sum of 8 GPUs | 32,826 | 32,164 | -2.0% | 32,548 | -0.8% | 32,697 | -0.4% | 2.5% * | same within noise |
| one process per GPU, mean per GPU | 4,103 | 4,021 | -2.0% | 4,069 | -0.8% | 4,087 | -0.4% | 2.5% * | same within noise |
| one process for 8 GPUs, sum | 18,465 | 15,683 | -15.1% | 16,823 | -8.9% | 14,304 | -22.5% | 2.5% * | node6101-c1 $\color{red}{\textbf{worse}}$, node6102-c1 **worse**, node6103-c1 $\color{red}{\textbf{worse}}$ |

- One process per GPU: per GPU 4,034.4-4,174.4 TFLOP/s on node6100-c1, 3,883.5-4,085.4 on node6101-c1, 3,983.6-4,133.9 on node6102-c1, 4,037.9-4,136.6 on node6103-c1.
- **One process for 8 GPUs differs (-15.1%, -8.9% and -22.5%).** This run varies more than that between two runs on one node (section 2). Deduction: run-to-run variation of the single-process FP4 run.

## 4. rocHPL FP64

1 node, NB = 512, 75% of GPU memory, same N and P x Q on all nodes. node6100-c1: 2026-12-02 13:26-13:53 EST, `rochpl_20261202_182630`. node6101-c1: 2026-12-11 22:34-23:04 EST, `rochpl/rochpl_20261212_033458`. node6102-c1: 2026-12-10 12:55-13:27 EST, `rochpl/rochpl_20261210_175559`. node6103-c1: 2026-12-10 12:55-13:26 EST, `rochpl/rochpl_20261210_175536`. All runs passed the residual check on all nodes. Source: `rochpl.csv` of each node. Values in TFLOP/s.

| test | node6100-c1 | node6101-c1 | change | node6102-c1 | change | node6103-c1 | change | noise level | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 GPU | 62.2 | 61.1 | -1.8% | 62.5 | +0.5% | 62.7 | +0.8% | 2.1% * | same within noise |
| 2 GPUs | 128.5 | 123.6 | -3.8% | 129.3 | +0.6% | 129.1 | +0.5% | 2.1% * | node6101-c1 **worse** |
| 3 GPUs | 195.2 | 187.8 | -3.8% | 195.2 | +0.0% | 195.7 | +0.3% | 2.1% * | node6101-c1 **worse** |
| 4 GPUs | 253.5 | 244.0 | -3.7% | 252.6 | -0.4% | 254.7 | +0.5% | 2.1% | node6101-c1 **worse** |
| 5 GPUs | 328.3 | 316.4 | -3.6% | 328.7 | +0.1% | 330.0 | +0.5% | 2.1% * | node6101-c1 **worse** |
| 6 GPUs | 385.5 | 371.6 | -3.6% | 374.8 | -2.8% | 388.1 | +0.7% | 2.0% | node6101-c1 **worse**, node6102-c1 **worse** |
| 7 GPUs | 460.8 | 444.7 | -3.5% | 446.4 | -3.1% | 461.7 | +0.2% | 2.1% * | node6101-c1 **worse**, node6102-c1 **worse** |
| 8 GPUs | 512.0 | 498.0 | -2.7% | 504.0 | -1.6% | 517.1 | +1.0% | 2.1% | node6101-c1 **worse** |

- **node6102-c1, 6 and 7 GPUs (-2.8% and -3.1%):** 115.93 vs 112.71 s and 121.80 vs 117.98 s. At 8 GPUs node6102-c1 is same within noise (504.0 vs 512.0, -1.6%). Each point is one run. The cause is not known.
- node6103-c1 is same within noise at every GPU count (8 GPUs: 517.1 TFLOP/s, 127.84 s).
- **node6101-c1 is lower at every GPU count.** 1 GPU: -1.8% (61.1 vs 62.2 TFLOP/s), same within noise. 2-8 GPUs: -2.7% to -3.8%, outside noise (8 GPUs: 498.0 vs 512.0 TFLOP/s, 132.75 vs 129.10 s). Each point is one run. This is the same direction as the GEMM rows of node6101-c1 (sections 1 and 2). The cause is not known.

## 5. RCCL bandwidth, 1 node

Bus bandwidth at the largest size (about 8 GB), GB/s. Single-process rccl-tests (8 GPUs in one process, no MPI). node6100-c1: 2026-12-01 17:56-18:49 EST. node6101-c1: 2026-12-11 21:30-22:26 EST, runs `rccl/rccl_all_20261212_023113` and `rccl/rccl_tests_20261212_025400`. node6102-c1: 2026-12-10 11:52-12:46 EST. node6103-c1: 2026-12-10 11:51-12:46 EST. Runs `rccl/rccl_all_20261210_165319` and `rccl/rccl_tests_20261210_171510` on node6102-c1 and node6103-c1. For all_gather and all_reduce the value of the later run is used on all nodes. Source: `rccl.csv` of each node.

Default settings:

| test | node6100-c1 | node6101-c1 | change | node6102-c1 | change | node6103-c1 | change | noise level | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| all_gather, N=2 | 59.88 | 59.78 | -0.2% | 59.42 | -0.8% | 59.62 | -0.4% | 7.8% * | same within noise |
| all_gather, N=3 | 91.29 | 88.59 | -3.0% | 87.44 | -4.2% | 88.62 | -2.9% | 7.8% * | same within noise |
| all_gather, N=4 | 167.30 | 166.91 | -0.2% | 167.17 | -0.1% | 166.80 | -0.3% | 7.8% * | same within noise |
| all_gather, N=5 | 45.74 | 46.11 | +0.8% | 40.09 | -12.4% | 40.31 | -11.9% | 7.8% * | node6102-c1 $\color{red}{\textbf{worse}}$, node6103-c1 $\color{red}{\textbf{worse}}$ |
| all_gather, N=6 | 44.47 | 43.69 | -1.8% | 44.23 | -0.5% | 44.35 | -0.3% | 7.8% * | same within noise |
| all_gather, N=7 | 43.77 | 43.72 | -0.1% | 43.76 | -0.0% | 43.75 | -0.0% | 7.8% * | same within noise |
| all_gather, N=8 | 388.90 | 388.28 | -0.2% | 389.51 | +0.2% | 388.93 | +0.0% | 7.8% * | same within noise |
| all_reduce, N=2 | 59.59 | 59.56 | -0.1% | 59.39 | -0.3% | 59.65 | +0.1% | 7.8% * | same within noise |
| all_reduce, N=3 | 91.39 | 91.39 | +0.0% | 91.28 | -0.1% | 80.34 | -12.1% | 7.8% * | node6103-c1 $\color{red}{\textbf{worse}}$ |
| all_reduce, N=4 | 169.10 | 167.52 | -0.9% | 168.47 | -0.4% | 168.65 | -0.3% | 7.8% * | same within noise |
| all_reduce, N=5 | 46.84 | 46.98 | +0.3% | 46.76 | -0.2% | 46.81 | -0.1% | 7.8% * | same within noise |
| all_reduce, N=6 | 46.47 | 46.66 | +0.4% | 46.55 | +0.2% | 46.47 | +0.0% | 7.8% * | same within noise |
| all_reduce, N=7 | 46.63 | 46.49 | -0.3% | 46.59 | -0.1% | 46.59 | -0.1% | 7.8% * | same within noise |
| all_reduce, N=8 | 396.04 | 395.87 | -0.0% | 394.26 | -0.4% | 396.16 | +0.0% | 7.8% * | same within noise |
| alltoall, N=2 | 58.57 | 58.24 | -0.6% | 58.50 | -0.1% | 58.44 | -0.2% | 7.8% * | same within noise |
| alltoall, N=3 | 112.78 | 112.78 | +0.0% | 112.87 | +0.1% | 112.85 | +0.1% | 7.8% * | same within noise |
| alltoall, N=4 | 155.37 | 154.08 | -0.8% | 154.41 | -0.6% | 155.79 | +0.3% | 7.8% * | same within noise |
| alltoall, N=5 | 61.32 | 61.46 | +0.2% | 61.43 | +0.2% | 61.12 | -0.3% | 7.8% * | same within noise |
| alltoall, N=6 | 61.44 | 61.43 | -0.0% | 61.33 | -0.2% | 61.29 | -0.2% | 7.8% * | same within noise |
| alltoall, N=7 | 61.84 | 61.86 | +0.0% | 61.75 | -0.1% | 61.70 | -0.2% | 7.8% * | same within noise |
| alltoall, N=8 | 347.36 | 347.61 | +0.1% | 347.95 | +0.2% | 346.96 | -0.1% | 7.8% * | same within noise |
| alltoallv, N=2 | 59.08 | 58.38 | -1.2% | 59.10 | +0.0% | 58.26 | -1.4% | 7.8% * | same within noise |
| alltoallv, N=3 | 88.10 | 88.22 | +0.1% | 88.04 | -0.1% | 87.72 | -0.4% | 7.8% * | same within noise |
| alltoallv, N=4 | 114.05 | 113.49 | -0.5% | 113.92 | -0.1% | 114.27 | +0.2% | 7.8% * | same within noise |
| alltoallv, N=5 | 45.54 | 45.14 | -0.9% | 45.26 | -0.6% | 45.42 | -0.3% | 7.8% * | same within noise |
| alltoallv, N=6 | 41.47 | 41.39 | -0.2% | 41.63 | +0.4% | 41.46 | -0.0% | 7.8% * | same within noise |
| alltoallv, N=7 | 40.82 | 41.02 | +0.5% | 40.89 | +0.2% | 42.10 | +3.1% | 7.8% * | same within noise |
| alltoallv, N=8 | 219.09 | 219.65 | +0.3% | 218.18 | -0.4% | 218.85 | -0.1% | 7.8% * | same within noise |
| broadcast, N=2 | 62.05 | 62.02 | -0.0% | 62.03 | -0.0% | 57.87 | -6.7% | 7.8% * | same within noise |
| broadcast, N=3 | 87.28 | 87.03 | -0.3% | 87.05 | -0.3% | 87.11 | -0.2% | 7.8% * | same within noise |
| broadcast, N=4 | 176.45 | 176.90 | +0.3% | 176.04 | -0.2% | 176.44 | -0.0% | 7.8% * | same within noise |
| broadcast, N=5 | 39.91 | 39.50 | -1.0% | 39.77 | -0.4% | 36.56 | -8.4% | 2.6% | node6103-c1 **worse** |
| broadcast, N=6 | 39.51 | 35.92 | -9.1% | 39.27 | -0.6% | 39.27 | -0.6% | 7.8% * | node6101-c1 **worse** |
| broadcast, N=7 | 39.39 | 39.50 | +0.3% | 38.64 | -1.9% | 35.43 | -10.1% | 2.2% | node6103-c1 $\color{red}{\textbf{worse}}$ |
| broadcast, N=8 | 389.91 | 388.86 | -0.3% | 389.74 | -0.0% | 389.34 | -0.1% | 2.1% | same within noise |
| gather, N=2 | 61.47 | 61.30 | -0.3% | 61.35 | -0.2% | 61.21 | -0.4% | 7.8% * | same within noise |
| gather, N=3 | 122.46 | 123.28 | +0.7% | 121.87 | -0.5% | 121.67 | -0.6% | 7.8% * | same within noise |
| gather, N=4 | 182.30 | 182.65 | +0.2% | 180.85 | -0.8% | 181.19 | -0.6% | 7.8% * | same within noise |
| gather, N=5 | 73.64 | 71.06 | -3.5% | 70.52 | -4.2% | 75.35 | +2.3% | 7.8% | same within noise |
| gather, N=6 | 77.79 | 81.01 | +4.1% | 74.06 | -4.8% | 74.83 | -3.8% | 7.8% * | same within noise |
| gather, N=7 | 87.16 | 87.46 | +0.3% | 87.53 | +0.4% | 87.32 | +0.2% | 4.5% | same within noise |
| gather, N=8 | 424.60 | 428.66 | +1.0% | 422.36 | -0.5% | 423.37 | -0.3% | 3.1% | same within noise |
| reduce, N=2 | 61.72 | 61.75 | +0.0% | 61.76 | +0.1% | 61.65 | -0.1% | 7.8% * | same within noise |
| reduce, N=3 | 96.56 | 97.07 | +0.5% | 96.94 | +0.4% | 96.65 | +0.1% | 7.8% * | same within noise |
| reduce, N=4 | 170.30 | 169.65 | -0.4% | 169.00 | -0.8% | 170.02 | -0.2% | 7.8% * | same within noise |
| reduce, N=5 | 44.91 | 44.62 | -0.6% | 43.42 | -3.3% | 44.04 | -1.9% | 7.8% * | same within noise |
| reduce, N=6 | 43.85 | 39.57 | -9.8% | 44.10 | +0.6% | 44.41 | +1.3% | 7.8% * | node6101-c1 **worse** |
| reduce, N=7 | 43.49 | 43.94 | +1.0% | 44.48 | +2.3% | 44.38 | +2.0% | 7.8% * | same within noise |
| reduce, N=8 | 328.63 | 327.16 | -0.4% | 325.57 | -0.9% | 327.48 | -0.3% | 7.8% * | same within noise |
| reduce_scatter, N=2 | 55.60 | 57.44 | +3.3% | 57.41 | +3.3% | 56.69 | +2.0% | 7.8% * | same within noise |
| reduce_scatter, N=3 | 81.21 | 80.93 | -0.3% | 81.08 | -0.2% | 81.03 | -0.2% | 7.8% * | same within noise |
| reduce_scatter, N=4 | 166.42 | 166.14 | -0.2% | 166.31 | -0.1% | 166.96 | +0.3% | 7.8% * | same within noise |
| reduce_scatter, N=5 | 45.92 | 46.09 | +0.4% | 45.81 | -0.2% | 40.97 | -10.8% | 7.8% * | node6103-c1 $\color{red}{\textbf{worse}}$ |
| reduce_scatter, N=6 | 46.70 | 46.34 | -0.8% | 46.86 | +0.3% | 46.81 | +0.2% | 7.8% * | same within noise |
| reduce_scatter, N=7 | 47.21 | 47.08 | -0.3% | 47.42 | +0.4% | 47.42 | +0.4% | 7.8% * | same within noise |
| reduce_scatter, N=8 | 390.69 | 387.83 | -0.7% | 390.69 | +0.0% | 389.53 | -0.3% | 7.8% * | same within noise |
| scatter, N=2 | 61.35 | 61.79 | +0.7% | 61.39 | +0.1% | 61.91 | +0.9% | 7.8% * | same within noise |
| scatter, N=3 | 120.78 | 120.64 | -0.1% | 122.15 | +1.1% | 122.17 | +1.2% | 7.8% * | same within noise |
| scatter, N=4 | 178.24 | 178.68 | +0.2% | 180.60 | +1.3% | 180.65 | +1.4% | 7.8% * | same within noise |
| scatter, N=5 | 76.41 | 75.38 | -1.3% | 76.36 | -0.1% | 75.75 | -0.9% | 7.8% * | same within noise |
| scatter, N=6 | 80.21 | 80.54 | +0.4% | 80.97 | +0.9% | 79.68 | -0.7% | 7.8% * | same within noise |
| scatter, N=7 | 84.28 | 84.09 | -0.2% | 84.35 | +0.1% | 84.06 | -0.3% | 7.8% * | same within noise |
| scatter, N=8 | 398.31 | 399.46 | +0.3% | 399.78 | +0.4% | 395.77 | -0.6% | 7.8% * | same within noise |
| sendrecv, N=2 | 58.38 | 59.12 | +1.3% | 59.19 | +1.4% | 58.84 | +0.8% | 7.8% * | same within noise |
| sendrecv, N=3 | 60.70 | 60.93 | +0.4% | 60.53 | -0.3% | 60.86 | +0.3% | 7.8% * | same within noise |
| sendrecv, N=4 | 60.62 | 60.49 | -0.2% | 60.39 | -0.4% | 60.78 | +0.3% | 7.8% * | same within noise |
| sendrecv, N=5 | 60.45 | 60.31 | -0.2% | 59.29 | -1.9% | 60.61 | +0.3% | 7.8% * | same within noise |
| sendrecv, N=6 | 60.29 | 60.49 | +0.3% | 60.43 | +0.2% | 58.89 | -2.3% | 7.8% * | same within noise |
| sendrecv, N=7 | 60.46 | 51.90 | -14.2% | 60.42 | -0.1% | 57.89 | -4.3% | 7.8% * | node6101-c1 $\color{red}{\textbf{worse}}$ |
| sendrecv, N=8 | 60.33 | 60.56 | +0.4% | 60.53 | +0.3% | 60.46 | +0.2% | 7.8% * | same within noise |

Config sweep (all_gather, all_reduce):

| test | node6100-c1 | node6101-c1 | change | node6102-c1 | change | node6103-c1 | change | noise level | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| all_gather, no_mscll, N=2 | 59.57 | 59.85 | +0.5% | 59.72 | +0.3% | 59.44 | -0.2% | 7.8% * | same within noise |
| all_gather, no_mscll, N=3 | 91.35 | 88.44 | -3.2% | 88.83 | -2.8% | 91.15 | -0.2% | 7.8% * | same within noise |
| all_gather, no_mscll, N=4 | 167.45 | 167.87 | +0.3% | 166.93 | -0.3% | 166.93 | -0.3% | 7.8% * | same within noise |
| all_gather, no_mscll, N=5 | 45.91 | 40.66 | -11.4% | 45.81 | -0.2% | 45.93 | +0.0% | 7.8% * | node6101-c1 $\color{red}{\textbf{worse}}$ |
| all_gather, no_mscll, N=6 | 44.49 | 44.32 | -0.4% | 44.19 | -0.7% | 44.50 | +0.0% | 7.8% * | same within noise |
| all_gather, no_mscll, N=7 | 43.73 | 42.56 | -2.7% | 43.72 | -0.0% | 43.68 | -0.1% | 7.8% * | same within noise |
| all_gather, no_mscll, N=8 | 388.59 | 388.36 | -0.1% | 387.73 | -0.2% | 388.47 | -0.0% | 7.8% * | same within noise |
| all_gather, proto_simple, N=2 | 59.58 | 59.84 | +0.4% | 59.61 | +0.1% | 59.59 | +0.0% | 7.8% * | same within noise |
| all_gather, proto_simple, N=3 | 91.33 | 88.41 | -3.2% | 91.32 | -0.0% | 87.98 | -3.7% | 7.8% * | same within noise |
| all_gather, proto_simple, N=4 | 167.08 | 167.44 | +0.2% | 167.23 | +0.1% | 166.77 | -0.2% | 7.8% * | same within noise |
| all_gather, proto_simple, N=5 | 45.89 | 45.68 | -0.5% | 45.79 | -0.2% | 45.79 | -0.2% | 7.8% * | same within noise |
| all_gather, proto_simple, N=6 | 44.21 | 44.42 | +0.5% | 44.34 | +0.3% | 43.26 | -2.1% | 7.8% * | same within noise |
| all_gather, proto_simple, N=7 | 43.74 | 43.79 | +0.1% | 43.93 | +0.4% | 44.03 | +0.7% | 7.8% * | same within noise |
| all_gather, proto_simple, N=8 | 387.92 | 386.60 | -0.3% | 387.64 | -0.1% | 388.69 | +0.2% | 7.8% * | same within noise |
| all_gather, ring, N=2 | 59.86 | 59.58 | -0.5% | 59.69 | -0.3% | 59.26 | -1.0% | 7.8% * | same within noise |
| all_gather, ring, N=3 | 87.97 | 88.88 | +1.0% | 91.45 | +4.0% | 88.54 | +0.6% | 7.8% * | same within noise |
| all_gather, ring, N=4 | 167.28 | 166.68 | -0.4% | 166.83 | -0.3% | 166.99 | -0.2% | 7.8% * | same within noise |
| all_gather, ring, N=5 | 45.83 | 45.65 | -0.4% | 45.68 | -0.3% | 45.71 | -0.3% | 7.8% * | same within noise |
| all_gather, ring, N=6 | 44.23 | 44.27 | +0.1% | 44.46 | +0.5% | 44.27 | +0.1% | 7.8% * | same within noise |
| all_gather, ring, N=7 | 43.74 | 43.63 | -0.3% | 37.95 | -13.2% | 43.83 | +0.2% | 7.8% * | node6102-c1 $\color{red}{\textbf{worse}}$ |
| all_gather, ring, N=8 | 387.31 | 387.45 | +0.0% | 388.53 | +0.3% | 388.44 | +0.3% | 7.8% * | same within noise |
| all_gather, tree, N=2 | 59.86 | 59.48 | -0.6% | 59.44 | -0.7% | 59.47 | -0.7% | 7.8% * | same within noise |
| all_gather, tree, N=3 | 91.29 | 88.76 | -2.8% | 88.43 | -3.1% | 88.71 | -2.8% | 7.8% * | same within noise |
| all_gather, tree, N=4 | 167.14 | 167.30 | +0.1% | 167.19 | +0.0% | 166.97 | -0.1% | 7.8% * | same within noise |
| all_gather, tree, N=5 | 45.76 | 40.52 | -11.5% | 45.79 | +0.1% | 45.66 | -0.2% | 7.8% * | node6101-c1 $\color{red}{\textbf{worse}}$ |
| all_gather, tree, N=6 | 44.31 | 44.60 | +0.7% | 39.17 | -11.6% | 44.46 | +0.3% | 7.8% * | node6102-c1 $\color{red}{\textbf{worse}}$ |
| all_gather, tree, N=7 | 43.69 | 43.73 | +0.1% | 43.80 | +0.3% | 37.92 | -13.2% | 7.8% * | node6103-c1 $\color{red}{\textbf{worse}}$ |
| all_gather, tree, N=8 | 387.66 | 387.42 | -0.1% | 387.66 | +0.0% | 387.22 | -0.1% | 7.8% * | same within noise |
| all_reduce, no_mscll, N=2 | 59.87 | 59.89 | +0.0% | 59.56 | -0.5% | 59.72 | -0.3% | 7.8% * | same within noise |
| all_reduce, no_mscll, N=3 | 91.28 | 82.82 | -9.3% | 91.24 | -0.0% | 91.32 | +0.0% | 7.8% * | node6101-c1 **worse** |
| all_reduce, no_mscll, N=4 | 168.84 | 168.40 | -0.3% | 168.45 | -0.2% | 168.98 | +0.1% | 7.8% * | same within noise |
| all_reduce, no_mscll, N=5 | 47.04 | 47.15 | +0.2% | 47.03 | -0.0% | 46.83 | -0.4% | 7.8% * | same within noise |
| all_reduce, no_mscll, N=6 | 46.55 | 46.81 | +0.6% | 46.49 | -0.1% | 46.62 | +0.2% | 7.8% * | same within noise |
| all_reduce, no_mscll, N=7 | 46.72 | 46.53 | -0.4% | 46.85 | +0.3% | 46.68 | -0.1% | 7.8% * | same within noise |
| all_reduce, no_mscll, N=8 | 396.21 | 395.38 | -0.2% | 396.18 | -0.0% | 397.02 | +0.2% | 7.8% * | same within noise |
| all_reduce, proto_simple, N=2 | 59.56 | 59.60 | +0.1% | 59.51 | -0.1% | 59.69 | +0.2% | 7.8% * | same within noise |
| all_reduce, proto_simple, N=3 | 91.15 | 91.34 | +0.2% | 91.18 | +0.0% | 91.13 | -0.0% | 7.8% * | same within noise |
| all_reduce, proto_simple, N=4 | 169.07 | 168.94 | -0.1% | 168.66 | -0.2% | 168.58 | -0.3% | 7.8% * | same within noise |
| all_reduce, proto_simple, N=5 | 46.70 | 47.11 | +0.9% | 46.72 | +0.0% | 46.98 | +0.6% | 7.8% * | same within noise |
| all_reduce, proto_simple, N=6 | 46.46 | 46.42 | -0.1% | 46.48 | +0.0% | 46.40 | -0.1% | 7.8% * | same within noise |
| all_reduce, proto_simple, N=7 | 46.62 | 46.50 | -0.3% | 46.60 | -0.0% | 46.62 | +0.0% | 7.8% * | same within noise |
| all_reduce, proto_simple, N=8 | 395.49 | 393.98 | -0.4% | 395.42 | -0.0% | 395.17 | -0.1% | 7.8% * | same within noise |
| all_reduce, ring, N=2 | 59.51 | 59.41 | -0.2% | 59.70 | +0.3% | 59.66 | +0.3% | 7.8% * | same within noise |
| all_reduce, ring, N=3 | 91.31 | 91.56 | +0.3% | 91.03 | -0.3% | 91.53 | +0.2% | 7.8% * | same within noise |
| all_reduce, ring, N=4 | 169.22 | 168.42 | -0.5% | 168.55 | -0.4% | 168.67 | -0.3% | 7.8% * | same within noise |
| all_reduce, ring, N=5 | 46.86 | 47.11 | +0.5% | 46.97 | +0.2% | 46.85 | -0.0% | 7.8% * | same within noise |
| all_reduce, ring, N=6 | 46.47 | 46.65 | +0.4% | 46.51 | +0.1% | 46.55 | +0.2% | 7.8% * | same within noise |
| all_reduce, ring, N=7 | 46.74 | 46.50 | -0.5% | 46.63 | -0.2% | 46.71 | -0.1% | 7.8% * | same within noise |
| all_reduce, ring, N=8 | 395.64 | 395.97 | +0.1% | 395.10 | -0.1% | 395.53 | -0.0% | 7.8% * | same within noise |
| all_reduce, tree, N=2 | 28.40 | 28.46 | +0.2% | 27.22 | -4.2% | 27.55 | -3.0% | 7.8% * | same within noise |
| all_reduce, tree, N=3 | 25.01 | 24.89 | -0.5% | 25.89 | +3.5% | 25.04 | +0.1% | 7.8% * | same within noise |
| all_reduce, tree, N=4 | 62.12 | 62.98 | +1.4% | 62.38 | +0.4% | 62.29 | +0.3% | 7.8% * | same within noise |
| all_reduce, tree, N=5 | 15.00 | 14.91 | -0.6% | 15.19 | +1.3% | 15.35 | +2.3% | 7.8% * | same within noise |
| all_reduce, tree, N=6 | 15.49 | 15.37 | -0.8% | 15.48 | -0.1% | 15.47 | -0.1% | 7.8% * | same within noise |
| all_reduce, tree, N=7 | 16.00 | 15.84 | -1.0% | 16.08 | +0.5% | 15.96 | -0.2% | 7.8% * | same within noise |
| all_reduce, tree, N=8 | 122.60 | 122.29 | -0.3% | 122.61 | +0.0% | 100.19 | -18.3% | 7.8% * | node6103-c1 $\color{red}{\textbf{worse}}$ |

- Rows outside noise: node6101-c1 6 (broadcast N = 6, reduce N = 6, sendrecv N = 7, all_gather `no_mscll` N = 5, all_gather `tree` N = 5, all_reduce `no_mscll` N = 3; -9.1% to -14.2%), node6102-c1 3 (all_gather N = 5, all_gather `ring` N = 7, all_gather `tree` N = 6), node6103-c1 7 (all_gather N = 5, all_reduce N = 3, broadcast N = 5 and 7, reduce_scatter N = 5, all_gather `tree` N = 7, all_reduce `tree` N = 8). All are lower on the new nodes.
- In every one of these runs the peak bus bandwidth over all sizes is within 1.0% of the node6100-c1 value (for example node6101-c1 sendrecv N = 7: peak 60.76, node6100-c1 60.73 GB/s; node6102-c1 all_gather N = 5: peak 45.66, node6100-c1 45.74 GB/s; node6103-c1 all_reduce `tree` N = 8: peak 262.89, node6100-c1 263.35 GB/s). Only the value at the largest size is low.
- all_gather N = 5 in the first run on the same nodes gives 45.81 (node6102-c1) and 45.73 GB/s (node6103-c1), same as node6100-c1. Deduction: a drop at one size in one run, not a lower bandwidth of the node.
- all_reduce N = 3 on node6103-c1 is low in both runs (83.43 and 80.34 GB/s; peak 91.10 and 91.29). The cause is not known.
- These runs use no MPI and no network, so `libxpmem.so.0` and the MPI build do not enter them.
- The plot step of this stage (`rccl_busbw.png`) gave rc=1 on all four nodes: `ModuleNotFoundError: No module named 'matplotlib'` (`rccl/part_b_*/plot.log`). The CSV data are complete (140 rows on each node).

## 6. RCCL latency, 1 node

8 MPI ranks on one node, 1000 iterations + 100 warm-up per size, µs per call, out-of-place. node6100-c1: 2026-12-02 13:53-13:58 EST, `rccl/lat_1node_20261202_185351`. node6101-c1: 2026-12-11 22:27-22:34 EST, `rccl/lat_1node_20261212_032734`. node6102-c1 and node6103-c1: 2026-12-10 12:47-12:55 EST, `rccl/lat_1node_20261210_174706`. Default = mean of 3 default runs on each node. Forced settings: one run each. Source: `rccl_lat_1node.md` of each node.

Default settings:

| test | node6100-c1 | node6101-c1 | change | node6102-c1 | change | node6103-c1 | change | noise level | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sendrecv 8 | 7.2 | 7.1 | +1.4% | 7.1 | +2.3% | 7.2 | +0.9% | 3.4% | same within noise |
| sendrecv 64 | 8.1 | 8.1 | +0.8% | 7.9 | +2.5% | 8.1 | +0.8% | 2.0% | node6102-c1 **better** |
| sendrecv 1K | 8.3 | 8.1 | +2.4% | 7.9 | +4.4% | 8.2 | +1.6% | 3.2% | node6102-c1 **better** |
| sendrecv 8K | 10.1 | 9.8 | +2.6% | 9.8 | +2.97% | 9.9 | +2.3% | 3.0% | same within noise |
| sendrecv 64K | 14.4 | 14.0 | +2.8% | 13.8 | +3.7% | 14.0 | +2.6% | 2.7% | node6101-c1 **better**, node6102-c1 **better** |
| sendrecv 1M | 31.0 | 30.0 | +3.3% | 29.9 | +3.5% | 29.9 | +3.8% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| sendrecv 4M | 95.1 | 91.7 | +3.6% | 91.7 | +3.5% | 91.6 | +3.6% | 2.1% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| all_reduce 8 | 15.7 | 15.5 | +1.1% | 15.5 | +1.5% | 15.1 | +3.6% | 7.8% | same within noise |
| all_reduce 64 | 6.3 | 7.0 | -10.6% | 6.2 | +1.6% | 6.4 | -1.6% | 2.0% | node6101-c1 $\color{red}{\textbf{worse}}$ |
| all_reduce 1K | 6.3 | 6.7 | -5.8% | 6.1 | +4.2% | 6.2 | +1.6% | 5.2% | node6101-c1 **worse** |
| all_reduce 8K | 6.5 | 6.7 | -3.1% | 6.1 | +5.6% | 6.3 | +2.6% | 2.0% | node6101-c1 **worse**, node6102-c1 **better**, node6103-c1 **better** |
| all_reduce 64K | 6.6 | 6.8 | -3.0% | 6.3 | +5.0% | 6.4 | +4.0% | 6.6% | same within noise |
| all_reduce 1M | 21.4 | 20.3 | +5.4% | 20.3 | +5.4% | 20.3 | +5.4% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| all_reduce 4M | 38.7 | 37.1 | +4.0% | 37.0 | +4.3% | 37.0 | +4.4% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| all_gather 1K | 5.9 | 6.7 | -14.1% | 5.7 | +2.8% | 6.0 | -1.7% | 5.3% | node6101-c1 $\color{red}{\textbf{worse}}$ |
| all_gather 8K | 5.8 | 6.6 | -13.7% | 5.8 | +0.6% | 5.9 | -1.1% | 7.0% | node6101-c1 $\color{red}{\textbf{worse}}$ |
| all_gather 64K | 6.8 | 6.9 | -2.0% | 6.4 | +4.9% | 6.4 | +5.9% | 3.6% | node6102-c1 **better**, node6103-c1 **better** |
| all_gather 1M | 7.9 | 7.8 | +0.4% | 7.8 | +0.8% | 7.8 | +0.8% | 2.0% | same within noise |
| all_gather 4M | 16.5 | 16.2 | +2.2% | 16.1 | +2.6% | 16.1 | +2.4% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| reduce_scatter 1K | 10.8 | 10.3 | +4.3% | 10.2 | +5.6% | 10.2 | +5.0% | 3.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| reduce_scatter 8K | 10.8 | 10.4 | +4.0% | 10.3 | +5.2% | 10.3 | +4.9% | 3.9% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| reduce_scatter 64K | 11.9 | 11.4 | +4.5% | 11.4 | +4.5% | 11.4 | +4.2% | 2.9% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| reduce_scatter 1M | 12.8 | 12.4 | +2.9% | 12.4 | +3.4% | 12.4 | +3.4% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| reduce_scatter 4M | 19.8 | 19.2 | +3.2% | 19.1 | +3.4% | 19.1 | +3.4% | 2.5% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| broadcast 8 | 6.6 | 6.5 | +0.5% | 6.4 | +2.03% | 6.4 | +2.03% | 2.0% | node6102-c1 **better**, node6103-c1 **better** |
| broadcast 64 | 7.9 | 7.7 | +1.7% | 7.8 | +0.8% | 7.8 | +1.3% | 2.0% | same within noise |
| broadcast 1K | 7.8 | 7.6 | +2.6% | 7.7 | +1.3% | 7.7 | +1.3% | 2.0% | node6101-c1 **better** |
| broadcast 8K | 8.9 | 8.8 | +0.7% | 9.0 | -0.7% | 9.0 | -1.1% | 2.0% | same within noise |
| broadcast 64K | 15.7 | 15.9 | -0.8% | 15.7 | +0.0% | 15.8 | -0.4% | 2.0% | same within noise |
| broadcast 1M | 39.2 | 39.1 | +0.3% | 39.1 | +0.3% | 39.0 | +0.4% | 2.3% | same within noise |
| broadcast 4M | 66.3 | 65.9 | +0.7% | 65.9 | +0.6% | 65.9 | +0.7% | 2.0% | same within noise |
| alltoall 1K | 5.7 | 5.9 | -2.3% | 5.6 | +2.3% | 5.7 | +0.6% | 3.8% | same within noise |
| alltoall 8K | 7.2 | 6.9 | +4.6% | 6.7 | +6.5% | 6.8 | +6.0% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| alltoall 64K | 12.3 | 11.7 | +4.3% | 11.7 | +4.9% | 11.7 | +4.6% | 2.9% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| alltoall 1M | 13.5 | 12.8 | +4.7% | 12.8 | +5.0% | 12.8 | +5.0% | 2.8% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| alltoall 4M | 21.5 | 20.8 | +3.4% | 20.8 | +3.3% | 20.7 | +3.7% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |

Forced settings (`NCCL_PROTO=LL`, `NCCL_ALGO=Ring NCCL_PROTO=LL`, `NCCL_ALGO=Tree NCCL_PROTO=LL`):

| test | node6100-c1 | node6101-c1 | change | node6102-c1 | change | node6103-c1 | change | noise level | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sendrecv 8, LL | 7.4 | 7.0 | +5.4% | 7.0 | +5.4% | 7.2 | +2.7% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| sendrecv 64, LL | 8.0 | 8.0 | +0.0% | 8.1 | -1.2% | 8.0 | +0.0% | 4.5% | same within noise |
| sendrecv 1K, LL | 8.5 | 7.8 | +8.2% | 7.9 | +7.1% | 8.1 | +4.7% | 3.2% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| sendrecv 8K, LL | 10.1 | 9.8 | +3.0% | 9.8 | +3.0% | 9.9 | +1.98% | 2.0% | node6101-c1 **better**, node6102-c1 **better** |
| sendrecv 64K, LL | 14.5 | 14.0 | +3.4% | 13.9 | +4.1% | 14.0 | +3.4% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| sendrecv 1M, LL | 31.0 | 29.9 | +3.5% | 29.9 | +3.5% | 29.9 | +3.5% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| sendrecv 4M, LL | 94.8 | 91.5 | +3.5% | 91.7 | +3.3% | 91.6 | +3.4% | 2.1% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| all_reduce 8, LL | 16.3 | 15.8 | +3.1% | 16.1 | +1.2% | 16.0 | +1.8% | 4.6% | same within noise |
| all_reduce 64, LL | 6.6 | 6.2 | +6.1% | 6.2 | +6.1% | 6.3 | +4.5% | 3.6% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| all_reduce 1K, LL | 6.6 | 6.1 | +7.6% | 6.1 | +7.6% | 5.9 | +10.6% | 6.7% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 $\color{red}{\textbf{better}}$ |
| all_reduce 8K, LL | 6.4 | 6.1 | +4.7% | 6.1 | +4.7% | 6.1 | +4.7% | 6.6% | same within noise |
| all_reduce 64K, LL | 6.6 | 6.3 | +4.5% | 6.2 | +6.1% | 6.2 | +6.1% | 5.1% | node6102-c1 **better**, node6103-c1 **better** |
| all_reduce 1M, LL | 21.9 | 20.3 | +7.3% | 20.4 | +6.8% | 20.4 | +6.8% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| all_reduce 4M, LL | 38.8 | 37.1 | +4.4% | 37.2 | +4.1% | 37.1 | +4.4% | 2.3% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| all_gather 1K, LL | 6.1 | 7.0 | -14.8% | 5.6 | +8.2% | 5.8 | +4.9% | 7.0% | node6101-c1 $\color{red}{\textbf{worse}}$, node6102-c1 **better** |
| all_gather 8K, LL | 5.8 | 6.0 | -3.4% | 5.6 | +3.4% | 5.9 | -1.7% | 3.7% | same within noise |
| all_gather 64K, LL | 7.0 | 6.3 | +10.0% | 6.3 | +10.0% | 7.1 | -1.4% | 2.0% | node6101-c1 $\color{red}{\textbf{better}}$, node6102-c1 **better** |
| all_gather 1M, LL | 7.8 | 7.8 | +0.0% | 7.8 | +0.0% | 7.8 | +0.0% | 2.0% | same within noise |
| all_gather 4M, LL | 16.9 | 16.2 | +4.1% | 16.0 | +5.3% | 16.0 | +5.3% | 2.6% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| reduce_scatter 1K, LL | 10.6 | 10.3 | +2.8% | 10.1 | +4.7% | 10.2 | +3.8% | 3.0% | node6102-c1 **better**, node6103-c1 **better** |
| reduce_scatter 8K, LL | 10.6 | 10.4 | +1.9% | 10.2 | +3.8% | 10.3 | +2.8% | 2.0% | node6102-c1 **better**, node6103-c1 **better** |
| reduce_scatter 64K, LL | 11.8 | 11.4 | +3.4% | 11.3 | +4.2% | 11.3 | +4.2% | 2.9% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| reduce_scatter 1M, LL | 12.8 | 12.4 | +3.1% | 12.4 | +3.1% | 12.4 | +3.1% | 2.8% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| reduce_scatter 4M, LL | 19.7 | 19.1 | +3.05% | 19.2 | +2.5% | 19.1 | +3.05% | 3.0% | node6101-c1 **better**, node6103-c1 **better** |
| broadcast 8, LL | 6.8 | 6.5 | +4.4% | 6.5 | +4.4% | 6.5 | +4.4% | 3.6% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| broadcast 64, LL | 8.0 | 7.7 | +3.8% | 7.7 | +3.8% | 7.7 | +3.8% | 3.3% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| broadcast 1K, LL | 7.9 | 7.7 | +2.5% | 7.6 | +3.8% | 7.6 | +3.8% | 4.7% | same within noise |
| broadcast 8K, LL | 9.1 | 9.0 | +1.1% | 8.8 | +3.3% | 8.9 | +2.2% | 2.0% | node6102-c1 **better**, node6103-c1 **better** |
| broadcast 64K, LL | 15.8 | 15.8 | +0.0% | 15.7 | +0.6% | 15.9 | -0.6% | 2.6% | same within noise |
| broadcast 1M, LL | 20.6 | 20.4 | +1.0% | 20.3 | +1.5% | 20.3 | +1.5% | 2.0% | same within noise |
| broadcast 4M, LL | 37.0 | 36.0 | +2.7% | 36.0 | +2.7% | 36.0 | +2.7% | 2.6% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| alltoall 1K, LL | 5.8 | 6.5 | -12.1% | 5.5 | +5.2% | 5.5 | +5.2% | 2.0% | node6101-c1 $\color{red}{\textbf{worse}}$, node6102-c1 **better**, node6103-c1 **better** |
| alltoall 8K, LL | 7.4 | 6.9 | +6.8% | 6.7 | +9.5% | 6.7 | +9.5% | 4.9% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| alltoall 64K, LL | 12.2 | 11.8 | +3.3% | 11.6 | +4.9% | 11.7 | +4.1% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| alltoall 1M, LL | 13.4 | 12.8 | +4.5% | 12.8 | +4.5% | 12.8 | +4.5% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| alltoall 4M, LL | 21.8 | 20.9 | +4.1% | 20.6 | +5.5% | 20.7 | +5.0% | 2.5% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| sendrecv 8, Ring/LL | 18.2 | 7.0 | +61.5% | 7.2 | +60.4% | 7.7 | +57.7% | 2.0% | node6101-c1 $\color{red}{\textbf{better}}$, node6102-c1 $\color{red}{\textbf{better}}$, node6103-c1 $\color{red}{\textbf{better}}$ |
| sendrecv 64, Ring/LL | 7.3 | 8.1 | -11.0% | 8.0 | -9.6% | 8.0 | -9.6% | 3.3% | node6101-c1 $\color{red}{\textbf{worse}}$, node6102-c1 **worse**, node6103-c1 **worse** |
| sendrecv 1K, Ring/LL | 7.6 | 8.0 | -5.3% | 8.3 | -9.2% | 7.9 | -3.9% | 4.5% | node6101-c1 **worse**, node6102-c1 **worse** |
| sendrecv 8K, Ring/LL | 20.9 | 9.8 | +53.1% | 9.8 | +53.1% | 9.8 | +53.1% | 3.0% | node6101-c1 $\color{red}{\textbf{better}}$, node6102-c1 $\color{red}{\textbf{better}}$, node6103-c1 $\color{red}{\textbf{better}}$ |
| sendrecv 64K, Ring/LL | 24.9 | 13.9 | +44.2% | 13.9 | +44.2% | 14.0 | +43.8% | 2.0% | node6101-c1 $\color{red}{\textbf{better}}$, node6102-c1 $\color{red}{\textbf{better}}$, node6103-c1 $\color{red}{\textbf{better}}$ |
| sendrecv 1M, Ring/LL | 63.3 | 29.9 | +52.8% | 29.9 | +52.8% | 29.9 | +52.8% | 2.0% | node6101-c1 $\color{red}{\textbf{better}}$, node6102-c1 $\color{red}{\textbf{better}}$, node6103-c1 $\color{red}{\textbf{better}}$ |
| sendrecv 4M, Ring/LL | 192.0 | 91.7 | +52.2% | 91.8 | +52.2% | 91.5 | +52.3% | 2.0% | node6101-c1 $\color{red}{\textbf{better}}$, node6102-c1 $\color{red}{\textbf{better}}$, node6103-c1 $\color{red}{\textbf{better}}$ |
| all_reduce 8, Ring/LL | 14.3 | 13.8 | +3.5% | 13.5 | +5.6% | 14.1 | +1.4% | 2.7% | node6101-c1 **better**, node6102-c1 **better** |
| all_reduce 64, Ring/LL | 16.5 | 16.6 | -0.6% | 16.2 | +1.8% | 17.1 | -3.6% | 3.8% | same within noise |
| all_reduce 1K, Ring/LL | 22.2 | 21.7 | +2.3% | 21.1 | +5.0% | 22.5 | -1.4% | 2.5% | node6102-c1 **better** |
| all_reduce 8K, Ring/LL | 22.7 | 22.1 | +2.6% | 21.8 | +4.0% | 22.9 | -0.9% | 2.5% | node6101-c1 **better**, node6102-c1 **better** |
| all_reduce 64K, Ring/LL | 24.3 | 23.8 | +2.1% | 23.8 | +2.1% | 23.8 | +2.1% | 3.3% | same within noise |
| all_reduce 1M, Ring/LL | 37.0 | 35.5 | +4.1% | 35.4 | +4.3% | 35.7 | +3.5% | 2.3% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| all_reduce 4M, Ring/LL | 55.4 | 53.1 | +4.2% | 53.3 | +3.8% | 53.1 | +4.2% | 3.5% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| all_gather 1K, Ring/LL | 9.0 | 8.7 | +3.3% | 8.8 | +2.2% | 8.9 | +1.1% | 2.0% | node6101-c1 **better**, node6102-c1 **better** |
| all_gather 8K, Ring/LL | 9.2 | 8.7 | +5.4% | 8.8 | +4.3% | 8.8 | +4.3% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| all_gather 64K, Ring/LL | 10.8 | 10.4 | +3.7% | 10.5 | +2.8% | 10.4 | +3.7% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| all_gather 1M, Ring/LL | 16.4 | 15.6 | +4.9% | 15.6 | +4.9% | 15.6 | +4.9% | 2.6% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| all_gather 4M, Ring/LL | 22.7 | 22.0 | +3.1% | 22.1 | +2.6% | 22.1 | +2.6% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| reduce_scatter 1K, Ring/LL | 14.6 | 13.2 | +9.6% | 14.0 | +4.1% | 14.2 | +2.7% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| reduce_scatter 8K, Ring/LL | 15.2 | 13.7 | +9.9% | 14.2 | +6.6% | 14.3 | +5.9% | 2.7% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| reduce_scatter 64K, Ring/LL | 15.9 | 14.9 | +6.3% | 15.1 | +5.0% | 15.1 | +5.0% | 2.7% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| reduce_scatter 1M, Ring/LL | 16.6 | 16.2 | +2.4% | 16.2 | +2.4% | 16.2 | +2.4% | 2.6% | same within noise |
| reduce_scatter 4M, Ring/LL | 32.2 | 31.2 | +3.1% | 30.9 | +4.0% | 30.9 | +4.0% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| broadcast 8, Ring/LL | 6.6 | 6.4 | +3.0% | 6.5 | +1.5% | 6.4 | +3.0% | 3.6% | same within noise |
| broadcast 64, Ring/LL | 7.9 | 7.5 | +5.1% | 7.7 | +2.5% | 7.6 | +3.8% | 5.8% | same within noise |
| broadcast 1K, Ring/LL | 7.9 | 7.4 | +6.3% | 7.8 | +1.3% | 7.6 | +3.8% | 2.0% | node6101-c1 **better**, node6103-c1 **better** |
| broadcast 8K, Ring/LL | 9.3 | 8.9 | +4.3% | 8.8 | +5.4% | 8.8 | +5.4% | 4.2% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| broadcast 64K, Ring/LL | 15.9 | 15.7 | +1.3% | 15.8 | +0.6% | 15.8 | +0.6% | 2.0% | same within noise |
| broadcast 1M, Ring/LL | 20.5 | 20.3 | +1.0% | 20.2 | +1.5% | 20.2 | +1.5% | 3.0% | same within noise |
| broadcast 4M, Ring/LL | 36.6 | 36.1 | +1.4% | 36.1 | +1.4% | 36.0 | +1.6% | 2.8% | same within noise |
| alltoall 1K, Ring/LL | 5.7 | 5.6 | +1.8% | 6.6 | -15.8% | 5.6 | +1.8% | 7.2% | node6102-c1 $\color{red}{\textbf{worse}}$ |
| alltoall 8K, Ring/LL | 7.3 | 6.8 | +6.8% | 6.7 | +8.2% | 6.7 | +8.2% | 3.5% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| alltoall 64K, Ring/LL | 12.4 | 11.6 | +6.5% | 11.7 | +5.6% | 11.7 | +5.6% | 2.9% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| alltoall 1M, Ring/LL | 13.7 | 12.8 | +6.6% | 12.8 | +6.6% | 12.8 | +6.6% | 2.8% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| alltoall 4M, Ring/LL | 21.6 | 20.7 | +4.2% | 20.8 | +3.7% | 20.7 | +4.2% | 2.5% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| sendrecv 8, Tree/LL | 7.5 | 7.1 | +5.3% | 7.1 | +5.3% | 7.1 | +5.3% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| sendrecv 64, Tree/LL | 8.4 | 8.2 | +2.4% | 8.5 | -1.2% | 8.3 | +1.2% | 2.0% | node6101-c1 **better** |
| sendrecv 1K, Tree/LL | 8.0 | 8.2 | -2.5% | 8.0 | +0.0% | 8.2 | -2.5% | 3.2% | same within noise |
| sendrecv 8K, Tree/LL | 10.2 | 9.8 | +3.9% | 9.8 | +3.9% | 9.8 | +3.9% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| sendrecv 64K, Tree/LL | 14.3 | 13.9 | +2.8% | 13.9 | +2.8% | 13.9 | +2.8% | 2.7% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| sendrecv 1M, Tree/LL | 31.3 | 29.9 | +4.5% | 29.9 | +4.5% | 29.9 | +4.5% | 2.3% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| sendrecv 4M, Tree/LL | 95.5 | 91.7 | +4.0% | 91.7 | +4.0% | 91.5 | +4.2% | 2.2% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| all_reduce 8, Tree/LL | 16.2 | 15.7 | +3.1% | 15.1 | +6.8% | 15.1 | +6.8% | 5.2% | node6102-c1 **better**, node6103-c1 **better** |
| all_reduce 64, Tree/LL | 16.3 | 15.6 | +4.3% | 14.8 | +9.2% | 14.8 | +9.2% | 6.5% | node6102-c1 **better**, node6103-c1 **better** |
| all_reduce 1K, Tree/LL | 17.7 | 16.8 | +5.1% | 16.0 | +9.6% | 16.1 | +9.0% | 5.6% | node6102-c1 **better**, node6103-c1 **better** |
| all_reduce 8K, Tree/LL | 24.9 | 24.0 | +3.6% | 23.6 | +5.2% | 24.1 | +3.2% | 4.9% | node6102-c1 **better** |
| all_reduce 64K, Tree/LL | 21.0 | 20.0 | +4.8% | 20.2 | +3.8% | 20.1 | +4.3% | 3.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| all_reduce 1M, Tree/LL | 37.5 | 36.4 | +2.9% | 36.4 | +2.9% | 36.4 | +2.9% | 2.3% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| all_reduce 4M, Tree/LL | 83.5 | 79.9 | +4.3% | 80.0 | +4.2% | 80.0 | +4.2% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| all_gather 1K, Tree/LL | 9.2 | 8.6 | +6.5% | 8.9 | +3.3% | 8.7 | +5.4% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| all_gather 8K, Tree/LL | 9.0 | 8.8 | +2.2% | 9.0 | +0.0% | 8.9 | +1.1% | 2.0% | node6101-c1 **better** |
| all_gather 64K, Tree/LL | 11.1 | 10.4 | +6.3% | 10.7 | +3.6% | 10.5 | +5.4% | 3.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| all_gather 1M, Tree/LL | 16.0 | 15.8 | +1.2% | 15.6 | +2.5% | 15.6 | +2.5% | 2.6% | same within noise |
| all_gather 4M, Tree/LL | 22.6 | 22.0 | +2.7% | 22.0 | +2.7% | 22.1 | +2.2% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| reduce_scatter 1K, Tree/LL | 25.5 | 23.7 | +7.1% | 23.5 | +7.8% | 23.5 | +7.8% | 2.9% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| reduce_scatter 8K, Tree/LL | 25.1 | 23.9 | +4.8% | 23.6 | +6.0% | 23.6 | +6.0% | 3.3% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| reduce_scatter 64K, Tree/LL | 25.6 | 24.6 | +3.9% | 24.5 | +4.3% | 24.4 | +4.7% | 2.8% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| reduce_scatter 1M, Tree/LL | 27.8 | 27.1 | +2.5% | 26.9 | +3.2% | 27.0 | +2.9% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| reduce_scatter 4M, Tree/LL | 38.9 | 37.4 | +3.9% | 37.4 | +3.9% | 37.3 | +4.1% | 2.3% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| broadcast 8, Tree/LL | 9.7 | 9.3 | +4.1% | 9.1 | +6.2% | 9.4 | +3.09% | 3.1% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| broadcast 64, Tree/LL | 9.5 | 9.2 | +3.2% | 9.0 | +5.3% | 9.3 | +2.1% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| broadcast 1K, Tree/LL | 9.4 | 9.1 | +3.2% | 9.0 | +4.3% | 9.2 | +2.1% | 3.1% | node6101-c1 **better**, node6102-c1 **better** |
| broadcast 8K, Tree/LL | 10.2 | 9.9 | +2.9% | 9.6 | +5.9% | 10.0 | +2.0% | 3.0% | node6102-c1 **better** |
| broadcast 64K, Tree/LL | 27.0 | 26.6 | +1.5% | 26.1 | +3.3% | 26.4 | +2.2% | 2.4% | node6102-c1 **better** |
| broadcast 1M, Tree/LL | 39.6 | 39.1 | +1.3% | 39.0 | +1.5% | 38.9 | +1.8% | 2.3% | same within noise |
| broadcast 4M, Tree/LL | 67.3 | 65.9 | +2.1% | 66.0 | +1.9% | 65.7 | +2.4% | 2.2% | node6103-c1 **better** |
| alltoall 1K, Tree/LL | 6.0 | 6.0 | +0.0% | 5.6 | +6.7% | 6.1 | -1.7% | 3.8% | node6102-c1 **better** |
| alltoall 8K, Tree/LL | 7.0 | 6.7 | +4.3% | 6.9 | +1.4% | 6.8 | +2.9% | 2.0% | node6101-c1 **better**, node6103-c1 **better** |
| alltoall 64K, Tree/LL | 12.1 | 11.6 | +4.1% | 11.8 | +2.5% | 11.8 | +2.5% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| alltoall 1M, Tree/LL | 13.2 | 12.8 | +3.0% | 12.9 | +2.3% | 12.8 | +3.0% | 2.8% | node6101-c1 **better**, node6103-c1 **better** |
| alltoall 4M, Tree/LL | 21.4 | 20.8 | +2.8% | 20.8 | +2.8% | 20.8 | +2.8% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |

What the setup and logs show for the rows outside noise:

- **Default (node6101-c1 16 rows better by 2.2-5.4%, node6102-c1 20 rows, node6103-c1 17 rows, all better by 2.0-6.5%).** The rows are sendrecv (1M, 4M; on node6102-c1 also 64 B, 1K, 64K), all_reduce (8K, 1M, 4M), all_gather (64K, 4M), reduce_scatter (all sizes), broadcast 8 B and alltoall (8K-4M). The three default runs of node6100-c1 vary more (up to 2.9 µs at one point) than those of node6102-c1 (0.8 µs) and node6103-c1 (0.6 µs). All three nodes load the same librccl file, use the same transport inside the node (P2P/IPC) and the same RCCL path (section 7). Measured differences: amdgpu driver, PSP firmware and the libionic message. node6101-c1 has the driver and PSP firmware of node6100-c1 and is also faster. Deduction: the driver and PSP firmware do not cause the 2-6%. node6101-c1 has no libionic message, like node6102-c1 and node6103-c1. The cause is not known.
- **Default, node6101-c1, 5 rows worse (all_reduce 64 B, 1K, 8K; all_gather 1K, 8K; -3.1% to -14.1%).** Default run 2 of node6101-c1 is slower at small sizes: all_reduce 64 B-64K 7.6-8.3 µs (runs 1 and 3: 6.0-6.5 µs), all_gather 1K-64K 7.9-8.3 µs (runs 1 and 3: 5.7-6.4 µs). The mean of the 3 runs includes run 2. Deduction: one slower default run, not a slower node.
- **Ring/LL sendrecv at 8 B and 8K-4M (all three nodes 43.8-61.5% better).** On node6101-c1, node6102-c1 and node6103-c1 Ring/LL sendrecv takes the default time (node6101-c1 4M: 91.7 µs Ring/LL, 91.7 µs default mean; (node6102-c1 4M: 91.8 µs Ring/LL, 91.7 µs default mean). On node6100-c1 it takes 1.7-2.5 times the default time (4M: 192.0 vs 95.1 µs). All four nodes log P2P/IPC for this run (1,744 lines each). Deduction: the slow Ring/LL sendrecv is a property of the node6100-c1 run; the same Rocky 8 builds do not show it on node6101-c1, node6102-c1 and node6103-c1. node6101-c1 has the driver and PSP firmware of node6100-c1, so these do not cause it. The cause is not known.
- **Ring/LL sendrecv 64 B (all three nodes) and 1K (node6101-c1, node6102-c1), worse by 5.3-11.0%.** At these two sizes node6100-c1 Ring/LL is faster than its own default (64 B: 7.3 vs 8.1 µs). On the new nodes Ring/LL is about the default time (node6102-c1 64 B: 8.0 µs Ring/LL, 7.9 µs default; node6101-c1 64 B: 8.1 µs Ring/LL, 8.1 µs default mean).
- **alltoall 1K, Ring/LL, node6102-c1 (-15.8%, 6.6 vs 5.7 µs).** One run. The other alltoall 1K values of node6102-c1 are 5.4-5.8 µs (default runs 5.6 / 5.8 / 5.4, LL 5.5, Tree/LL 5.6). Deduction: a single-run outlier.
- **node6101-c1, LL, all_gather 1K (-14.8%, 7.0 vs 6.1 µs) and alltoall 1K (-12.1%, 6.5 vs 5.8 µs).** One run each. The three default runs of node6101-c1 at the same points: all_gather 1K 5.7 / 8.3 / 6.2 µs, alltoall 1K 5.6 / 5.5 / 6.5 µs. Deduction: run-to-run variation at 1K, not a slower node.
- **Other forced rows:** LL, Ring/LL and Tree/LL are better on all three new nodes by 2.1-10.6% in most rows, the same direction as the default rows.

## 7. 1-node "why" runs

node6100-c1: 2026-12-02 13:59-14:01 EST, `rccl/why_1node_20261202_185926/`. node6101-c1: 2026-12-11 23:08-23:11 EST, `rccl/why_1node_20261212_040819/`. node6102-c1: 2026-12-10 13:30-13:34 EST, `rccl/why_1node_20261210_183036/`. node6103-c1: 2026-12-10 13:30-13:34 EST, `rccl/why_1node_20261210_183016/`.

### 7.1 Debug runs (rank 0, `NCCL_DEBUG=INFO`)

The debug part of `digest.txt` is identical on all four nodes.

| test | node6100-c1 | node6101-c1 | node6102-c1 | node6103-c1 | verdict |
|---|---|---|---|---|---|
| all_reduce, DDA-IPC calls | 205 | 205 | 205 | 205 | same |
| all_reduce 8 B | TREE/LL, 13 calls | TREE/LL, 13 calls | TREE/LL, 13 calls | TREE/LL, 13 calls | same |
| all_gather, DDA-IPC calls | 169 (49 Direct) | 169 (49 Direct) | 169 (49 Direct) | 169 (49 Direct) | same |
| alltoall, DDA-IPC calls | 169 (49 Direct) | 169 (49 Direct) | 169 (49 Direct) | 169 (49 Direct) | same |
| broadcast | RING/LL up to 256 KB, RING/SIMPLE at 512 KB and 1 MB | same | same | same | same |

### 7.2 Timing, µs per call (one run each)

Logs: node6101-c1 `rccl/rccl_2node_why1n_default_20261212_040906` and `rccl/rccl_2node_why1n_nodda_20261212_041000`; node6102-c1 `rccl/rccl_2node_why1n_default_20261210_183130` and `rccl/rccl_2node_why1n_nodda_20261210_183251`; node6103-c1 `rccl/rccl_2node_why1n_default_20261210_183119` and `rccl/rccl_2node_why1n_nodda_20261210_183231`. Values: out-of-place time in the rccl-tests logs (`*_ppn8_np8.log`).

Default:

| test | node6100-c1 | node6101-c1 | change | node6102-c1 | change | node6103-c1 | change | noise level | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sendrecv 8, default | 7.36 | 7.28 | +1.1% | 7.06 | +4.1% | 7.17 | +2.6% | 3.4% | node6102-c1 **better** |
| sendrecv 64, default | 8.16 | 8.11 | +0.6% | 7.93 | +2.8% | 8.03 | +1.6% | 2.0% | node6102-c1 **better** |
| sendrecv 1K, default | 8.13 | 8.13 | +0.0% | 8.04 | +1.1% | 8.16 | -0.4% | 3.2% | same within noise |
| sendrecv 8K, default | 10.12 | 10.03 | +0.9% | 9.99 | +1.3% | 9.83 | +2.9% | 3.0% | same within noise |
| sendrecv 64K, default | 14.12 | 14.11 | +0.1% | 13.94 | +1.3% | 13.96 | +1.1% | 2.7% | same within noise |
| sendrecv 1M, default | 31.30 | 30.00 | +4.2% | 29.89 | +4.5% | 29.90 | +4.5% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| sendrecv 4M, default | 95.72 | 91.67 | +4.2% | 91.58 | +4.3% | 91.64 | +4.3% | 2.1% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| all_reduce 8, default | 15.86 | 15.52 | +2.1% | 14.81 | +6.6% | 14.95 | +5.7% | 7.8% | same within noise |
| all_reduce 64, default | 6.00 | 6.13 | -2.2% | 6.33 | -5.5% | 5.95 | +0.8% | 2.0% | node6101-c1 **worse**, node6102-c1 **worse** |
| all_reduce 1K, default | 6.56 | 6.03 | +8.1% | 6.25 | +4.7% | 5.81 | +11.4% | 5.2% | node6101-c1 **better**, node6103-c1 $\color{red}{\textbf{better}}$ |
| all_reduce 8K, default | 6.31 | 6.18 | +2.1% | 6.46 | -2.4% | 6.14 | +2.7% | 2.0% | node6101-c1 **better**, node6102-c1 **worse**, node6103-c1 **better** |
| all_reduce 64K, default | 6.67 | 6.27 | +6.0% | 6.62 | +0.7% | 6.25 | +6.3% | 6.6% | same within noise |
| all_reduce 1M, default | 21.25 | 20.39 | +4.0% | 20.38 | +4.1% | 20.38 | +4.1% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| all_reduce 4M, default | 38.73 | 36.90 | +4.7% | 37.05 | +4.3% | 37.12 | +4.2% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| all_gather 1K, default | 5.84 | 5.87 | -0.5% | 5.91 | -1.2% | 5.82 | +0.3% | 5.3% | same within noise |
| all_gather 8K, default | 5.69 | 5.76 | -1.2% | 5.71 | -0.4% | 5.93 | -4.2% | 7.0% | same within noise |
| all_gather 64K, default | 6.64 | 6.46 | +2.7% | 6.32 | +4.8% | 6.46 | +2.7% | 3.6% | node6102-c1 **better** |
| all_gather 1M, default | 8.08 | 7.80 | +3.5% | 7.79 | +3.6% | 7.82 | +3.2% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| all_gather 4M, default | 16.31 | 16.20 | +0.7% | 15.98 | +2.02% | 16.05 | +1.6% | 2.0% | node6102-c1 **better** |
| reduce_scatter 1K, default | 10.80 | 10.24 | +5.2% | 10.16 | +5.9% | 10.20 | +5.6% | 3.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| reduce_scatter 8K, default | 10.83 | 10.35 | +4.4% | 10.25 | +5.4% | 10.25 | +5.4% | 3.9% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| reduce_scatter 64K, default | 11.91 | 11.26 | +5.5% | 11.33 | +4.9% | 11.31 | +5.0% | 2.9% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| reduce_scatter 1M, default | 12.92 | 12.36 | +4.3% | 12.47 | +3.5% | 12.40 | +4.0% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| reduce_scatter 4M, default | 20.16 | 19.20 | +4.8% | 19.20 | +4.8% | 19.18 | +4.9% | 2.5% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| broadcast 8, default | 6.46 | 6.54 | -1.2% | 6.40 | +0.9% | 6.41 | +0.8% | 2.0% | same within noise |
| broadcast 64, default | 7.84 | 7.82 | +0.3% | 7.59 | +3.2% | 7.97 | -1.7% | 2.0% | node6102-c1 **better** |
| broadcast 1K, default | 8.03 | 7.87 | +1.99% | 7.63 | +5.0% | 8.43 | -5.0% | 2.0% | node6102-c1 **better**, node6103-c1 **worse** |
| broadcast 8K, default | 9.16 | 9.15 | +0.1% | 8.85 | +3.4% | 9.04 | +1.3% | 2.0% | node6102-c1 **better** |
| broadcast 64K, default | 15.74 | 15.95 | -1.3% | 15.79 | -0.3% | 15.79 | -0.3% | 2.0% | same within noise |
| broadcast 1M, default | 38.96 | 38.96 | +0.0% | 38.97 | -0.0% | 39.06 | -0.3% | 2.3% | same within noise |
| broadcast 4M, default | 65.89 | 65.82 | +0.1% | 65.85 | +0.1% | 65.84 | +0.1% | 2.0% | same within noise |
| alltoall 1K, default | 5.60 | 5.33 | +4.8% | 5.63 | -0.5% | 5.62 | -0.4% | 3.8% | node6101-c1 **better** |
| alltoall 8K, default | 7.45 | 6.79 | +8.9% | 6.75 | +9.4% | 6.81 | +8.6% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| alltoall 64K, default | 12.27 | 11.63 | +5.2% | 11.76 | +4.2% | 11.79 | +3.9% | 2.9% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| alltoall 1M, default | 13.64 | 12.91 | +5.4% | 12.85 | +5.8% | 12.83 | +5.9% | 2.8% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |
| alltoall 4M, default | 21.43 | 20.92 | +2.4% | 20.82 | +2.8% | 20.80 | +2.9% | 2.0% | node6101-c1 **better**, node6102-c1 **better**, node6103-c1 **better** |

`RCCL_DDA_ENABLE=0`:

| test | node6100-c1 | node6101-c1 | change | node6102-c1 | change | node6103-c1 | change | noise level | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sendrecv 8, RCCL_DDA_ENABLE=0 | 7.70 | 7.03 | +8.7% | 7.24 | +6.0% | 7.69 | +0.1% | 7.8% * | node6101-c1 **better** |
| sendrecv 64, RCCL_DDA_ENABLE=0 | 8.38 | 7.82 | +6.7% | 8.12 | +3.1% | 8.04 | +4.1% | 7.8% * | same within noise |
| sendrecv 1K, RCCL_DDA_ENABLE=0 | 8.04 | 8.08 | -0.5% | 8.22 | -2.2% | 8.17 | -1.6% | 7.8% * | same within noise |
| sendrecv 8K, RCCL_DDA_ENABLE=0 | 10.41 | 9.72 | +6.6% | 10.02 | +3.7% | 9.96 | +4.3% | 7.8% * | same within noise |
| sendrecv 64K, RCCL_DDA_ENABLE=0 | 14.44 | 13.85 | +4.1% | 14.02 | +2.9% | 14.03 | +2.8% | 7.8% * | same within noise |
| sendrecv 1M, RCCL_DDA_ENABLE=0 | 31.05 | 29.84 | +3.9% | 29.90 | +3.7% | 29.93 | +3.6% | 7.8% * | same within noise |
| sendrecv 4M, RCCL_DDA_ENABLE=0 | 95.12 | 91.48 | +3.8% | 91.74 | +3.6% | 91.59 | +3.7% | 7.8% * | same within noise |
| all_reduce 8, RCCL_DDA_ENABLE=0 | 15.54 | 16.34 | -5.1% | 15.13 | +2.6% | 15.73 | -1.2% | 7.8% * | same within noise |
| all_reduce 64, RCCL_DDA_ENABLE=0 | 15.28 | 16.32 | -6.8% | 14.77 | +3.3% | 15.34 | -0.4% | 7.8% * | same within noise |
| all_reduce 1K, RCCL_DDA_ENABLE=0 | 16.95 | 17.52 | -3.4% | 16.15 | +4.7% | 16.83 | +0.7% | 7.8% * | same within noise |
| all_reduce 8K, RCCL_DDA_ENABLE=0 | 25.23 | 24.13 | +4.4% | 23.73 | +5.9% | 23.90 | +5.3% | 7.8% * | same within noise |
| all_reduce 64K, RCCL_DDA_ENABLE=0 | 26.84 | 23.88 | +11.0% | 23.78 | +11.4% | 23.78 | +11.4% | 7.8% * | node6101-c1 $\color{red}{\textbf{better}}$, node6102-c1 $\color{red}{\textbf{better}}$, node6103-c1 $\color{red}{\textbf{better}}$ |
| all_reduce 1M, RCCL_DDA_ENABLE=0 | 37.11 | 35.51 | +4.3% | 35.51 | +4.3% | 35.55 | +4.2% | 7.8% * | same within noise |
| all_reduce 4M, RCCL_DDA_ENABLE=0 | 66.85 | 63.90 | +4.4% | 63.71 | +4.7% | 63.74 | +4.7% | 7.8% * | same within noise |
| all_gather 1K, RCCL_DDA_ENABLE=0 | 8.92 | 8.91 | +0.1% | 8.85 | +0.8% | 8.72 | +2.2% | 7.8% * | same within noise |
| all_gather 8K, RCCL_DDA_ENABLE=0 | 8.93 | 8.83 | +1.1% | 8.84 | +1.0% | 8.83 | +1.1% | 7.8% * | same within noise |
| all_gather 64K, RCCL_DDA_ENABLE=0 | 10.85 | 10.55 | +2.8% | 10.52 | +3.0% | 10.35 | +4.6% | 7.8% * | same within noise |
| all_gather 1M, RCCL_DDA_ENABLE=0 | 15.82 | 15.72 | +0.6% | 15.65 | +1.1% | 15.64 | +1.1% | 7.8% * | same within noise |
| all_gather 4M, RCCL_DDA_ENABLE=0 | 22.27 | 21.88 | +1.8% | 21.91 | +1.6% | 21.89 | +1.7% | 7.8% * | same within noise |
| reduce_scatter 1K, RCCL_DDA_ENABLE=0 | 14.79 | 13.91 | +5.9% | 13.41 | +9.3% | 15.01 | -1.5% | 7.8% * | node6102-c1 **better** |
| reduce_scatter 8K, RCCL_DDA_ENABLE=0 | 14.77 | 14.26 | +3.5% | 13.96 | +5.5% | 15.38 | -4.1% | 7.8% * | same within noise |
| reduce_scatter 64K, RCCL_DDA_ENABLE=0 | 15.88 | 14.95 | +5.9% | 15.16 | +4.5% | 15.88 | +0.0% | 7.8% * | same within noise |
| reduce_scatter 1M, RCCL_DDA_ENABLE=0 | 17.02 | 16.14 | +5.2% | 16.14 | +5.2% | 16.61 | +2.4% | 7.8% * | same within noise |
| reduce_scatter 4M, RCCL_DDA_ENABLE=0 | 32.36 | 31.14 | +3.8% | 31.31 | +3.2% | 31.34 | +3.2% | 7.8% * | same within noise |
| broadcast 8, RCCL_DDA_ENABLE=0 | 6.42 | 6.50 | -1.2% | 6.41 | +0.2% | 6.48 | -0.9% | 7.8% * | same within noise |
| broadcast 64, RCCL_DDA_ENABLE=0 | 8.00 | 7.64 | +4.5% | 7.56 | +5.5% | 7.80 | +2.5% | 7.8% * | same within noise |
| broadcast 1K, RCCL_DDA_ENABLE=0 | 7.59 | 7.54 | +0.7% | 7.62 | -0.4% | 7.75 | -2.1% | 7.8% * | same within noise |
| broadcast 8K, RCCL_DDA_ENABLE=0 | 9.37 | 8.68 | +7.4% | 8.89 | +5.1% | 9.00 | +3.9% | 7.8% * | same within noise |
| broadcast 64K, RCCL_DDA_ENABLE=0 | 16.01 | 15.76 | +1.6% | 16.06 | -0.3% | 16.00 | +0.1% | 7.8% * | same within noise |
| broadcast 1M, RCCL_DDA_ENABLE=0 | 39.03 | 39.14 | -0.3% | 39.00 | +0.1% | 38.85 | +0.5% | 7.8% * | same within noise |
| broadcast 4M, RCCL_DDA_ENABLE=0 | 66.45 | 66.04 | +0.6% | 65.90 | +0.8% | 65.69 | +1.1% | 7.8% * | same within noise |
| alltoall 1K, RCCL_DDA_ENABLE=0 | 9.35 | 8.80 | +5.9% | 8.98 | +4.0% | 8.87 | +5.1% | 7.8% * | same within noise |
| alltoall 8K, RCCL_DDA_ENABLE=0 | 9.27 | 9.02 | +2.7% | 9.06 | +2.3% | 8.92 | +3.8% | 7.8% * | same within noise |
| alltoall 64K, RCCL_DDA_ENABLE=0 | 11.03 | 10.55 | +4.4% | 10.76 | +2.4% | 10.53 | +4.5% | 7.8% * | same within noise |
| alltoall 1M, RCCL_DDA_ENABLE=0 | 16.08 | 15.65 | +2.7% | 15.67 | +2.5% | 15.64 | +2.7% | 7.8% * | same within noise |
| alltoall 4M, RCCL_DDA_ENABLE=0 | 22.84 | 21.93 | +4.0% | 21.90 | +4.1% | 21.94 | +3.9% | 7.8% * | same within noise |

- Default: node6101-c1 18 rows outside noise (17 better by 2.1-8.9%, 1 worse: all_reduce 64 B -2.2%). node6102-c1 23 rows outside noise (21 better, 2 worse: all_reduce 64 B -5.5%, all_reduce 8K -2.4%). node6103-c1 17 rows (16 better, 1 worse: broadcast 1K -5.0%). The better rows are the same pattern as section 6.
- **all_reduce 1K, default, node6103-c1 (+11.4%, 5.81 vs 6.56 µs).** One run. In section 6 the same point is same within noise (+1.6%). Deduction: a single-run difference.
- **all_reduce 64K, `RCCL_DDA_ENABLE=0` (node6101-c1 +11.0%, 23.88 µs; node6102-c1 and node6103-c1 +11.4%, 23.78 vs 26.84 µs).** node6102-c1 and node6103-c1 give the same value, node6101-c1 a value 0.10 µs higher. Deduction: the node6100-c1 value is the outlier. One run each; the cause is not known.
- **reduce_scatter 1K, `RCCL_DDA_ENABLE=0`, node6102-c1 (+9.3%, 13.41 vs 14.79 µs).** One run; 1.5 percentage points above the 7.8% limit.
- **sendrecv 8 B, `RCCL_DDA_ENABLE=0`, node6101-c1 (+8.7%, 7.03 vs 7.70 µs).** One run; 0.9 percentage points above the 7.8% limit.
- With DDA on or off, the four nodes take the same RCCL path (section 7.1).
