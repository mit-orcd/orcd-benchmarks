# ROCm 10.2, 1 node: node6100 (Rocky Linux 8) vs node6101 (Ubuntu 24.04)

node6100: Rocky Linux 8.10 container `node6100-c1` on the node6100 host, Slurm jobs, 2026-12-01 and 2026-12-02. Results `results/rocky8-rocm10.2/node6100/`, logs `logs/node6100/rocky8-rocm10.2/`. node6101: Ubuntu 24.04 host, run over ssh on 2026-11-30. Results `results/rocm-10.2/node6101/`, logs `logs/node6101/rocm10.2/`. Both use ROCm 10.2.0 and the same test scripts and settings. The two nodes have the same hardware model but different physical GPUs. All times are US Eastern (EST).

## Summary

- **MX GEMM check:** 7 of 7 cases PASS on both nodes. Speed: 4 cases same within noise. 3 differ, node6100 better: MXFP8 +3.6%, MXBF8 +4.3%, MXFP4 +4.1%.
- **RVS sweep:** 40 of 72 rows same within noise, 32 differ. node6100 is better by 2.6-5.4% in 27 fp8, bf8, fp16 and bf16 rows and in fp4 N = 1 (+2.7%). node6100 is worse in fp4 at N = 3, 4, 5 and 8 (-3.4% to -14.9%). fp4, fp6, bf6, fp32 and fp64 are same within noise at all other points.
- **FP4, one process per GPU:** sum +1.9%, same within noise. One process for 8 GPUs: -3.6%, differs.
- **RCCL bandwidth:** 70 of 70 default rows and 56 of 56 config rows same within noise.
- **RCCL latency:** default settings: 18 of 36 points same within noise, 18 differ, all with node6100 slower (-2.6% to -6.4%). Forced settings: 33 of 108 same, 75 differ. `NCCL_ALGO=Ring NCCL_PROTO=LL` sendrecv is 1.8-2.5 times slower on node6100 at 8 B and 8K-4M.
- **Why runs:** the debug logs show the same RCCL path on both nodes (DDA-IPC for all_reduce, all_gather, alltoall). Timing, default: 14 of 36 same, 22 differ (21 of them node6100 slower). `RCCL_DDA_ENABLE=0`: 34 of 36 same.
- **rocHPL:** 8 of 8 rows differ, node6100 better by 2.1-4.3%.
- **Setup:** same GPU model, NUMA layout, kernel, amdgpu driver, GPU firmware and ROCm 10.2 library files. Different: OS and glibc, launch (Slurm container vs ssh), builds of RVS, rccl-tests, Open MPI, UCX and rocHPL, and the network seen by RCCL. The container sets no CPU or memory limit.
- **2 nodes over Pollara (section 8):** no comparison is possible. The Ubuntu ROCm 10.2 2-node tests were not run (the Ubuntu result files say "pending: 2-node tests not run yet"). Rocky 8 (node6100-c1 + node6101-c1, upstream rdma-core 66.0 ionic provider, RCCL `NCCL_NET=IB`): all_reduce peak 264.8 GB/s at 16 ranks, sendrecv 8 B 32.5 µs with 1 GPU per node. Failed on Rocky 8: RCCL default IB-CAST transport, all_gather and broadcast bandwidth, OSU, rocHPL 16 GPUs; the cause is the missing AMD `libionic` (details in [`rocky8-network-check.md`](rocky8-network-check.md)).
- **Causes:** for the compute rows (MX, RVS) the same library files run on one GPU without MPI. Deduction: a difference of the GPUs, not of the OS. For the latency rows the RCCL path and transport are the same; the cause of the 3-6% is not known. For rocHPL the FP64 GEMM rate is the same on both nodes; the cause is not known.

## Noise rule

Change = (node6100 − node6101) / node6101 for throughput, and (node6101 − node6100) / node6101 for time. Negative = Rocky 8 worse, positive = Rocky 8 better.

Noise level of a row = run-to-run spread + 2%, at least 2%. The spread is |r1 − r2| / mean of the two ROCm 10.2 runs of the same test on node6101 (2026-12-01): `results/rocm-10.2/recheck/recheck_data.csv`, columns `10.2 r1` and `10.2 r2`. Verdict: "same within noise" when |change| is not larger than the noise level; otherwise "better" (change positive, Rocky 8 better) or "worse" (change negative, Rocky 8 worse). $\color{red}{\textbf{better}}$ or $\color{red}{\textbf{worse}}$ in red: |change| > 10%. (Red text renders on GitHub; other viewers show the `$\color{red}...$` code.)

Where a row has no recheck data (marked `*` in the tables), the noise level is 2% + the largest spread of the same benchmark in the recheck file:

| benchmark | rows with recheck data | largest spread | noise level for rows without data |
|---|---|---:|---:|
| MX GEMM | all 7 cases | 1.5% (FP8 x FP4) | 3.5% (not used) |
| RVS | fp32 N = 1-8, fp16 N = 8 | 0.5% (fp16 N = 8) | 2.5% |
| FP4 per-process test | none (RVS benchmark) | 0.5% (RVS) | 2.5% |
| RCCL bandwidth | gather and broadcast, N = 5, 7, 8 (default) | 5.8% (gather N = 5) | 7.8% |
| RCCL latency | all 36 points of default, LL, Ring/LL, Tree/LL | 5.8% (all_reduce 8 B, default) | 7.8% (not used) |
| why runs | default rows use the latency spread of the same point | 5.8% (latency) | 7.8% (`RCCL_DDA_ENABLE=0` rows) |
| rocHPL | 4, 6, 8 GPUs | 0.1% | 2.1% |

## Setup

| item | node6100 (Rocky 8) | node6101 (Ubuntu) | same? |
|---|---|---|---|
| OS | Rocky Linux 8.10, container `node6100-c1` on the node6100 host | Ubuntu 24.04.4 LTS, host OS | differs |
| glibc | 2.28 | not recorded in the inputs | not known |
| host compiler of the rebuilt tools | gcc 12.2.0 (Spack) | not recorded in the inputs | not known |
| device compiler | ROCm 10.2 clang (AMD clang 24.0.0git, bdc35841c97f) | same | same |
| launch | Slurm jobs 31240088, 31361571, 31361666, 8 GPUs | ssh to the host | differs |
| CPU / memory limits | none: nproc 256, cpuset 0-255, `cpu.max` max, `memory.max` max | host OS, no cgroup data recorded | not known |
| CPU | 2 x EPYC 9575F, 256 logical CPUs | NUMA lists show 256 CPUs; model not recorded | same CPU count |
| NUMA | 2 nodes; CPUs 0-63,128-191 / 64-127,192-255; 1,160,439 / 1,161,080 MB | same lists and sizes (snapshot 2026-12-01) | same |
| free memory at snapshot | 1,101,930 / 1,102,447 MB (job 31361666) | 123,094 / 69,622 MB, load average 32.33 (2026-12-01 10:52 EST, one day after the tests) | differs at snapshot time; at test time not known |
| network seen by the job | `lo` and `mv0` (10.1.61.64/16) | host interfaces; RCCL OOB on `eno17695np0` (10.1.61.1) | differs |
| RCCL network plugin (1-node MPI runs) | "Failed to open libionic.so", "NET/IB : No device found", "Using network Socket" | "Using network IB-CAST", 8 ionic RoCE HCAs | differs |
| RCCL transport inside the node | P2P/IPC (1,744 lines in the Ring/LL sendrecv info log) | P2P/IPC (1,744 lines) | same |
| MPI launch | mpirun on `localhost`, `NCCL_SOCKET_IFNAME=mv0` | mpirun on `node6101.inband`, `NCCL_SOCKET_IFNAME=eno17695np0` | differs |
| UCX transports (rocHPL) | `UCX_TLS=self,sm,rocm` | same | same |
| kernel | 6.17.0-42-generic | 6.17.0-42-generic | same |
| amdgpu driver | 6.19.14.31400100 (RVS prints "26.04") | 6.19.14.31400100 (RVS prints "6.19.14") | same driver; RVS reads the version differently |
| GPU firmware | IFWI 00175784, boot 023.040.001.008.000001, PSP_SOSDRV 00.45.00.2F | same values (snapshot 2026-12-01) | same |
| GPU mode | SPX / NPS1, 1400 W | SPX / NPS1, 1400 W | same |
| ROCm libraries | `amd-software/rocm-10.2.0`: HIP 7.17.26434, RCCL 2.32.3, hipBLASLt 1.5.0, rocBLAS 5.8.0 | same path and versions | same |
| librccl used by rccl-tests | `amd-software/rocm-10.2.0/lib/librccl.so.1` | same file | same |
| hipblaslt-bench (MX) | hipBLASLt git 8faffed0f | same | same |
| RVS | 1.7.8, c82e4aeb, Rocky 8 build `amd-software/rocky8/rvs-10.2.0` | 1.7.8, c82e4aeb, Ubuntu build | same source, different build |
| Open MPI / UCX | 5.0.8 / 1.18.0, Rocky 8 build | 5.0.8 / 1.18.0, Ubuntu build (`amd-software/openmpi`) | same version, different build |
| rccl-tests | `build-rocm10.2-rocky8`, `build-mpi-rocm10.2-rocky8` | `build-mpi-rocm10.2` (Ubuntu) | same version (develop_deprecated:40b1b17), different build |
| rocHPL | d76d0c3, `build-rocm10.2-rocky8` | d76d0c3, Ubuntu build | same source, different build |

Sources: `results/rocky8-rocm10.2/node6100/setup.txt`, `versions.txt`; `results/rocm-10.2/node6101/versions.txt`; node6101 snapshot `logs/node6101/recheck/run_20261201_155251/snapshot/` (`basic.txt`, `numactl.txt`, `amd-smi_*.txt`); headers of the RVS, RCCL, MX and rocHPL logs of both nodes; RCCL info logs `nccl_info_sendrecv.p8.log` in `rccl_2node_lat1n_ringll_*` of both nodes.

## 1. hipBLASLt MX GEMM check

One GPU, `hipblaslt-bench`, 8192³, TFLOP/s = GFLOP/s / 1000. node6100: 2026-12-01 16:44-16:46 EST. node6101: 2026-11-30 11:40 EST (`results/rocm-10.2/node6101/mx_check.csv`, ROCm 10.2 rows).

| test | node6100 (Rocky 8) | node6101 (Ubuntu) | change | noise level | verdict |
|---|---:|---:|---:|---:|---|
| status, all 7 cases | PASS | PASS | – | – | same |
| MXFP8 (E4M3), TFLOP/s | 2,095.3 | 2,023.2 | +3.6% | 2.9% | **better** |
| MXBF8 (E5M2), TFLOP/s | 2,094.4 | 2,008.1 | +4.3% | 2.6% | **better** |
| MXFP6 (E2M3), TFLOP/s | 1,254.0 | 1,252.0 | +0.2% | 2.0% | same within noise |
| MXBF6 (E3M2), TFLOP/s | 1,252.5 | 1,260.9 | -0.7% | 2.6% | same within noise |
| MXFP4 (E2M1), TFLOP/s | 3,386.4 | 3,252.0 | +4.1% | 2.3% | **better** |
| FP8 x FP4, TFLOP/s | 2,256.5 | 2,228.1 | +1.3% | 3.5% | same within noise |
| FP4 x FP8, TFLOP/s | 2,288.7 | 2,266.5 | +1.0% | 2.2% | same within noise |

- The error values are the same on both nodes for every case (for example MXFP4 0.00401659).
- **Differs (node6100 better): MXFP8, MXBF8, MXFP4.** The library and the benchmark binary are the same files on both nodes. The test runs on one GPU without MPI. Deduction: the OS, glibc, the rebuilt tools and the container do not enter the GEMM time, so the change comes from the GPU of node6100. GPU clocks during the runs were not logged; the cause is not known.

## 2. RVS gst GEMM sweep, aggregate TFLOP/s

node6100: 2026-12-01 16:46-17:56 EST. node6101: sweep `logs/node6101/rocm10.2/rvs/sweep_20261130_164338` (2026-11-30, 11:43-12:51 EST).

| test | node6100 (Rocky 8) | node6101 (Ubuntu) | change | noise level | verdict |
|---|---:|---:|---:|---:|---|
| fp4, N=1 | 4,078.9 | 3,973.1 | +2.7% | 2.5% * | **better** |
| fp6, N=1 | 1,241.2 | 1,241.2 | +0.0% | 2.5% * | same within noise |
| bf6, N=1 | 1,241.2 | 1,242.0 | -0.1% | 2.5% * | same within noise |
| fp8, N=1 | 3,771.9 | 3,622.8 | +4.1% | 2.5% * | **better** |
| bf8, N=1 | 3,352.2 | 3,291.9 | +1.8% | 2.5% * | same within noise |
| fp16, N=1 | 1,567.8 | 1,522.7 | +3.0% | 2.5% * | **better** |
| bf16, N=1 | 1,677.3 | 1,624.5 | +3.2% | 2.5% * | **better** |
| fp32, N=1 | 150.0 | 151.8 | -1.2% | 2.1% | same within noise |
| fp64, N=1 | 76.8 | 77.7 | -1.2% | 2.5% * | same within noise |
| fp4, N=2 | 8,036.5 | 7,866.0 | +2.2% | 2.5% * | same within noise |
| fp6, N=2 | 2,483.0 | 2,479.2 | +0.2% | 2.5% * | same within noise |
| bf6, N=2 | 2,484.2 | 2,480.8 | +0.1% | 2.5% * | same within noise |
| fp8, N=2 | 7,448.6 | 7,194.8 | +3.5% | 2.5% * | **better** |
| bf8, N=2 | 6,714.6 | 6,392.9 | +5.0% | 2.5% * | **better** |
| fp16, N=2 | 3,163.0 | 3,002.0 | +5.4% | 2.5% * | **better** |
| bf16, N=2 | 3,351.4 | 3,225.1 | +3.9% | 2.5% * | **better** |
| fp32, N=2 | 302.6 | 301.6 | +0.3% | 2.1% | same within noise |
| fp64, N=2 | 154.5 | 154.6 | -0.0% | 2.5% * | same within noise |
| fp4, N=3 | 11,520.0 | 11,924.0 | -3.4% | 2.5% * | **worse** |
| fp6, N=3 | 3,723.5 | 3,718.8 | +0.1% | 2.5% * | same within noise |
| bf6, N=3 | 3,721.9 | 3,722.0 | -0.0% | 2.5% * | same within noise |
| fp8, N=3 | 11,169.2 | 10,835.0 | +3.1% | 2.5% * | **better** |
| bf8, N=3 | 10,139.6 | 9,736.8 | +4.1% | 2.5% * | **better** |
| fp16, N=3 | 4,744.8 | 4,617.1 | +2.8% | 2.5% * | **better** |
| bf16, N=3 | 5,060.1 | 4,865.1 | +4.0% | 2.5% * | **better** |
| fp32, N=3 | 453.5 | 452.2 | +0.3% | 2.0% | same within noise |
| fp64, N=3 | 231.6 | 231.3 | +0.1% | 2.5% * | same within noise |
| fp4, N=4 | 12,190.5 | 12,859.9 | -5.2% | 2.5% * | **worse** |
| fp6, N=4 | 4,965.6 | 4,954.9 | +0.2% | 2.5% * | same within noise |
| bf6, N=4 | 4,965.8 | 4,954.4 | +0.2% | 2.5% * | same within noise |
| fp8, N=4 | 15,163.5 | 14,642.5 | +3.6% | 2.5% * | **better** |
| bf8, N=4 | 13,497.9 | 13,144.1 | +2.7% | 2.5% * | **better** |
| fp16, N=4 | 6,366.4 | 6,161.3 | +3.3% | 2.5% * | **better** |
| bf16, N=4 | 6,783.9 | 6,507.6 | +4.2% | 2.5% * | **better** |
| fp32, N=4 | 604.9 | 602.3 | +0.4% | 2.1% | same within noise |
| fp64, N=4 | 308.8 | 307.9 | +0.3% | 2.5% * | same within noise |
| fp4, N=5 | 12,937.2 | 15,201.5 | -14.9% | 2.5% * | $\color{red}{\textbf{worse}}$ |
| fp6, N=5 | 6,206.8 | 6,196.9 | +0.2% | 2.5% * | same within noise |
| bf6, N=5 | 6,204.8 | 6,196.0 | +0.1% | 2.5% * | same within noise |
| fp8, N=5 | 18,887.9 | 18,417.9 | +2.6% | 2.5% * | **better** |
| bf8, N=5 | 16,973.7 | 16,574.5 | +2.4% | 2.5% * | same within noise |
| fp16, N=5 | 7,981.6 | 7,720.4 | +3.4% | 2.5% * | **better** |
| bf16, N=5 | 8,487.2 | 8,164.0 | +4.0% | 2.5% * | **better** |
| fp32, N=5 | 755.8 | 752.8 | +0.4% | 2.0% | same within noise |
| fp64, N=5 | 386.4 | 384.8 | +0.4% | 2.5% * | same within noise |
| fp4, N=6 | 15,655.8 | 15,320.8 | +2.2% | 2.5% * | same within noise |
| fp6, N=6 | 7,444.2 | 7,437.4 | +0.1% | 2.5% * | same within noise |
| bf6, N=6 | 7,444.5 | 7,418.2 | +0.4% | 2.5% * | same within noise |
| fp8, N=6 | 22,818.7 | 22,053.9 | +3.5% | 2.5% * | **better** |
| bf8, N=6 | 20,399.1 | 19,648.6 | +3.8% | 2.5% * | **better** |
| fp16, N=6 | 9,601.0 | 9,373.9 | +2.4% | 2.5% * | same within noise |
| bf16, N=6 | 10,219.5 | 9,893.7 | +3.3% | 2.5% * | **better** |
| fp32, N=6 | 906.2 | 904.3 | +0.2% | 2.0% | same within noise |
| fp64, N=6 | 463.3 | 462.6 | +0.2% | 2.5% * | same within noise |
| fp4, N=7 | 17,661.2 | 17,562.2 | +0.6% | 2.5% * | same within noise |
| fp6, N=7 | 8,686.0 | 8,663.0 | +0.3% | 2.5% * | same within noise |
| bf6, N=7 | 8,681.0 | 8,673.1 | +0.1% | 2.5% * | same within noise |
| fp8, N=7 | 26,368.0 | 25,832.4 | +2.1% | 2.5% * | same within noise |
| bf8, N=7 | 23,832.6 | 23,120.8 | +3.1% | 2.5% * | **better** |
| fp16, N=7 | 11,222.8 | 10,895.3 | +3.0% | 2.5% * | **better** |
| bf16, N=7 | 11,930.5 | 11,533.3 | +3.4% | 2.5% * | **better** |
| fp32, N=7 | 1,056.5 | 1,055.1 | +0.1% | 2.0% | same within noise |
| fp64, N=7 | 540.1 | 539.6 | +0.1% | 2.5% * | same within noise |
| fp4, N=8 | 15,239.0 | 17,620.8 | -13.5% | 2.5% * | $\color{red}{\textbf{worse}}$ |
| fp6, N=8 | 9,927.9 | 9,845.7 | +0.8% | 2.5% * | same within noise |
| bf6, N=8 | 9,922.3 | 9,914.3 | +0.1% | 2.5% * | same within noise |
| fp8, N=8 | 30,082.5 | 29,504.4 | +2.0% | 2.5% * | same within noise |
| bf8, N=8 | 27,249.3 | 26,547.9 | +2.6% | 2.5% * | **better** |
| fp16, N=8 | 12,740.2 | 12,412.9 | +2.6% | 2.5% | **better** |
| bf16, N=8 | 13,580.4 | 13,120.8 | +3.5% | 2.5% * | **better** |
| fp32, N=8 | 1,207.7 | 1,206.0 | +0.1% | 2.0% | same within noise |
| fp64, N=8 | 617.3 | 616.5 | +0.1% | 2.5% * | same within noise |

Rows that differ:

- **fp8, bf8, fp16, bf16 and fp4 N = 1 (node6100 better, +2.6% to +5.4%).** Most of these rows are only 0.1-2.9 percentage points above the 2.5% limit. The MX check (section 1), which uses the same library files on one GPU, shows the same direction (+3.6% to +4.3%). The RVS builds differ (Rocky 8 build vs Ubuntu build), but the GEMM kernels come from the same hipBLASLt library. Deduction: the GPUs of node6100 are faster in these precisions, not Rocky 8. fp32 and fp64 are the same within noise at every N (largest change -1.2%). The cause of the low-precision difference is not known.
- **fp4, N = 3, 4, 5, 8 (node6100 worse, -3.4% to -14.9%).** With several GPUs in one RVS process the per-GPU FP4 values spread widely (node6100 N = 5: 1,437.3-3,574.0 TFLOP/s per GPU). The same FP4 run (8 GPUs, one process) gave 15,239.0 in the sweep and 18,465 later the same day in section 3 on node6100; on node6101 17,620.8 and 19,155. With one process per GPU both nodes are the same within noise (section 3). Deduction: the FP4 drop is a property of running several GPUs in one RVS process, and its size changes from run to run. It is not shown to come from Rocky 8. The setup shows no CPU or memory limit that could cause it.

## 3. FP4, one RVS process per GPU (N = 8)

node6100: 2026-12-01 18:50-18:53 EST, `logs/node6100/rocky8-rocm10.2/rvs/fp4_multiproc_20261201_235056/`. node6101: 2026-11-30 14:11-14:14 EST, `logs/node6101/rocm10.2/rvs/fp4_multiproc_20261130_191147/`.

The node6100 script summary shows 0 because of a parser error (field shift from the RVS timestamp `[ 28132.168397]`; details in [`rocky8-rocm10.2.md`](rocky8-rocm10.2.md#3-fp4-one-rvs-process-per-gpu)). The node6100 values below are the highest `GFLOPS` value per GPU in the raw logs. The same rule on the node6101 logs gives the node6101 summary values exactly (32,210 and 19,155).

| test | node6100 (Rocky 8) | node6101 (Ubuntu) | change | noise level | verdict |
|---|---:|---:|---:|---:|---|
| one process per GPU, sum of 8 GPUs | 32,826 | 32,210 | +1.9% | 2.5% * | same within noise |
| one process per GPU, mean per GPU | 4,103 | 4,026 | +1.9% | 2.5% * | same within noise |
| one process for 8 GPUs, sum | 18,465 | 19,155 | -3.6% | 2.5% * | **worse** |

- One process per GPU: per GPU 4,034.4-4,174.4 TFLOP/s on node6100, 3,901.5-4,083.3 on node6101.
- **One process for 8 GPUs differs (-3.6%).** The same run varies more than that between two runs on one node (node6100: 15,239.0 and 18,465; node6101: 17,620.8 and 19,155). Deduction: run-to-run variation of the single-process FP4 run, not a Rocky 8 effect.

## 4. rocHPL FP64

1 node, NB = 512, 75% of GPU memory, same N and P x Q on both nodes. node6100: 2026-12-02 13:26-13:53 EST, `rochpl_20261202_182630`. node6101: 2026-11-30 13:43 EST, `rochpl_20261130_184321`. All runs passed the residual check on both nodes.

| test | node6100 (Rocky 8), TFLOP/s | node6101 (Ubuntu), TFLOP/s | change | noise level | verdict |
|---|---:|---:|---:|---:|---|
| 1 GPU | 62.2 | 60.9 | +2.13% | 2.1% * | **better** |
| 2 GPUs | 128.5 | 123.3 | +4.2% | 2.1% * | **better** |
| 3 GPUs | 195.2 | 187.2 | +4.3% | 2.1% * | **better** |
| 4 GPUs | 253.5 | 243.9 | +3.9% | 2.1% | **better** |
| 5 GPUs | 328.3 | 315.3 | +4.1% | 2.1% * | **better** |
| 6 GPUs | 385.5 | 370.3 | +4.1% | 2.0% | **better** |
| 7 GPUs | 460.8 | 443.2 | +4.0% | 2.1% * | **better** |
| 8 GPUs | 512.0 | 496.4 | +3.1% | 2.1% | **better** |

What the setup and logs show:

- node6100 is 2.1-4.3% faster at every GPU count (8 GPUs: 129.10 vs 133.16 s).
- node6101 is stable: the two recheck runs give 243.9 / 244.1 (4 GPUs), 370.0 / 369.9 (6 GPUs) and 496.8 / 496.4 (8 GPUs).
- The FP64 GEMM rate is the same on both nodes: RVS fp64 differs by 0.4% at most (section 2). Deduction: the faster GEMM is not the cause.
- Same: rocBLAS 5.8.0, rocHPL source d76d0c3, `UCX_TLS=self,sm,rocm`, N and P x Q. Different: the rocHPL, Open MPI and UCX builds (Rocky 8 builds with gcc 12.2.0), the OS, and the free host memory seen at the node6101 snapshot one day later. Which of these causes the 2-4% is not known.

## 5. RCCL bandwidth, 1 node

Bus bandwidth at the largest size, GB/s. Both nodes use the single-process rccl-tests (8 GPUs in one process, no MPI) and the same librccl file. node6100: 2026-12-01 17:56-18:49 EST. node6101: runs `rccl_all_20261130_175253` and `rccl_tests_20261130_181248` (2026-11-30, 12:52-13:42 EST). For all_gather and all_reduce the value of the later run is used on both nodes.

Default settings:

| test | node6100 (Rocky 8) | node6101 (Ubuntu) | change | noise level | verdict |
|---|---:|---:|---:|---:|---|
| all_gather, N=2 | 59.88 | 59.66 | +0.4% | 7.8% * | same within noise |
| all_gather, N=3 | 91.29 | 91.65 | -0.4% | 7.8% * | same within noise |
| all_gather, N=4 | 167.30 | 168.08 | -0.5% | 7.8% * | same within noise |
| all_gather, N=5 | 45.74 | 45.83 | -0.2% | 7.8% * | same within noise |
| all_gather, N=6 | 44.47 | 44.50 | -0.1% | 7.8% * | same within noise |
| all_gather, N=7 | 43.77 | 43.88 | -0.3% | 7.8% * | same within noise |
| all_gather, N=8 | 388.90 | 389.86 | -0.2% | 7.8% * | same within noise |
| all_reduce, N=2 | 59.59 | 59.79 | -0.3% | 7.8% * | same within noise |
| all_reduce, N=3 | 91.39 | 91.47 | -0.1% | 7.8% * | same within noise |
| all_reduce, N=4 | 169.10 | 169.45 | -0.2% | 7.8% * | same within noise |
| all_reduce, N=5 | 46.84 | 46.90 | -0.1% | 7.8% * | same within noise |
| all_reduce, N=6 | 46.47 | 46.54 | -0.2% | 7.8% * | same within noise |
| all_reduce, N=7 | 46.63 | 46.45 | +0.4% | 7.8% * | same within noise |
| all_reduce, N=8 | 396.04 | 393.27 | +0.7% | 7.8% * | same within noise |
| alltoall, N=2 | 58.57 | 58.96 | -0.7% | 7.8% * | same within noise |
| alltoall, N=3 | 112.78 | 113.31 | -0.5% | 7.8% * | same within noise |
| alltoall, N=4 | 155.37 | 154.62 | +0.5% | 7.8% * | same within noise |
| alltoall, N=5 | 61.32 | 61.45 | -0.2% | 7.8% * | same within noise |
| alltoall, N=6 | 61.44 | 61.45 | -0.0% | 7.8% * | same within noise |
| alltoall, N=7 | 61.84 | 61.80 | +0.1% | 7.8% * | same within noise |
| alltoall, N=8 | 347.36 | 347.69 | -0.1% | 7.8% * | same within noise |
| alltoallv, N=2 | 59.08 | 59.08 | +0.0% | 7.8% * | same within noise |
| alltoallv, N=3 | 88.10 | 88.13 | -0.0% | 7.8% * | same within noise |
| alltoallv, N=4 | 114.05 | 114.74 | -0.6% | 7.8% * | same within noise |
| alltoallv, N=5 | 45.54 | 45.19 | +0.8% | 7.8% * | same within noise |
| alltoallv, N=6 | 41.47 | 41.56 | -0.2% | 7.8% * | same within noise |
| alltoallv, N=7 | 40.82 | 40.80 | +0.0% | 7.8% * | same within noise |
| alltoallv, N=8 | 219.09 | 218.85 | +0.1% | 7.8% * | same within noise |
| broadcast, N=2 | 62.05 | 61.94 | +0.2% | 7.8% * | same within noise |
| broadcast, N=3 | 87.28 | 86.95 | +0.4% | 7.8% * | same within noise |
| broadcast, N=4 | 176.45 | 176.08 | +0.2% | 7.8% * | same within noise |
| broadcast, N=5 | 39.91 | 39.85 | +0.2% | 2.6% | same within noise |
| broadcast, N=6 | 39.51 | 39.22 | +0.7% | 7.8% * | same within noise |
| broadcast, N=7 | 39.39 | 39.45 | -0.2% | 2.2% | same within noise |
| broadcast, N=8 | 389.91 | 390.21 | -0.1% | 2.1% | same within noise |
| gather, N=2 | 61.47 | 61.45 | +0.0% | 7.8% * | same within noise |
| gather, N=3 | 122.46 | 122.56 | -0.1% | 7.8% * | same within noise |
| gather, N=4 | 182.30 | 182.41 | -0.1% | 7.8% * | same within noise |
| gather, N=5 | 73.64 | 75.83 | -2.9% | 7.8% | same within noise |
| gather, N=6 | 77.79 | 80.00 | -2.8% | 7.8% * | same within noise |
| gather, N=7 | 87.16 | 87.25 | -0.1% | 4.5% | same within noise |
| gather, N=8 | 424.60 | 424.87 | -0.1% | 3.1% | same within noise |
| reduce, N=2 | 61.72 | 61.74 | -0.0% | 7.8% * | same within noise |
| reduce, N=3 | 96.56 | 96.78 | -0.2% | 7.8% * | same within noise |
| reduce, N=4 | 170.30 | 170.10 | +0.1% | 7.8% * | same within noise |
| reduce, N=5 | 44.91 | 44.17 | +1.7% | 7.8% * | same within noise |
| reduce, N=6 | 43.85 | 43.88 | -0.1% | 7.8% * | same within noise |
| reduce, N=7 | 43.49 | 44.02 | -1.2% | 7.8% * | same within noise |
| reduce, N=8 | 328.63 | 329.65 | -0.3% | 7.8% * | same within noise |
| reduce_scatter, N=2 | 55.60 | 57.15 | -2.7% | 7.8% * | same within noise |
| reduce_scatter, N=3 | 81.21 | 80.94 | +0.3% | 7.8% * | same within noise |
| reduce_scatter, N=4 | 166.42 | 166.65 | -0.1% | 7.8% * | same within noise |
| reduce_scatter, N=5 | 45.92 | 45.70 | +0.5% | 7.8% * | same within noise |
| reduce_scatter, N=6 | 46.70 | 46.78 | -0.2% | 7.8% * | same within noise |
| reduce_scatter, N=7 | 47.21 | 47.06 | +0.3% | 7.8% * | same within noise |
| reduce_scatter, N=8 | 390.69 | 389.54 | +0.3% | 7.8% * | same within noise |
| scatter, N=2 | 61.35 | 61.57 | -0.4% | 7.8% * | same within noise |
| scatter, N=3 | 120.78 | 122.70 | -1.6% | 7.8% * | same within noise |
| scatter, N=4 | 178.24 | 178.79 | -0.3% | 7.8% * | same within noise |
| scatter, N=5 | 76.41 | 75.84 | +0.8% | 7.8% * | same within noise |
| scatter, N=6 | 80.21 | 80.03 | +0.2% | 7.8% * | same within noise |
| scatter, N=7 | 84.28 | 83.62 | +0.8% | 7.8% * | same within noise |
| scatter, N=8 | 398.31 | 397.56 | +0.2% | 7.8% * | same within noise |
| sendrecv, N=2 | 58.38 | 58.83 | -0.8% | 7.8% * | same within noise |
| sendrecv, N=3 | 60.70 | 60.53 | +0.3% | 7.8% * | same within noise |
| sendrecv, N=4 | 60.62 | 60.63 | -0.0% | 7.8% * | same within noise |
| sendrecv, N=5 | 60.45 | 60.66 | -0.3% | 7.8% * | same within noise |
| sendrecv, N=6 | 60.29 | 60.58 | -0.5% | 7.8% * | same within noise |
| sendrecv, N=7 | 60.46 | 60.80 | -0.6% | 7.8% * | same within noise |
| sendrecv, N=8 | 60.33 | 60.64 | -0.5% | 7.8% * | same within noise |

Config sweep (all_gather, all_reduce):

| test | node6100 (Rocky 8) | node6101 (Ubuntu) | change | noise level | verdict |
|---|---:|---:|---:|---:|---|
| all_gather, no_mscll, N=2 | 59.57 | 59.60 | -0.1% | 7.8% * | same within noise |
| all_gather, no_mscll, N=3 | 91.35 | 88.64 | +3.1% | 7.8% * | same within noise |
| all_gather, no_mscll, N=4 | 167.45 | 167.26 | +0.1% | 7.8% * | same within noise |
| all_gather, no_mscll, N=5 | 45.91 | 45.75 | +0.3% | 7.8% * | same within noise |
| all_gather, no_mscll, N=6 | 44.49 | 44.49 | +0.0% | 7.8% * | same within noise |
| all_gather, no_mscll, N=7 | 43.73 | 43.70 | +0.1% | 7.8% * | same within noise |
| all_gather, no_mscll, N=8 | 388.59 | 389.82 | -0.3% | 7.8% * | same within noise |
| all_gather, proto_simple, N=2 | 59.58 | 59.42 | +0.3% | 7.8% * | same within noise |
| all_gather, proto_simple, N=3 | 91.33 | 87.44 | +4.4% | 7.8% * | same within noise |
| all_gather, proto_simple, N=4 | 167.08 | 168.02 | -0.6% | 7.8% * | same within noise |
| all_gather, proto_simple, N=5 | 45.89 | 45.94 | -0.1% | 7.8% * | same within noise |
| all_gather, proto_simple, N=6 | 44.21 | 44.19 | +0.0% | 7.8% * | same within noise |
| all_gather, proto_simple, N=7 | 43.74 | 43.70 | +0.1% | 7.8% * | same within noise |
| all_gather, proto_simple, N=8 | 387.92 | 389.68 | -0.5% | 7.8% * | same within noise |
| all_gather, ring, N=2 | 59.86 | 59.60 | +0.4% | 7.8% * | same within noise |
| all_gather, ring, N=3 | 87.97 | 87.81 | +0.2% | 7.8% * | same within noise |
| all_gather, ring, N=4 | 167.28 | 167.26 | +0.0% | 7.8% * | same within noise |
| all_gather, ring, N=5 | 45.83 | 45.62 | +0.5% | 7.8% * | same within noise |
| all_gather, ring, N=6 | 44.23 | 44.20 | +0.1% | 7.8% * | same within noise |
| all_gather, ring, N=7 | 43.74 | 43.63 | +0.3% | 7.8% * | same within noise |
| all_gather, ring, N=8 | 387.31 | 389.39 | -0.5% | 7.8% * | same within noise |
| all_gather, tree, N=2 | 59.86 | 59.83 | +0.1% | 7.8% * | same within noise |
| all_gather, tree, N=3 | 91.29 | 88.42 | +3.2% | 7.8% * | same within noise |
| all_gather, tree, N=4 | 167.14 | 167.08 | +0.0% | 7.8% * | same within noise |
| all_gather, tree, N=5 | 45.76 | 45.71 | +0.1% | 7.8% * | same within noise |
| all_gather, tree, N=6 | 44.31 | 44.26 | +0.1% | 7.8% * | same within noise |
| all_gather, tree, N=7 | 43.69 | 43.59 | +0.2% | 7.8% * | same within noise |
| all_gather, tree, N=8 | 387.66 | 388.43 | -0.2% | 7.8% * | same within noise |
| all_reduce, no_mscll, N=2 | 59.87 | 59.56 | +0.5% | 7.8% * | same within noise |
| all_reduce, no_mscll, N=3 | 91.28 | 91.08 | +0.2% | 7.8% * | same within noise |
| all_reduce, no_mscll, N=4 | 168.84 | 168.95 | -0.1% | 7.8% * | same within noise |
| all_reduce, no_mscll, N=5 | 47.04 | 46.76 | +0.6% | 7.8% * | same within noise |
| all_reduce, no_mscll, N=6 | 46.55 | 46.50 | +0.1% | 7.8% * | same within noise |
| all_reduce, no_mscll, N=7 | 46.72 | 46.55 | +0.4% | 7.8% * | same within noise |
| all_reduce, no_mscll, N=8 | 396.21 | 393.22 | +0.8% | 7.8% * | same within noise |
| all_reduce, proto_simple, N=2 | 59.56 | 59.77 | -0.4% | 7.8% * | same within noise |
| all_reduce, proto_simple, N=3 | 91.15 | 91.35 | -0.2% | 7.8% * | same within noise |
| all_reduce, proto_simple, N=4 | 169.07 | 169.42 | -0.2% | 7.8% * | same within noise |
| all_reduce, proto_simple, N=5 | 46.70 | 46.80 | -0.2% | 7.8% * | same within noise |
| all_reduce, proto_simple, N=6 | 46.46 | 46.54 | -0.2% | 7.8% * | same within noise |
| all_reduce, proto_simple, N=7 | 46.62 | 46.50 | +0.3% | 7.8% * | same within noise |
| all_reduce, proto_simple, N=8 | 395.49 | 395.67 | -0.0% | 7.8% * | same within noise |
| all_reduce, ring, N=2 | 59.51 | 59.48 | +0.1% | 7.8% * | same within noise |
| all_reduce, ring, N=3 | 91.31 | 91.08 | +0.3% | 7.8% * | same within noise |
| all_reduce, ring, N=4 | 169.22 | 168.67 | +0.3% | 7.8% * | same within noise |
| all_reduce, ring, N=5 | 46.86 | 46.73 | +0.3% | 7.8% * | same within noise |
| all_reduce, ring, N=6 | 46.47 | 46.53 | -0.1% | 7.8% * | same within noise |
| all_reduce, ring, N=7 | 46.74 | 46.50 | +0.5% | 7.8% * | same within noise |
| all_reduce, ring, N=8 | 395.64 | 395.66 | -0.0% | 7.8% * | same within noise |
| all_reduce, tree, N=2 | 28.40 | 28.23 | +0.6% | 7.8% * | same within noise |
| all_reduce, tree, N=3 | 25.01 | 24.95 | +0.2% | 7.8% * | same within noise |
| all_reduce, tree, N=4 | 62.12 | 63.33 | -1.9% | 7.8% * | same within noise |
| all_reduce, tree, N=5 | 15.00 | 14.94 | +0.4% | 7.8% * | same within noise |
| all_reduce, tree, N=6 | 15.49 | 15.85 | -2.3% | 7.8% * | same within noise |
| all_reduce, tree, N=7 | 16.00 | 15.99 | +0.1% | 7.8% * | same within noise |
| all_reduce, tree, N=8 | 122.60 | 123.07 | -0.4% | 7.8% * | same within noise |

- All 126 rows are the same within noise. The largest change is -2.9% (default, gather N = 5) and +4.4% (configs, all_gather `proto_simple` N = 3).
- These runs use no MPI and no network, so the container network and the MPI build do not enter them.

## 6. RCCL latency, 1 node

8 MPI ranks on one node, 1000 iterations + 100 warm-up per size, µs per call, out-of-place. node6100: 2026-12-02 13:53-13:58 EST, `logs/node6100/rocky8-rocm10.2/rccl/lat_1node_20261202_185351`. node6101: 2026-11-30 11:30-11:39 EST, `logs/node6101/rocm10.2/rccl/lat_1node_20261130_163051`. Default = mean of 3 default runs on each node. Forced settings: one run each.

Default settings:

| test | node6100 (Rocky 8) | node6101 (Ubuntu) | change | noise level | verdict |
|---|---:|---:|---:|---:|---|
| sendrecv 8 | 7.2 | 7.1 | -1.9% | 3.4% | same within noise |
| sendrecv 64 | 8.1 | 8.1 | -0.8% | 2.0% | same within noise |
| sendrecv 1K | 8.3 | 8.2 | -1.2% | 3.2% | same within noise |
| sendrecv 8K | 10.1 | 9.8 | -2.7% | 3.0% | same within noise |
| sendrecv 64K | 14.4 | 14.0 | -2.9% | 2.7% | **worse** |
| sendrecv 1M | 31.0 | 29.9 | -3.9% | 2.0% | **worse** |
| sendrecv 4M | 95.1 | 91.5 | -3.9% | 2.1% | **worse** |
| all_reduce 8 | 15.7 | 15.3 | -2.6% | 7.8% | same within noise |
| all_reduce 64 | 6.3 | 6.4 | +1.0% | 2.0% | same within noise |
| all_reduce 1K | 6.3 | 6.3 | -0.5% | 5.2% | same within noise |
| all_reduce 8K | 6.5 | 6.4 | -1.0% | 2.0% | same within noise |
| all_reduce 64K | 6.6 | 6.5 | -2.6% | 6.6% | same within noise |
| all_reduce 1M | 21.4 | 20.4 | -5.1% | 2.0% | **worse** |
| all_reduce 4M | 38.7 | 37.1 | -4.3% | 2.0% | **worse** |
| all_gather 1K | 5.9 | 6.0 | +1.1% | 5.3% | same within noise |
| all_gather 8K | 5.8 | 6.0 | +2.8% | 7.0% | same within noise |
| all_gather 64K | 6.8 | 6.4 | -5.7% | 3.6% | **worse** |
| all_gather 1M | 7.9 | 7.8 | -0.9% | 2.0% | same within noise |
| all_gather 4M | 16.5 | 16.1 | -2.9% | 2.0% | **worse** |
| reduce_scatter 1K | 10.8 | 10.2 | -5.2% | 3.0% | **worse** |
| reduce_scatter 8K | 10.8 | 10.3 | -4.8% | 3.9% | **worse** |
| reduce_scatter 64K | 11.9 | 11.4 | -4.1% | 2.9% | **worse** |
| reduce_scatter 1M | 12.8 | 12.5 | -2.7% | 2.0% | **worse** |
| reduce_scatter 4M | 19.8 | 19.2 | -2.9% | 2.5% | **worse** |
| broadcast 8 | 6.6 | 6.5 | -1.5% | 2.0% | same within noise |
| broadcast 64 | 7.9 | 7.7 | -2.6% | 2.0% | **worse** |
| broadcast 1K | 7.8 | 7.6 | -3.1% | 2.0% | **worse** |
| broadcast 8K | 8.9 | 9.0 | +0.7% | 2.0% | same within noise |
| broadcast 64K | 15.7 | 15.8 | +0.4% | 2.0% | same within noise |
| broadcast 1M | 39.2 | 39.0 | -0.6% | 2.3% | same within noise |
| broadcast 4M | 66.3 | 65.8 | -0.8% | 2.0% | same within noise |
| alltoall 1K | 5.7 | 5.6 | -1.8% | 3.8% | same within noise |
| alltoall 8K | 7.2 | 6.8 | -6.4% | 2.0% | **worse** |
| alltoall 64K | 12.3 | 11.7 | -4.8% | 2.9% | **worse** |
| alltoall 1M | 13.5 | 12.8 | -4.9% | 2.8% | **worse** |
| alltoall 4M | 21.5 | 20.8 | -3.5% | 2.0% | **worse** |

Forced settings (`NCCL_PROTO=LL`, `NCCL_ALGO=Ring NCCL_PROTO=LL`, `NCCL_ALGO=Tree NCCL_PROTO=LL`):

| test | node6100 (Rocky 8) | node6101 (Ubuntu) | change | noise level | verdict |
|---|---:|---:|---:|---:|---|
| sendrecv 8, LL | 7.4 | 7.1 | -4.2% | 2.0% | **worse** |
| sendrecv 64, LL | 8.0 | 8.1 | +1.2% | 4.5% | same within noise |
| sendrecv 1K, LL | 8.5 | 8.0 | -6.2% | 3.2% | **worse** |
| sendrecv 8K, LL | 10.1 | 9.9 | -2.02% | 2.0% | **worse** |
| sendrecv 64K, LL | 14.5 | 14.0 | -3.6% | 2.0% | **worse** |
| sendrecv 1M, LL | 31.0 | 29.8 | -4.0% | 2.0% | **worse** |
| sendrecv 4M, LL | 94.8 | 91.4 | -3.7% | 2.1% | **worse** |
| all_reduce 8, LL | 16.3 | 15.2 | -7.2% | 4.6% | **worse** |
| all_reduce 64, LL | 6.6 | 6.6 | +0.0% | 3.6% | same within noise |
| all_reduce 1K, LL | 6.6 | 6.4 | -3.1% | 6.7% | same within noise |
| all_reduce 8K, LL | 6.4 | 6.4 | +0.0% | 6.6% | same within noise |
| all_reduce 64K, LL | 6.6 | 6.8 | +2.9% | 5.1% | same within noise |
| all_reduce 1M, LL | 21.9 | 20.4 | -7.4% | 2.0% | **worse** |
| all_reduce 4M, LL | 38.8 | 37.1 | -4.6% | 2.3% | **worse** |
| all_gather 1K, LL | 6.1 | 6.2 | +1.6% | 7.0% | same within noise |
| all_gather 8K, LL | 5.8 | 6.1 | +4.9% | 3.7% | **better** |
| all_gather 64K, LL | 7.0 | 6.4 | -9.4% | 2.0% | **worse** |
| all_gather 1M, LL | 7.8 | 7.8 | +0.0% | 2.0% | same within noise |
| all_gather 4M, LL | 16.9 | 16.2 | -4.3% | 2.6% | **worse** |
| reduce_scatter 1K, LL | 10.6 | 10.3 | -2.9% | 3.0% | same within noise |
| reduce_scatter 8K, LL | 10.6 | 10.4 | -1.9% | 2.0% | same within noise |
| reduce_scatter 64K, LL | 11.8 | 11.4 | -3.5% | 2.9% | **worse** |
| reduce_scatter 1M, LL | 12.8 | 12.4 | -3.2% | 2.8% | **worse** |
| reduce_scatter 4M, LL | 19.7 | 19.2 | -2.6% | 3.0% | same within noise |
| broadcast 8, LL | 6.8 | 6.5 | -4.6% | 3.6% | **worse** |
| broadcast 64, LL | 8.0 | 7.8 | -2.6% | 3.3% | same within noise |
| broadcast 1K, LL | 7.9 | 7.8 | -1.3% | 4.7% | same within noise |
| broadcast 8K, LL | 9.1 | 9.0 | -1.1% | 2.0% | same within noise |
| broadcast 64K, LL | 15.8 | 15.8 | +0.0% | 2.6% | same within noise |
| broadcast 1M, LL | 20.6 | 20.3 | -1.5% | 2.0% | same within noise |
| broadcast 4M, LL | 37.0 | 36.0 | -2.8% | 2.6% | **worse** |
| alltoall 1K, LL | 5.8 | 6.0 | +3.3% | 2.0% | **better** |
| alltoall 8K, LL | 7.4 | 6.8 | -8.8% | 4.9% | **worse** |
| alltoall 64K, LL | 12.2 | 11.8 | -3.4% | 2.0% | **worse** |
| alltoall 1M, LL | 13.4 | 12.8 | -4.7% | 2.0% | **worse** |
| alltoall 4M, LL | 21.8 | 20.8 | -4.8% | 2.5% | **worse** |
| sendrecv 8, Ring/LL | 18.2 | 7.2 | -152.8% | 2.0% | $\color{red}{\textbf{worse}}$ |
| sendrecv 64, Ring/LL | 7.3 | 8.2 | +11.0% | 3.3% | $\color{red}{\textbf{better}}$ |
| sendrecv 1K, Ring/LL | 7.6 | 8.1 | +6.2% | 4.5% | **better** |
| sendrecv 8K, Ring/LL | 20.9 | 9.8 | -113.3% | 3.0% | $\color{red}{\textbf{worse}}$ |
| sendrecv 64K, Ring/LL | 24.9 | 14.0 | -77.9% | 2.0% | $\color{red}{\textbf{worse}}$ |
| sendrecv 1M, Ring/LL | 63.3 | 29.8 | -112.4% | 2.0% | $\color{red}{\textbf{worse}}$ |
| sendrecv 4M, Ring/LL | 192.0 | 91.3 | -110.3% | 2.0% | $\color{red}{\textbf{worse}}$ |
| all_reduce 8, Ring/LL | 14.3 | 14.1 | -1.4% | 2.7% | same within noise |
| all_reduce 64, Ring/LL | 16.5 | 16.5 | +0.0% | 3.8% | same within noise |
| all_reduce 1K, Ring/LL | 22.2 | 21.5 | -3.3% | 2.5% | **worse** |
| all_reduce 8K, Ring/LL | 22.7 | 22.0 | -3.2% | 2.5% | **worse** |
| all_reduce 64K, Ring/LL | 24.3 | 23.7 | -2.5% | 3.3% | same within noise |
| all_reduce 1M, Ring/LL | 37.0 | 35.4 | -4.5% | 2.3% | **worse** |
| all_reduce 4M, Ring/LL | 55.4 | 53.0 | -4.5% | 3.5% | **worse** |
| all_gather 1K, Ring/LL | 9.0 | 8.8 | -2.3% | 2.0% | **worse** |
| all_gather 8K, Ring/LL | 9.2 | 8.8 | -4.5% | 2.0% | **worse** |
| all_gather 64K, Ring/LL | 10.8 | 10.5 | -2.9% | 2.0% | **worse** |
| all_gather 1M, Ring/LL | 16.4 | 15.6 | -5.1% | 2.6% | **worse** |
| all_gather 4M, Ring/LL | 22.7 | 22.0 | -3.2% | 2.0% | **worse** |
| reduce_scatter 1K, Ring/LL | 14.6 | 13.9 | -5.0% | 2.0% | **worse** |
| reduce_scatter 8K, Ring/LL | 15.2 | 14.2 | -7.0% | 2.7% | **worse** |
| reduce_scatter 64K, Ring/LL | 15.9 | 15.2 | -4.6% | 2.7% | **worse** |
| reduce_scatter 1M, Ring/LL | 16.6 | 16.1 | -3.1% | 2.6% | **worse** |
| reduce_scatter 4M, Ring/LL | 32.2 | 30.9 | -4.2% | 2.0% | **worse** |
| broadcast 8, Ring/LL | 6.6 | 6.5 | -1.5% | 3.6% | same within noise |
| broadcast 64, Ring/LL | 7.9 | 7.8 | -1.3% | 5.8% | same within noise |
| broadcast 1K, Ring/LL | 7.9 | 7.7 | -2.6% | 2.0% | **worse** |
| broadcast 8K, Ring/LL | 9.3 | 8.9 | -4.5% | 4.2% | **worse** |
| broadcast 64K, Ring/LL | 15.9 | 15.9 | +0.0% | 2.0% | same within noise |
| broadcast 1M, Ring/LL | 20.5 | 20.2 | -1.5% | 3.0% | same within noise |
| broadcast 4M, Ring/LL | 36.6 | 35.8 | -2.2% | 2.8% | same within noise |
| alltoall 1K, Ring/LL | 5.7 | 5.6 | -1.8% | 7.2% | same within noise |
| alltoall 8K, Ring/LL | 7.3 | 6.7 | -9.0% | 3.5% | **worse** |
| alltoall 64K, Ring/LL | 12.4 | 11.7 | -6.0% | 2.9% | **worse** |
| alltoall 1M, Ring/LL | 13.7 | 12.8 | -7.0% | 2.8% | **worse** |
| alltoall 4M, Ring/LL | 21.6 | 20.7 | -4.3% | 2.5% | **worse** |
| sendrecv 8, Tree/LL | 7.5 | 7.6 | +1.3% | 2.0% | same within noise |
| sendrecv 64, Tree/LL | 8.4 | 8.1 | -3.7% | 2.0% | **worse** |
| sendrecv 1K, Tree/LL | 8.0 | 8.0 | +0.0% | 3.2% | same within noise |
| sendrecv 8K, Tree/LL | 10.2 | 9.8 | -4.1% | 2.0% | **worse** |
| sendrecv 64K, Tree/LL | 14.3 | 13.9 | -2.9% | 2.7% | **worse** |
| sendrecv 1M, Tree/LL | 31.3 | 29.9 | -4.7% | 2.3% | **worse** |
| sendrecv 4M, Tree/LL | 95.5 | 91.5 | -4.4% | 2.2% | **worse** |
| all_reduce 8, Tree/LL | 16.2 | 15.5 | -4.5% | 5.2% | same within noise |
| all_reduce 64, Tree/LL | 16.3 | 15.3 | -6.54% | 6.5% | **worse** |
| all_reduce 1K, Tree/LL | 17.7 | 16.7 | -6.0% | 5.6% | **worse** |
| all_reduce 8K, Tree/LL | 24.9 | 24.5 | -1.6% | 4.9% | same within noise |
| all_reduce 64K, Tree/LL | 21.0 | 19.9 | -5.5% | 3.0% | **worse** |
| all_reduce 1M, Tree/LL | 37.5 | 36.3 | -3.3% | 2.3% | **worse** |
| all_reduce 4M, Tree/LL | 83.5 | 79.6 | -4.9% | 2.0% | **worse** |
| all_gather 1K, Tree/LL | 9.2 | 8.7 | -5.7% | 2.0% | **worse** |
| all_gather 8K, Tree/LL | 9.0 | 8.8 | -2.3% | 2.0% | **worse** |
| all_gather 64K, Tree/LL | 11.1 | 10.6 | -4.7% | 3.0% | **worse** |
| all_gather 1M, Tree/LL | 16.0 | 15.7 | -1.9% | 2.6% | same within noise |
| all_gather 4M, Tree/LL | 22.6 | 21.9 | -3.2% | 2.0% | **worse** |
| reduce_scatter 1K, Tree/LL | 25.5 | 23.6 | -8.1% | 2.9% | **worse** |
| reduce_scatter 8K, Tree/LL | 25.1 | 23.7 | -5.9% | 3.3% | **worse** |
| reduce_scatter 64K, Tree/LL | 25.6 | 24.7 | -3.6% | 2.8% | **worse** |
| reduce_scatter 1M, Tree/LL | 27.8 | 27.0 | -3.0% | 2.0% | **worse** |
| reduce_scatter 4M, Tree/LL | 38.9 | 37.5 | -3.7% | 2.3% | **worse** |
| broadcast 8, Tree/LL | 9.7 | 9.4 | -3.2% | 3.1% | **worse** |
| broadcast 64, Tree/LL | 9.5 | 9.2 | -3.3% | 2.0% | **worse** |
| broadcast 1K, Tree/LL | 9.4 | 9.2 | -2.2% | 3.1% | same within noise |
| broadcast 8K, Tree/LL | 10.2 | 9.9 | -3.03% | 3.0% | **worse** |
| broadcast 64K, Tree/LL | 27.0 | 26.4 | -2.3% | 2.4% | same within noise |
| broadcast 1M, Tree/LL | 39.6 | 39.0 | -1.5% | 2.3% | same within noise |
| broadcast 4M, Tree/LL | 67.3 | 65.9 | -2.1% | 2.2% | same within noise |
| alltoall 1K, Tree/LL | 6.0 | 5.4 | -11.1% | 3.8% | $\color{red}{\textbf{worse}}$ |
| alltoall 8K, Tree/LL | 7.0 | 6.7 | -4.5% | 2.0% | **worse** |
| alltoall 64K, Tree/LL | 12.1 | 11.6 | -4.3% | 2.0% | **worse** |
| alltoall 1M, Tree/LL | 13.2 | 12.8 | -3.1% | 2.8% | **worse** |
| alltoall 4M, Tree/LL | 21.4 | 20.8 | -2.9% | 2.0% | **worse** |

What the setup and logs show for the rows that differ:

- **Default (18 rows, node6100 slower by 2.6-6.4%).** The rows are in sendrecv (64K-4M), all_reduce (1M, 4M), all_gather (64K, 4M), reduce_scatter (all sizes), broadcast (64 B, 1K) and alltoall (8K-4M). Measured: both nodes load the same librccl file, use the same RCCL path (DDA-IPC for all_reduce, all_gather and alltoall, section 7) and the same transport inside the node (P2P/IPC). Measured differences: the MPI launch (`localhost` vs `node6101.inband`), the Open MPI and rccl-tests builds, and the RCCL network plugin (Socket with no IB device in the container, IB-CAST with 8 ionic HCAs on node6101). Deduction: the network plugin carries no data in a 1-node run, but it is part of the set-up. The three default runs on node6100 also vary more (up to 2.9 µs at sendrecv 4M, node6101 up to 0.8 µs). Which of these differences causes the 3-6% is not known.
- **Forced settings (75 rows).** 71 rows are node6100 slower, mostly by 2-11%. 4 rows are node6100 faster (sendrecv 64 B and 1K with Ring/LL, all_gather 8K with LL, alltoall 1K with LL).
- **Ring/LL sendrecv (node6100 1.8-2.5 times slower at 8 B and 8K-4M**, for example 4M: 192.0 vs 91.3 µs). On node6101 Ring/LL sendrecv takes about the default time. Both nodes log P2P/IPC for this run (1,744 lines each). The cause is not known. This is the largest difference between the two nodes in this report.

## 7. 1-node "why" runs

node6100: 2026-12-02 13:59-14:01 EST, `logs/node6100/rocky8-rocm10.2/rccl/why_1node_20261202_185926/`. node6101: 2026-11-30 14:14-14:20 EST, `logs/node6101/rocm10.2/rccl/why_1node_20261130_191439/` and `results/rocm-10.2/node6101/rccl_why_1node_short.md`.

### 7.1 Debug runs (rank 0, `NCCL_DEBUG=INFO`)

| test | node6100 (Rocky 8) | node6101 (Ubuntu) | verdict |
|---|---|---|---|
| all_reduce, DDA-IPC calls | 205 | 205 of 218 | same |
| all_reduce 8 B | TREE/LL, 13 calls | TREE/LL, 13 calls | same |
| all_gather, DDA-IPC calls | 169 (49 Direct) | 169 (49 Direct) | same |
| alltoall, DDA-IPC calls | 169 (49 Direct) | 169 (49 Direct) | same |
| broadcast | RING/LL up to 256 KB, RING/SIMPLE at 512 KB and 1 MB | RING/LL up to 64K, RING/SIMPLE at 1M | same where both are listed |

### 7.2 Timing, µs per call (one run each)

Default:

| test | node6100 (Rocky 8) | node6101 (Ubuntu) | change | noise level | verdict |
|---|---:|---:|---:|---:|---|
| sendrecv 8, default | 7.36 | 7.09 | -3.8% | 3.4% | **worse** |
| sendrecv 64, default | 8.16 | 7.94 | -2.8% | 2.0% | **worse** |
| sendrecv 1K, default | 8.13 | 8.11 | -0.2% | 3.2% | same within noise |
| sendrecv 8K, default | 10.12 | 9.78 | -3.5% | 3.0% | **worse** |
| sendrecv 64K, default | 14.12 | 13.92 | -1.4% | 2.7% | same within noise |
| sendrecv 1M, default | 31.30 | 29.85 | -4.9% | 2.0% | **worse** |
| sendrecv 4M, default | 95.72 | 91.34 | -4.8% | 2.1% | **worse** |
| all_reduce 8, default | 15.86 | 15.00 | -5.7% | 7.8% | same within noise |
| all_reduce 64, default | 6.00 | 6.32 | +5.1% | 2.0% | **better** |
| all_reduce 1K, default | 6.56 | 6.19 | -6.0% | 5.2% | **worse** |
| all_reduce 8K, default | 6.31 | 6.38 | +1.1% | 2.0% | same within noise |
| all_reduce 64K, default | 6.67 | 6.52 | -2.3% | 6.6% | same within noise |
| all_reduce 1M, default | 21.25 | 20.40 | -4.2% | 2.0% | **worse** |
| all_reduce 4M, default | 38.73 | 37.10 | -4.4% | 2.0% | **worse** |
| all_gather 1K, default | 5.84 | 6.01 | +2.8% | 5.3% | same within noise |
| all_gather 8K, default | 5.69 | 5.98 | +4.8% | 7.0% | same within noise |
| all_gather 64K, default | 6.64 | 6.52 | -1.8% | 3.6% | same within noise |
| all_gather 1M, default | 8.08 | 7.79 | -3.7% | 2.0% | **worse** |
| all_gather 4M, default | 16.31 | 16.10 | -1.3% | 2.0% | same within noise |
| reduce_scatter 1K, default | 10.80 | 10.23 | -5.6% | 3.0% | **worse** |
| reduce_scatter 8K, default | 10.83 | 10.30 | -5.1% | 3.9% | **worse** |
| reduce_scatter 64K, default | 11.91 | 11.38 | -4.7% | 2.9% | **worse** |
| reduce_scatter 1M, default | 12.92 | 12.40 | -4.2% | 2.0% | **worse** |
| reduce_scatter 4M, default | 20.16 | 19.17 | -5.2% | 2.5% | **worse** |
| broadcast 8, default | 6.46 | 6.47 | +0.2% | 2.0% | same within noise |
| broadcast 64, default | 7.84 | 7.56 | -3.7% | 2.0% | **worse** |
| broadcast 1K, default | 8.03 | 7.61 | -5.5% | 2.0% | **worse** |
| broadcast 8K, default | 9.16 | 8.83 | -3.7% | 2.0% | **worse** |
| broadcast 64K, default | 15.74 | 15.79 | +0.3% | 2.0% | same within noise |
| broadcast 1M, default | 38.96 | 38.96 | +0.0% | 2.3% | same within noise |
| broadcast 4M, default | 65.89 | 65.72 | -0.3% | 2.0% | same within noise |
| alltoall 1K, default | 5.60 | 5.70 | +1.8% | 3.8% | same within noise |
| alltoall 8K, default | 7.45 | 6.80 | -9.6% | 2.0% | **worse** |
| alltoall 64K, default | 12.27 | 11.69 | -5.0% | 2.9% | **worse** |
| alltoall 1M, default | 13.64 | 12.88 | -5.9% | 2.8% | **worse** |
| alltoall 4M, default | 21.43 | 20.78 | -3.1% | 2.0% | **worse** |

`RCCL_DDA_ENABLE=0`:

| test | node6100 (Rocky 8) | node6101 (Ubuntu) | change | noise level | verdict |
|---|---:|---:|---:|---:|---|
| sendrecv 8, RCCL_DDA_ENABLE=0 | 7.70 | 7.30 | -5.5% | 7.8% * | same within noise |
| sendrecv 64, RCCL_DDA_ENABLE=0 | 8.38 | 7.92 | -5.8% | 7.8% * | same within noise |
| sendrecv 1K, RCCL_DDA_ENABLE=0 | 8.04 | 7.94 | -1.3% | 7.8% * | same within noise |
| sendrecv 8K, RCCL_DDA_ENABLE=0 | 10.41 | 9.69 | -7.4% | 7.8% * | same within noise |
| sendrecv 64K, RCCL_DDA_ENABLE=0 | 14.44 | 13.81 | -4.6% | 7.8% * | same within noise |
| sendrecv 1M, RCCL_DDA_ENABLE=0 | 31.05 | 29.83 | -4.1% | 7.8% * | same within noise |
| sendrecv 4M, RCCL_DDA_ENABLE=0 | 95.12 | 91.47 | -4.0% | 7.8% * | same within noise |
| all_reduce 8, RCCL_DDA_ENABLE=0 | 15.54 | 15.47 | -0.5% | 7.8% * | same within noise |
| all_reduce 64, RCCL_DDA_ENABLE=0 | 15.28 | 15.23 | -0.3% | 7.8% * | same within noise |
| all_reduce 1K, RCCL_DDA_ENABLE=0 | 16.95 | 16.72 | -1.4% | 7.8% * | same within noise |
| all_reduce 8K, RCCL_DDA_ENABLE=0 | 25.23 | 24.31 | -3.8% | 7.8% * | same within noise |
| all_reduce 64K, RCCL_DDA_ENABLE=0 | 26.84 | 23.93 | -12.2% | 7.8% * | $\color{red}{\textbf{worse}}$ |
| all_reduce 1M, RCCL_DDA_ENABLE=0 | 37.11 | 35.53 | -4.4% | 7.8% * | same within noise |
| all_reduce 4M, RCCL_DDA_ENABLE=0 | 66.85 | 63.92 | -4.6% | 7.8% * | same within noise |
| all_gather 1K, RCCL_DDA_ENABLE=0 | 8.92 | 8.83 | -1.0% | 7.8% * | same within noise |
| all_gather 8K, RCCL_DDA_ENABLE=0 | 8.93 | 9.00 | +0.8% | 7.8% * | same within noise |
| all_gather 64K, RCCL_DDA_ENABLE=0 | 10.85 | 10.58 | -2.6% | 7.8% * | same within noise |
| all_gather 1M, RCCL_DDA_ENABLE=0 | 15.82 | 15.69 | -0.8% | 7.8% * | same within noise |
| all_gather 4M, RCCL_DDA_ENABLE=0 | 22.27 | 21.88 | -1.8% | 7.8% * | same within noise |
| reduce_scatter 1K, RCCL_DDA_ENABLE=0 | 14.79 | 14.28 | -3.6% | 7.8% * | same within noise |
| reduce_scatter 8K, RCCL_DDA_ENABLE=0 | 14.77 | 14.60 | -1.2% | 7.8% * | same within noise |
| reduce_scatter 64K, RCCL_DDA_ENABLE=0 | 15.88 | 15.24 | -4.2% | 7.8% * | same within noise |
| reduce_scatter 1M, RCCL_DDA_ENABLE=0 | 17.02 | 16.19 | -5.1% | 7.8% * | same within noise |
| reduce_scatter 4M, RCCL_DDA_ENABLE=0 | 32.36 | 30.98 | -4.5% | 7.8% * | same within noise |
| broadcast 8, RCCL_DDA_ENABLE=0 | 6.42 | 6.51 | +1.4% | 7.8% * | same within noise |
| broadcast 64, RCCL_DDA_ENABLE=0 | 8.00 | 7.91 | -1.1% | 7.8% * | same within noise |
| broadcast 1K, RCCL_DDA_ENABLE=0 | 7.59 | 8.00 | +5.1% | 7.8% * | same within noise |
| broadcast 8K, RCCL_DDA_ENABLE=0 | 9.37 | 9.24 | -1.4% | 7.8% * | same within noise |
| broadcast 64K, RCCL_DDA_ENABLE=0 | 16.01 | 15.67 | -2.2% | 7.8% * | same within noise |
| broadcast 1M, RCCL_DDA_ENABLE=0 | 39.03 | 39.25 | +0.6% | 7.8% * | same within noise |
| broadcast 4M, RCCL_DDA_ENABLE=0 | 66.45 | 66.00 | -0.7% | 7.8% * | same within noise |
| alltoall 1K, RCCL_DDA_ENABLE=0 | 9.35 | 8.66 | -8.0% | 7.8% * | **worse** |
| alltoall 8K, RCCL_DDA_ENABLE=0 | 9.27 | 8.69 | -6.7% | 7.8% * | same within noise |
| alltoall 64K, RCCL_DDA_ENABLE=0 | 11.03 | 10.40 | -6.1% | 7.8% * | same within noise |
| alltoall 1M, RCCL_DDA_ENABLE=0 | 16.08 | 15.60 | -3.1% | 7.8% * | same within noise |
| alltoall 4M, RCCL_DDA_ENABLE=0 | 22.84 | 21.92 | -4.2% | 7.8% * | same within noise |

- Default: 22 rows differ. 21 are node6100 slower (2.8-9.6%), the same pattern as section 6. all_reduce 64 B is node6100 faster (6.00 vs 6.32 µs). The cause is the same open question as in section 6 (not known).
- `RCCL_DDA_ENABLE=0`: 34 of 36 rows same within the 7.8% limit. all_reduce 64K (-12.2%) and alltoall 1K (-8.0%) differ. These are single runs without recheck data; the cause is not known.
- With DDA on or off, the two nodes take the same RCCL path. The OS does not change which algorithm RCCL selects (measured for all_reduce, all_gather, alltoall and broadcast).

## 8. 2 nodes over Pollara

Rocky 8: node6100-c1 + node6101-c1, 8 ionic rails per node, Slurm jobs 32536097 (2026-12-11, latency) and 33069387 (2026-12-14, bandwidth). Results `results/rocky8-rocm10.2/2node/rccl_lat.md` and `results/rocky8-rocm10.2/2node-pollara-rerun/rccl_2node.md`; details in [`rocky8-network-check.md`](rocky8-network-check.md). Ubuntu ROCm 10.2: node6100 + node6101 as Ubuntu 24.04 hosts. Its 2-node runs did not start: `results/rocm-10.2/node6100/rccl_2node.md` and `rccl_lat.md` say "pending: 2-node tests not run yet", and rocHPL 16 GPUs is pending as well.

| item | Rocky 8 | Ubuntu 24.04 |
|---|---|---|
| ionic user-space provider | upstream rdma-core 66.0 with a PCI-ID match patch (our build); no AMD `libionic` | AMD `libionic` (host install) |
| RCCL transport | default IB-CAST fails (`ionic_dv_qp_set_gda` missing); results use `NCCL_NET=IB` (`NET/IB/0-7/GDRDMA`) | default IB-CAST ("Using network IB-CAST", 8 ionic RoCE HCAs, seen in the 1-node runs on node6101) |
| MPI launch | mpirun through Slurm (srun) | 2-node: not run; the 1-node runs used ssh |

Same columns and noise rule as the 1-node sections. The recheck file has no 2-node rows, and the Ubuntu values do not exist, so no change and no verdict can be given.

| test | node6100 + node6101 (Rocky 8) | node6100 + node6101 (Ubuntu) | change | noise level | verdict |
|---|---:|---:|---:|---:|---|
| RCCL all_reduce, PPN 8, peak busbw (GB/s) | 264.8 | not run | – | – | no comparison |
| RCCL reduce_scatter, PPN 8, peak busbw (GB/s) | 269.6 | not run | – | – | no comparison |
| RCCL alltoall, PPN 8, peak busbw (GB/s) | 78.5 | not run | – | – | no comparison |
| RCCL sendrecv, PPN 8, peak busbw (GB/s) | 33.2 | not run | – | – | no comparison |
| RCCL all_reduce, PPN 1, peak busbw (GB/s) | 43.5 | not run | – | – | no comparison |
| RCCL all_gather, PPN 8 | failed (GPU memory fault on node6100-c1 before the first message) | not run | – | – | no comparison |
| RCCL broadcast, PPN 8 | failed (same) | not run | – | – | no comparison |
| latency sendrecv 8 B, 2 nodes x 1 GPU (µs) | 32.5 | not run | – | – | no comparison |
| latency all_reduce 8 B, 2 nodes x 1 GPU (µs) | 21.9 | not run | – | – | no comparison |
| latency sendrecv 8 B, 2 nodes x 8 GPUs (µs) | 28.7 | not run | – | – | no comparison |
| latency all_reduce 8 B, 2 nodes x 8 GPUs (µs) | 32.6 | not run | – | – | no comparison |
| latency all_reduce 1M, 2 nodes x 8 GPUs (µs) | 63.7 | not run | – | – | no comparison |
| RCCL, default IB-CAST transport | failed (`IBV_WC_REM_ACCESS_ERR`) | not run | – | – | no comparison |
| rocHPL 16 GPUs | failed (UCX `rc_verbs`: `ibv_create_srq()` not supported; `ud_verbs`: UD endpoint timeout) | not run | – | – | no comparison |

- The Rocky 8 failures come from the container software, not from the network: raw RDMA from GPU memory reaches 3,136.77 Gb/s on 8 rails (98.0% of line rate). The missing AMD `libionic` explains the IB-CAST and `rc_verbs` failures (log lines in [`rocky8-network-check.md`](rocky8-network-check.md#8-failures-and-causes)). The `ud_verbs` timeouts and the GPU memory faults on node6100-c1 have no known cause.
- A fair 2-node comparison needs `libionic` in the Rocky 8 images and the Ubuntu ROCm 10.2 2-node run.
