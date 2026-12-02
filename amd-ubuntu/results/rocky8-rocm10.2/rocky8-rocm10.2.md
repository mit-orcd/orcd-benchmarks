# ROCm 10.2 on node6100 under Rocky Linux 8: 1-node results

node6100 runs in Slurm as `node6100-c1`: a Rocky Linux 8.10 container on node6100. All tests ran in Slurm job 31240088 on 2026-12-01, 16:44:28-18:54:18 EST (`rocky8-rocm10.2/run_1node_rocky8.sh`, `rocky8-rocm10.2/slurm_tests.sbatch`). Results: `results/rocky8-rocm10.2/node6100/`. Logs: `logs/node6100/rocky8-rocm10.2/`.

## Status

| stage | time (EST, 2026-12-01) | result |
|---|---|---|
| build (last try) | 16:34:58-16:44:21 | OK (`Rocky 8 build READY`) |
| 1. MX GEMM check | 16:44:31-16:46:04 | OK: 7 of 7 cases PASS |
| 2. RVS sweep, N = 1-8 x 9 precisions | 16:46:34-17:56:25 | OK: 72 of 72 rows, every GPU reporting |
| 3. RCCL 1-node bandwidth | 17:56:55-18:49:24 | OK (plot step rc=1, no `rccl_busbw.png`) |
| 4. RCCL 1-node latency | 18:49:54-18:49:55 | **failed**: no data (ssh host key check) |
| 5. rocHPL 1-8 GPUs | 18:50:25-18:50:26 | **failed**: 1-GPU smoke rc=2 (OS check in `run_rochpl`); 2-8 GPUs not run |
| 6. FP4, one process per GPU | 18:50:56-18:53:17 | ran, all RVS actions PASS; script summary shows 0 (parse error), values below are recomputed from the logs |
| 7. "why" runs | 18:53:47-18:53:48 | **failed**: no data (mpirun slots, ssh host key check) |

Source: `logs/node6100/rocky8-rocm10.2/driver/CHAIN.txt` (times there are UTC), `logs/node6100/rocky8-rocm10.2/build/BUILD.txt`.

## Setup

| item | value |
|---|---|
| node | node6100, Slurm node `node6100-c1`, partition `mit_testing`, `--exclusive`, `--gres=gpu:mi355x:8`, `--mem=0` |
| OS | Rocky Linux 8.10 (Green Obsidian), container on the node6100 host kernel |
| glibc | 2.28 |
| host compiler | gcc 12.2.0 (Spack, module `gcc/12.2.0`) for host code; ROCm 10.2 clang (AMD clang 24.0.0git, bdc35841c97f) for device code |
| CPU | 2 x AMD EPYC 9575F 64-core, 2 threads per core, 256 logical CPUs |
| CPU / memory limits seen by the job | `nproc` 256, cpuset 0-255, cgroup `cpu.max` = `max 100000` (no quota), `memory.max` = `max` (no limit), Slurm `cpus_on_node=256` |
| NUMA | 2 nodes. node 0: CPUs 0-63,128-191, 1,160,439 MB. node 1: CPUs 64-127,192-255, 1,161,080 MB. Distance 10/32 |
| network in the container | `lo` and `mv0` (10.1.61.64/16) only |
| kernel | 6.17.0-42-generic (host kernel) |
| amdgpu driver | 6.19.14.31400100 |
| GPUs | 8 x AMD Instinct MI355X (gfx950), SPX / NPS1, power limit 1400 W, XGMI: all 7 links per GPU up |
| GPU firmware (GPU 0) | IFWI 00175784 (build 2026/01/22), boot firmware 023.040.001.008.000001, PSP_SOSDRV 00.45.00.2F, TA_XGMI 20.00.00.14, PM 04.86.16.03, PLDM_BUNDLE 01.26.00.04, CP_MEC1/2 44, RLC 43, SDMA 14 |
| ROCm | 10.2.0 user-space install `amd-software/rocm-10.2.0`: HIP 7.17.26434, RCCL 2.32.3, hipBLASLt 1.5.0, rocBLAS 5.8.0 |
| Rocky 8 builds (`amd-software/rocky8`) | RVS c82e4aeb (RVS 1.7.8), UCX 1.18.0, Open MPI 5.0.8, numactl 2.0.18, yaml-cpp 0.8.0 |
| rccl-tests | `amd-software/src/rccl-tests/build-rocm10.2-rocky8` (single process) and `build-mpi-rocm10.2-rocky8` (MPI) |
| rocHPL | d76d0c3, `../rochpl/build-rocm10.2-rocky8` |
| MX check binary | `amd-software/hipblaslt-bench-10.2.0` (hipBLASLt git 8faffed0f) |

Sources: `results/rocky8-rocm10.2/node6100/setup.txt`, `results/rocky8-rocm10.2/node6100/versions.txt`, `logs/node6100/rocky8-rocm10.2/build/BUILD.txt`. Build: the first four tries stopped on UCX, Open MPI and RVS errors; the fifth try (16:34:58 EST) built all parts and passed the check step.

## 1. hipBLASLt MX GEMM check

`hipblaslt-bench`, one GPU (device 0). Correctness at 2048³, speed at 8192³. Source: `results/rocky8-rocm10.2/node6100/mx_check.csv`, logs in `logs/node6100/rocky8-rocm10.2/mx/mx_20261201_214431/`.

| case | A / B type | status | error | rtol | TFLOP/s at 8192³ |
|---|---|---|---:|---:|---:|
| MXFP8 (E4M3) | f8_r / f8_r | PASS | 0.00359 | 0.1 | 2,095.3 |
| MXBF8 (E5M2) | bf8_r / bf8_r | PASS | 0.00373 | 0.01 | 2,094.4 |
| MXFP6 (E2M3) | f6_r / f6_r | PASS | 0.00355 | 0.01 | 1,254.0 |
| MXBF6 (E3M2) | bf6_r / bf6_r | PASS | 0.00373 | 0.01 | 1,252.5 |
| MXFP4 (E2M1) | f4_r / f4_r | PASS | 0.00402 | 0.01 | 3,386.4 |
| FP8 x FP4 | f8_r / f4_r | PASS | 0.00384 | 0.01 | 2,256.5 |
| FP4 x FP8 | f4_r / f8_r | PASS | 0.00384 | 0.01 | 2,288.7 |

All 7 cases pass, rc=0 on the verify and the speed run.

## 2. RVS gst GEMM sweep

RVS `gst`, all selected GPUs in one RVS process, 30 s per point, peak per-GPU GFLOPS summed. Sweep `logs/node6100/rocky8-rocm10.2/rvs/sweep_20261201_214634`, 16:46-17:56 EST. Source: `results/rocky8-rocm10.2/node6100/rvs_tflops.csv`. Every row has all GPUs reporting.

Aggregate TFLOP/s:

| GPUs | fp4 | fp6 | bf6 | fp8 | bf8 | fp16 | bf16 | fp32 | fp64 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,078.9 | 1,241.2 | 1,241.2 | 3,771.9 | 3,352.2 | 1,567.8 | 1,677.3 | 150.0 | 76.8 |
| 2 | 8,036.5 | 2,483.0 | 2,484.2 | 7,448.6 | 6,714.6 | 3,163.0 | 3,351.4 | 302.6 | 154.5 |
| 3 | 11,520.0 | 3,723.5 | 3,721.9 | 11,169.2 | 10,139.6 | 4,744.8 | 5,060.1 | 453.5 | 231.6 |
| 4 | 12,190.5 | 4,965.6 | 4,965.8 | 15,163.5 | 13,497.9 | 6,366.4 | 6,783.9 | 604.9 | 308.8 |
| 5 | 12,937.2 | 6,206.8 | 6,204.8 | 18,887.9 | 16,973.7 | 7,981.6 | 8,487.2 | 755.8 | 386.4 |
| 6 | 15,655.8 | 7,444.2 | 7,444.5 | 22,818.7 | 20,399.1 | 9,601.0 | 10,219.5 | 906.2 | 463.3 |
| 7 | 17,661.2 | 8,686.0 | 8,681.0 | 26,368.0 | 23,832.6 | 11,222.8 | 11,930.5 | 1,056.5 | 540.1 |
| 8 | 15,239.0 | 9,927.9 | 9,922.3 | 30,082.5 | 27,249.3 | 12,740.2 | 13,580.4 | 1,207.7 | 617.3 |

Mean TFLOP/s per GPU, and the lowest / highest GPU, for FP4:

| GPUs | mean per GPU | lowest GPU | highest GPU |
|---:|---:|---:|---:|
| 1 | 4,078.9 | 4,078.9 | 4,078.9 |
| 2 | 4,018.2 | 4,000.2 | 4,036.3 |
| 3 | 3,840.0 | 3,497.5 | 4,081.9 |
| 4 | 3,047.6 | 2,257.4 | 4,004.8 |
| 5 | 2,587.4 | 1,437.3 | 3,574.0 |
| 6 | 2,609.3 | 1,491.8 | 3,997.1 |
| 7 | 2,523.0 | 1,515.9 | 3,537.3 |
| 8 | 1,904.9 | 1,475.8 | 2,687.2 |

Notes:
- fp6, bf6, fp32 and fp64 scale with N: the mean per GPU stays within 1240.2-1242.1 (fp6, bf6), 150.0-151.3 (fp32) and 76.8-77.3 (fp64) TFLOP/s.
- fp8, bf8, fp16 and bf16: the mean per GPU stays within 3723-3803, 3352-3406, 1568-1603 and 1676-1704 TFLOP/s.
- FP4 does not scale above 3 GPUs: the mean per GPU falls from 4,078.9 (N = 1) to 1,904.9 (N = 8). From N = 4 the per-GPU values within one run spread widely (N = 5: 1,437.3 to 3,574.0 TFLOP/s). With one RVS process per GPU (section 3) every GPU reaches 4,034-4,174 TFLOP/s.

## 3. FP4, one RVS process per GPU

FP4 at N = 8 with the sweep conf `8x_fp4.conf`: (a) 8 RVS processes, one per GPU, started together; (b) one RVS process for all 8 GPUs. 18:50:56-18:53:17 EST. Logs: `logs/node6100/rocky8-rocm10.2/rvs/fp4_multiproc_20261201_235056/`.

**The script summary is wrong.** `summary.txt` shows `GPUs=0 sum=0` for both arms. All 9 RVS runs finished with `tflops-fp4 | GST | PASS` and wrote GFLOPS lines. The summary parser in `rocky8-rocm10.2/fp4_multiproc_rocky8.sh` reads the GPU id from awk field 5. In these logs the timestamp is 5 digits with a leading space (`[ 28132.168397]`), so awk sees one more field and finds no GPU id. The table below applies the same rule (highest `GFLOPS` line per GPU, /1000) to the same logs with a regex parser.

| arm | GPUs | sum TFLOP/s | mean per GPU | lowest GPU | highest GPU |
|---|---:|---:|---:|---:|---:|
| one process per GPU | 8 | 32,826 | 4,103 | 4,034 | 4,174 |
| one process, 8 GPUs | 8 | 18,465 | 2,308 | 1,609 | 3,115 |

Per GPU, one process per GPU (TFLOP/s): 19314 4,125, 24206 4,118, 26060 4,151, 29144 4,174, 49070 4,083, 49875 4,082, 52179 4,034, 58501 4,056.

With one process per GPU all 8 GPUs reach the 1-GPU FP4 rate of the sweep (4,078.9). With one process for 8 GPUs the sum is 18,465 here and 15,239.0 in the sweep (same conf, 16:46-17:56 EST run).

## 4. RCCL bandwidth, 1 node

rccl-tests, single process with 8 GPUs (`build-rocm10.2-rocky8`, no MPI), librccl from `amd-software/rocm-10.2.0`. Bus bandwidth at the largest size (8 GiB; smaller cap for alltoall/alltoallv), GB/s. Runs `logs/node6100/rocky8-rocm10.2/rccl/rccl_all_20261201_225732` (17:57-18:18 EST) and `rccl_tests_20261201_231827` (config sweep, 18:18-18:49 EST). All 70 logs of the collective sweep report `Out of bounds values : 0 OK`. Source: `results/rocky8-rocm10.2/node6100/rccl.csv` and `rccl.md`. The header text of `node6100/rccl.md` names ROCm 7.2.4 / RCCL 2.30.4: that text comes from the analysis template; the logs show RCCL 2.32.3 and ROCm 10.2.0.

Default settings:

| collective | N=2 | N=3 | N=4 | N=5 | N=6 | N=7 | N=8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| all_gather | 59.88 | 91.29 | 167.30 | 45.74 | 44.47 | 43.77 | 388.90 |
| all_reduce | 59.59 | 91.39 | 169.10 | 46.84 | 46.47 | 46.63 | 396.04 |
| alltoall | 58.57 | 112.78 | 155.37 | 61.32 | 61.44 | 61.84 | 347.36 |
| alltoallv | 59.08 | 88.10 | 114.05 | 45.54 | 41.47 | 40.82 | 219.09 |
| broadcast | 62.05 | 87.28 | 176.45 | 39.91 | 39.51 | 39.39 | 389.91 |
| gather | 61.47 | 122.46 | 182.30 | 73.64 | 77.79 | 87.16 | 424.60 |
| reduce | 61.72 | 96.56 | 170.30 | 44.91 | 43.85 | 43.49 | 328.63 |
| reduce_scatter | 55.60 | 81.21 | 166.42 | 45.92 | 46.70 | 47.21 | 390.69 |
| scatter | 61.35 | 120.78 | 178.24 | 76.41 | 80.21 | 84.28 | 398.31 |
| sendrecv | 58.38 | 60.70 | 60.62 | 60.45 | 60.29 | 60.46 | 60.33 |

Config sweep (all_gather and all_reduce):

| collective | config | N=2 | N=3 | N=4 | N=5 | N=6 | N=7 | N=8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| all_gather | no_mscll | 59.57 | 91.35 | 167.45 | 45.91 | 44.49 | 43.73 | 388.59 |
| all_gather | proto_simple | 59.58 | 91.33 | 167.08 | 45.89 | 44.21 | 43.74 | 387.92 |
| all_gather | ring | 59.86 | 87.97 | 167.28 | 45.83 | 44.23 | 43.74 | 387.31 |
| all_gather | tree | 59.86 | 91.29 | 167.14 | 45.76 | 44.31 | 43.69 | 387.66 |
| all_reduce | no_mscll | 59.87 | 91.28 | 168.84 | 47.04 | 46.55 | 46.72 | 396.21 |
| all_reduce | proto_simple | 59.56 | 91.15 | 169.07 | 46.70 | 46.46 | 46.62 | 395.49 |
| all_reduce | ring | 59.51 | 91.31 | 169.22 | 46.86 | 46.47 | 46.74 | 395.64 |
| all_reduce | tree | 28.40 | 25.01 | 62.12 | 15.00 | 15.49 | 16.00 | 122.60 |

Notes:
- The ring-based collectives drop at N = 5, 6, 7 (for example all_reduce 169.10 at N = 4, 46.47-46.84 at N = 5-7, 396.04 at N = 8). sendrecv stays at 58.38-60.70 for all N.
- No config recovers N = 5-7. `tree` lowers all_reduce at every N (122.60 vs 396.04 at N = 8).
- The smoke run (all_reduce, N = 8) gave 396.63 GB/s. The plot step ended with rc=1, so `rccl_busbw.png` was not written.

## 5. RCCL latency, 1 node

**Failed, no data.** All 6 runs (default x 3, `NCCL_PROTO=LL`, `NCCL_ALGO=Ring NCCL_PROTO=LL`, `NCCL_ALGO=Tree NCCL_PROTO=LL`) stopped at 18:49:54-18:49:55 EST before mpirun started. Each `rccl_*.log` in `logs/node6100/rocky8-rocm10.2/rccl/lat_1node_20261201_234954/` contains:

```
Host key verification failed.
ERROR: cannot ssh to node6100-c1.inband
```

The launcher checks ssh to `node6100-c1.inband` before it runs mpirun. The container has no accepted host key for that name. The `rccl_2node_lat1n_*` directories are empty, and `node6100/rccl_lat_1node.md` has only the header.

## 6. 1-node "why" runs

**Failed, no data.** Logs: `logs/node6100/rocky8-rocm10.2/rccl/why_1node_20261201_235347/`, 18:53:47-18:53:48 EST.

| part | result | reason from the logs |
|---|---|---|
| debug runs (`NCCL_DEBUG=INFO`), sendrecv, all_reduce, all_gather, broadcast, alltoall | rc=213 each, no rank logs | mpirun (`-np 8 --host node6100-c1.inband:8`): "There are not enough slots available in the system to satisfy the 8 slots that were requested" |
| timing, default | no data | `Host key verification failed.` / `ERROR: cannot ssh to node6100-c1.inband` |
| timing, `RCCL_DDA_ENABLE=0` | no data | same ssh error; `CURRENT_2NODE_DIR.txt` was not written |

`digest.txt` holds only the section headers. Why PRRTE found fewer than 8 slots inside the Slurm job is not known from the logs.

## 7. rocHPL, 1-8 GPUs

**Failed.** The 1-GPU smoke run (P=1, Q=1, N=46080, NB=512) ended after 1 s with rc=2 and no HPL output, so the script stopped and 2-8 GPUs did not run. Log: `logs/node6100/rocky8-rocm10.2/rochpl/rochpl_20261201_235025/rochpl_g1_N46080_NB512.log` (18:50:25 EST):

```
This script is currently supported on Debian, Linuxmint, Ubuntu, CentOS, RHEL, Fedora and SLES
# rc=2 wall=1s
```

The message comes from `supported_distro()` in `../rochpl/build-rocm10.2-rocky8/rocHPL/run_rochpl`. It exits with 2 when `ID` from `/etc/os-release` is not one of debian, linuxmint, ubuntu, centos, rhel, fedora, sles, tencentos. Rocky Linux sets `ID="rocky"` (deduction: `/etc/os-release` was not saved in the logs). The `rochpl` binary itself was not started. No `rochpl.csv` was written.
