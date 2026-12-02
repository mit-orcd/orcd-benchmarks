# ROCm 10.2, 1 node: node6100 (Rocky Linux 8) vs node6101 (Ubuntu 24.04)

node6100: Rocky Linux 8.10 container `node6100-c1`, Slurm job 31240088, 2026-12-01 16:44-18:54 EST, results `results/rocky8-rocm10.2/node6100/`, logs `logs/node6100/rocky8-rocm10.2/`. node6101: Ubuntu 24.04 host, run over ssh on 2026-11-30 11:27-14:21 EST, results `results/rocm-10.2/node6101/`, logs `logs/node6101/rocm10.2/`. Same test scripts and settings, ROCm 10.2.0 on both.

## Summary

- **MX GEMM check:** 7 of 7 cases PASS on both nodes. Speed: 4 cases same within noise, 3 differ (MXFP8 (E4M3), MXBF8 (E5M2), MXFP4 (E2M1): node6100 +3.6% to +4.3%).
- **RVS sweep:** 67 of 72 rows same within noise, 5 differ: FP4 at N = 4, 5, 8 (node6100 lower, -5.2%, -14.9%, -13.5%) and bf8 at N = 3, 6 (node6100 higher, +4.14%, +3.82%, just above the limit).
- **FP4, one process per GPU:** sum +1.9%, same within noise. With one process for 8 GPUs: -3.6%, differs by the rule; the same test varies more than that between two runs on one node (section 3).
- **RCCL bandwidth:** default settings 70 of 70 rows same within noise. Config sweep 54 of 56 same, 2 differ (all_gather N = 3, `no_mscll` and `tree`, node6100 +3.1% and +3.2%).
- **RCCL latency, why runs, rocHPL:** failed on node6100, no data to compare. Causes in the logs: ssh host key check to `node6100-c1.inband`, mpirun slot count, and the OS check in rocHPL's `run_rochpl` script. None of the three is a performance result.
- **Setup:** same GPU model, NUMA layout, kernel, amdgpu driver, GPU firmware, ROCm 10.2 libraries, librccl and hipblaslt-bench binaries. Different: OS, RVS / rccl-tests / Open MPI / UCX / rocHPL builds, container network, launch method (Slurm vs ssh). The container sets no CPU or memory limit.
- **Where node6100 is higher (MX, RVS bf8):** in the RVS fp8, bf8, fp16 and bf16 rows node6100 was also 1.1-5.3% higher than node6101 on ROCm 7.14, when both ran Ubuntu. Deduction: a node difference, not a Rocky 8 effect.

## Noise rule

Change = (node6100 − node6101) / node6101 for throughput. Negative = Rocky 8 worse, positive = Rocky 8 better. (For times the change would be (Ubuntu − Rocky) / Ubuntu; no time results ran on Rocky 8.)

Noise level of a row:
1. **RVS and RCCL bandwidth:** |node6100 − node6101 difference of the same row on ROCm 7.14| + 2%, at least 2%. On ROCm 7.14 both nodes ran Ubuntu with the same software, so that difference is node-to-node plus run-to-run variation. Data: `results/node6100/rocm7.14/` and `results/node6101/rocm7.14/`. Same rule as `logs/node6100/rocky8-rocm10.2/compare_tables.md` (generator `rocky8-rocm10.2/compare_rocky8_tables.py`).
2. **MX GEMM:** no ROCm 7.14 data on node6100. Noise = 2% + run-to-run spread of two ROCm 10.2 runs on node6101 (|r1 − r2| / mean, `results/rocm-10.2/recheck/recheck_data.csv`, columns `10.2 r1`, `10.2 r2`).
3. **FP4 one process per GPU:** no reference data. Noise = 2%.

Run-to-run spread on node6101 (ROCm 10.2, 2 runs, recheck file) for reference: MX 0.0-1.5%; RVS fp32 N = 1-8 0.0-0.1%, fp16 N = 8 0.5%; RCCL bandwidth gather N = 5 5.8%, N = 7 2.5%, N = 8 1.1%, broadcast N = 5/7/8 0.1-0.6%; rocHPL 4/6/8 GPUs 0.0-0.1%.

## Setup

| item | node6100 (Rocky 8) | node6101 (Ubuntu) | same? |
|---|---|---|---|
| OS | Rocky Linux 8.10, container `node6100-c1` on the node6100 host | Ubuntu 24.04.4 LTS, host OS | differs |
| glibc | 2.28 | not recorded in the inputs | not known (OS differs) |
| host compiler of rebuilt tools | gcc 12.2.0 (Spack) | not recorded in the inputs (Ubuntu builds) | not known |
| device compiler | ROCm 10.2 clang (AMD clang 24.0.0git, bdc35841c97f) | same | same |
| launch | Slurm job, `--exclusive`, 8 GPUs, `--mem=0` | ssh to the host | differs |
| CPU / memory limits | none: nproc 256, cpuset 0-255, `cpu.max` max, `memory.max` max | host OS; cgroup limits not recorded | not known (node6100 has no limit) |
| CPU | 2 x EPYC 9575F, 256 logical CPUs | model not recorded in the inputs; NUMA CPU lists 0-255 as on node6100 | same CPU count |
| NUMA | 2 nodes; CPUs 0-63,128-191 / 64-127,192-255; 1,160,439 / 1,161,080 MB | 2 nodes, same CPU lists and sizes (snapshot 2026-12-01) | same |
| network seen by the job | `lo`, `mv0` (10.1.61.64/16) only; `node6100-c1.inband` not reachable by ssh | host interfaces; RCCL latency runs used `NCCL_SOCKET_IFNAME=eno17695np0`, `NCCL_IB_HCA=ionic_0..7` | differs |
| kernel | 6.17.0-42-generic | 6.17.0-42-generic | same |
| amdgpu driver | 6.19.14.31400100 | 6.19.14.31400100 | same |
| GPU firmware | IFWI 00175784, boot 023.040.001.008.000001, PSP_SOSDRV 00.45.00.2F, TA_XGMI 20.00.00.14, PM 04.86.16.03, PLDM 01.26.00.04 | same values (snapshot 2026-12-01) | same |
| GPU mode | SPX / NPS1, 1400 W | SPX / NPS1, 1400 W | same |
| ROCm libraries | ROCm 10.2.0 (`amd-software/rocm-10.2.0`): HIP 7.17.26434, RCCL 2.32.3, hipBLASLt 1.5.0, rocBLAS 5.8.0 | same install path and versions | same |
| librccl used by rccl-tests | `amd-software/rocm-10.2.0/lib/librccl.so.1` | same file | same |
| hipblaslt-bench (MX) | `amd-software/hipblaslt-bench-10.2.0`, hipBLASLt git 8faffed0f | same | same |
| RVS | c82e4aeb, Rocky 8 build `amd-software/rocky8/rvs-10.2.0` | c82e4aeb, Ubuntu build `amd-software/rvs-10.2.0` | same source, different build |
| Open MPI / UCX | 5.0.8 / 1.18.0, Rocky 8 build | 5.0.8 / 1.18.0, Ubuntu build | same version, different build |
| rccl-tests | `build-rocm10.2-rocky8`, `build-mpi-rocm10.2-rocky8` | Ubuntu builds | different build |
| rocHPL | d76d0c3, `build-rocm10.2-rocky8` | d76d0c3, Ubuntu build | same source, different build |

Sources: `results/rocky8-rocm10.2/node6100/setup.txt`, `versions.txt`; `results/rocm-10.2/node6101/versions.txt`; node6101 snapshot `logs/node6101/recheck/run_20261201_155251/snapshot/` (taken one day after the node6101 run); `Librccl path` and `hipBLASLt git version` lines in the RCCL and MX logs of both nodes.

## 1. hipBLASLt MX GEMM check

One GPU (device 0), 8192³, GFLOP/s / 1000 = TFLOP/s. node6101: `results/rocm-10.2/node6101/mx_check.csv` (2026-11-30, 11:40 EST).

| test | node6100 (Rocky 8) | node6101 (Ubuntu) | change | noise level | verdict |
|---|---:|---:|---:|---:|---|
| MXFP8 (E4M3), status | PASS | PASS | – | – | same |
| MXBF8 (E5M2), status | PASS | PASS | – | – | same |
| MXFP6 (E2M3), status | PASS | PASS | – | – | same |
| MXBF6 (E3M2), status | PASS | PASS | – | – | same |
| MXFP4 (E2M1), status | PASS | PASS | – | – | same |
| FP8 x FP4, status | PASS | PASS | – | – | same |
| FP4 x FP8, status | PASS | PASS | – | – | same |
| MXFP8 (E4M3), TFLOP/s | 2,095.3 | 2,023.2 | +3.6% | 2.9% | **differs** |
| MXBF8 (E5M2), TFLOP/s | 2,094.4 | 2,008.1 | +4.3% | 2.6% | **differs** |
| MXFP6 (E2M3), TFLOP/s | 1,254.0 | 1,252.0 | +0.2% | 2.0% | same within noise |
| MXBF6 (E3M2), TFLOP/s | 1,252.5 | 1,260.9 | -0.7% | 2.6% | same within noise |
| MXFP4 (E2M1), TFLOP/s | 3,386.4 | 3,252.0 | +4.1% | 2.3% | **differs** |
| FP8 x FP4, TFLOP/s | 2,256.5 | 2,228.1 | +1.3% | 3.5% | same within noise |
| FP4 x FP8, TFLOP/s | 2,288.7 | 2,266.5 | +1.0% | 2.2% | same within noise |

- The error values are the same on both nodes for every case (for example MXFP4 0.00401659).
- **Differs (node6100 better): MXFP8 (E4M3), MXBF8 (E5M2), MXFP4 (E2M1).** The library and the benchmark binary are the same files on both nodes, and the test runs on one GPU without MPI, so the OS, glibc, compiler and container do not enter the GEMM time (deduction). The RVS 1-GPU fp8 row shows the same direction: node6100 +4.1% on ROCm 10.2 and +3.4% on ROCm 7.14, when both nodes ran Ubuntu. Deduction: GPU 0 of node6100 is faster than GPU 0 of node6101. GPU clocks during the run were not logged; the cause is not known.
- ROCm 7.14 rows of the node6101 MX check: not run (ROCm 10.2 only).

## 2. RVS gst GEMM sweep, aggregate TFLOP/s

node6101: sweep `logs/node6101/rocm10.2/rvs/sweep_20261130_164338` (2026-11-30, 11:44-12:51 EST). Column "7.14 diff" = node6100 vs node6101 on ROCm 7.14 (both Ubuntu).

| test | node6100 (Rocky 8) | node6101 (Ubuntu) | change | 7.14 diff | noise level | verdict |
|---|---:|---:|---:|---:|---:|---|
| fp4, N=1 | 4,078.9 | 3,973.1 | +2.7% | +2.2% | 4.2% | same within noise |
| fp6, N=1 | 1,241.2 | 1,241.2 | +0.0% | -0.0% | 2.0% | same within noise |
| bf6, N=1 | 1,241.2 | 1,242.0 | -0.1% | -0.0% | 2.0% | same within noise |
| fp8, N=1 | 3,771.9 | 3,622.8 | +4.1% | +3.4% | 5.4% | same within noise |
| bf8, N=1 | 3,352.2 | 3,291.9 | +1.8% | +1.1% | 3.1% | same within noise |
| fp16, N=1 | 1,567.8 | 1,522.7 | +3.0% | +3.3% | 5.3% | same within noise |
| bf16, N=1 | 1,677.3 | 1,624.5 | +3.2% | +2.4% | 4.4% | same within noise |
| fp32, N=1 | 150.0 | 151.8 | -1.2% | -1.0% | 3.0% | same within noise |
| fp64, N=1 | 76.8 | 77.7 | -1.2% | -1.0% | 3.0% | same within noise |
| fp4, N=2 | 8,036.5 | 7,866.0 | +2.2% | +2.5% | 4.5% | same within noise |
| fp6, N=2 | 2,483.0 | 2,479.2 | +0.2% | -0.0% | 2.0% | same within noise |
| bf6, N=2 | 2,484.2 | 2,480.8 | +0.1% | -0.0% | 2.0% | same within noise |
| fp8, N=2 | 7,448.6 | 7,194.8 | +3.5% | +4.5% | 6.5% | same within noise |
| bf8, N=2 | 6,714.6 | 6,392.9 | +5.0% | +3.6% | 5.6% | same within noise |
| fp16, N=2 | 3,163.0 | 3,002.0 | +5.4% | +5.3% | 7.3% | same within noise |
| bf16, N=2 | 3,351.4 | 3,225.1 | +3.9% | +4.2% | 6.2% | same within noise |
| fp32, N=2 | 302.6 | 301.6 | +0.3% | -0.2% | 2.2% | same within noise |
| fp64, N=2 | 154.5 | 154.6 | -0.0% | -0.3% | 2.3% | same within noise |
| fp4, N=3 | 11,520.0 | 11,924.0 | -3.4% | -2.9% | 4.9% | same within noise |
| fp6, N=3 | 3,723.5 | 3,718.8 | +0.1% | +0.2% | 2.2% | same within noise |
| bf6, N=3 | 3,721.9 | 3,722.0 | -0.0% | +0.2% | 2.2% | same within noise |
| fp8, N=3 | 11,169.2 | 10,835.0 | +3.1% | +2.5% | 4.5% | same within noise |
| bf8, N=3 | 10,139.6 | 9,736.8 | +4.1% | +1.9% | 3.9% | **differs** |
| fp16, N=3 | 4,744.8 | 4,617.1 | +2.8% | +2.9% | 4.9% | same within noise |
| bf16, N=3 | 5,060.1 | 4,865.1 | +4.0% | +3.6% | 5.6% | same within noise |
| fp32, N=3 | 453.5 | 452.2 | +0.3% | -0.0% | 2.0% | same within noise |
| fp64, N=3 | 231.6 | 231.3 | +0.1% | -0.0% | 2.0% | same within noise |
| fp4, N=4 | 12,190.5 | 12,859.9 | -5.2% | +0.7% | 2.7% | **differs** |
| fp6, N=4 | 4,965.6 | 4,954.9 | +0.2% | +0.1% | 2.1% | same within noise |
| bf6, N=4 | 4,965.8 | 4,954.4 | +0.2% | +0.1% | 2.1% | same within noise |
| fp8, N=4 | 15,163.5 | 14,642.5 | +3.6% | +2.6% | 4.6% | same within noise |
| bf8, N=4 | 13,497.9 | 13,144.1 | +2.7% | +1.8% | 3.8% | same within noise |
| fp16, N=4 | 6,366.4 | 6,161.3 | +3.3% | +3.8% | 5.8% | same within noise |
| bf16, N=4 | 6,783.9 | 6,507.6 | +4.2% | +3.8% | 5.8% | same within noise |
| fp32, N=4 | 604.9 | 602.3 | +0.4% | +0.3% | 2.3% | same within noise |
| fp64, N=4 | 308.8 | 307.9 | +0.3% | +0.3% | 2.3% | same within noise |
| fp4, N=5 | 12,937.2 | 15,201.5 | -14.9% | +7.0% | 9.0% | **differs** |
| fp6, N=5 | 6,206.8 | 6,196.9 | +0.2% | +0.2% | 2.2% | same within noise |
| bf6, N=5 | 6,204.8 | 6,196.0 | +0.1% | +0.2% | 2.2% | same within noise |
| fp8, N=5 | 18,887.9 | 18,417.9 | +2.6% | +2.7% | 4.7% | same within noise |
| bf8, N=5 | 16,973.7 | 16,574.5 | +2.4% | +3.6% | 5.6% | same within noise |
| fp16, N=5 | 7,981.6 | 7,720.4 | +3.4% | +4.1% | 6.1% | same within noise |
| bf16, N=5 | 8,487.2 | 8,164.0 | +4.0% | +3.8% | 5.8% | same within noise |
| fp32, N=5 | 755.8 | 752.8 | +0.4% | +0.3% | 2.3% | same within noise |
| fp64, N=5 | 386.4 | 384.8 | +0.4% | +0.4% | 2.4% | same within noise |
| fp4, N=6 | 15,655.8 | 15,320.8 | +2.2% | -16.9% | 18.9% | same within noise |
| fp6, N=6 | 7,444.2 | 7,437.4 | +0.1% | -0.3% | 2.3% | same within noise |
| bf6, N=6 | 7,444.5 | 7,418.2 | +0.4% | -0.2% | 2.2% | same within noise |
| fp8, N=6 | 22,818.7 | 22,053.9 | +3.5% | +2.6% | 4.6% | same within noise |
| bf8, N=6 | 20,399.1 | 19,648.6 | +3.82% | +1.8% | 3.79% | **differs** |
| fp16, N=6 | 9,601.0 | 9,373.9 | +2.4% | +2.6% | 4.6% | same within noise |
| bf16, N=6 | 10,219.5 | 9,893.7 | +3.3% | +3.2% | 5.2% | same within noise |
| fp32, N=6 | 906.2 | 904.3 | +0.2% | +0.2% | 2.2% | same within noise |
| fp64, N=6 | 463.3 | 462.6 | +0.2% | +0.2% | 2.2% | same within noise |
| fp4, N=7 | 17,661.2 | 17,562.2 | +0.6% | -8.9% | 10.9% | same within noise |
| fp6, N=7 | 8,686.0 | 8,663.0 | +0.3% | +0.6% | 2.6% | same within noise |
| bf6, N=7 | 8,681.0 | 8,673.1 | +0.1% | -0.4% | 2.4% | same within noise |
| fp8, N=7 | 26,368.0 | 25,832.4 | +2.1% | +1.6% | 3.6% | same within noise |
| bf8, N=7 | 23,832.6 | 23,120.8 | +3.1% | +1.7% | 3.7% | same within noise |
| fp16, N=7 | 11,222.8 | 10,895.3 | +3.0% | +3.3% | 5.3% | same within noise |
| bf16, N=7 | 11,930.5 | 11,533.3 | +3.4% | +2.8% | 4.8% | same within noise |
| fp32, N=7 | 1,056.5 | 1,055.1 | +0.1% | +0.1% | 2.1% | same within noise |
| fp64, N=7 | 540.1 | 539.6 | +0.1% | +0.0% | 2.0% | same within noise |
| fp4, N=8 | 15,239.0 | 17,620.8 | -13.5% | -0.4% | 2.4% | **differs** |
| fp6, N=8 | 9,927.9 | 9,845.7 | +0.8% | +0.1% | 2.1% | same within noise |
| bf6, N=8 | 9,922.3 | 9,914.3 | +0.1% | -0.0% | 2.0% | same within noise |
| fp8, N=8 | 30,082.5 | 29,504.4 | +2.0% | +3.3% | 5.3% | same within noise |
| bf8, N=8 | 27,249.3 | 26,547.9 | +2.6% | +2.6% | 4.6% | same within noise |
| fp16, N=8 | 12,740.2 | 12,412.9 | +2.6% | +2.2% | 4.2% | same within noise |
| bf16, N=8 | 13,580.4 | 13,120.8 | +3.5% | +2.7% | 4.7% | same within noise |
| fp32, N=8 | 1,207.7 | 1,206.0 | +0.1% | +0.2% | 2.2% | same within noise |
| fp64, N=8 | 617.3 | 616.5 | +0.1% | +0.2% | 2.2% | same within noise |

Rows that differ:

- **FP4, N = 4, 5, 8 (node6100 worse).** In these runs the per-GPU values spread widely (node6100 N = 5: lowest 1,437.3, highest 3,574.0 TFLOP/s). The same test varies between runs on one node: FP4 at N = 8 on node6100 gave 15,239.0 in the sweep and 18,465 in the FP4 test at 18:51-18:53 EST (section 3, same conf, one process); on node6101 17,620.8 and 19,155. On ROCm 7.14 (both Ubuntu) the node difference was −16.9% at N = 6 and −8.9% at N = 7. With one process per GPU the mean per GPU is 4,103 (node6100) and 4,026 (node6101) TFLOP/s (section 3). Deduction: the FP4 drop is a property of running 4 or more GPUs in one RVS process, and its size changes from run to run; it is not shown to come from Rocky 8. The setup shows no CPU or memory limit that could cause it.
- **bf8, N = 3 and N = 6 (node6100 better), +4.1% and +3.8%,** just above the limits of 3.9% and 3.8%. On ROCm 7.14 (both Ubuntu) node6100 was also higher (+1.9%, +1.8%). Across bf8, fp8, fp16 and bf16, node6100 is 1.8-5.4% higher on ROCm 10.2 and was 1.1-5.3% higher on ROCm 7.14. Deduction: a node (GPU) difference, not Rocky 8.

## 3. FP4, one RVS process per GPU (N = 8)

node6100 values are recomputed from the RVS logs, because the script summary on node6100 shows 0 (awk field shift from the 5-digit timestamp `[ 28132.168397]`; see `rocky8-rocm10.2.md` section 3). The same parser gives the node6101 values in `logs/node6101/rocm10.2/rvs/fp4_multiproc_20261130_191147/summary.txt` exactly (32,210 and 19,155).

| test | node6100 (Rocky 8) | node6101 (Ubuntu) | change | noise level | verdict |
|---|---:|---:|---:|---:|---|
| one process per GPU, sum of 8 GPUs (TFLOP/s) | 32,826 | 32,210 | +1.9% | 2.0% | same within noise |
| one process for 8 GPUs, sum (TFLOP/s) | 18,465 | 19,155 | -3.6% | 2.0% | **differs** |
| one process per GPU, mean per GPU | 4,103 | 4,026 | +1.9% | 2.0% | same within noise |

- One process per GPU: every GPU reaches 4,034-4,174 TFLOP/s on node6100 and 3,901-4,083 on node6101.
- One process for 8 GPUs, −3.6%: differs by the 2% rule. The same measurement on one node varies more than that: node6100 15,239.0 (sweep) vs 18,465 (this test); node6101 17,620.8 (sweep) vs 19,155 (this test). Deduction: run-to-run variation of the single-process FP4 test, not a Rocky 8 effect.

## 4. RCCL bandwidth, 1 node

Bus bandwidth at the largest size, GB/s. Both nodes use the single-process rccl-tests (8 GPUs in one process, no MPI) and the same librccl file. node6100: 2026-12-01 17:57-18:49 EST. node6101: `results/rocm-10.2/node6101/rccl.csv`, runs `rccl_all_20261130_175253` and `rccl_tests_20261130_181248` (2026-11-30, 12:52-13:42 EST).

Default settings:

| test | node6100 (Rocky 8) | node6101 (Ubuntu) | change | 7.14 diff | noise level | verdict |
|---|---:|---:|---:|---:|---:|---|
| all_gather, N=2 | 59.88 | 59.66 | +0.4% | -0.3% | 2.3% | same within noise |
| all_gather, N=3 | 91.29 | 91.65 | -0.4% | -3.7% | 5.7% | same within noise |
| all_gather, N=4 | 167.30 | 168.08 | -0.5% | -0.2% | 2.2% | same within noise |
| all_gather, N=5 | 45.74 | 45.83 | -0.2% | -0.3% | 2.3% | same within noise |
| all_gather, N=6 | 44.47 | 44.50 | -0.1% | -0.1% | 2.1% | same within noise |
| all_gather, N=7 | 43.77 | 43.88 | -0.3% | +0.4% | 2.4% | same within noise |
| all_gather, N=8 | 388.90 | 389.86 | -0.2% | -0.2% | 2.2% | same within noise |
| all_reduce, N=2 | 59.59 | 59.79 | -0.3% | -0.6% | 2.6% | same within noise |
| all_reduce, N=3 | 91.39 | 91.47 | -0.1% | +0.2% | 2.2% | same within noise |
| all_reduce, N=4 | 169.10 | 169.45 | -0.2% | -0.2% | 2.2% | same within noise |
| all_reduce, N=5 | 46.84 | 46.90 | -0.1% | -0.1% | 2.1% | same within noise |
| all_reduce, N=6 | 46.47 | 46.54 | -0.2% | +0.0% | 2.0% | same within noise |
| all_reduce, N=7 | 46.63 | 46.45 | +0.4% | +0.8% | 2.8% | same within noise |
| all_reduce, N=8 | 396.04 | 393.27 | +0.7% | -0.5% | 2.5% | same within noise |
| alltoall, N=2 | 58.57 | 58.96 | -0.7% | -0.8% | 2.8% | same within noise |
| alltoall, N=3 | 112.78 | 113.31 | -0.5% | -0.1% | 2.1% | same within noise |
| alltoall, N=4 | 155.37 | 154.62 | +0.5% | +0.1% | 2.1% | same within noise |
| alltoall, N=5 | 61.32 | 61.45 | -0.2% | +0.4% | 2.4% | same within noise |
| alltoall, N=6 | 61.44 | 61.45 | -0.0% | +0.0% | 2.0% | same within noise |
| alltoall, N=7 | 61.84 | 61.80 | +0.1% | -0.1% | 2.1% | same within noise |
| alltoall, N=8 | 347.36 | 347.69 | -0.1% | +0.0% | 2.0% | same within noise |
| alltoallv, N=2 | 59.08 | 59.08 | +0.0% | -0.6% | 2.6% | same within noise |
| alltoallv, N=3 | 88.10 | 88.13 | -0.0% | -0.0% | 2.0% | same within noise |
| alltoallv, N=4 | 114.05 | 114.74 | -0.6% | +0.0% | 2.0% | same within noise |
| alltoallv, N=5 | 45.54 | 45.19 | +0.8% | +0.5% | 2.5% | same within noise |
| alltoallv, N=6 | 41.47 | 41.56 | -0.2% | +0.4% | 2.4% | same within noise |
| alltoallv, N=7 | 40.82 | 40.80 | +0.0% | +0.8% | 2.8% | same within noise |
| alltoallv, N=8 | 219.09 | 218.85 | +0.1% | -1.0% | 3.0% | same within noise |
| broadcast, N=2 | 62.05 | 61.94 | +0.2% | -1.1% | 3.1% | same within noise |
| broadcast, N=3 | 87.28 | 86.95 | +0.4% | -0.2% | 2.2% | same within noise |
| broadcast, N=4 | 176.45 | 176.08 | +0.2% | +0.2% | 2.2% | same within noise |
| broadcast, N=5 | 39.91 | 39.85 | +0.2% | -0.3% | 2.3% | same within noise |
| broadcast, N=6 | 39.51 | 39.22 | +0.7% | +1.2% | 3.2% | same within noise |
| broadcast, N=7 | 39.39 | 39.45 | -0.2% | -0.1% | 2.1% | same within noise |
| broadcast, N=8 | 389.91 | 390.21 | -0.1% | -0.2% | 2.2% | same within noise |
| gather, N=2 | 61.47 | 61.45 | +0.0% | +0.0% | 2.0% | same within noise |
| gather, N=3 | 122.46 | 122.56 | -0.1% | -0.1% | 2.1% | same within noise |
| gather, N=4 | 182.30 | 182.41 | -0.1% | -0.0% | 2.0% | same within noise |
| gather, N=5 | 73.64 | 75.83 | -2.9% | +3.5% | 5.5% | same within noise |
| gather, N=6 | 77.79 | 80.00 | -2.8% | -1.2% | 3.2% | same within noise |
| gather, N=7 | 87.16 | 87.25 | -0.1% | +4.3% | 6.3% | same within noise |
| gather, N=8 | 424.60 | 424.87 | -0.1% | +0.5% | 2.5% | same within noise |
| reduce, N=2 | 61.72 | 61.74 | -0.0% | -0.5% | 2.5% | same within noise |
| reduce, N=3 | 96.56 | 96.78 | -0.2% | -0.0% | 2.0% | same within noise |
| reduce, N=4 | 170.30 | 170.10 | +0.1% | +0.3% | 2.3% | same within noise |
| reduce, N=5 | 44.91 | 44.17 | +1.7% | +1.1% | 3.1% | same within noise |
| reduce, N=6 | 43.85 | 43.88 | -0.1% | +0.4% | 2.4% | same within noise |
| reduce, N=7 | 43.49 | 44.02 | -1.2% | +1.1% | 3.1% | same within noise |
| reduce, N=8 | 328.63 | 329.65 | -0.3% | -2.0% | 4.0% | same within noise |
| reduce_scatter, N=2 | 55.60 | 57.15 | -2.7% | -1.2% | 3.2% | same within noise |
| reduce_scatter, N=3 | 81.21 | 80.94 | +0.3% | +0.0% | 2.0% | same within noise |
| reduce_scatter, N=4 | 166.42 | 166.65 | -0.1% | +0.2% | 2.2% | same within noise |
| reduce_scatter, N=5 | 45.92 | 45.70 | +0.5% | -0.7% | 2.7% | same within noise |
| reduce_scatter, N=6 | 46.70 | 46.78 | -0.2% | -0.1% | 2.1% | same within noise |
| reduce_scatter, N=7 | 47.21 | 47.06 | +0.3% | +0.4% | 2.4% | same within noise |
| reduce_scatter, N=8 | 390.69 | 389.54 | +0.3% | -0.1% | 2.1% | same within noise |
| scatter, N=2 | 61.35 | 61.57 | -0.4% | -0.3% | 2.3% | same within noise |
| scatter, N=3 | 120.78 | 122.70 | -1.6% | -0.1% | 2.1% | same within noise |
| scatter, N=4 | 178.24 | 178.79 | -0.3% | -0.0% | 2.0% | same within noise |
| scatter, N=5 | 76.41 | 75.84 | +0.8% | +0.7% | 2.7% | same within noise |
| scatter, N=6 | 80.21 | 80.03 | +0.2% | +0.4% | 2.4% | same within noise |
| scatter, N=7 | 84.28 | 83.62 | +0.8% | -0.8% | 2.8% | same within noise |
| scatter, N=8 | 398.31 | 397.56 | +0.2% | -0.1% | 2.1% | same within noise |
| sendrecv, N=2 | 58.38 | 58.83 | -0.8% | +0.1% | 2.1% | same within noise |
| sendrecv, N=3 | 60.70 | 60.53 | +0.3% | +0.4% | 2.4% | same within noise |
| sendrecv, N=4 | 60.62 | 60.63 | -0.0% | +0.2% | 2.2% | same within noise |
| sendrecv, N=5 | 60.45 | 60.66 | -0.3% | +0.5% | 2.5% | same within noise |
| sendrecv, N=6 | 60.29 | 60.58 | -0.5% | -0.4% | 2.4% | same within noise |
| sendrecv, N=7 | 60.46 | 60.80 | -0.6% | +0.1% | 2.1% | same within noise |
| sendrecv, N=8 | 60.33 | 60.64 | -0.5% | -0.3% | 2.3% | same within noise |

Config sweep (all_gather, all_reduce; `no_mscll`, `proto_simple`, `ring`, `tree`; N = 2-8), same rule. 54 of 56 rows same within noise; largest change of those: +4.4%. Rows that differ:

| test | node6100 (Rocky 8) | node6101 (Ubuntu) | change | 7.14 diff | noise level | verdict |
|---|---:|---:|---:|---:|---:|---|
| all_gather, no_mscll, N=3 | 91.35 | 88.64 | +3.1% | -0.9% | 2.9% | **differs** |
| all_gather, tree, N=3 | 91.29 | 88.42 | +3.2% | -1.0% | 3.0% | **differs** |

- The two config rows that differ are node6100 better, at N = 3 only. On node6101 the five N = 3 all_gather runs give 87.44-91.65 GB/s (default 91.65, `no_mscll` 88.64, `tree` 88.42, `ring` 87.81, `proto_simple` 87.44), a 4.8% range; on node6100 `ring` gives 87.97 and the other four 91.29-91.35. At N = 2 and N = 4-8 the configs agree within 0.7% on each node. Deduction: run-to-run variation of all_gather at N = 3, not Rocky 8. RCCL runs inside one process here, so the MPI interface and the container network do not enter these results.

## 5. RCCL latency, 1 node

| test | node6100 (Rocky 8) | node6101 (Ubuntu) | change | noise level | verdict |
|---|---|---|---|---|---|
| 6 runs (default x 3, LL, Ring/LL, Tree/LL) x 6 collectives, 8 B-4 MB | failed, no data | ran (`results/rocm-10.2/node6101/rccl_lat_1node.md`) | – | – | no comparison |

node6100 reason (`logs/node6100/rocky8-rocm10.2/rccl/lat_1node_20261201_234954/rccl_*.log`): `Host key verification failed.` / `ERROR: cannot ssh to node6100-c1.inband`. The launcher runs mpirun over ssh to the `.inband` host name. On node6101 this works; in the node6100 container ssh has no accepted host key for `node6100-c1.inband`, and the container shows only `lo` and `mv0`. The latency and why runs start 8 MPI ranks through the `.inband` host name; the bandwidth runs use no MPI. This is the MPI-launch difference between the two setups.

## 6. 1-node "why" runs

| test | node6100 (Rocky 8) | node6101 (Ubuntu) | change | noise level | verdict |
|---|---|---|---|---|---|
| debug runs (`NCCL_DEBUG=INFO`), 5 collectives | failed, rc=213 | ran | – | – | no comparison |
| timing, default | failed, no data | ran | – | – | no comparison |
| timing, `RCCL_DDA_ENABLE=0` | failed, no data | ran | – | – | no comparison |
| ROCm 7.14 debug and timing runs | not run (ROCm 10.2 only) | ran | – | – | – |

node6100 reasons (`logs/node6100/rocky8-rocm10.2/rccl/why_1node_20261201_235347/`): the debug mpirun (`-np 8 --host node6100-c1.inband:8`) stopped with "There are not enough slots available in the system to satisfy the 8 slots"; the two timing runs stopped with the same ssh host key error as section 5. Why PRRTE saw fewer than 8 slots in the Slurm job is not known from the logs. node6101 results: `results/rocm-10.2/node6101/rccl_why_1node_short.md`.

## 7. rocHPL FP64

| test | node6100 (Rocky 8) | node6101 (Ubuntu), TFLOP/s | change | noise level | verdict |
|---|---|---:|---|---|---|
| 1 GPU | failed (smoke, rc=2) | 60.9 | – | – | no comparison |
| 2 GPUs | not run (stopped after failed smoke) | 123.3 | – | – | no comparison |
| 3 GPUs | not run (stopped after failed smoke) | 187.2 | – | – | no comparison |
| 4 GPUs | not run (stopped after failed smoke) | 243.9 | – | – | no comparison |
| 5 GPUs | not run (stopped after failed smoke) | 315.3 | – | – | no comparison |
| 6 GPUs | not run (stopped after failed smoke) | 370.3 | – | – | no comparison |
| 7 GPUs | not run (stopped after failed smoke) | 443.2 | – | – | no comparison |
| 8 GPUs | not run (stopped after failed smoke) | 496.4 | – | – | no comparison |

node6100 reason (`logs/node6100/rocky8-rocm10.2/rochpl/rochpl_20261201_235025/rochpl_g1_N46080_NB512.log`): "This script is currently supported on Debian, Linuxmint, Ubuntu, CentOS, RHEL, Fedora and SLES", rc=2 after 1 s. The `supported_distro()` check in `../rochpl/build-rocm10.2-rocky8/rocHPL/run_rochpl` accepts only those IDs. Rocky Linux reports `ID="rocky"` (deduction: `/etc/os-release` was not saved). This is a build/launch-script difference: node6101 runs the same script on Ubuntu, which passes the check.
