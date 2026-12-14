# ROCm 10.2 on node6100 under Rocky Linux 8 (1-node and 2-node tests)

node6100 ran as the Slurm node `node6100-c1`: a Rocky Linux 8.10 container on the node6100 host. The ROCm 10.2 user-space tools were rebuilt for Rocky 8. The tests are the ROCm 10.2 1-node tests: MX GEMM check, RVS GEMM sweep, FP4 with one process per GPU, RCCL bandwidth, RCCL latency, the "why" runs and rocHPL. Driver script: `rocky8-rocm10.2/run_1node_rocky8.sh`. Results: `results/rocky8-rocm10.2/node6100/`. Logs: `logs/node6100/rocky8-rocm10.2/`. Section 9 adds the 2-node tests over the AMD Pensando Pollara network (node6100-c1 + node6101-c1). All times are US Eastern (EST).

## Summary

- All seven stages have a valid result. The latest run of each stage is used (`logs/node6100/rocky8-rocm10.2/driver/CHAIN.txt`).
- MX GEMM check: 7 of 7 cases PASS.
- RVS: 72 of 72 runs give results. FP4 with 3 or more GPUs in one RVS process has a large per-GPU spread (14.3-62.7%).
- FP4, one RVS process per GPU: sum 32,826 TFLOP/s over 8 GPUs. The script summary shows 0 because of a parser error; the values come from the raw RVS logs.
- RCCL bandwidth: 140 runs, all with results. RCCL latency: 6 runs x 6 collectives, all with results.
- Why runs: debug logs and timing with and without `RCCL_DDA_ENABLE=0` ran.
- rocHPL: 1-8 GPUs, all 8 runs passed the residual check, 512.0 TFLOP/s on 8 GPUs.
- Earlier attempts of latency, why runs and rocHPL failed. Section 8 lists them with the reasons.
- 2 nodes over Pollara (section 9, 2026-12-11 and 2026-12-14): RCCL works only with `NCCL_NET=IB`. Bandwidth peak at 16 ranks: all_reduce 264.8 GB/s, reduce_scatter 269.6 GB/s (66-67% of 400 GB/s per node). Latency: sendrecv 8 B 32.5 µs (1 GPU per node), 28.7 µs (8 GPUs per node). Failed: RCCL with its default IB-CAST transport, all_gather and broadcast bandwidth, OSU and rocHPL 16 GPUs. The containers lack AMD's `libionic`; details in [`rocky8-network-check.md`](rocky8-network-check.md), admin list in [`admin-actions-rocky8.md`](admin-actions-rocky8.md).
- node6101-c1 (same tests, 2026-12-11), node6102-c1 and node6103-c1 (2026-12-10) are normal: all 7 stages pass, and most 1-node results are the same within noise as node6100-c1. On node6101-c1 GEMM and rocHPL are lower by 2.53-6.0% in some rows (MXFP8 -4.3%, MXFP4 -3.0%, RVS fp8/bf8/fp16/bf16 in 21 rows, rocHPL 2-8 GPUs -2.7% to -3.8%); the cause is not known. Rows with |change| > 10% are RVS FP4 with several GPUs in one process (all three nodes), FP4 one process for 8 GPUs (node6101-c1, node6103-c1), single RCCL bandwidth points (all three nodes, -10.1% to -18.3%), RCCL latency `NCCL_ALGO=Ring NCCL_PROTO=LL` sendrecv at 8 B and 8K-4M (all three nodes 43.8-61.5% faster than node6100-c1), small-size latency points (all_reduce, all_gather, alltoall, sendrecv 64 B; -10.6% to -15.8%, and all_reduce 1K +10.6% to +11.4% on node6103-c1) and all_reduce 64K with `RCCL_DDA_ENABLE=0` (all three nodes); details in [`node-comparison-rocky8.md`](node-comparison-rocky8.md).

## Setup

| item | value |
|---|---|
| node | node6100 host, Slurm node `node6100-c1` |
| container | Rocky Linux 8.10 (Green Obsidian) container on the node6100 host |
| OS | Rocky Linux 8.10 |
| glibc | 2.28 |
| host compiler (rebuilt tools) | gcc 12.2.0 (Spack module `gcc/12.2.0`), cmake 3.27.9 |
| device compiler | ROCm 10.2 clang: AMD clang 24.0.0git (llvm-project bdc35841c97ff51400273b91d7bc05c96e19c2d9) |
| Slurm jobs | 31240088 (MX, RVS, RCCL bandwidth, FP4), 31361571 (rocHPL), 31361666 (latency, why runs); 8 GPUs (gres 0-7) |
| CPU limit seen by the job | none: `nproc` 256, cpuset 0-255, `cpu.max` = `max 100000` |
| memory limit seen by the job | none: `memory.max` = `max` |
| CPU | 2 x AMD EPYC 9575F 64-core, 2 threads per core, 256 logical CPUs |
| NUMA | 2 nodes. Node 0: CPUs 0-63, 128-191, 1,160,439 MB. Node 1: CPUs 64-127, 192-255, 1,161,080 MB. Distance 10 / 32 |
| network seen by the job | `lo` and `mv0` (10.1.61.64/16) only. RCCL lists no ionic RDMA device (`NET/IB : Using [RO]`) |
| Pollara network (2-node tests) | 8 ionic RoCE v2 rails, 400 Gb/s each, usable only with our rdma-core 66.0 build; no AMD `libionic` in the image ([`rocky8-network-check.md`](rocky8-network-check.md)) |
| MPI launch | mpirun on `localhost`, 8 ranks, `NCCL_SOCKET_IFNAME=mv0`, `UCX_TLS=self,sm,rocm` |
| kernel | 6.17.0-42-generic (host kernel) |
| amdgpu driver | 6.19.14.31400100 (RVS reports "amdgpu version 26.04") |
| GPUs | 8 x AMD Instinct MI355X (gfx950), SPX / NPS1, power limit 1400 W, XGMI all links up |
| GPU firmware (GPU 0) | IFWI 00175784 (build 2026/01/22), boot 023.040.001.008.000001, PSP_SOSDRV 00.45.00.2F, TA_XGMI 20.00.00.14, PM 04.86.16.03, PLDM_BUNDLE 01.26.00.04, CP_MEC 44, RLC 43, SDMA 14 |
| ROCm | 10.2.0 (`amd-software/rocm-10.2.0`): HIP 7.17.26434, RCCL 2.32.3, hipBLASLt 1.5.0, rocBLAS 5.8.0 |
| MX benchmark | `hipblaslt-bench`, hipBLASLt git 8faffed0f |
| RVS | 1.7.8, commit c82e4aeb, build `amd-software/rocky8/rvs-10.2.0` |
| Open MPI / UCX | 5.0.8 / 1.18.0, build `amd-software/rocky8/ompi-5.0.8-rocm10.2` |
| numactl / yaml-cpp | 2.0.18 / 0.8.0 (built in `amd-software/rocky8`) |
| rccl-tests | `build-rocm10.2-rocky8` (single process), `build-mpi-rocm10.2-rocky8` (MPI; reports version develop_deprecated:40b1b17) |
| rocHPL | d76d0c3, `rochpl/build-rocm10.2-rocky8` |
| build | 2026-12-01 16:23-16:44 EST; ready at 16:44 after two failed tries for UCX and Open MPI. Log `logs/node6100/rocky8-rocm10.2/build/BUILD.txt` |

Sources: `results/rocky8-rocm10.2/node6100/setup.txt` and `versions.txt` (written by job 31361666), `logs/node6100/rocky8-rocm10.2/build/BUILD.txt`, `logs/node6100/rocky8-rocm10.2/toolchain.txt`, headers of the RCCL and RVS logs.

## 1. hipBLASLt MX GEMM check

2026-12-01 16:44-16:46 EST. One GPU, `hipblaslt-bench`, check at 2048³ and timing at 8192³. TFLOP/s = GFLOP/s / 1000. Source: `results/rocky8-rocm10.2/node6100/mx_check.csv`, logs `logs/node6100/rocky8-rocm10.2/mx/mx_20261201_214431/`.

| case | A x B types | status | TFLOP/s | error | tolerance |
|---|---|---|---:|---:|---:|
| MXFP8 (E4M3) | f8_r x f8_r | PASS | 2,095.3 | 0.00359226 | 0.1 |
| MXBF8 (E5M2) | bf8_r x bf8_r | PASS | 2,094.4 | 0.00372901 | 0.01 |
| MXFP6 (E2M3) | f6_r x f6_r | PASS | 1,254.0 | 0.00354729 | 0.01 |
| MXBF6 (E3M2) | bf6_r x bf6_r | PASS | 1,252.5 | 0.00372501 | 0.01 |
| MXFP4 (E2M1) | f4_r x f4_r | PASS | 3,386.4 | 0.00401659 | 0.01 |
| FP8 x FP4 | f8_r x f4_r | PASS | 2,256.5 | 0.00383805 | 0.01 |
| FP4 x FP8 | f4_r x f8_r | PASS | 2,288.7 | 0.00383805 | 0.01 |

- All 7 cases pass the tolerance check.
- MXFP4 is the fastest case (3,386.4 TFLOP/s). MXFP6 and MXBF6 are the slowest (about 1,250 TFLOP/s).

## 2. RVS gst GEMM sweep

2026-12-01 16:46-17:56 EST. RVS `gst` module, hipBLASLt, 8192 x 8192 x 16384, 30 s per run, all N GPUs in one RVS process. Aggregate TFLOP/s for N GPUs. Source: `results/rocky8-rocm10.2/node6100/rvs_tflops.csv`, logs `logs/node6100/rocky8-rocm10.2/rvs/sweep_20261201_214634/`.

| precision | N=1 | N=2 | N=3 | N=4 | N=5 | N=6 | N=7 | N=8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fp4 | 4,078.9 | 8,036.5 | 11,520.0 | 12,190.5 | 12,937.2 | 15,655.8 | 17,661.2 | 15,239.0 |
| fp6 | 1,241.2 | 2,483.0 | 3,723.5 | 4,965.6 | 6,206.8 | 7,444.2 | 8,686.0 | 9,927.9 |
| bf6 | 1,241.2 | 2,484.2 | 3,721.9 | 4,965.8 | 6,204.8 | 7,444.5 | 8,681.0 | 9,922.3 |
| fp8 | 3,771.9 | 7,448.6 | 11,169.2 | 15,163.5 | 18,887.9 | 22,818.7 | 26,368.0 | 30,082.5 |
| bf8 | 3,352.2 | 6,714.6 | 10,139.6 | 13,497.9 | 16,973.7 | 20,399.1 | 23,832.6 | 27,249.3 |
| fp16 | 1,567.8 | 3,163.0 | 4,744.8 | 6,366.4 | 7,981.6 | 9,601.0 | 11,222.8 | 12,740.2 |
| bf16 | 1,677.3 | 3,351.4 | 5,060.1 | 6,783.9 | 8,487.2 | 10,219.5 | 11,930.5 | 13,580.4 |
| fp32 | 150.0 | 302.6 | 453.5 | 604.9 | 755.8 | 906.2 | 1,056.5 | 1,207.7 |
| fp64 | 76.8 | 154.5 | 231.6 | 308.8 | 386.4 | 463.3 | 540.1 | 617.3 |

- All 72 runs report results.
- For fp6, bf6, fp8, bf8, fp16, bf16, fp32 and fp64, the aggregate grows linearly with N. Per GPU at N = 8: fp8 3,760 TFLOP/s, fp32 151.0, fp64 77.2.
- FP4 does not grow linearly with 3 or more GPUs in one process. The per-GPU values spread widely:

| N | aggregate | lowest GPU | highest GPU | spread (RVS script) |
|---:|---:|---:|---:|---:|
| 1 | 4,078.9 | 4,078.9 | 4,078.9 | 0.0% |
| 2 | 8,036.5 | 4,000.2 | 4,036.3 | 0.9% |
| 3 | 11,520.0 | 3,497.5 | 4,081.9 | 14.3% |
| 4 | 12,190.5 | 2,257.4 | 4,004.8 | 43.6% |
| 5 | 12,937.2 | 1,437.3 | 3,574.0 | 59.8% |
| 6 | 15,655.8 | 1,491.8 | 3,997.1 | 62.7% |
| 7 | 17,661.2 | 1,515.9 | 3,537.3 | 57.1% |
| 8 | 15,239.0 | 1,475.8 | 2,687.2 | 45.1% |

- Section 3 runs FP4 with one process per GPU. Then every GPU gives 4,034-4,174 TFLOP/s. So the low FP4 values come from running several GPUs in one RVS process, not from single GPUs.

## 3. FP4, one RVS process per GPU

2026-12-01 18:50-18:53 EST. Same FP4 config as the sweep (`8x_fp4.conf`), 8 GPUs. "One process per GPU" starts 8 RVS processes at the same time; "one process for 8 GPUs" repeats the sweep run. Logs: `logs/node6100/rocky8-rocm10.2/rvs/fp4_multiproc_20261201_235056/`.

The script summary (`summary.txt`) shows `GPUs=0 sum=0` for both runs. This is a parser error, not a test failure. All 16 RVS runs report `met: TRUE` and PASS. The parser in `rocky8-rocm10.2/fp4_multiproc_rocky8.sh` reads field 5 of each `GFLOPS` line. On this node the RVS timestamp has a leading space (`[ 28132.168397]`), so the fields shift by one and no line matches. The values below are the highest `GFLOPS` value per GPU in the raw logs. This is the rule the script uses.

| GPU id | one process per GPU (TFLOP/s) | one process for 8 GPUs (TFLOP/s) |
|---|---:|---:|
| 19314 | 4,125.5 | 3,000.6 |
| 24206 | 4,118.9 | 1,662.9 |
| 26060 | 4,151.4 | 3,084.2 |
| 29144 | 4,174.4 | 1,609.1 |
| 49070 | 4,083.4 | 3,114.8 |
| 49875 | 4,082.1 | 1,710.1 |
| 52179 | 4,034.4 | 1,702.4 |
| 58501 | 4,056.2 | 2,580.6 |
| **sum** | **32,826** | **18,465** |
| mean per GPU | 4,103 | 2,308 |

- One process per GPU: 4,034.4-4,174.4 TFLOP/s per GPU. This is the single-GPU rate of the sweep (4,078.9 at N = 1).
- One process for 8 GPUs: 18,465 TFLOP/s, 56% of the one-process-per-GPU sum. In the sweep the same run gave 15,239.0.

## 4. RCCL bandwidth, 1 node

2026-12-01 17:56-18:49 EST. Single-process rccl-tests (`build-rocm10.2-rocky8`), N GPUs in one process, no MPI. Bus bandwidth at the largest size (about 8 GB), GB/s. Source: `results/rocky8-rocm10.2/node6100/rccl.csv`, runs `rccl_all_20261201_225732` and `rccl_tests_20261201_231827`. For all_gather and all_reduce the value of the later run is shown.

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

Config sweep (all_gather, all_reduce):

| collective | config | N=2 | N=3 | N=4 | N=5 | N=6 | N=7 | N=8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| all_gather | default | 59.88 | 91.29 | 167.30 | 45.74 | 44.47 | 43.77 | 388.90 |
| all_gather | no_mscll | 59.57 | 91.35 | 167.45 | 45.91 | 44.49 | 43.73 | 388.59 |
| all_gather | proto_simple | 59.58 | 91.33 | 167.08 | 45.89 | 44.21 | 43.74 | 387.92 |
| all_gather | ring | 59.86 | 87.97 | 167.28 | 45.83 | 44.23 | 43.74 | 387.31 |
| all_gather | tree | 59.86 | 91.29 | 167.14 | 45.76 | 44.31 | 43.69 | 387.66 |
| all_reduce | default | 59.59 | 91.39 | 169.10 | 46.84 | 46.47 | 46.63 | 396.04 |
| all_reduce | no_mscll | 59.87 | 91.28 | 168.84 | 47.04 | 46.55 | 46.72 | 396.21 |
| all_reduce | proto_simple | 59.56 | 91.15 | 169.07 | 46.70 | 46.46 | 46.62 | 395.49 |
| all_reduce | ring | 59.51 | 91.31 | 169.22 | 46.86 | 46.47 | 46.74 | 395.64 |
| all_reduce | tree | 28.40 | 25.01 | 62.12 | 15.00 | 15.49 | 16.00 | 122.60 |

- N = 2, 4 and 8 give the highest bandwidth (up to 424.60 GB/s, gather N = 8). all_gather, all_reduce, broadcast, reduce and reduce_scatter drop to 39.39-47.21 GB/s at N = 5, 6 and 7.
- sendrecv stays at 58.38-60.70 GB/s for all N.
- `no_mscll`, `proto_simple` and `ring` change all_gather and all_reduce by less than 1%, except `ring` at all_gather N = 3 (87.97 vs 91.29 GB/s, -3.6%).
- `tree` lowers all_reduce by 52.3-72.6% at every N (N = 8: 122.60 vs 396.04 GB/s). `tree` does not change all_gather by more than 1%.

## 5. RCCL latency, 1 node

2026-12-02 13:53-13:58 EST (job 31361666). rccl-tests MPI build (`build-mpi-rocm10.2-rocky8`), 8 ranks on one node, NUMA-bound ranks, 1000 iterations + 100 warm-up per size, no data check. Time per call in µs, out-of-place. Six runs in this order: default r1, `NCCL_PROTO=LL`, `NCCL_ALGO=Ring NCCL_PROTO=LL`, default r2, `NCCL_ALGO=Tree NCCL_PROTO=LL`, default r3. GPUs were idle before each run. Source: `results/rocky8-rocm10.2/node6100/rccl_lat_1node.md`, logs `logs/node6100/rocky8-rocm10.2/rccl/lat_1node_20261202_185351/`.

| collective | bytes | default, mean of 3 | default, 3 runs | LL | Ring/LL | Tree/LL |
|---|---:|---:|---|---:|---:|---:|
| sendrecv | 8 | 7.2 | 7.1 / 7.0 / 7.6 | 7.4 | 18.2 | 7.5 |
| sendrecv | 64 | 8.1 | 8.1 / 7.9 / 8.4 | 8.0 | 7.3 | 8.4 |
| sendrecv | 1K | 8.3 | 8.8 / 7.9 / 8.2 | 8.5 | 7.6 | 8.0 |
| sendrecv | 8K | 10.1 | 10.2 / 9.8 / 10.3 | 10.1 | 20.9 | 10.2 |
| sendrecv | 64K | 14.4 | 14.8 / 14.1 / 14.2 | 14.5 | 24.9 | 14.3 |
| sendrecv | 1M | 31.0 | 31.5 / 30.5 / 31.1 | 31.0 | 63.3 | 31.3 |
| sendrecv | 4M | 95.1 | 96.4 / 93.5 / 95.3 | 94.8 | 192.0 | 95.5 |
| all_reduce | 8 | 15.7 | 15.6 / 16.4 / 15.1 | 16.3 | 14.3 | 16.2 |
| all_reduce | 64 | 6.3 | 6.2 / 6.2 / 6.5 | 6.6 | 16.5 | 16.3 |
| all_reduce | 1K | 6.3 | 6.5 / 6.3 / 6.2 | 6.6 | 22.2 | 17.7 |
| all_reduce | 8K | 6.5 | 6.4 / 6.8 / 6.3 | 6.4 | 22.7 | 24.9 |
| all_reduce | 64K | 6.6 | 6.8 / 6.6 / 6.5 | 6.6 | 24.3 | 21.0 |
| all_reduce | 1M | 21.4 | 21.8 / 21.5 / 21.0 | 21.9 | 37.0 | 37.5 |
| all_reduce | 4M | 38.7 | 39.6 / 38.5 / 37.9 | 38.8 | 55.4 | 83.5 |
| all_gather | 1K | 5.9 | 6.0 / 5.8 / 5.9 | 6.1 | 9.0 | 9.2 |
| all_gather | 8K | 5.8 | 6.0 / 5.7 / 5.8 | 5.8 | 9.2 | 9.0 |
| all_gather | 64K | 6.8 | 6.7 / 6.6 / 7.0 | 7.0 | 10.8 | 11.1 |
| all_gather | 1M | 7.9 | 7.8 / 8.0 / 7.8 | 7.8 | 16.4 | 16.0 |
| all_gather | 4M | 16.5 | 16.6 / 16.2 / 16.8 | 16.9 | 22.7 | 22.6 |
| reduce_scatter | 1K | 10.8 | 10.8 / 10.8 / 10.7 | 10.6 | 14.6 | 25.5 |
| reduce_scatter | 8K | 10.8 | 10.8 / 10.8 / 10.9 | 10.6 | 15.2 | 25.1 |
| reduce_scatter | 64K | 11.9 | 12.0 / 11.8 / 11.9 | 11.8 | 15.9 | 25.6 |
| reduce_scatter | 1M | 12.8 | 12.8 / 12.8 / 12.8 | 12.8 | 16.6 | 27.8 |
| reduce_scatter | 4M | 19.8 | 19.5 / 19.8 / 20.1 | 19.7 | 32.2 | 38.9 |
| broadcast | 8 | 6.6 | 6.8 / 6.4 / 6.5 | 6.8 | 6.6 | 9.7 |
| broadcast | 64 | 7.9 | 8.0 / 7.8 / 7.8 | 8.0 | 7.9 | 9.5 |
| broadcast | 1K | 7.8 | 7.9 / 7.8 / 7.8 | 7.9 | 7.9 | 9.4 |
| broadcast | 8K | 8.9 | 8.9 / 8.8 / 9.0 | 9.1 | 9.3 | 10.2 |
| broadcast | 64K | 15.7 | 15.9 / 15.7 / 15.6 | 15.8 | 15.9 | 27.0 |
| broadcast | 1M | 39.2 | 39.7 / 39.0 / 38.9 | 20.6 | 20.5 | 39.6 |
| broadcast | 4M | 66.3 | 67.1 / 65.9 / 65.9 | 37.0 | 36.6 | 67.3 |
| alltoall | 1K | 5.7 | 5.7 / 5.6 / 5.9 | 5.8 | 5.7 | 6.0 |
| alltoall | 8K | 7.2 | 7.0 / 7.4 / 7.2 | 7.4 | 7.3 | 7.0 |
| alltoall | 64K | 12.3 | 12.0 / 12.7 / 12.1 | 12.2 | 12.4 | 12.1 |
| alltoall | 1M | 13.5 | 13.5 / 13.4 / 13.5 | 13.4 | 13.7 | 13.2 |
| alltoall | 4M | 21.5 | 21.2 / 21.7 / 21.6 | 21.8 | 21.6 | 21.4 |

- all_gather, reduce_scatter and alltoall at 8 B and 64 B: no value. With 8 ranks the per-rank size is 0 B.
- The three default runs differ by up to 2.9 µs (sendrecv 4M: 93.5-96.4 µs). At 1K and below they differ by up to 1.3 µs (all_reduce 8 B).
- `NCCL_ALGO=Ring NCCL_PROTO=LL` makes sendrecv about 2 times slower at 8 B and at 8K-4M (for example 4M: 192.0 vs 95.1 µs). It also slows all_reduce (1K: 22.2 vs 6.3 µs), all_gather and reduce_scatter.
- `NCCL_ALGO=Tree NCCL_PROTO=LL` slows all_reduce (4M: 83.5 vs 38.7 µs), reduce_scatter (1K: 25.5 vs 10.8 µs) and broadcast at 64K (27.0 vs 15.7 µs).
- `NCCL_PROTO=LL` alone halves broadcast at 1M and 4M (20.6 vs 39.2 µs; 37.0 vs 66.3 µs).

## 6. 1-node "why" runs

2026-12-02 13:59-14:01 EST (job 31361666). Same MPI setup as section 5. Logs: `logs/node6100/rocky8-rocm10.2/rccl/why_1node_20261202_185926/` (digest in `digest.txt`).

### 6.1 Debug logs (`NCCL_DEBUG=INFO`), rank 0

RCCL's choices for all_gather, all_reduce, alltoall, broadcast and sendrecv (counts of log lines from `digest.txt`):

| collective | RCCL choice (count of lines) |
|---|---|
| all_reduce | "AllReduce impl selected: algo DDA-IPC" 205; "AllReduce: 8 Bytes -> Algo TREE proto LL" 13; 1,744 `rcclSelectAllReduce` lines, 104 "disqualified" |
| all_gather | "AllGather impl selected: algo DDA-IPC" 169; "algo Direct" 49; 784 "disqualified" |
| alltoall | "AlltoAll impl selected: algo DDA-IPC" 169; "algo Direct" 49; 392 "disqualified" |
| broadcast | Algo RING proto LL for 8 B-256 KB; Algo RING proto SIMPLE at 512 KB and 1 MB |
| sendrecv | no algorithm line in the digest |

- RCCL 2.32.3 runs all_reduce, all_gather and alltoall on the DDA-IPC path. With DDA-IPC each GPU reads the buffers of the other GPUs directly.
- reduce_scatter is not in the debug run.

### 6.2 Timing, default vs `RCCL_DDA_ENABLE=0`

Logs: `rccl/rccl_2node_why1n_default_20261202_185959` and `rccl/rccl_2node_why1n_nodda_20261202_190048`. One run each, µs per call, out-of-place.

| collective | bytes | default (µs) | RCCL_DDA_ENABLE=0 (µs) | DDA off vs default |
|---|---:|---:|---:|---:|
| sendrecv | 8 | 7.36 | 7.70 | +4.6% |
| sendrecv | 64 | 8.16 | 8.38 | +2.7% |
| sendrecv | 1K | 8.13 | 8.04 | -1.1% |
| sendrecv | 8K | 10.12 | 10.41 | +2.9% |
| sendrecv | 64K | 14.12 | 14.44 | +2.3% |
| sendrecv | 1M | 31.30 | 31.05 | -0.8% |
| sendrecv | 4M | 95.72 | 95.12 | -0.6% |
| all_reduce | 8 | 15.86 | 15.54 | -2.0% |
| all_reduce | 64 | 6.00 | 15.28 | +154.7% |
| all_reduce | 1K | 6.56 | 16.95 | +158.4% |
| all_reduce | 8K | 6.31 | 25.23 | +299.8% |
| all_reduce | 64K | 6.67 | 26.84 | +302.4% |
| all_reduce | 1M | 21.25 | 37.11 | +74.6% |
| all_reduce | 4M | 38.73 | 66.85 | +72.6% |
| all_gather | 1K | 5.84 | 8.92 | +52.7% |
| all_gather | 8K | 5.69 | 8.93 | +56.9% |
| all_gather | 64K | 6.64 | 10.85 | +63.4% |
| all_gather | 1M | 8.08 | 15.82 | +95.8% |
| all_gather | 4M | 16.31 | 22.27 | +36.5% |
| reduce_scatter | 1K | 10.80 | 14.79 | +36.9% |
| reduce_scatter | 8K | 10.83 | 14.77 | +36.4% |
| reduce_scatter | 64K | 11.91 | 15.88 | +33.3% |
| reduce_scatter | 1M | 12.92 | 17.02 | +31.7% |
| reduce_scatter | 4M | 20.16 | 32.36 | +60.5% |
| broadcast | 8 | 6.46 | 6.42 | -0.6% |
| broadcast | 64 | 7.84 | 8.00 | +2.0% |
| broadcast | 1K | 8.03 | 7.59 | -5.5% |
| broadcast | 8K | 9.16 | 9.37 | +2.3% |
| broadcast | 64K | 15.74 | 16.01 | +1.7% |
| broadcast | 1M | 38.96 | 39.03 | +0.2% |
| broadcast | 4M | 65.89 | 66.45 | +0.8% |
| alltoall | 1K | 5.60 | 9.35 | +67.0% |
| alltoall | 8K | 7.45 | 9.27 | +24.4% |
| alltoall | 64K | 12.27 | 11.03 | -10.1% |
| alltoall | 1M | 13.64 | 16.08 | +17.9% |
| alltoall | 4M | 21.43 | 22.84 | +6.6% |

- With DDA off, all_reduce is 2.5-4.0 times slower from 64 B to 64K (for example 64K: 26.84 vs 6.67 µs).
- With DDA off, all_gather is 1.4-2.0 times slower (1M: 15.82 vs 8.08 µs) and reduce_scatter 1.3-1.6 times slower.
- alltoall is 1.7 times slower at 1K with DDA off, but 10.1% faster at 64K (11.03 vs 12.27 µs).
- all_reduce at 8 B runs on TREE/LL, not on DDA-IPC. It does not change with DDA off (15.54 vs 15.86 µs).
- sendrecv and broadcast do not use DDA-IPC. They change by -5.5% to +4.6%. The default runs of section 5 vary by up to 8% at small sizes (sendrecv 8 B: 7.0-7.6 µs). Whether these changes are only run-to-run variation is not known.
- The default timing agrees with the mean of the three default runs of section 5 within 0.7 µs at every point (largest: sendrecv 4M, 95.72 vs 95.1 µs).

## 7. rocHPL FP64

2026-12-02 13:26-13:53 EST (job 31361571). rocHPL d76d0c3, 1 node, 1-8 GPUs, NB = 512, 75% of GPU memory, `UCX_TLS=self,sm,rocm`. Source: `results/rocky8-rocm10.2/node6100/rochpl.csv`, logs `logs/node6100/rocky8-rocm10.2/rochpl/rochpl_20261202_182630/`.

| GPUs | P x Q | N | NB | time (s) | TFLOP/s | TFLOP/s per GPU | passed |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | 1 x 1 | 163,840 | 512 | 47.13 | 62.2 | 62.20 | yes |
| 2 | 1 x 2 | 231,424 | 512 | 64.30 | 128.5 | 64.25 | yes |
| 3 | 1 x 3 | 284,160 | 512 | 78.37 | 195.2 | 65.07 | yes |
| 4 | 2 x 2 | 327,680 | 512 | 92.52 | 253.5 | 63.38 | yes |
| 5 | 1 x 5 | 366,080 | 512 | 99.63 | 328.3 | 65.66 | yes |
| 6 | 2 x 3 | 402,432 | 512 | 112.71 | 385.5 | 64.25 | yes |
| 7 | 1 x 7 | 433,664 | 512 | 117.98 | 460.8 | 65.83 | yes |
| 8 | 2 x 4 | 462,848 | 512 | 129.10 | 512.0 | 64.00 | yes |

- All 8 runs pass the residual check. A smoke run at N = 46,080 on 1 GPU (34.0 TFLOP/s, passed) ran first.
- 8 GPUs: 512.0 TFLOP/s, 64.00 per GPU. Per GPU stays between 62.20 (1 GPU) and 65.83 (7 GPUs).

## 8. Failed and repeated attempts

`logs/node6100/rocky8-rocm10.2/driver/CHAIN.txt` lists 4 chain runs. The first run (job 31240088, 2026-12-01 16:44-18:54 EST) ran all 7 stages. Three stages gave no data; they ran again on 2026-12-02. The results above use the latest run of each stage.

| stage | attempt | result | reason in the logs |
|---|---|---|---|
| RCCL latency | 2026-12-01 18:49 EST, job 31240088 | no data (chain rc=0) | `Host key verification failed.` / `ERROR: cannot ssh to node6100-c1.inband` (`rccl/lat_1node_20261201_234954/rccl_r1.log`) |
| why runs | 2026-12-01 18:53 EST, job 31240088 | no data (chain rc=0) | debug runs: "There are not enough slots available in the system to satisfy the 8 slots"; timing runs: the same ssh host key error (`rccl/why_1node_20261201_235347/`) |
| rocHPL | 2026-12-01 18:50 EST, job 31240088 | failed, rc=1 (smoke run rc=2 after 1 s) | "This script is currently supported on ..." with a list of distributions that does not include Rocky Linux (`rochpl/rochpl_20261201_235025/rochpl_g1_N46080_NB512.log`). The OS check of the `run_rochpl` launch script rejects Rocky Linux |
| RCCL latency | 2026-12-02 13:21 EST, job 31360925 | no data (chain rc=0), all collectives rc=14 | `PMIX ERROR: PMIX_ERROR in file gds_shmem2.c` (`rccl/rccl_2node_lat1n_r1_20261202_182117/`) |
| why runs | 2026-12-02 13:22 EST, job 31360925 | no data (chain rc=0), all collectives rc=14 | the same rc=14 for each collective (`rccl/why_1node_20261202_182227/STATE.txt`) |
| rocHPL | 2026-12-02 13:26 EST, job 31361571 | OK, rc=0 | used in section 7 |
| RCCL latency, why runs | 2026-12-02 13:53-14:01 EST, job 31361666 | OK, rc=0 | used in sections 5 and 6 |

- The chain reports rc=0 for the failed latency and why attempts, although every collective failed. Deduction: the stage scripts do not pass the rc of the single collectives on.
- How the launch was fixed between the attempts is not recorded in these logs. The working runs use mpirun on `localhost` (section 5 header).

## 9. 2-node tests over Pollara

Hosts: `node6100-c1` + `node6101-c1`, 8 x MI355X each, 8 AMD Pensando Pollara NICs each (ionic 26.08.17, RoCE v2, 400 Gb/s, GID index 1). One Slurm job on both nodes; mpirun starts the remote ranks through Slurm (srun), because ssh between the containers fails. The image rdma-core has no ionic provider, so all runs load our upstream rdma-core 66.0 build (`amd-software/rocky8/rdma-core-66.0`). The raw network check, the failure lines and the causes are in [`rocky8-network-check.md`](rocky8-network-check.md). node6102-c1 and node6103-c1 ran no 2-node tests (their 2-node network was not ready).

| test | run | transport (from the logs) | result |
|---|---|---|---|
| RCCL bandwidth | job 32536097, 2026-12-11 12:46-12:47 | RCCL default `NET/IB-CAST`, 8 rails | failed: `IBV_WC_REM_ACCESS_ERR` |
| RCCL latency, default | job 32536097, 2026-12-11 12:48-15:10 | `NET/IB-CAST` | failed: hangs and errors, no value |
| RCCL latency, `NCCL_NET=IB` | job 32536097, 2026-12-11 15:11-15:17 | `NET/IB/0-7/GDRDMA` | 13 of 14 collective runs pass |
| rocHPL 16 GPUs | job 32536097, 2026-12-11 15:18-15:20 | UCX `rc_verbs`, 8 rails | failed: `ibv_create_srq() failed` |
| OSU, 1 rail | job 33069387, 2026-12-14 11:05-11:12 | UCX `rc_verbs` and `ud_verbs` | failed |
| RCCL bandwidth, `NCCL_NET=IB` | job 33069387, 2026-12-14 11:12-12:04 | `NET/IB/0-7/GDRDMA` | data for 9 of 12 runs; 11 of 12 end with a GPU memory fault |
| rocHPL 16 GPUs | job 33069387, 2026-12-14 12:05-12:07 | UCX `ud_verbs`, 8 rails | failed: UD endpoint timeout |

The driver stage of the 2026-12-11 latency runs reports rc=0 (`logs/node6100/rocky8-rocm10.2/2node/driver/CHAIN.txt`), although all default-transport runs failed. The stage is partly failed.

### 9.1 RCCL bandwidth, 2 nodes (`NCCL_NET=IB`)

2026-12-14 11:12-12:04 EST. In-place bus bandwidth, GB/s. Source: `results/rocky8-rocm10.2/2node-pollara-rerun/rccl_2node.{md,csv}`. Line rate: 400 GB/s per node.

| collective | PPN | ranks | 1M | 64M | 1G | peak busbw | @size |
|---|---:|---:|---:|---:|---:|---:|---:|
| all_reduce | 1 | 2 | 11.6 | 40.5 | 43.3 | 43.5 | 4G |
| all_reduce | 2 | 4 | 12.5 | 48.7 | 48.7 | 48.8 | 512M |
| all_reduce | 4 | 8 | 18.2 | 118.6 | 107.1 | 119.5 | 256M |
| all_reduce | 8 | 16 | 32.5 | 191.2 | 248.2 | **264.8** | 512M |
| all_gather | 2 | 4 | 7.5 | 48.7 | – | 48.9 | 512M |
| all_gather | 4 | 8 | 17.9 | 118.4 | 108.0 | 119.5 | 128M |
| reduce_scatter | 8 | 16 | 14.5 | 168.2 | 252.6 | **269.6** | 512M |
| alltoall | 8 | 16 | 17.4 | 73.1 | 75.8 | 78.5 | 512M |
| sendrecv | 8 | 16 | 15.3 | 18.1 | – | 33.2 | 8M |
| all_gather | 1, 8 | 2, 16 | failed | | | | |
| broadcast | 8 | 16 | failed | | | | |

- all_reduce grows with PPN: 43.5, 48.8, 119.5, 264.8 GB/s at PPN 1, 2, 4, 8. At PPN 8 it reaches 66% of the 400 GB/s line rate.
- Only reduce_scatter ran to 16 GiB (239.6 GB/s there). The other runs end at 512M-8G with a GPU memory access fault on node6100-c1. all_gather (PPN 1, 8) and broadcast fault before the first message. The cause is not known.

### 9.2 RCCL latency, 2 nodes (`NCCL_NET=IB`)

2026-12-11 15:11-15:17 EST. 1000 iterations + 100 warm-up, µs per call (out-of-place). Source: `results/rocky8-rocm10.2/2node/rccl_lat.md` (all sizes). "1 node" = node6100-c1, XGMI only, same setting.

| collective | bytes | 2 nodes, 1 GPU/node | 2 nodes, 8 GPU/node | 1 node, 8 GPU/node |
|---|---:|---:|---:|---:|
| sendrecv | 8 | 32.5 | 28.7 | 7.5 |
| sendrecv | 64K | 42.7 | 32.3 | 14.3 |
| sendrecv | 1M | 69.8 | 60.2 | 31.4 |
| all_reduce | 8 | 21.9 | 32.6 | 15.3 |
| all_reduce | 64K | 39.7 | 45.9 | 6.4 |
| all_reduce | 1M | 91.1 | 63.7 | 21.2 |
| all_gather | 1K | – | 44.0 | 6.1 |
| all_gather | 1M | – | 60.8 | 7.9 |
| reduce_scatter | 1K | – | 60.2 | 11.4 |
| reduce_scatter | 1M | – | 72.4 | 13.1 |
| broadcast | 8 | – | 45.7 | 6.7 |
| broadcast | 1M | – | 123.9 | 38.8 |
| alltoall | 1K | – | 44.3 | 5.6 |
| alltoall | 1M | – | 61.0 | 13.4 |

- all_reduce at 2 nodes x 8 GPUs has no value at 4M: the run ended after 1M with a GPU memory access fault on node6100-c1 (rc=134).
- The network adds 21-25 µs to sendrecv at 8 B (28.7-32.5 vs 7.5 µs).

### 9.3 rocHPL, 16 GPUs

No result. Both runs failed in the N = 131,072 smoke run; N = 460,800 was not run.

| run | UCX transport | result | error line |
|---|---|---|---|
| 2026-12-11 15:18 EST, `rochpl_2node_20261211_201805` | `rc_verbs` | failed, rc=1 | `ibv_create_srq() failed: Operation not supported`; `Failed to create UCP worker` |
| 2026-12-14 12:05 EST, `rochpl_2node_20261214_170528`, 2 tries | `ud_verbs` | failed, rc=134 | `ud_ep.c:278  Fatal: UD endpoint ... unhandled timeout error` |

### 9.4 Failed 2-node tests and causes

- RCCL with the default IB-CAST transport: the upstream ionic provider has no `ionic_dv_qp_set_gda` (log: "undefined symbol"); RCCL warns "Upgrade libionic for full IB-CAST support" and gets `IBV_WC_REM_ACCESS_ERR`. The latency runs hung until the timeout: 2 h 21 min 44 s lost.
- OSU and rocHPL with UCX `rc_verbs`: `ibv_create_srq()` is not supported by the upstream provider.
- OSU and rocHPL with UCX `ud_verbs`: UD endpoint timeout at the first MPI collective; cause not known.
- RCCL `NCCL_NET=IB`: GPU memory access faults, only on node6100-c1; cause not known.
- Deduction: AMD's `libionic` (installed on the Ubuntu nodes) provides the GDA calls and SRQ support that the upstream provider lacks. Suggested fix: [`admin-actions-rocky8.md`](admin-actions-rocky8.md).
