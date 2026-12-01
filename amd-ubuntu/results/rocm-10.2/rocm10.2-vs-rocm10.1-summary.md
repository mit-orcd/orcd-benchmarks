# ROCm 10.2 vs ROCm 10.1 on MI355X: summary

This file lists only what differs between ROCm 10.1.0 and ROCm 10.2.0. Details: [`rocm10.2-vs-rocm10.1-compute.md`](rocm10.2-vs-rocm10.1-compute.md) and [`rocm10.2-vs-rocm10.1-interconnect.md`](rocm10.2-vs-rocm10.1-interconnect.md).

- Change (%): negative = 10.2 is worse, positive = 10.2 is better (for latency: less time on 10.2 is positive).
- ROCm 10.2: all 1-node tests ran on **node6101**, 2026-11-30 11:09–14:20 EST. node6100 was held back.
- ROCm 10.1: node6100 and node6101, 2026-10-27 (EDT); 1-node "why" runs on node6100, 2026-10-29 (EDT).
- "Different nodes" means node6100 (10.1) vs node6101 (10.2). Each detail file states its noise threshold and where it comes from.
- **pending: 2-node tests not run yet** (rocHPL 16 GPUs, RCCL 2-node bandwidth and latency, 2-node all_reduce check and setting choice, 2-node "why" runs).

## Versions

Sources: `results/rocm-10.1/node6100/versions.txt` and `results/rocm-10.2/node6101/versions.txt` (10.2 has no `node6100/versions.txt`).

| Component | ROCm 10.1 | ROCm 10.2 |
|---|---|---|
| ROCm | 10.1.0 | 10.2.0 |
| HIP | 7.16.26385-0000000 | 7.17.26434-0000000 |
| hipBLASLt | 1.4.1 | 1.5.0 |
| RCCL | 2.30.7 | 2.32.3 |
| rocBLAS | 5.7.0 | 5.8.0 |
| AMD clang | 24.0.0git, commit d6f6cb69 | 24.0.0git, commit bdc35841 |

Not changed: amdgpu driver 6.19.14.31400100, kernel 6.17.0-42-generic, UCX 1.18.0, Open MPI 5.0.8, rocHPL d76d0c3, RVS commit c82e4aeb.

## Faster on 10.2

- RCCL 1-node latency, broadcast 4M: +10.5% (node6101). Cause not known. [Interconnect §3.1](rocm10.2-vs-rocm10.1-interconnect.md#31-default-setting-median-of-three-default-runs)
- RCCL 1-node latency with `RCCL_DDA_ENABLE=0`, all_gather 1K–1M: +28% to +49% (different nodes). Cause not known. [Interconnect §6.1](rocm10.2-vs-rocm10.1-interconnect.md#61-1-node)
- RCCL 1-node bandwidth, gather at N = 5 and 7: +8.3% and +7.3% (different nodes, one run each). Cause not known. [Interconnect §1](rocm10.2-vs-rocm10.1-interconnect.md#1-rccl-bandwidth-1-node-8-gpus)

## Slower on 10.2

- RCCL 1-node latency, default setting (node6101):
  - reduce_scatter 1K–4M: -22% to -66%. Cause not known.
  - alltoall 1K–4M: -17% to -54%. The debug logs show a path change: 10.2 runs alltoall on DDA-IPC, 10.1 did not. That this causes the slowdown is a deduction.
  - all_reduce 64 B, 1K, 1M, 4M: -24% to -49%. Cause not known (DDA-IPC on both versions).
  - all_gather 1K and 8K: -18% and -20%. Cause not known.
  - [Interconnect §3.1](rocm10.2-vs-rocm10.1-interconnect.md#31-default-setting-median-of-three-default-runs)
- RVS FP32 GEMM, N = 1–8: -1.6% to -2.3% (node6101 at N = 1 and 8; other N different nodes). Noise for FP32 is 1.2%. ROCm 7.14 on node6101 matches 10.1. Cause not known; hipBLASLt changed from 1.4.1 to 1.5.0. [Compute §2](rocm10.2-vs-rocm10.1-compute.md#2-rvs-gemm-throughput)
- hipBLASLt MX GEMM speed (different nodes): MXBF8 -5.0%, MXFP4 -3.7%. For MXFP4, most of the drop follows the node and day: the ROCm 7.14 control run fell 2.8% too. Cause not known. [Compute §1](rocm10.2-vs-rocm10.1-compute.md#1-hipblaslt-mx-gemm-check)
- rocHPL 4, 6 and 8 GPUs (the P = 2 grids): -3.1% to -3.7% (different nodes). A node effect cannot be separated from the version. [Compute §4.1](rocm10.2-vs-rocm10.1-compute.md#41-18-gpus)

## Fixed, broken, settings

- **Setting change:** on 10.2, `NCCL_ALGO=Ring` or `NCCL_ALGO=Tree` (with `NCCL_PROTO=LL`) takes effect in one node. the change vs 10.1 is all_reduce 64 B–4M -92% to -330%, all_gather -37% to -101%, reduce_scatter -85% to -282% (slower). On 10.1 these settings gave the default time. Cause, a deduction: the setting moves these collectives off the DDA-IPC path on 10.2 (the times match the `RCCL_DDA_ENABLE=0` times). [Interconnect §3.2](rocm10.2-vs-rocm10.1-interconnect.md#32-forced-settings-one-run-per-setting-setting-now-takes-effect)
- **Correctness:** no change. All 7 MX cases pass with the same errors, and every rocHPL run (1–8 GPUs) passes the residual check on both versions. The 1-node run logs show no failed test on either version.
- **2-node all_reduce correctness and chosen setting:** pending: 2-node tests not run yet. [Interconnect §5](rocm10.2-vs-rocm10.1-interconnect.md#5-2-node-all_reduce-correctness-and-chosen-setting)

## No change beyond noise

RVS GEMM FP4, FP6, BF6, FP8, BF8, FP16, BF16, FP64 (N = 1–8); FP4 one-process-per-GPU test; MX GEMM speed for MXFP8, MXFP6, MXBF6, FP8×FP4, FP4×FP8; rocHPL 1, 2, 3, 5, 7 GPUs; RCCL 1-node bandwidth (all collectives and the config sweep, except gather at N = 5 and 7); RCCL 1-node latency with the default setting for sendrecv (all sizes), all_reduce 8 B, 8K and 64K, all_gather 64K–4M, broadcast 8 B–1M and alltoall 8K; RCCL 1-node "why" runs for sendrecv and broadcast (with and without `RCCL_DDA_ENABLE=0`).
