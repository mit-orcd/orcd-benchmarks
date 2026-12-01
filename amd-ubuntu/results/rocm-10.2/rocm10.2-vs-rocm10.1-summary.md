# ROCm 10.2 vs ROCm 10.1 on MI355X: summary

This file lists only what differs between ROCm 10.1.0 and ROCm 10.2.0. Details: [`rocm10.2-vs-rocm10.1-compute.md`](rocm10.2-vs-rocm10.1-compute.md) and [`rocm10.2-vs-rocm10.1-interconnect.md`](rocm10.2-vs-rocm10.1-interconnect.md).

- **Recheck (2026-12-01, node6101, 2 runs per version on one day):** 63 rows rechecked. 56 confirmed, 2 were noise, 5 were errors (node6100 vs node6101). node6101 did not change. Details and causes: [`rocm10.2-vs-rocm10.1-recheck.md`](rocm10.2-vs-rocm10.1-recheck.md).
- Change (%): negative = 10.2 worse, positive = 10.2 better. For times: (10.1 − 10.2) / 10.1.
- ROCm 10.2: all 1-node tests ran on **node6101**, 2026-11-30 11:09–14:20 EST. node6100 was held back.
- ROCm 10.1: node6100 and node6101, 2026-10-27 (EDT); 1-node "why" runs on node6100, 2026-10-29 (EDT).
- "Different nodes" means node6100 (10.1) vs node6101 (10.2). Each detail file states its noise threshold.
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

- RCCL 1-node latency, broadcast 4M: +10.5% (node6101). Confirmed by 2 more runs per version (2026-12-01). Cause not known. [Interconnect §3.1](rocm10.2-vs-rocm10.1-interconnect.md#31-default-setting-median-of-three-default-runs)
- RCCL 1-node latency with `RCCL_DDA_ENABLE=0`, all_gather 1K–1M: +28% to +49% (different nodes). Cause not known. [Interconnect §6.1](rocm10.2-vs-rocm10.1-interconnect.md#61-1-node)

## Slower on 10.2

- RCCL 1-node latency, default setting (node6101). Confirmed by 2 more runs per version (2026-12-01).
  - reduce_scatter 1K–4M: -22% to -66%. Both versions select the same DDA-IPC path (debug logs, measured). Cause not known.
  - alltoall 1K–4M: -17% to -54%. 10.2 runs alltoall on DDA-IPC, 10.1 did not (debug logs, measured). That this causes the slowdown is a deduction.
  - all_reduce 64 B, 1K, 1M, 4M: -24% to -49%. DDA-IPC on both versions. Cause not known.
  - all_gather 1K and 8K: -18% and -20%. Cause not known.
  - [Interconnect §3.1](rocm10.2-vs-rocm10.1-interconnect.md#31-default-setting-median-of-three-default-runs)
- RVS FP32 GEMM, N = 1–8: -1.6% to -2.3%. Confirmed by 2 more runs per version (2026-12-01): -1.8% to -2.0%, both on node6101. **Cause, measured:** hipBLASLt 1.5.0 picks a different FP32 kernel (tile MT80x256x32 instead of MT256x256x32), which takes 1.8% longer per call. Deduction: this is a kernel-selection change, because hipBLASLt 1.5.0 has a candidate that reaches the old speed. [Compute §2](rocm10.2-vs-rocm10.1-compute.md#2-rvs-gemm-throughput)

## Fixed, broken, settings

- **Setting change:** on 10.2, `NCCL_ALGO=Ring` or `NCCL_ALGO=Tree` (with `NCCL_PROTO=LL`) takes effect in one node. The change vs 10.1 is all_reduce 64 B–4M -92% to -330%, all_gather -37% to -101%, reduce_scatter -85% to -282% (slower). On 10.1 these settings gave the default time. Confirmed by 2 more runs per version (2026-12-01). **Cause, measured in debug logs:** with the setting, 10.2 skips DDA-IPC (all_reduce and reduce_scatter run ring or tree kernels, all_gather runs the Direct path); 10.1 keeps DDA-IPC. That leaving DDA-IPC makes the calls slower is a deduction. [Interconnect §3.2](rocm10.2-vs-rocm10.1-interconnect.md#32-forced-settings-one-run-per-setting-setting-now-takes-effect)
- **Correctness:** no change. All 7 MX cases pass with the same errors (also in all 4 recheck runs). Every rocHPL run (1–8 GPUs) passes the residual check on both versions. The 1-node run logs show no failed test on either version.
- **2-node all_reduce correctness and chosen setting:** pending: 2-node tests not run yet. [Interconnect §5](rocm10.2-vs-rocm10.1-interconnect.md#5-2-node-all_reduce-correctness-and-chosen-setting)

## Corrected (earlier numbers were wrong)

- hipBLASLt MX GEMM, MXBF8 and MXFP4: earlier -5.0% and -3.7% (different nodes). On node6101: +0.4% and +0.2%, no change. The 10.1 values came from one run on node6100. [Compute §1](rocm10.2-vs-rocm10.1-compute.md#1-hipblaslt-mx-gemm-check)
- rocHPL 4, 6 and 8 GPUs: earlier -3.1% to -3.7% (different nodes). On node6101: 0.0% to -0.7%, no change. node6101 gives 3.0–3.2% less than node6100 on these grids with the same stack. [Compute §4.1](rocm10.2-vs-rocm10.1-compute.md#41-18-gpus)

## No change beyond noise

RVS GEMM FP4, FP6, BF6, FP8, BF8, FP16, BF16, FP64 (N = 1–8); FP4 one-process-per-GPU test; MX GEMM speed for all 7 cases (MXBF8 and MXFP4 after correction); rocHPL 1–8 GPUs (4, 6 and 8 after correction); RCCL 1-node bandwidth (all collectives and the config sweep), including gather at N = 5 and 7: repeat runs (2 per version) show no change; RCCL 1-node latency with the default setting for sendrecv (all sizes), all_reduce 8 B, 8K and 64K, all_gather 64K–4M, broadcast 8 B–1M and alltoall 8K (threshold 10%; the recheck finds some of these change by 3–8%, see the [recheck file](rocm10.2-vs-rocm10.1-recheck.md#11-rccl-latency-1-node-default-setting-µs-per-call)); RCCL 1-node "why" runs for sendrecv and broadcast (with and without `RCCL_DDA_ENABLE=0`).
