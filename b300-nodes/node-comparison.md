# B300 node comparison — node5901-c1 vs node5900-c1

- Updated: 2026-12-22 10:47 (ET)
- New node: **node5901-c1** (mit_testing, 8 x B300), runs from 2026-12-21. Old node: **node5900-c1**, saved runs from Oct 2026 (newest run per test).
- Same scripts, containers and settings as the node5900-c1 runs; one run per test on each node (NCCL and ib_write_bw were repeated on the new node, see sections 3 and 4).
- Difference = (node5901-c1 − node5900-c1) / node5900-c1; **negative = node5901-c1 is worse**. **Same** = within ±3%; values outside are in bold.
- This file is regenerated after every node5901-c1 job (`compare-nodes.py`); sections marked pending have no result yet.

## Summary

| Benchmark | Status | Works normally? | Same as node5900-c1? |
|---|---|---|---|
| 1. System probe | done | **Yes** | **Different** (NVIDIA driver, active NIC ports) |
| 2. gpu-fryer | done | **Yes** | **Same** |
| 3. NCCL 1-node | done | **Yes** | **Different** (8 of 9 values outside ±3%); 3 repeats: 12 of 13 values confirmed different |
| 4. ib_write_bw | done | **Yes** | **Different** (2 of 4 values outside ±3%); 3 repeats: 2 of 16 values confirmed different |
| 5. cuBLASLt GEMM | done | **Yes** | **Different** (1 of 7 values outside ±3%) |
| 6. Megatron-LM 1-node | done | **Yes** | **Different** (3 of 8 values outside ±3%) |
| 7. Megatron-LM max-throughput sweep | done | **Yes** | **Different** (10 of 28 values outside ±3%) |

**Overall: node5901-c1 works normally, and it differs from node5900-c1 in the sections marked Different.**

## 1. System probe — OS, driver, GPUs, NICs, software

- **Does node5901-c1 work normally?** **Yes**: 8 GPUs visible, container GPU matmul works, modules load, at least as many active 400 Gb/s NIC ports as node5900-c1.
- **Same as node5900-c1?** **Different from node5900-c1** in: NVIDIA driver, active NIC ports (see table).

| Item | node5900-c1 | node5901-c1 | Same? |
|---|---|---|---|
| Probe date | 2026-10-01 11:41:38 | 2026-12-21 16:56:52 | — |
| OS (os-release) | Rocky Linux 8.10 (Green Obsidian) | Rocky Linux 8.10 (Green Obsidian) | same |
| Kernel | 6.12.0-211.47.1.el10_2.x86_64 | 6.12.0-211.47.1.el10_2.x86_64 | same |
| CPU | Intel(R) Xeon(R) 6776P | Intel(R) Xeon(R) 6776P | same |
| NVIDIA driver | 590.48.01 | 620.70.10 | **different** |
| nvidia_peermem | 3 module(s) | 3 module(s) | same |
| GPUs | 8 x NVIDIA B300 SXM6 AC, 275,040 MiB, 1100 W limit, 2032 MHz max, cc 10.3 | 8 x NVIDIA B300 SXM6 AC, 275,040 MiB, 1100 W limit, 2032 MHz max, cc 10.3 | same |
| Active NIC ports | 6 x 400 Gb/sec InfiniBand, 4 x 100 Gb/sec InfiniBand, 1 x 25 Gb/sec Ethernet | 8 x 400 Gb/sec InfiniBand, 4 x 100 Gb/sec InfiniBand, 1 x 25 Gb/sec Ethernet | **different** |
| module apptainer/1.4.2 | OK | OK | same |
| module nvhpc/26.1 | OK | OK | same |
| PyTorch container | torch 2.11.0a0+eb65b36914.nv26.02 / CUDA 13.1, 8 GPUs | torch 2.11.0a0+eb65b36914.nv26.02 / CUDA 13.1, 8 GPUs | same |
| Container bf16 matmul | ok | ok | same |

Sources: `slurm-logs/probe-b300-24550224.out` and `slurm-logs/probe-b300-33981894.out` (`job-probe.sh`).

## 2. gpu-fryer — sustained matmul per GPU (TFLOP/s, 300 s per precision)

- **Does node5901-c1 work normally?** **Yes**: all 8 GPUs ran all 3 precisions, no throttling, no GPU more than 5% below the node mean.
- **Same as node5900-c1?** **Same as node5900-c1**: all 3 compared values are within ±3% (range +0.7% to +2.4%).

| Precision | node5900-c1 mean | GPU range | node5901-c1 mean | GPU range | Difference |
|---|---:|---:|---:|---:|---:|
| FP32 | 797 | 781–812 | 816 | 796–831 | +2.4% |
| BF16 | 1,521 | 1,495–1,546 | 1,549 | 1,510–1,576 | +1.8% |
| FP8 | 4,228 | 4,226–4,233 | 4,259 | 4,259–4,259 | +0.7% |

Throttling reported: node5900-c1 none, node5901-c1 none.

### Per GPU

| GPU | FP32 old | FP32 new | diff | BF16 old | BF16 new | diff | FP8 old | FP8 new | diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GPU0 | 792 | 825 | **+4.2%** | 1,513 | 1,563 | **+3.3%** | 4,226 | 4,259 | +0.8% |
| GPU1 | 800 | 824 | +3.0% | 1,528 | 1,566 | +2.5% | 4,226 | 4,259 | +0.8% |
| GPU2 | 800 | 825 | **+3.1%** | 1,529 | 1,562 | +2.2% | 4,226 | 4,259 | +0.8% |
| GPU3 | 798 | 796 | −0.3% | 1,524 | 1,510 | −0.9% | 4,226 | 4,259 | +0.8% |
| GPU4 | 799 | 831 | **+4.0%** | 1,526 | 1,576 | **+3.3%** | 4,233 | 4,259 | +0.6% |
| GPU5 | 812 | 821 | +1.1% | 1,546 | 1,555 | +0.6% | 4,233 | 4,259 | +0.6% |
| GPU6 | 794 | 805 | +1.3% | 1,507 | 1,530 | +1.6% | 4,226 | 4,259 | +0.8% |
| GPU7 | 781 | 803 | +2.8% | 1,495 | 1,527 | +2.2% | 4,226 | 4,259 | +0.8% |

Files: `out-gpu-fryer/gpu-fryer-node5900-c1-20261001-114942.out`, `out-gpu-fryer/gpu-fryer-node5901-c1-20261221-170127.out`.

## 3. NCCL 1-node — NVLink bus bandwidth, 8 GPUs (GB/s)

- **Does node5901-c1 work normally?** **Yes**: every collective that ran on node5900-c1 ran on node5901-c1 with correct results.
- **Same as node5900-c1?** **Different from node5900-c1**: 8 of 9 compared values are outside ±3% (worse: gather −7.0%, reduce_scatter −9.1%, all_reduce −4.9%; better: sendrecv +4.1%, reduce +5.7%, scatter +7.4%, all_gather +8.4%, alltoall +5.2%); range −9.1% to +8.4%.

Converged busbw = busbw at the largest message (16 GiB), best of out-of-place / in-place (same rule as `COMPARISON-b200-vs-b300.md`).

| Collective | node5900-c1 | node5901-c1 | Difference | Correct (old) | Correct (new) |
|---|---:|---:|---:|---:|---:|
| sendrecv | 638.4 | 664.7 | **+4.1%** | ok | ok |
| reduce | 657.3 | 694.5 | **+5.7%** | ok | ok |
| broadcast | 670.5 | 675.2 | +0.7% | ok | ok |
| gather | 797.5 | 741.5 | **−7.0%** | ok | ok |
| scatter | 689.5 | 740.6 | **+7.4%** | ok | ok |
| reduce_scatter | 759.9 | 691.1 | **−9.1%** | ok | ok |
| all_gather | 646.0 | 700.5 | **+8.4%** | ok | ok |
| all_reduce | 914.3 | 869.3 | **−4.9%** | ok | ok |
| alltoall | 628.0 | 660.4 | **+5.2%** | ok | ok |

### all_reduce busbw vs message size (out-of-place)

| Size | node5900-c1 | node5901-c1 | Difference |
|---|---:|---:|---:|
| 1 MiB | 38.7 | 40.2 | **+3.7%** |
| 4 MiB | 121.6 | 124.6 | +2.4% |
| 16 MiB | 256.7 | 264.6 | **+3.1%** |
| 64 MiB | 402.8 | 416.5 | **+3.4%** |
| 256 MiB | 717.0 | 649.6 | **−9.4%** |
| 1 GiB | 798.4 | 727.1 | **−8.9%** |
| 4 GiB | 904.4 | 820.7 | **−9.3%** |
| 16 GiB | 913.5 | 831.6 | **−9.0%** |

Small messages (≤ 64 MiB) are latency-bound and vary more between runs; the verdict uses the converged (16 GiB) values only.

Files: `out-nccl-1node/nccl-1node-node5900-c1-20261001-120727.out`, `out-nccl-1node/nccl-1node-node5901-c1-20261221-171742.out`.

### Repeat runs on node5901-c1

**Result:** 3 repeats: difference confirmed for sendrecv (converged) +5.1%, reduce (converged) +6.1%, gather (converged) −10.7%, scatter (converged) +8.3%, reduce_scatter (converged) −9.6%, all_gather (converged) +5.8%, all_reduce (converged) −8.3%, alltoall (converged) +7.9%, all_reduce 256 MiB out-of-place −8.6%, all_reduce 1 GiB out-of-place −8.2%, all_reduce 4 GiB out-of-place −8.6%, all_reduce 16 GiB out-of-place −8.3%.

Difference = mean of the repeats vs node5900-c1. Spread = (max − min) / mean of the repeats. "Repeatable difference" = every repeat is outside ±3% with the same sign. node5900-c1 has only one run, so its own run-to-run variation is not known.

| Metric (GB/s) | node5900-c1 | first run | repeat 1 | repeat 2 | repeat 3 | Mean of repeats | Difference | Spread | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sendrecv (converged) | 638.4 | 664.7 | 666.4 | 671.2 | 674.8 | 670.8 | **+5.1%** | 1.3% | **repeatable difference** |
| reduce (converged) | 657.3 | 694.5 | 703.8 | 701.3 | 686.3 | 697.1 | **+6.1%** | 2.5% | **repeatable difference** |
| broadcast (converged) | 670.5 | 675.2 | 680.5 | 679.8 | 682.7 | 681.0 | +1.6% | 0.4% | same |
| gather (converged) | 797.5 | 741.5 | 717.6 | 717.3 | 702.4 | 712.4 | **−10.7%** | 2.1% | **repeatable difference** |
| scatter (converged) | 689.5 | 740.6 | 746.3 | 746.6 | 746.9 | 746.6 | **+8.3%** | 0.1% | **repeatable difference** |
| reduce_scatter (converged) | 759.9 | 691.1 | 696.6 | 681.5 | 681.9 | 686.7 | **−9.6%** | 2.2% | **repeatable difference** |
| all_gather (converged) | 646.0 | 700.5 | 680.5 | 685.7 | 684.7 | 683.7 | **+5.8%** | 0.8% | **repeatable difference** |
| all_reduce (converged) | 914.3 | 869.3 | 839.8 | 852.4 | 823.1 | 838.4 | **−8.3%** | 3.5% | **repeatable difference** |
| alltoall (converged) | 628.0 | 660.4 | 666.7 | 665.9 | 699.7 | 677.4 | **+7.9%** | 5.0% | **repeatable difference** |
| all_reduce 256 MiB out-of-place | 717.0 | 649.6 | 656.0 | 667.2 | 641.9 | 655.0 | **−8.6%** | 3.9% | **repeatable difference** |
| all_reduce 1 GiB out-of-place | 798.4 | 727.1 | 732.0 | 746.1 | 719.5 | 732.5 | **−8.2%** | 3.6% | **repeatable difference** |
| all_reduce 4 GiB out-of-place | 904.4 | 820.7 | 829.3 | 840.2 | 810.4 | 826.6 | **−8.6%** | 3.6% | **repeatable difference** |
| all_reduce 16 GiB out-of-place | 913.5 | 831.6 | 839.8 | 852.4 | 821.2 | 837.8 | **−8.3%** | 3.7% | **repeatable difference** |

Repeat files: `out-nccl-1node/nccl-1node-node5901-c1-20261222-101951.out`, `out-nccl-1node/nccl-1node-node5901-c1-20261222-103000.out`, `out-nccl-1node/nccl-1node-node5901-c1-20261222-103911.out`.

## 4. ib_write_bw — GPUDirect RDMA between two rails of the node (Gb/s)

- **Does node5901-c1 work normally?** **Yes**: all four GPUDirect RDMA paths run at ≥ 85% of the 400 Gb/s NDR link rate.
- **Same as node5900-c1?** **Different from node5900-c1**: 2 of 4 compared values are outside ±3% (better: NIC reads from GPU +4.8%, NIC writes into GPU +4.8%); range −2.9% to +4.8%.

64 MiB RDMA write, 200 iterations. NICs picked from `nvidia-smi topo -m` (first PIX/PXB NIC of GPU0 and GPU1).

|  | node5900-c1 | node5901-c1 |
|---|---|---|
| Client NIC + GPU0 | mlx5_0 | mlx5_0 |
| Server NIC + GPU1 | mlx5_6 | mlx5_6 |
| Link rate | mlx5_0 400 Gb/sec (4X NDR), mlx5_6 400 Gb/sec (4X NDR) | mlx5_0 400 Gb/sec (4X NDR), mlx5_6 400 Gb/sec (4X NDR) |

| Test | node5900-c1 | node5901-c1 | Difference |
|---|---:|---:|---:|
| host mem -> host mem | 404.94 | 408.34 | +0.8% |
| NIC reads from GPU | 373.56 | 391.66 | **+4.8%** |
| NIC writes into GPU | 373.70 | 391.66 | **+4.8%** |
| GPU -> GPU | 403.46 | 391.66 | −2.9% |

### Size sweep, NIC reads from GPU

| Size | node5900-c1 | node5901-c1 | Difference |
|---|---:|---:|---:|
| 4 KiB | 162.81 | 126.85 | **−22.1%** |
| 8 KiB | 324.00 | 252.92 | **−21.9%** |
| 16 KiB | 398.86 | 386.24 | **−3.2%** |
| 32 KiB | 401.21 | 389.22 | −3.0% |
| 64 KiB | 402.64 | 390.43 | **−3.0%** |
| 128 KiB | 403.15 | 391.05 | **−3.0%** |
| 256 KiB | 403.56 | 391.35 | **−3.0%** |
| 512 KiB | 403.72 | 391.47 | **−3.0%** |
| 1 MiB | 403.75 | 391.57 | **−3.0%** |
| 2 MiB | 403.82 | 391.61 | **−3.0%** |
| 4 MiB | 403.84 | 391.63 | **−3.0%** |
| 8 MiB | 403.84 | 391.64 | **−3.0%** |

The verdict uses the four 64 MiB tests only.

Files: `out-ibwrite/ibwrite-1node-24550230.out`, `out-ibwrite/ibwrite-1node-33981897.out`.

### Repeat runs on node5901-c1

**Result:** 3 repeats: difference confirmed for NIC reads from GPU, 64 MiB +7.0%, NIC writes into GPU, 64 MiB +6.6%; 14 value(s) vary between runs.

Difference = mean of the repeats vs node5900-c1. Spread = (max − min) / mean of the repeats. "Repeatable difference" = every repeat is outside ±3% with the same sign. node5900-c1 has only one run, so its own run-to-run variation is not known.

| Metric (Gb/s) | node5900-c1 | first run | repeat 1 | repeat 2 | repeat 3 | Mean of repeats | Difference | Spread | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| host mem -> host mem, 64 MiB | 404.9 | 408.3 | 386.9 | 395.2 | 400.9 | 394.3 | −2.6% | 3.6% | varies between runs |
| NIC reads from GPU, 64 MiB | 373.6 | 391.7 | 403.3 | 395.2 | 400.9 | 399.8 | **+7.0%** | 2.0% | **repeatable difference** |
| NIC writes into GPU, 64 MiB | 373.7 | 391.7 | 413.2 | 395.2 | 386.9 | 398.4 | **+6.6%** | 6.6% | **repeatable difference** |
| GPU -> GPU, 64 MiB | 403.5 | 391.7 | 386.9 | 395.2 | 386.9 | 389.7 | **−3.4%** | 2.1% | varies between runs |
| NIC reads from GPU, 4 KiB | 162.8 | 126.8 | 173.9 | 160.1 | 155.9 | 163.3 | +0.3% | 11.0% | varies between runs |
| NIC reads from GPU, 8 KiB | 324.0 | 252.9 | 348.9 | 319.1 | 312.4 | 326.8 | +0.9% | 11.2% | varies between runs |
| NIC reads from GPU, 16 KiB | 398.9 | 386.2 | 381.9 | 404.5 | 390.2 | 392.2 | −1.7% | 5.7% | varies between runs |
| NIC reads from GPU, 32 KiB | 401.2 | 389.2 | 384.5 | 407.1 | 392.8 | 394.8 | −1.6% | 5.7% | varies between runs |
| NIC reads from GPU, 64 KiB | 402.6 | 390.4 | 385.8 | 408.4 | 394.1 | 396.1 | −1.6% | 5.7% | varies between runs |
| NIC reads from GPU, 128 KiB | 403.1 | 391.1 | 386.3 | 409.0 | 394.7 | 396.7 | −1.6% | 5.7% | varies between runs |
| NIC reads from GPU, 256 KiB | 403.6 | 391.4 | 386.6 | 409.3 | 395.0 | 397.0 | −1.6% | 5.7% | varies between runs |
| NIC reads from GPU, 512 KiB | 403.7 | 391.5 | 386.8 | 409.5 | 395.1 | 397.1 | −1.6% | 5.7% | varies between runs |
| NIC reads from GPU, 1 MiB | 403.8 | 391.6 | 386.8 | 409.6 | 395.2 | 397.2 | −1.6% | 5.7% | varies between runs |
| NIC reads from GPU, 2 MiB | 403.8 | 391.6 | 386.9 | 409.6 | 395.2 | 397.2 | −1.6% | 5.7% | varies between runs |
| NIC reads from GPU, 4 MiB | 403.8 | 391.6 | 386.9 | 409.6 | 395.2 | 397.2 | −1.6% | 5.7% | varies between runs |
| NIC reads from GPU, 8 MiB | 403.8 | 391.6 | 386.9 | 409.6 | 395.2 | 397.3 | −1.6% | 5.7% | varies between runs |

Repeat files: `out-ibwrite/ibwrite-1node-34098006.out`, `out-ibwrite/ibwrite-1node-34098008.out`, `out-ibwrite/ibwrite-1node-34098009.out`.

## 5. cuBLASLt GEMM — sustained throughput per GPU, 7 precisions (TFLOP/s)

- **Does node5901-c1 work normally?** **Yes**: all 7 precisions ran on all 8 GPUs.
- **Same as node5900-c1?** **Different from node5900-c1**: 1 of 7 compared values are outside ±3% (better: FP8 (E4M3) +3.2%); range −0.9% to +3.2%.

Same program and settings as `../cuBLASLt/summary.md` (`lt-bench`, all 8 GPUs at once, shape + algorithm sweep, then the fastest shape for 60 s; first 10 s dropped). Value = mean over the 8 GPUs (INT8 in TOPS).

| Precision | node5900-c1 | node5901-c1 | node5901-c1 GPU range | Difference |
|---|---:|---:|---:|---:|
| FP4 (NVFP4) | 6,877 | 7,011 | 6,826–7,126 | +2.0% |
| FP8 (E4M3) | 2,524 | 2,606 | 2,525–2,711 | **+3.2%** |
| BF16 | 1,437 | 1,439 | 1,396–1,490 | +0.1% |
| FP16 | 1,333 | 1,320 | 1,284–1,345 | −0.9% |
| TF32 | 756 | 759 | 729–809 | +0.5% |
| FP64 | 1.10 | 1.10 | 1.10–1.10 | +0.4% |
| INT8 (TOPS) | 151 | 151 | 151–151 | +0.0% |

### Clocks, power and temperature during the sustained run

Mean over the GPUs, nvidia-smi 1 s samples with GPU utilization ≥ 90%.

| Precision | SM MHz old | SM MHz new | W old | W new | max °C old | max °C new |
|---|---:|---:|---:|---:|---:|---:|
| FP4 (NVFP4) | 1,099 | 1,121 | 1,091 | 1,089 | 74 | 75 |
| FP8 (E4M3) | 1,114 | 1,132 | 1,086 | 1,089 | 75 | 76 |
| BF16 | 1,241 | 1,239 | 1,091 | 1,090 | 76 | 76 |
| FP16 | 1,172 | 1,141 | 1,088 | 1,087 | 76 | 76 |
| TF32 | 1,402 | 1,373 | 1,089 | 1,092 | 75 | 76 |
| FP64 | 2,032 | 2,032 | 276 | 276 | 42 | 42 |
| INT8 (TOPS) | 2,032 | 2,032 | 371 | 370 | 47 | 47 |

Runs: `cuBLASLt/results/b300/fp4-node5901-c1-33981901`, `cuBLASLt/results/b300/fp8-node5901-c1-33981902`, `cuBLASLt/results/b300/bf16-node5901-c1-33981903`, `cuBLASLt/results/b300/fp16-node5901-c1-33981904`, `cuBLASLt/results/b300/tf32-node5901-c1-33981905`, `cuBLASLt/results/b300/fp64-node5901-c1-33981906`, `cuBLASLt/results/b300/int8-node5901-c1-33981898`

## 6. Megatron-LM 1-node — reference ~7B GPT, 1 to 8 GPUs (TFLOP/s per GPU)

- **Does node5901-c1 work normally?** **Yes**: all 8 GPU counts (1..8) finished all 100 iterations.
- **Same as node5900-c1?** **Different from node5900-c1**: 3 of 8 compared values are outside ±3% (better: 1 GPU +6.7%, 2 GPUs +3.7%, 3 GPUs +5.0%); range +0.2% to +6.7%.

Same config as on node5900-c1: 36 layers, hidden 4096, FFN 14336, seq 2048, bf16, micro-batch 4, global batch = 128 x GPUs, 100 iterations, no recompute, TP=PP=1, `pytorch_26.02` container. Value = last-iteration TFLOP/s per GPU.

On node5900-c1 each GPU count was its own job with N GPUs allocated; on node5901-c1 the 8 runs are one Slurm array with all 8 GPUs allocated and `torchrun` using GPUs 0..N-1. The work per GPU is the same.

| #GPUs | GBS | node5900-c1 | node5901-c1 | Difference | iter ms old | iter ms new | Status |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 1,021.2 | 1,089.8 | **+6.7%** | 11,016 | 10,322 | ok |
| 2 | 256 | 1,030.8 | 1,069.1 | **+3.7%** | 10,913 | 10,523 | ok |
| 3 | 384 | 1,025.3 | 1,076.6 | **+5.0%** | 10,972 | 10,449 | ok |
| 4 | 512 | 1,018.3 | 1,037.2 | +1.9% | 11,048 | 10,846 | ok |
| 5 | 640 | 1,015.0 | 1,036.3 | +2.1% | 11,084 | 10,856 | ok |
| 6 | 768 | 1,014.2 | 1,016.0 | +0.2% | 11,092 | 11,072 | ok |
| 7 | 896 | 1,018.3 | 1,025.2 | +0.7% | 11,047 | 10,973 | ok |
| 8 | 1024 | 1,003.2 | 1,023.5 | +2.0% | 11,214 | 10,992 | ok |

## 7. Megatron-LM max-throughput sweep — 30 configs, 8 GPUs (TFLOP/s per GPU)

- **Does node5901-c1 work normally?** **Yes**: all 30 configs have the same outcome (ok / OOM) as on node5900-c1.
- **Same as node5900-c1?** **Different from node5900-c1**: 10 of 28 compared values are outside ±3% (worse: fp8 5b mb4 full −3.6%, fp8 13b mb2 none −6.9%; better: bf16 5b mb8 none +6.8%, bf16 5b mb8 full +4.8%, bf16 13b mb2 full +3.4%, fp8 5b mb4 selective +7.5%, fp8 5b mb8 selective +3.4%, fp8 5b mb16 none +4.4%, fp8 13b mb4 none +6.4%, fp8 13b mb8 full +4.7%); range −6.9% to +7.5%.

Same grid and settings as on node5900-c1 (seq 4096, distributed optimizer, overlapped grad-reduce / param-gather, TP=PP=1, grad-acc 4, 20 iterations): 5B micro 4/8/16 x recompute none/selective/full and 13B micro 2/4/8 x recompute none/full, bf16 and fp8. OOM at the top of the grid is expected. Value = Megatron model TFLOP/s per GPU (peak memory allocated on rank 0).

### Best config per precision

| Precision | node5900-c1 best | config | node5901-c1 best | config | Difference |
|---|---:|---|---:|---|---:|
| bf16 | 1,135.7 | 13b mb4 none | 1,127.9 | 13b mb4 none | −0.7% |
| fp8 | 1,697.5 | 13b mb2 none | 1,687.7 | 13b mb4 none | −0.6% |

### Full grid

| Prec | Model | Micro | Recompute | node5900-c1 | node5901-c1 | Difference |
|---|---|---:|---|---:|---:|---:|
| bf16 | 5b | 4 | none | 1,080.8 (92 GiB) | 1,081.9 (92 GiB) | +0.1% |
| bf16 | 5b | 4 | selective | 1,058.4 (92 GiB) | 1,043.4 (92 GiB) | −1.4% |
| bf16 | 5b | 4 | full | 842.4 (44 GiB) | 828.3 (44 GiB) | −1.7% |
| bf16 | 5b | 8 | none | 1,011.0 (148 GiB) | 1,079.4 (148 GiB) | **+6.8%** |
| bf16 | 5b | 8 | selective | 1,046.1 (148 GiB) | 1,056.6 (148 GiB) | +1.0% |
| bf16 | 5b | 8 | full | 796.6 (52 GiB) | 834.8 (52 GiB) | **+4.8%** |
| bf16 | 5b | 16 | none | 1,059.1 (260 GiB) | 1,083.2 (260 GiB) | +2.3% |
| bf16 | 5b | 16 | selective | 1,054.1 (260 GiB) | 1,064.2 (260 GiB) | +1.0% |
| bf16 | 5b | 16 | full | 830.2 (68 GiB) | 844.0 (68 GiB) | +1.7% |
| bf16 | 13b | 2 | none | 1,062.4 (147 GiB) | 1,082.0 (147 GiB) | +1.8% |
| bf16 | 13b | 2 | full | 814.4 (97 GiB) | 841.9 (97 GiB) | **+3.4%** |
| bf16 | 13b | 4 | none | 1,135.7 (202 GiB) | 1,127.9 (202 GiB) | −0.7% |
| bf16 | 13b | 4 | full | 856.2 (102 GiB) | 870.8 (102 GiB) | +1.7% |
| bf16 | 13b | 8 | none | OOM | OOM | — |
| bf16 | 13b | 8 | full | 880.9 (114 GiB) | 884.5 (114 GiB) | +0.4% |
| fp8 | 5b | 4 | none | 1,325.1 (89 GiB) | 1,362.0 (89 GiB) | +2.8% |
| fp8 | 5b | 4 | selective | 1,272.6 (86 GiB) | 1,368.1 (86 GiB) | **+7.5%** |
| fp8 | 5b | 4 | full | 1,218.1 (49 GiB) | 1,173.8 (49 GiB) | **−3.6%** |
| fp8 | 5b | 8 | none | 1,493.7 (138 GiB) | 1,481.3 (138 GiB) | −0.8% |
| fp8 | 5b | 8 | selective | 1,427.5 (132 GiB) | 1,475.4 (132 GiB) | **+3.4%** |
| fp8 | 5b | 8 | full | 1,201.0 (57 GiB) | 1,217.8 (57 GiB) | +1.4% |
| fp8 | 5b | 16 | none | 1,476.6 (235 GiB) | 1,542.0 (235 GiB) | **+4.4%** |
| fp8 | 5b | 16 | selective | 1,524.1 (223 GiB) | 1,505.8 (223 GiB) | −1.2% |
| fp8 | 5b | 16 | full | 1,194.0 (73 GiB) | 1,223.3 (73 GiB) | +2.5% |
| fp8 | 13b | 2 | none | 1,697.5 (151 GiB) | 1,580.1 (151 GiB) | **−6.9%** |
| fp8 | 13b | 2 | full | 1,175.9 (108 GiB) | 1,201.3 (108 GiB) | +2.2% |
| fp8 | 13b | 4 | none | 1,585.6 (199 GiB) | 1,687.7 (199 GiB) | **+6.4%** |
| fp8 | 13b | 4 | full | 1,280.8 (114 GiB) | 1,310.6 (114 GiB) | +2.3% |
| fp8 | 13b | 8 | none | OOM | OOM | — |
| fp8 | 13b | 8 | full | 1,276.2 (125 GiB) | 1,336.5 (125 GiB) | **+4.7%** |
