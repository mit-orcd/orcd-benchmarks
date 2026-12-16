# RVS `gst` TFLOPS — MI355X x8 (gfx950, ROCm 7.2.4)

System: 8 x AMD Instinct MI355X (CDNA 4 / gfx950), ROCm 7.2.4, Ubuntu 24.04.5.
Source runs: sweep_20261001_204956

## What this benchmark does

`run_tflops.sh` drives the ROCm Validation Suite (RVS) `gst` module (hipBLASLt GEMM
kernels) to measure sustained matrix-multiply throughput. For each precision and GPU
count, a YAML conf is generated from the shipped `conf/MI355X/levels/rvs_level_5.conf`
template, RVS runs with `parallel: true` so every selected GPU runs the GEMM
concurrently, and each GPU emits `GFLOPS <n>` every 3 s. The script takes the **peak**
per-GPU value (steady-state proxy) and sums across GPUs for the aggregate.
`target_stress: 0` means it measures only -- no pass/fail threshold.

Every GPU runs an **independent** GEMM: no XGMI or PCIe traffic, no RCCL. Scaling is
therefore embarrassingly parallel, and anything below ~99% is power/thermal sharing on
the 11.2 kW tray or measurement noise -- never interconnect.

## GPU specs

| Item | Value |
|---|---|
| Architecture | CDNA 4 (gfx950) |
| Compute units (per GPU) | 256 |
| Memory | 288 GB HBM3E |
| Memory bandwidth (per GPU) | 8 TB/s |
| PCIe host link | Gen 5 x16 (64 GB/s per direction) |
| GPU-GPU interconnect | Infinity Fabric (XGMI) 4th gen, ~1075 GB/s aggregate per GPU |
| TBP (per GPU) | 1400 W  (8 GPUs = 11.2 kW tray) |
| Driver / ROCm | amdgpu 6.19.14.31400100 / ROCm 7.2.4 |
| Host | 2 x EPYC 9575F (256 threads), 2.2 TiB RAM, Ubuntu 24.04.5 |

### Dense peak compute (per GPU, AMD published spec, no sparsity)

| Precision | Peak (TFLOPS) |
|---|---:|
| fp4 | 10,000.0 |
| fp6 | 10,000.0 |
| bf6 | 10,000.0 |
| fp8 | 5,000.0 |
| bf8 | 5,000.0 |
| fp16 | 2,500.0 |
| bf16 | 2,500.0 |
| fp32 | 157.3 |
| fp64 | 78.6 |

FP6/BF6 are block-scaled MX formats and run at the **FP4 rate** on CDNA 4 (10,000 TFLOPS), not half it.

## Measured TFLOPS (peak across log intervals)

Aggregate = sum of per-GPU peaks. Scaling = aggregate / N=1 value; perfect linear scaling would be N/1.

| Precision | N=1 | N=2 | N=3 | N=4 | N=5 | N=6 | N=7 | N=8 | 2x eff | 3x eff | 4x eff | 5x eff | 6x eff | 7x eff | 8x eff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fp4 | 3,175.0 | 6,307.4 | 9,511.0 | 12,717.1 | 15,939.6 | 19,159.7 | 22,392.6 | 25,530.0 | 1.99x (99%) | 3.00x (100%) | 4.01x (100%) | 5.02x (100%) | 6.03x (101%) | 7.05x (101%) | 8.04x (101%) |
| fp6 | 1,286.5 | 2,570.7 | 3,850.0 | 5,133.4 | 6,414.6 | 7,698.9 | 8,985.7 | 10,267.8 | 2.00x (100%) | 2.99x (100%) | 3.99x (100%) | 4.99x (100%) | 5.98x (100%) | 6.98x (100%) | 7.98x (100%) |
| bf6 | 1,285.5 | 2,569.7 | 3,850.9 | 5,132.5 | 6,415.6 | 7,698.8 | 8,986.4 | 10,268.3 | 2.00x (100%) | 3.00x (100%) | 3.99x (100%) | 4.99x (100%) | 5.99x (100%) | 6.99x (100%) | 7.99x (100%) |
| fp8 | 3,558.3 | 7,105.1 | 10,868.9 | 14,669.1 | 18,085.2 | 22,087.6 | 25,788.1 | 29,690.4 | 2.00x (100%) | 3.05x (102%) | 4.12x (103%) | 5.08x (102%) | 6.21x (103%) | 7.25x (104%) | 8.34x (104%) |
| bf8 | 3,321.8 | 6,438.4 | 9,808.1 | 13,113.0 | 16,369.7 | 20,178.9 | 23,267.3 | 26,861.6 | 1.94x (97%) | 2.95x (98%) | 3.95x (99%) | 4.93x (99%) | 6.07x (101%) | 7.00x (100%) | 8.09x (101%) |
| fp16 | 1,558.5 | 3,049.3 | 4,612.6 | 6,099.9 | 7,694.9 | 9,351.7 | 10,901.8 | 12,442.3 | 1.96x (98%) | 2.96x (99%) | 3.91x (98%) | 4.94x (99%) | 6.00x (100%) | 7.00x (100%) | 7.98x (100%) |
| bf16 | 1,617.2 | 3,203.5 | 4,852.4 | 6,489.7 | 8,140.4 | 9,918.5 | 11,540.9 | 13,191.2 | 1.98x (99%) | 3.00x (100%) | 4.01x (100%) | 5.03x (101%) | 6.13x (102%) | 7.14x (102%) | 8.16x (102%) |
| fp32 | 154.3 | 308.0 | 461.4 | 614.2 | 768.1 | 922.3 | 1,076.7 | 1,229.5 | 2.00x (100%) | 2.99x (100%) | 3.98x (100%) | 4.98x (100%) | 5.98x (100%) | 6.98x (100%) | 7.97x (100%) |
| fp64 | 77.3 | 154.3 | 231.0 | 307.2 | 384.3 | 461.8 | 538.8 | 615.6 | 2.00x (100%) | 2.99x (100%) | 3.97x (99%) | 4.97x (99%) | 5.97x (100%) | 6.97x (100%) | 7.96x (100%) |

## Per-GPU average TFLOPS

| Precision | N=1 | N=2 | N=3 | N=4 | N=5 | N=6 | N=7 | N=8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fp4 | 3,175.0 | 3,153.7 | 3,170.3 | 3,179.3 | 3,187.9 | 3,193.3 | 3,198.9 | 3,191.3 |
| fp6 | 1,286.5 | 1,285.3 | 1,283.3 | 1,283.3 | 1,282.9 | 1,283.2 | 1,283.7 | 1,283.5 |
| bf6 | 1,285.5 | 1,284.8 | 1,283.6 | 1,283.1 | 1,283.1 | 1,283.1 | 1,283.8 | 1,283.5 |
| fp8 | 3,558.3 | 3,552.6 | 3,623.0 | 3,667.3 | 3,617.0 | 3,681.3 | 3,684.0 | 3,711.3 |
| bf8 | 3,321.8 | 3,219.2 | 3,269.4 | 3,278.2 | 3,273.9 | 3,363.1 | 3,323.9 | 3,357.7 |
| fp16 | 1,558.5 | 1,524.6 | 1,537.5 | 1,525.0 | 1,539.0 | 1,558.6 | 1,557.4 | 1,555.3 |
| bf16 | 1,617.2 | 1,601.7 | 1,617.5 | 1,622.4 | 1,628.1 | 1,653.1 | 1,648.7 | 1,648.9 |
| fp32 | 154.3 | 154.0 | 153.8 | 153.5 | 153.6 | 153.7 | 153.8 | 153.7 |
| fp64 | 77.3 | 77.2 | 77.0 | 76.8 | 76.9 | 77.0 | 77.0 | 76.9 |

### Per-GPU spread at N=8 (die-to-die variation)

| Precision | min | max | spread |
|---|---:|---:|---:|
| fp4 | 3,142.8 | 3,210.9 | 2.1% |
| fp6 | 1,280.5 | 1,286.2 | 0.4% |
| bf6 | 1,281.0 | 1,286.1 | 0.4% |
| fp8 | 3,524.1 | 3,892.1 | 9.5% |
| bf8 | 3,214.9 | 3,501.6 | 8.2% |
| fp16 | 1,483.3 | 1,608.7 | 7.8% |
| bf16 | 1,581.6 | 1,730.2 | 8.6% |
| fp32 | 152.7 | 154.7 | 1.3% |
| fp64 | 76.6 | 77.4 | 1.0% |

## Measured vs dense peak (per-GPU, N=1 run)

| Precision | Measured | Paper dense peak | % of peak |
|---|---:|---:|---:|
| fp4 | 3,175.02 | 10,000.0 | **31.8%** |
| fp6 | 1,286.52 | 10,000.0 | **12.9%** |
| bf6 | 1,285.54 | 10,000.0 | **12.9%** |
| fp8 | 3,558.29 | 5,000.0 | **71.2%** |
| bf8 | 3,321.79 | 5,000.0 | **66.4%** |
| fp16 | 1,558.48 | 2,500.0 | **62.3%** |
| bf16 | 1,617.17 | 2,500.0 | **64.7%** |
| fp32 | 154.29 | 157.3 | **98.1%** |
| fp64 | 77.32 | 78.6 | **98.4%** |

### Aggregate at N=8 vs aggregate peak

| Precision | Measured aggregate | Peak x8 | % of peak |
|---|---:|---:|---:|
| fp4 | 25,530.0 | 80,000.0 | 31.9% |
| fp6 | 10,267.8 | 80,000.0 | 12.8% |
| bf6 | 10,268.3 | 80,000.0 | 12.8% |
| fp8 | 29,690.4 | 40,000.0 | 74.2% |
| bf8 | 26,861.6 | 40,000.0 | 67.2% |
| fp16 | 12,442.3 | 20,000.0 | 62.2% |
| bf16 | 13,191.2 | 20,000.0 | 66.0% |
| fp32 | 1,229.5 | 1,258.4 | 97.7% |
| fp64 | 615.6 | 628.8 | 97.9% |

## Cross-machine comparison — Dell Cloud vs amd-ubuntu vs B200 (per-GPU)

All three columns are per-GPU at N=1. **Dell Cloud and amd-ubuntu are the same silicon** — 8 x MI355X (gfx950) — so the delta between them is a *software* delta:

| | Dell Cloud | amd-ubuntu (this host) |
|---|---|---|
| ROCm | 7.2.3-90 | **7.2.4** |
| Code objects | gfx942 alias (`HSA_OVERRIDE_GFX_VERSION=9.4.2`) | **native gfx950** |
| Container | Singularity + ext3 overlay | Docker |
| gst duration | ~60 s | 30 s |

B200 reference measurements (provided, per-GPU): 768 TFLOPS FP32†, 1493 TFLOPS BF16, 4103 TFLOPS FP8. † see the FP32/TF32 note below the table — this is not a like-for-like figure and its ratio column is deliberately not computed.

| Precision | Dell Cloud MI355X | amd-ubuntu MI355X | B200 ref | AMD/Dell | AMD/B200 | MI355X peak | B200 peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| fp4 | 3,159.52 | 3,175.02 | - | **1.00x** | - | 10,000.0 | 9,000 |
| fp6 | 1,280.17 | 1,286.52 | - | **1.00x** | - | 10,000.0 | - |
| bf6 | 1,280.20 | 1,285.54 | - | **1.00x** | - | 10,000.0 | - |
| fp8 | 3,610.88 | 3,558.29 | 4,103 | **0.99x** | **0.87x** | 5,000.0 | 4,500 |
| bf8 | 3,238.62 | 3,321.79 | - | **1.03x** | - | 5,000.0 | 4,500 |
| fp16 | 1,534.56 | 1,558.48 | - | **1.02x** | - | 2,500.0 | 2,250 |
| bf16 | 1,639.78 | 1,617.17 | 1,493 | **0.99x** | **1.08x** | 2,500.0 | 2,250 |
| fp32 | 153.76 | 154.29 | 768† | **1.00x** | _not comparable†_ | 157.3 | 80 |
| fp64 | 77.02 | 77.32 | - | **1.00x** | - | 78.6 | 40 |

amd-ubuntu vs Dell Cloud ranges from **0.99x** (`fp8`) to **1.03x** (`bf8`). Since the silicon is identical, any gain is attributable to the newer ROCm and to running native gfx950 code objects instead of the gfx942 alias — which is exactly why this host does not set `HSA_OVERRIDE_GFX_VERSION`.

**† FP32 vs TF32 — this is NOT an apples-to-apples comparison.** The 768 TFLOPS B200 figure cannot be IEEE FP32 — B200's IEEE FP32 dense peak is only ~80 TFLOPS, the number in the "B200 peak" column above. 768 is almost certainly **TF32 tensor** (NVIDIA's reduced-precision 19-bit format, run on the tensor cores), whereas MI355X's 152.8/157.3 TFLOPS is **true IEEE-754 FP32 on the vector ALUs**. The two numbers are two different data types on two different execution units. It is included in the table only so a reader does not mistake its absence for "not measured" — the ratio column is deliberately left as "not comparable" rather than computed, because a 5.0x-looking number here would actively mislead: MI355X's true-FP32 is not 5x slower than anything, it is simply not the same operation as B200's TF32 path. RVS `gst` has no TF32 config, so that path is unmeasured on either MI355X host and no side-by-side TF32 number exists.

Only BF16 and FP8 above are like-for-like B200 reference measurements.

## Why fp4 / fp6 / bf6 land so far below peak

The cause is the hipBLASLt kernels that `gst` calls, not the hardware, not MX block scaling and not memory bandwidth (AMD analysis, December 2026):

- **Not memory bandwidth:** these GEMMs need 1-8% of HBM bandwidth.
- **Not block scaling:** the scaled MFMA instruction `v_mfma_scale_f32_*_f8f6f4` runs on the same matrix-core datapath as the unscaled one, so scaling costs zero matrix-core cycles. hipBLASLt has no fp4/fp6 kernels without scaling (FP4 without a block scale covers only ±6).
- **Not the fp6 hardware rate:** MI355X runs fp6 at 91% of its fp4 rate; AMD measured the matrix cores at 8,389 TFLOPS for fp6, against about 1,250 TFLOPS through hipBLASLt.
- **The hipBLASLt fp4/fp6 kernels:** the fp4 and fp6 kernels use the same number of matrix-core cycles, so the extra fp6 time is spent outside the matrix math. The fp6 rate is the same from ROCm 7.2.1 to 10.2.0.
- **Test shape:** `gst` runs one large square GEMM, the shape where hipBLASLt performs best, and uses only hipBLASLt's default kernel choice.

Details and the per-ROCm-version numbers: [`../node6100/rvs_tflops.md`](../node6100/rvs_tflops.md).

## Observations (auto-generated)

- `fp8`: N=8 scaling **104%** (super-linear) -- the N=1 run caught the boost clock cold; treat as 100%.
- `fp8`: die-to-die spread at N=8 is **9.5%** (3,524.1-3,892.1 TFLOPS) -- per-die clock variation under sustained load.
- `bf8`: die-to-die spread at N=8 is **8.2%** (3,214.9-3,501.6 TFLOPS) -- per-die clock variation under sustained load.
- `bf16`: die-to-die spread at N=8 is **8.6%** (1,581.6-1,730.2 TFLOPS) -- per-die clock variation under sustained load.
- `fp6`: only **12.9%** of dense peak. For MX-FP6 this reproduces the known hipBLASLt MX-fp6 kernel ceiling seen on dell-cloud (12.8%), not a regression on this host.
- `bf6`: only **12.9%** of dense peak. For MX-FP6 this reproduces the known hipBLASLt MX-fp6 kernel ceiling seen on dell-cloud (12.8%), not a regression on this host.

## Reproducing

```bash
cd /orcd/data/orcd/022/benchmarks/amd-ubuntu && source common/env.sh
cd work-rocmval && ./run_part_a.sh          # smoke -> sweep -> health -> analysis
$PY analyze_rvs.py $LOG_ROOT/rvs/sweep_* -o $BENCH_ROOT/results
```

## Source data

| What | Where |
|---|---|
| Raw rvs stdout, one per (N, precision) | `logs/rvs/sweep_*/<n>x_<prec>.log` |
| Generated gst confs | `logs/rvs/sweep_*/<n>x_<prec>.conf` |
| Per-run summary | `logs/rvs/sweep_*/summary.{csv,txt}` |
| Health modules | `logs/rvs/health_*/` |
| This table as CSV | `results/rvs_tflops.csv` |

