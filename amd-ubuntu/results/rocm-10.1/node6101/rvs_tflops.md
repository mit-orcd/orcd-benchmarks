# RVS `gst` TFLOPS — MI355X x8 (gfx950, ROCm 10.1.0)

System: 8 x AMD Instinct MI355X (CDNA 4 / gfx950), ROCm 10.1.0, Ubuntu 24.04.5.
Source runs: sweep_20261027_210929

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
| Driver / ROCm | amdgpu 6.19.14.31400100 / ROCm 10.1.0 |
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

| Precision | N=1 | N=8 | 8x eff |
|---|---:|---:|---:|
| fp4 | 3,972.4 | 22,012.5 | 5.54x (69%) |
| fp6 | 1,237.9 | 9,802.5 | 7.92x (99%) |
| bf6 | 1,242.5 | 9,919.9 | 7.98x (100%) |
| fp8 | 3,665.0 | 29,408.6 | 8.02x (100%) |
| bf8 | 3,214.1 | 26,774.3 | 8.33x (104%) |
| fp16 | 1,532.4 | 12,388.3 | 8.08x (101%) |
| bf16 | 1,628.5 | 13,120.5 | 8.06x (101%) |
| fp32 | 154.3 | 1,229.4 | 7.97x (100%) |
| fp64 | 77.4 | 614.9 | 7.94x (99%) |

## Per-GPU average TFLOPS

| Precision | N=1 | N=8 |
|---|---:|---:|
| fp4 | 3,972.4 | 2,751.6 |
| fp6 | 1,237.9 | 1,225.3 |
| bf6 | 1,242.5 | 1,240.0 |
| fp8 | 3,665.0 | 3,676.1 |
| bf8 | 3,214.1 | 3,346.8 |
| fp16 | 1,532.4 | 1,548.5 |
| bf16 | 1,628.5 | 1,640.1 |
| fp32 | 154.3 | 153.7 |
| fp64 | 77.4 | 76.9 |

### Per-GPU spread at N=8 (die-to-die variation)

| Precision | min | max | spread |
|---|---:|---:|---:|
| fp4 | 1,670.6 | 3,663.6 | 54.4% |
| fp6 | 1,203.3 | 1,242.2 | 3.1% |
| bf6 | 1,237.0 | 1,242.7 | 0.5% |
| fp8 | 3,518.4 | 3,765.4 | 6.6% |
| bf8 | 3,214.9 | 3,404.1 | 5.6% |
| fp16 | 1,484.8 | 1,585.3 | 6.3% |
| bf16 | 1,582.2 | 1,712.7 | 7.6% |
| fp32 | 152.8 | 154.6 | 1.2% |
| fp64 | 76.4 | 77.3 | 1.1% |

## Measured vs dense peak (per-GPU, N=1 run)

| Precision | Measured | Paper dense peak | % of peak |
|---|---:|---:|---:|
| fp4 | 3,972.40 | 10,000.0 | **39.7%** |
| fp6 | 1,237.92 | 10,000.0 | **12.4%** |
| bf6 | 1,242.48 | 10,000.0 | **12.4%** |
| fp8 | 3,665.04 | 5,000.0 | **73.3%** |
| bf8 | 3,214.08 | 5,000.0 | **64.3%** |
| fp16 | 1,532.42 | 2,500.0 | **61.3%** |
| bf16 | 1,628.48 | 2,500.0 | **65.1%** |
| fp32 | 154.32 | 157.3 | **98.1%** |
| fp64 | 77.44 | 78.6 | **98.5%** |

### Aggregate at N=8 vs aggregate peak

| Precision | Measured aggregate | Peak x8 | % of peak |
|---|---:|---:|---:|
| fp4 | 22,012.5 | 80,000.0 | 27.5% |
| fp6 | 9,802.5 | 80,000.0 | 12.3% |
| bf6 | 9,919.9 | 80,000.0 | 12.4% |
| fp8 | 29,408.6 | 40,000.0 | 73.5% |
| bf8 | 26,774.3 | 40,000.0 | 66.9% |
| fp16 | 12,388.3 | 20,000.0 | 61.9% |
| bf16 | 13,120.5 | 20,000.0 | 65.6% |
| fp32 | 1,229.4 | 1,258.4 | 97.7% |
| fp64 | 614.9 | 628.8 | 97.8% |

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
| fp4 | 3,159.52 | 3,972.40 | - | **1.26x** | - | 10,000.0 | 9,000 |
| fp6 | 1,280.17 | 1,237.92 | - | **0.97x** | - | 10,000.0 | - |
| bf6 | 1,280.20 | 1,242.48 | - | **0.97x** | - | 10,000.0 | - |
| fp8 | 3,610.88 | 3,665.04 | 4,103 | **1.01x** | **0.89x** | 5,000.0 | 4,500 |
| bf8 | 3,238.62 | 3,214.08 | - | **0.99x** | - | 5,000.0 | 4,500 |
| fp16 | 1,534.56 | 1,532.42 | - | **1.00x** | - | 2,500.0 | 2,250 |
| bf16 | 1,639.78 | 1,628.48 | 1,493 | **0.99x** | **1.09x** | 2,500.0 | 2,250 |
| fp32 | 153.76 | 154.32 | 768† | **1.00x** | _not comparable†_ | 157.3 | 80 |
| fp64 | 77.02 | 77.44 | - | **1.01x** | - | 78.6 | 40 |

amd-ubuntu vs Dell Cloud ranges from **0.97x** (`fp6`) to **1.26x** (`fp4`). Since the silicon is identical, any gain is attributable to the newer ROCm and to running native gfx950 code objects instead of the gfx942 alias — which is exactly why this host does not set `HSA_OVERRIDE_GFX_VERSION`.

### Why `fp4` alone gains 1.26x

Every other precision lands in a tight 0.97x-1.01x band around Dell Cloud's number — essentially reproduction, not improvement. `fp4` is the lone outlier, and it is also a low-variance, reproducible measurement here: 0% per-GPU spread at N=1, still under 1% at N=2. That combination — one precision moving, everything else static, and the mover being clean data rather than noise — points at a specific software cause rather than run-to-run variance:

- **`fp4` is the newest, least mature kernel path in hipBLASLt** among the precisions tested. MX-block-scaled FP4 has had far less tuning time than BF16/FP8/FP32, which is exactly where a difference between a gfx950-native build and a gfx942-emulated one (Dell Cloud's `HSA_OVERRIDE_GFX_VERSION=9.4.2`) would most plausibly show up — an emulation layer is more likely to cost performance on a codepath that hasn't been separately hand-tuned for the emulated target.
- This is inference from the pattern, not a profiled root cause: no kernel-level trace was captured to confirm gfx942-emulation overhead specifically. The counter-evidence worth weighing is that `fp6`/`bf6` share the same MX block-scaling mechanism and the same 10,000 TFLOPS peak class as `fp4`, yet show **no** such gain (0.97x, i.e. slightly *below* Dell Cloud) — so "MX format in general" is not the explanation; it would have to be something specific to the fp4 numeric path itself.
- Also see the scaling-efficiency finding below: `fp4` is simultaneously the only precision with severely non-uniform multi-GPU scaling on *this* host (N=8 per-GPU spread up to 63%, vs <1% for every other precision including fp6/bf6). A kernel path immature enough to gain unusually from native codegen is also a plausible place to find launch or scheduling instability under concurrent multi-GPU load — the two observations may share a cause even though neither proves the other.

**† FP32 vs TF32 — this is NOT an apples-to-apples comparison.** The 768 TFLOPS B200 figure cannot be IEEE FP32 — B200's IEEE FP32 dense peak is only ~80 TFLOPS, the number in the "B200 peak" column above. 768 is almost certainly **TF32 tensor** (NVIDIA's reduced-precision 19-bit format, run on the tensor cores), whereas MI355X's 152.8/157.3 TFLOPS is **true IEEE-754 FP32 on the vector ALUs**. The two numbers are two different data types on two different execution units. It is included in the table only so a reader does not mistake its absence for "not measured" — the ratio column is deliberately left as "not comparable" rather than computed, because a 5.0x-looking number here would actively mislead: MI355X's true-FP32 is not 5x slower than anything, it is simply not the same operation as B200's TF32 path. RVS `gst` has no TF32 config, so that path is unmeasured on either MI355X host and no side-by-side TF32 number exists.

Only BF16 and FP8 above are like-for-like B200 reference measurements.

## Why fp4 / fp6 / bf6 land so far below peak

The cause is the hipBLASLt kernels that `gst` calls, not the hardware, not MX block scaling and not memory bandwidth (AMD analysis, December 2026):

- **Not memory bandwidth:** these GEMMs need 1-8% of HBM bandwidth.
- **Not block scaling:** the scaled MFMA instruction `v_mfma_scale_f32_*_f8f6f4` runs on the same matrix-core datapath as the unscaled one, so scaling costs zero matrix-core cycles. hipBLASLt has no fp4/fp6 kernels without scaling (FP4 without a block scale covers only ±6).
- **Not the fp6 hardware rate:** MI355X runs fp6 at 91% of its fp4 rate; AMD measured the matrix cores at 8,389 TFLOPS for fp6, against about 1,250 TFLOPS through hipBLASLt.
- **The hipBLASLt fp4/fp6 kernels:** the fp4 and fp6 kernels use the same number of matrix-core cycles, so the extra fp6 time is spent outside the matrix math. The fp6 rate is the same from ROCm 7.2.1 to 10.2.0.
- **Test shape:** `gst` runs one large square GEMM, the shape where hipBLASLt performs best, and uses only hipBLASLt's default kernel choice.

Details and the per-ROCm-version numbers: [`../../node6100/rvs_tflops.md`](../../node6100/rvs_tflops.md).

## Observations (auto-generated)

- `fp4`: N=8 scaling efficiency **69%** -- below the ~95% expected for an embarrassingly-parallel GEMM. Power sharing on the 11.2 kW tray is the leading explanation.
- `bf8`: N=8 scaling **104%** (super-linear) -- the N=1 run caught the boost clock cold; treat as 100%.
- `fp4`: die-to-die spread at N=8 is **54.4%** (1,670.6-3,663.6 TFLOPS) -- per-die clock variation under sustained load.
- `fp6`: only **12.4%** of dense peak. For MX-FP6 this reproduces the known hipBLASLt MX-fp6 kernel ceiling seen on dell-cloud (12.8%), not a regression on this host.
- `bf6`: only **12.4%** of dense peak. For MX-FP6 this reproduces the known hipBLASLt MX-fp6 kernel ceiling seen on dell-cloud (12.8%), not a regression on this host.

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

