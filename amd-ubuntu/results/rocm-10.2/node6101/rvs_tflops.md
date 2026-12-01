# RVS `gst` TFLOPS — MI355X x8 (gfx950, ROCm 10.2.0)

System: 8 x AMD Instinct MI355X (CDNA 4 / gfx950), ROCm 10.2.0, Ubuntu 24.04.5.
Source runs: sweep_20261130_160933 (`logs/node6101/rocm10.2/rvs/sweep_20261130_160933`), 2026-11-30 11:09–11:26 EST.
Node: **node6101**. Short run, N=1 and N=8 only (`rocm-10.2/run_rvs_node_rocm10.2.sh`). The full N=1–8 sweep, also on node6101, is in [`../node6100/rvs_tflops.md`](../node6100/rvs_tflops.md).

## What this benchmark does

`run_tflops.sh` drives the ROCm Validation Suite (RVS) `gst` module (hipBLASLt GEMM
kernels) to measure sustained matrix-multiply throughput. For each precision and GPU
count, a YAML conf is generated from the shipped `conf/MI355X/levels/rvs_level_5.conf`
template, RVS runs with `parallel: true` so every selected GPU runs the GEMM
concurrently, and each GPU emits `GFLOPS <n>` every 3 s. The script takes the **peak**
per-GPU value (steady-state proxy) and sums across GPUs for the aggregate.
`target_stress: 0` means it measures only -- no pass/fail threshold.

Every GPU runs an **independent** GEMM: no XGMI or PCIe traffic, no RCCL. Scaling should
therefore be linear. A loss in scaling comes from the host side (one RVS process drives all
selected GPUs), from power/thermal sharing on the 11.2 kW tray, or from measurement noise, not
from the interconnect. For fp4 the one-process-per-GPU test (see Observations) shows that the
loss comes from the single RVS process.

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
| Driver / ROCm | amdgpu 6.19.14.31400100 / ROCm 10.2.0 (hipBLASLt 1.5.0) |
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
| fp4 | 3,954.7 | 18,563.0 | 4.69x (59%) |
| fp6 | 1,241.5 | 9,916.3 | 7.99x (100%) |
| bf6 | 1,243.5 | 9,918.4 | 7.98x (100%) |
| fp8 | 3,677.3 | 29,505.0 | 8.02x (100%) |
| bf8 | 3,229.1 | 26,805.4 | 8.30x (104%) |
| fp16 | 1,521.8 | 12,433.4 | 8.17x (102%) |
| bf16 | 1,625.3 | 13,158.4 | 8.10x (101%) |
| fp32 | 151.6 | 1,205.7 | 7.95x (99%) |
| fp64 | 77.6 | 616.3 | 7.95x (99%) |

## Per-GPU average TFLOPS

| Precision | N=1 | N=8 |
|---|---:|---:|
| fp4 | 3,954.7 | 2,320.4 |
| fp6 | 1,241.5 | 1,239.5 |
| bf6 | 1,243.5 | 1,239.8 |
| fp8 | 3,677.3 | 3,688.1 |
| bf8 | 3,229.1 | 3,350.7 |
| fp16 | 1,521.8 | 1,554.2 |
| bf16 | 1,625.3 | 1,644.8 |
| fp32 | 151.6 | 150.7 |
| fp64 | 77.6 | 77.0 |

### Per-GPU spread at N=8 (die-to-die variation)

| Precision | min | max | spread |
|---|---:|---:|---:|
| fp4 | 1,947.5 | 2,928.1 | 33.5% |
| fp6 | 1,234.9 | 1,243.3 | 0.7% |
| bf6 | 1,235.4 | 1,243.9 | 0.7% |
| fp8 | 3,524.1 | 3,871.5 | 9.0% |
| bf8 | 3,224.4 | 3,425.3 | 5.9% |
| fp16 | 1,481.4 | 1,594.7 | 7.1% |
| bf16 | 1,572.8 | 1,724.7 | 8.8% |
| fp32 | 149.9 | 151.7 | 1.1% |
| fp64 | 76.6 | 77.6 | 1.3% |

## Measured vs dense peak (per-GPU, N=1 run)

| Precision | Measured | Paper dense peak | % of peak |
|---|---:|---:|---:|
| fp4 | 3,954.67 | 10,000.0 | **39.5%** |
| fp6 | 1,241.55 | 10,000.0 | **12.4%** |
| bf6 | 1,243.50 | 10,000.0 | **12.4%** |
| fp8 | 3,677.30 | 5,000.0 | **73.5%** |
| bf8 | 3,229.11 | 5,000.0 | **64.6%** |
| fp16 | 1,521.82 | 2,500.0 | **60.9%** |
| bf16 | 1,625.32 | 2,500.0 | **65.0%** |
| fp32 | 151.59 | 157.3 | **96.4%** |
| fp64 | 77.56 | 78.6 | **98.7%** |

### Aggregate at N=8 vs aggregate peak

| Precision | Measured aggregate | Peak x8 | % of peak |
|---|---:|---:|---:|
| fp4 | 18,563.0 | 80,000.0 | 23.2% |
| fp6 | 9,916.3 | 80,000.0 | 12.4% |
| bf6 | 9,918.4 | 80,000.0 | 12.4% |
| fp8 | 29,505.0 | 40,000.0 | 73.8% |
| bf8 | 26,805.4 | 40,000.0 | 67.0% |
| fp16 | 12,433.4 | 20,000.0 | 62.2% |
| bf16 | 13,158.4 | 20,000.0 | 65.8% |
| fp32 | 1,205.7 | 1,258.4 | 95.8% |
| fp64 | 616.3 | 628.8 | 98.0% |

## Cross-machine comparison — Dell Cloud vs amd-ubuntu vs B200 (per-GPU)

All three columns are per-GPU at N=1. **Dell Cloud and amd-ubuntu are the same silicon** — 8 x MI355X (gfx950) — so the delta between them is a *software* delta:

| | Dell Cloud | amd-ubuntu (this host) |
|---|---|---|
| ROCm | 7.2.3-90 | **10.2.0** (hipBLASLt 1.5.0) |
| Code objects | gfx942 alias (`HSA_OVERRIDE_GFX_VERSION=9.4.2`) | **native gfx950** |
| Container | Singularity + ext3 overlay | none (host user-space install, `../amd-software/rvs-10.2.0/bin/rvs`) |
| gst duration | ~60 s | 30 s |

B200 reference measurements (provided, per-GPU): 768 TFLOPS FP32†, 1493 TFLOPS BF16, 4103 TFLOPS FP8. † see the FP32/TF32 note below the table — this is not a like-for-like figure and its ratio column is deliberately not computed.

| Precision | Dell Cloud MI355X | amd-ubuntu MI355X | B200 ref | AMD/Dell | AMD/B200 | MI355X peak | B200 peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| fp4 | 3,159.52 | 3,954.67 | - | **1.25x** | - | 10,000.0 | 9,000 |
| fp6 | 1,280.17 | 1,241.55 | - | **0.97x** | - | 10,000.0 | - |
| bf6 | 1,280.20 | 1,243.50 | - | **0.97x** | - | 10,000.0 | - |
| fp8 | 3,610.88 | 3,677.30 | 4,103 | **1.02x** | **0.90x** | 5,000.0 | 4,500 |
| bf8 | 3,238.62 | 3,229.11 | - | **1.00x** | - | 5,000.0 | 4,500 |
| fp16 | 1,534.56 | 1,521.82 | - | **0.99x** | - | 2,500.0 | 2,250 |
| bf16 | 1,639.78 | 1,625.32 | 1,493 | **0.99x** | **1.09x** | 2,500.0 | 2,250 |
| fp32 | 153.76 | 151.59 | 768† | **0.99x** | _not comparable†_ | 157.3 | 80 |
| fp64 | 77.02 | 77.56 | - | **1.01x** | - | 78.6 | 40 |

amd-ubuntu vs Dell Cloud ranges from **0.97x** (`fp6`) to **1.25x** (`fp4`). The silicon is identical, so the difference comes from the software: ROCm 10.2.0 and native gfx950 code objects instead of ROCm 7.2.3 and the gfx942 alias. This is a deduction; the two parts were not separated. It is why this host does not set `HSA_OVERRIDE_GFX_VERSION`.

### Why `fp4` alone gains 1.25x

Every other precision lands in a 0.97x-1.02x band around Dell Cloud's number. `fp4` is the only outlier. Its N=1 value is clean (one GPU, 0% spread), and the full sweep on the same node gives the same N=1 value within 0.5% (3,973.1, [`../node6100/rvs_tflops.md`](../node6100/rvs_tflops.md)). One precision moves, the rest stay, and the moving one is reproducible, so the cause is likely in the software for that precision:

- **`fp4` is the newest kernel path in hipBLASLt** among the precisions tested. MX-block-scaled FP4 has had less tuning time than BF16/FP8/FP32. A native gfx950 build vs a gfx942-alias build (Dell Cloud's `HSA_OVERRIDE_GFX_VERSION=9.4.2`) is most likely to differ on such a path.
- This is a deduction from the pattern, not a profiled cause: no kernel trace was captured. Counter-evidence: `fp6`/`bf6` share the MX block-scaling mechanism and the 10,000 TFLOPS peak class with `fp4`, yet show **no** gain (0.97x). So "MX format in general" is not the explanation; it would have to be specific to the fp4 path.
- `fp4` is also the precision with the most uneven N=8 result in this run: per-GPU spread 33.5%, against 0.7–9.0% for the other precisions. The one-process-per-GPU test (Observations) shows that this comes from driving all GPUs from one RVS process, not from the GPUs.

**† FP32 vs TF32 — this is NOT an apples-to-apples comparison.** The 768 TFLOPS B200 figure cannot be IEEE FP32 — B200's IEEE FP32 dense peak is only ~80 TFLOPS, the number in the "B200 peak" column above. 768 is almost certainly **TF32 tensor** (NVIDIA's reduced-precision 19-bit format, run on the tensor cores), whereas MI355X's 151.6/157.3 TFLOPS is **true IEEE-754 FP32 on the vector ALUs**. The two numbers are two different data types on two different execution units. It is included in the table only so a reader does not mistake its absence for "not measured" — the ratio column is deliberately left as "not comparable" rather than computed, because a 5.1x-looking number here would mislead: MI355X's true FP32 is not the same operation as B200's TF32 path. RVS `gst` has no TF32 config, so that path is unmeasured on MI355X and no side-by-side TF32 number exists.

Only BF16 and FP8 above are like-for-like B200 reference measurements.

## Why fp4 / fp6 / bf6 land so far below peak

**Short version.** Not memory bandwidth — these GEMMs use only 1.0–8.4% of HBM. Three likely causes (deductions, not profiled):

1. **MX block scaling** (fp4, fp6, bf6 only) — an E8M0 scale per 32-element block is real work the theoretical peak ignores. It is about the size of the fp4 40% vs fp8 74% gap.
2. **FP6 is not byte-aligned** (4 values per 3 bytes) — cross-byte unpacking, and likely no native full-rate MFMA path. This would explain why **fp6 is absolutely slower than fp8 (0.34x) despite twice the nominal peak**.
3. **Kernel maturity** — but only partly: against Dell Cloud (gfx942 alias), fp4 is **25%** faster here while fp6 is not faster **at all** (0.97x). So fp4 is under-tuned; fp6 hits a floor that better code generation does not touch.

The rest of this section is the evidence for each.

### It is not memory bandwidth

For the `gst` shape (8192x8192x16384, ~2.20 TFLOP per GEMM), required HBM bandwidth at the measured N=1 rates of this run is:

| Precision | Bytes/GEMM | Bandwidth needed | % of 8 TB/s HBM |
|---|---:|---:|---:|
| fp4 | 277 MB | 498 GB/s | 6.2% |
| fp6 / bf6 | 344 MB | 194 GB/s | 2.4% |
| fp8 | 403 MB | 674 GB/s | 8.4% |
| bf16 | 671 MB | 496 GB/s | 6.2% |
| fp64 | 2282 MB | 80 GB/s | 1.0% |

Every precision uses **1.0–8.4% of HBM bandwidth**. These GEMMs have arithmetic intensity in the thousands of FLOP/byte, so they are compute-bound. Memory bandwidth is not the limiter; the cause is in the kernels.

### Cause 1 — MX block scaling costs throughput (fp4, fp6, bf6)

Exactly the three low outliers carry `scale_a: block, scale_b: block` in their generated conf; fp8/bf8/fp16/bf16 do not. MX formats attach an E8M0 scale per 32-element block, and applying those scales is real work that the theoretical peak number does not account for. fp4 at **39.5%** vs fp8 at **73.5%** of peak is about the size of that cost.

### Cause 2 — FP6 is not byte-aligned, and pays much more (fp6, bf6 only)

Block scaling alone cannot explain fp6, because fp4 and fp6 share the same mechanism *and the same 10,000 TFLOPS nominal peak*, yet differ 3.2x. The cross-precision ratios (N=1):

| Comparison | Measured | Nominal peak ratio |
|---|---:|---:|
| fp4 / fp8 | 1.08x | 2.00x |
| **fp6 / fp8** | **0.34x** | 2.00x |
| **fp4 / fp6** | **3.19x** | 1.00x |

**fp6 is slower in absolute terms than fp8** — 1,242 vs 3,677 TFLOPS — despite nominally having twice the peak. A format that is 2x faster on paper and 3.0x slower in practice is most likely not running on the fast path at all.

The most likely mechanism is packing: fp4 is 2 values per byte (clean nibbles) and fp8 is 1 value per byte, but **fp6 is 4 values per 3 bytes** — not byte-aligned. Feeding packed 6-bit operands into the matrix engine requires cross-byte bit extraction, and if the MFMA instruction cannot consume packed FP6 natively the kernel must widen it first, so throughput is set by the wider format, not by FP6's nominal rate. Consistent with that, measured fp6 (1,242) is 0.82x measured fp16 (1,522) — about 16-bit-class throughput minus unpack overhead.

### Cause 3 — kernel maturity, and the evidence that separates it from the above

Comparing the two MI355X hosts separates software from silicon. Dell Cloud ran ROCm 7.2.3 with the gfx942 alias; this host runs ROCm 10.2.0 with native gfx950 code objects. **Identical hardware.** Only one precision responded:

| Precision | amd-ubuntu / Dell Cloud |
|---|---:|
| **fp4** | **1.25x** |
| fp6, bf6 | 0.97x |
| fp8, bf8, fp16, bf16, fp32, fp64 | 0.99–1.02x |

fp4 is 25% faster than on Dell Cloud while **fp6 is not faster at all**. So fp4's shortfall is partly a *tuning* problem (it improves with a different software stack), whereas fp6's shortfall is a floor that the software change does not touch — consistent with Cause 2 rather than with immature tuning.

### Caveat on the fp6 peak figure

The 10,000 TFLOPS peak used for fp6/bf6 comes from AMD's claim that CDNA 4 processes FP6 at the FP4 rate (a stated differentiator vs competitors that run FP6 at FP8 rate). If that claim does not hold for this silicon/stack, the correct denominator would be 5,000 and fp6 would read **24.8%** rather than 12.4% of peak. Either way it is the lowest precision measured, and either way fp6 being absolutely slower than fp8 is the result to explain. This is flagged because the percentage — unlike the measured TFLOPS — depends on a vendor claim this benchmark cannot verify.

### What would settle it

None of the above is a profiled root cause. Confirming Cause 2 requires kernel-level inspection — `rocprof` on a single fp6 GEMM to see which MFMA variant is issued and whether an unpack/convert kernel precedes it, or hipBLASLt's heuristic log to see which algorithm it selects for `fp6_e3m2_r`. That is a worthwhile follow-up if low-precision throughput matters for a real workload.

## Observations

- `fp4`: N=8 scaling efficiency **59%** -- below the ~95% expected for independent GEMMs. **Cause measured: one RVS process for all 8 GPUs.** The one-process-per-GPU test used this run's fp4 conf (`logs/node6101/rocm10.2/rvs/fp4_multiproc_20261130_191147`, 2026-11-30 14:11 EST): 8 separate one-GPU RVS processes give 3,901–4,083 TFLOPS per GPU (32,210 total, 8.14x this run's N=1 value), while one process for all 8 GPUs gives 1,505–3,446 per GPU (19,155 total). So power sharing on the tray is not the cause.
- `bf8`: N=8 scaling **104%** (above linear): the N=8 per-GPU mean (3,350.7) is 3.8% above the N=1 value (3,229.1). The cause was not measured.
- `fp4`: per-GPU spread at N=8 is **33.5%** (1,947.5-2,928.1 TFLOPS). With one process per GPU the spread is 4.5% (3,901–4,083), so the 33.5% is not die-to-die variation.
- `fp8`: per-GPU spread at N=8 is **9.0%** (3,524.1-3,871.5 TFLOPS); `bf16`: **8.8%** (1,572.8-1,724.7 TFLOPS). The cause was not measured (clocks were not logged).
- `fp32`: **96.4%** of dense peak at N = 1. **The selected kernel is not the fastest one (measured).** A 1-GPU trace on node6101 (2026-12-01, `logs/node6101/recheck/run_20261201_155251/p2_blas/rocm10.2/`, rocprofv3 + hipBLASLt log + hipblaslt-bench, 8192³) shows that RVS runs kernel `..._MT80x256x32_MI16x16x1_...` (solution 82381), 151.7 TFLOPS. Of 96 candidate solutions, hipBLASLt 1.5.0 ranks this one first, but the fastest gives 154.64 TFLOPS (1.8% more). Why the heuristic ranks it first is not known.
- `fp6`: only **12.4%** of dense peak. For MX-FP6 this matches the hipBLASLt MX-fp6 ceiling seen on Dell Cloud (12.8%).
- `bf6`: only **12.4%** of dense peak. Same as fp6.

## Reproducing

```bash
cd /orcd/data/orcd/022/benchmarks/amd-ubuntu
./launch.sh node6101 rocm-10.2/run_node6101_extras.sh     # install, then run_rvs_node_rocm10.2.sh (N=1, 8)
python3 work-rocmval/analyze_rvs.py logs/node6101/rocm10.2/rvs/sweep_20261130_160933 -o <output dir>
```

## Source data

| What | Where |
|---|---|
| Raw rvs stdout, one per (N, precision) | `logs/node6101/rocm10.2/rvs/sweep_20261130_160933/<n>x_<prec>.log` |
| Generated gst confs | `logs/node6101/rocm10.2/rvs/sweep_20261130_160933/<n>x_<prec>.conf` |
| Per-run summary | `logs/node6101/rocm10.2/rvs/sweep_20261130_160933/summary.{csv,txt}` |
| One-process-per-GPU fp4 test | `logs/node6101/rocm10.2/rvs/fp4_multiproc_20261130_191147/summary.txt` |
| Health modules (`pbqt`, `pebb`) | not run on ROCm 10.2 |
| This table as CSV | `logs/node6101/rocm10.2/rvs/sweep_20261130_160933/summary.csv` (`results/rocm-10.2/node6101/rvs_tflops.csv` holds the full sweep, sweep_20261130_164338) |
