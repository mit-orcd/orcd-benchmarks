# AMD MI355X (Rocky Linux 8, ROCm 10.2) vs NVIDIA B200

Written 2026-12-02; 2-node results (Pollara) added 2026-12-14. Every ratio is **MI355X / B200**: above 1 means MI355X is higher. For latency, "speed" = B200 time ÷ MI355X time: above 1 means MI355X is faster.

$\color{red}{\textsf{Red}}$ = a result far from what the specs on paper predict; each is explained in the **Quick summary** at the end of the file. (Red text renders on GitHub; other viewers show the `$\color{red}...$` code.)

| | MI355X (this directory) | B200 |
|---|---|---|
| Nodes | node6100: 8 × MI355X (288 GB), 2 × EPYC 9575F. All tests run as Slurm jobs on `node6100-c1`, a Rocky Linux 8.10 container (glibc 2.28) on node6100. | node5500–5502, node5600–5802: 8 × B200 (180 GB) each |
| Network | 8 × 400G AMD Pollara RoCEv2 per node (400 GB/s). 2-node tests: node6100-c1 + node6101-c1, upstream rdma-core 66.0 ionic provider (no AMD `libionic` in the containers), RCCL with `NCCL_NET=IB` ([`rocky8-network-check.md`](rocky8-network-check.md)) | 8 × 400G NDR InfiniBand per node (400 GB/s) |
| Software | ROCm 10.2.0 (user-space install; HIP 7.17.26434, hipBLASLt 1.5.0, RCCL 2.32.3, rocBLAS 5.8.0) for RVS (ROCm Validation Suite, c82e4aeb), rocHPL (d76d0c3) and rccl-tests, all built for Rocky 8 with gcc 12.2.0 (`amd-software/rocky8`); host driver 6.19.14.31400100, kernel 6.17.0-42-generic, Open MPI 5.0.8, UCX 1.18.0 (Rocky 8 builds) | CUDA 13.x, NGC containers, vLLM |
| Sources | `results/rocky8-rocm10.2/node6100/` (RVS, RCCL, rocHPL, versions, setup); `logs/node6100/rocky8-rocm10.2/`; 2 nodes: `results/rocky8-rocm10.2/2node/`, `results/rocky8-rocm10.2/2node-pollara-rerun/` | `../b200-nodes/out-gpu-fryer/`, `../cuBLASLt/summary.md`, `../b200-nodes/results/hpl-b200.md`, `../b200-nodes/out-nccl-{1node,2node}/`, `../b200-nodes/out-nccl-lat-1node/`, `../b200-nodes/out-nccl-lat/25690497/` |

## Summary

| Area | MI355X / B200 | Apple-to-apple? |
|---|---|---|
| BF16 GEMM | 1.17–1.22x | ❌ |
| FP8 GEMM | 0.94x (vs gpu-fryer) or 1.49x (vs cuBLASLt) | ❌ |
| FP4 GEMM | 0.71x (1 GPU), 0.72x (8 GPUs, one process per GPU) | ❌ |
| FP64 GEMM | 2.14x | ❌ |
| FP64 HPL (Linpack) (§3) | 1.79–1.92x (1–8 GPUs); 16 GPUs (2 nodes): failed (Pollara: UCX `rc_verbs` has no SRQ, `ud_verbs` times out) | ✅ same benchmark, each vendor's own build |
| Collectives inside one node, bandwidth (§4) | 0.47–0.59x (sendrecv 0.09x) | ⚠️ close |
| Latency inside one node, 8 B–1 MB (§4) | mixed in sendrecv, broadcast, alltoall (0.32–1.72x); MI355X faster in all_reduce, all_gather, reduce_scatter (1.19–4.06x) (default settings) | ✅ same tests |
| Collectives across 2 nodes, bandwidth (§4) | all_reduce 1.14x, alltoall 1.61x, reduce_scatter 0.71x, sendrecv 0.68x (peak busbw, MI355X RCCL `NCCL_NET=IB`); all_gather, broadcast: failed (Pollara: GPU memory fault on node6100-c1) | ⚠️ partly: MI355X not on its default transport |
| Latency across 2 nodes (§4) | 2 nodes × 1 GPU: B200 faster (0.60–0.75x); 2 nodes × 8 GPUs: B200 faster up to 64 KB (0.17–0.96x), MI355X faster at 1 MB in all_reduce, all_gather, reduce_scatter, alltoall (1.02–1.37x) (speed) | ✅ same tests |
| Training (§5), Kimi-K3 inference (§6) | not run on Rocky 8 | — |

---

## 1. RVS vs gpu-fryer (BF16, FP8, FP32/TF32 GEMM stress test, all 8 GPUs at once)

TFLOP/s per GPU. MI355X = RVS `gst` on ROCm 10.2, N = 8, node6100-c1 (aggregate / 8; sweep `logs/node6100/rocky8-rocm10.2/rvs/sweep_20261201_214634`, started 2026-12-01 16:46 EST). B200 = gpu-fryer mean of node5500–5502 (the 7 newer nodes are within 1%).

| Precision | MI355X (RVS) | MI355X on paper | MI355X % of paper | B200 (gpu-fryer) | B200 on paper | B200 % of paper | MI355X / B200, measured | MI355X / B200, on paper |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 1,698 | 2,516 | 67% | 1,450 | 2,250 | 64% | **1.17x** | 1.12x |
| FP8 | 3,760 | 5,033 | 75% | 4,018 | 4,500 | 89% | **0.94x** | 1.12x |
| FP32 (MI355X) / TF32 (B200) | 151 | 157.3 | 96% | 751 | 1,100 | 68% | 0.20x *(not comparable: B200 uses TF32 tensor cores, MI355X runs true FP32)* | — |

On paper = vendor datasheet peak per GPU, dense (no sparsity), TFLOP/s.

**Apple-to-apple: no.**
- Different tools: RVS `gst` (hipBLASLt) vs gpu-fryer (cuBLASLt).
- RVS runs 30 s and reports the **peak** per-GPU sample. gpu-fryer runs 300 s and reports the **converged mean**. This favours RVS by a few percent.
- Matrix shapes are not the same: RVS uses 8192×8192×16384, gpu-fryer uses its own fixed shape.
- "FP32" means a different operation on each GPU (see the table). MI355X has no TF32.

**MI355X FP32 (96% of paper).** 1,207.7 TFLOP/s at N = 8 (150.2–152.2 per GPU). With hipBLASLt 1.5.0 (ROCm 10.2), a profile of the same RVS FP32 test (1 GPU, 8192³, rocprofv3 trace and hipblaslt-bench; [`../rocm-10.2/rocm10.2-vs-rocm10.1-recheck.md`](../rocm-10.2/rocm10.2-vs-rocm10.1-recheck.md) §3.2) shows the cause. The library selects kernel tile MT80x256x32. Among its 96 candidate solutions the fastest reaches 98% of paper, but the heuristic ranks it lower. Deduction: the same kernel choice applies here, since the library version is the same; it was not profiled on node6100-c1.

### 1.1 MI355X vs B300 (RVS vs gpu-fryer)

**Compared:** the MI355X numbers above with B300 (node5900-c1, gpu-fryer, same method as B200; `../b300-nodes/COMPARISON-b200-vs-b300.md` §3). **MI355X is faster in BF16, B300 is faster in FP8.**

| Precision | MI355X (RVS) | MI355X on paper | MI355X % of paper | B300 (gpu-fryer) | B300 on paper | B300 % of paper | MI355X / B300, measured | MI355X / B300, on paper |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 1,698 | 2,516 | 67% | 1,521 | 2,250 | 68% | **1.12x** | 1.12x |
| FP8 | 3,760 | 5,033 | 75% | 4,228 | 4,500 | 94% | **0.89x** | 1.12x |
| FP32 (MI355X) / TF32 (B300) | 151 | 157.3 | 96% | 797 | 1,100 | 72% | 0.19x *(not comparable)* | — |

- B300 is only 4–6% faster than B200 here, so the ratios are close to those against B200. The apple-to-apple notes above apply.

## 2. RVS vs cuBLASLt (FP4, FP6, FP8, BF16, FP16, FP32/TF32, FP64 GEMM throughput, all 8 GPUs at once)

TFLOP/s per GPU. MI355X = RVS `gst` N = 8 as above. B200 = `../cuBLASLt` **sustained** (60 s at the tuned shape), node5802-c1.

| Precision | MI355X (RVS) | MI355X on paper | MI355X % of paper | B200 (cuBLASLt) | B200 on paper | B200 % of paper | MI355X / B200, measured | MI355X / B200, on paper |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP4, 1 GPU | 4,079 | 10,066 | $\color{red}{\textsf{41\\%}}$ | 5,708¹ | 9,000 | 63% | $\color{red}{\textbf{0.71x}}$ | 1.12x |
| FP4, 8 GPUs, one RVS process for all 8 (standard run) | 1,905 | 10,066 | $\color{red}{\textsf{19\\%}}$ | 5,708 | 9,000 | 63% | $\color{red}{\textbf{0.33x}}$ | 1.12x |
| FP4, 8 GPUs, one RVS process per GPU | ≈4,103 | 10,066 | $\color{red}{\textsf{41\\%}}$ | 5,708 | 9,000 | 63% | $\color{red}{\textbf{0.72x}}$ | 1.12x |
| FP8 | 3,760 | 5,033 | 75% | 2,524 | 4,500 | $\color{red}{\textsf{56\\%}}$ | $\color{red}{\textbf{1.49x}}$ | 1.12x |
| BF16 | 1,698 | 2,516 | 67% | 1,396 | 2,250 | 62% | **1.22x** | 1.12x |
| FP16 | 1,593 | 2,516 | 63% | 1,322 | 2,250 | 59% | **1.20x** | 1.12x |
| FP64 | 77 | 78.6 | 98% | 36 | 37 | 97% | **2.14x** | 2.12x |
| FP32 (MI355X) / TF32 (B200) | 151 | 157.3 | 96% | 720 | 1,100 | 65% | 0.21x *(not comparable)* | — |
| FP6 | 1,241 | 10,066 | $\color{red}{\textsf{12\\%}}$ | — | — | — | — *(not run on B200)* | — |

On paper = vendor datasheet peak per GPU, dense (no sparsity), TFLOP/s. MI355X FP6 runs at the FP4 rate on paper.

**FP4 rows and how the test was run:**
- MI355X 1 GPU = RVS N = 1 (4,079); 8 GPUs = per GPU.
- **FP4 needs one process per GPU.** With one RVS process for all 8 GPUs (the standard RVS run) the rate falls to ≈1,905 per GPU, and the GPUs are uneven (1,476–2,687 per GPU).
- With 8 separate one-GPU processes at once (`logs/node6100/rocky8-rocm10.2/rvs/fp4_multiproc_20261201_235056`, 2026-12-01 18:50–18:53 EST), each GPU gives 4,034–4,174 (32,826 total), the same as 1 GPU. In the same test a repeat of the one-process run gave 2,308 per GPU (1,609–3,115). The values are the highest `GFLOPS` line per GPU in the raw logs; the script summary shows 0 because of a parser error ([`rocky8-rocm10.2.md`](rocky8-rocm10.2.md#3-fp4-one-rvs-process-per-gpu)).
- FP4 was not profiled on ROCm 10.2. An earlier profile on ROCm 7.14 and 7.2.4 (`results/vs-amd-cloud/rvs-fp4-recheck.md`) showed that the FP4 kernel runs at full speed, but the GPUs sit idle much of the time because one process cannot launch work fast enough. *Deduction:* the same cause applies here.
- Real workloads run one process per GPU, so the last FP4 row is the one to use.

¹ B200 FP4 was measured only with all 8 GPUs at once (one process per GPU; 5,647–5,824 per GPU), so the 1-GPU row uses the same B200 value.

**Apple-to-apple: no.**
- cuBLASLt is **tuned**: it tries 28 shapes and up to 8 algorithms per shape and keeps the fastest. RVS runs one fixed shape with the library's default choice. This favours B200.
- The two B200 tools disagree on FP8: gpu-fryer gives 4,018 and cuBLASLt 2,524 (56% of datasheet). The FP8 ratio therefore depends on which B200 number is used (0.94x vs 1.49x).
- FP4 formats differ: MI355X uses MXFP4 (32-element blocks), B200 uses NVFP4 (16-element blocks). The format does not change the FP4 work done, so the expected speed ratio between the two is about 1.0x for compute-bound GEMMs; NVFP4 only stores about 6% more bytes per element.

**Results far from paper** (in the order of the table at the end of the file):

- **Why MI355X FP4 is far below paper (0.72x measured with one process per GPU and 0.71x on 1 GPU, vs 1.12x on paper):** MI355X reaches only 41% of its FP4 peak (B200: 63%). Its FP8 reaches 75% and BF16 67% in the same test.
  - **The likely cause is the ROCm software, not the hardware:** the FP4 GEMM kernels in ROCm's hipBLASLt library (1.5.0) are less mature than its FP8/BF16 kernels.
  - **Power or clocks are not the likely cause:** in the fp4 recheck on ROCm 7.14 and 7.2.4 the GPUs ran at 1.6–2.1 GHz and 260–800 W during FP4, well below MI355X's 1,400 W limit (`results/vs-amd-cloud/rvs-fp4-recheck.md`). Clocks and power were not logged in the Rocky 8 runs.
  - The test favours B200: cuBLASLt picks the best of many shapes and algorithms; RVS runs one fixed shape.
- **Why MI355X FP6 is only 12% of paper:** on paper FP6 runs at the FP4 rate, but RVS measures it at 30% of FP4 (1,241 vs ≈4,103).
  - **The likely cause is the same as for FP4, the ROCm software, not the hardware:** hipBLASLt's FP6 GEMM kernels are even less mature than its FP4 ones.
  - Evidence: fp6 and bf6 give about the same number (8 GPUs: 1,241 and 1,240 per GPU; 1 GPU: 1,241 and 1,241; not profiled).
- **Why B200 FP8 is only 56% of paper with cuBLASLt: the power limit, not the kernel.**
  - All precisions run at the ≈1,000 W limit. FP8 uses the most power per clock, so it gets the lowest clock (1,131 MHz, 58% of the maximum; `../cuBLASLt/summary.md` §3). Per clock the kernel reaches ≈97% of paper.
  - gpu-fryer gets 89% because its FP8 matrices are constant (every value is clamped to 448). Constant data uses less power, so the GPU clocks higher. **So gpu-fryer's FP8 number shows the clock with constant data, not what a real workload gets.**
  - **For real applications use the cuBLASLt number.** cuBLASLt uses random data, the most power-hungry case, so 56% is the lower bound and 89% the upper bound; real data uses a bit less power than random data and lies in between. Use gpu-fryer to check node health, not to estimate application speed.
  - 1-GPU check (job 25320492, node5501-c1), cuBLASLt:

    | data | TFLOP/s | clock |
    |---|---:|---:|
    | random | 2,559 | 1,120 MHz |
    | all zeros | 4,358 | 1,965 MHz |
    | all 448 | 4,207 | 1,901 MHz |
    | 8192³ (gpu-fryer's shape), random | 2,444 | 1,057 MHz |
    | 8192³ (gpu-fryer's shape), all 448 | 3,886 | 1,817 MHz |

    gpu-fryer itself gave 4,023 TFLOP/s at 1,943 MHz. **Confirmed:** with gpu-fryer's constant data cuBLASLt reaches gpu-fryer's number, so the gap is the data.
- **Why FP64 reaches over 90% of paper but FP8, BF16 and FP4 only 41–75% (B200, B300, MI355X):** the low-precision matrix units do far more operations per clock, so they hit limits that FP64 does not.
  1. **Power:** B200 hits its ≈1,000 W cap and lowers its clock (FP8: 1,131 MHz, 58% of maximum), while FP64 draws less power and keeps its clock; this is measured. B300 behaves the same (FP8 56%, FP4 51% at its 1,100 W cap; FP4 clock 1,099 MHz).
  2. **Data supply (all GPUs: B200, B300 and MI355X):** memory bandwidth is the same for all precisions, so the fast units run short of data sooner. This is the general expectation and was not measured here.
  3. **Clock on MI355X:** in the fp4 recheck on ROCm 7.14 and 7.2.4 it ran at 1.6–2.1 GHz of 2.4 GHz during FP4, which explains part of the gap. Clocks were not logged in the Rocky 8 runs.
  4. **Software:** FP64 kernels are old and well tuned; the low-precision kernels are newer, and FP4 is the least mature in ROCm.

  **B300 FP64 is 88% of paper, lower than B200 (97%).** B300 is not designed for FP64 (almost no FP64 hardware, 1.25 TFLOP/s), so its FP64 path is not as well tuned and gets a lower share of its small peak.

> [!NOTE]
> In this test MI355X FP4 GEMM is only 0.72x of B200, against 1.12x on paper. The likely reason is that ROCm's FP4 GEMM kernels are not fully optimized yet. In the other precisions MI355X is faster than B200, as expected; FP64 is 2.14x faster.

### 2.1 MI355X vs B300 (RVS vs cuBLASLt)

**Compared:** the MI355X numbers of the table above with B300 (Blackwell Ultra, SXM6 AC, air-cooled, 1,100 W limit), `../cuBLASLt` **sustained**, node5900-c1, same cuBLASLt method as for B200 (`../cuBLASLt/summary.md`, `../b300-nodes/COMPARISON-b200-vs-b300.md` §4). **MI355X is faster in FP8, BF16, FP16 and FP64; B300 is faster in FP4.**

| Precision | MI355X (RVS) | MI355X on paper | MI355X % of paper | B300 (cuBLASLt) | B300 on paper | B300 % of paper | MI355X / B300, measured | MI355X / B300, on paper |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP4, 1 GPU | 4,079 | 10,066 | $\color{red}{\textsf{41\\%}}$ | 6,877² | 13,500 | $\color{red}{\textsf{51\\%}}$ | $\color{red}{\textbf{0.59x}}$ | 0.75x |
| FP4, 8 GPUs, one RVS process for all 8 (standard run) | 1,905 | 10,066 | $\color{red}{\textsf{19\\%}}$ | 6,877 | 13,500 | $\color{red}{\textsf{51\\%}}$ | $\color{red}{\textbf{0.28x}}$ | 0.75x |
| FP4, 8 GPUs, one RVS process per GPU | ≈4,103 | 10,066 | $\color{red}{\textsf{41\\%}}$ | 6,877 | 13,500 | $\color{red}{\textsf{51\\%}}$ | $\color{red}{\textbf{0.60x}}$ | 0.75x |
| FP8 | 3,760 | 5,033 | 75% | 2,524 | 4,500 | $\color{red}{\textsf{56\\%}}$ | $\color{red}{\textbf{1.49x}}$ | 1.12x |
| BF16 | 1,698 | 2,516 | 67% | 1,437 | 2,250 | 64% | **1.18x** | 1.12x |
| FP16 | 1,593 | 2,516 | 63% | 1,333 | 2,250 | 59% | **1.19x** | 1.12x |
| FP64 | 77 | 78.6 | 98% | 1.10 | 1.25 | 88% | **70x** | 63x |
| FP32 (MI355X) / TF32 (B300) | 151 | 157.3 | 96% | 756 | 1,100 | 69% | 0.20x *(not comparable)* | — |
| FP6 | 1,241 | 10,066 | $\color{red}{\textsf{12\\%}}$ | — | — | — | — *(not run on B300)* | — |

² As for B200, B300 FP4 was measured only with all 8 GPUs at once (one process per GPU), so the 1-GPU row uses the same value.

- **The MI355X/B300 FP4 ratio is closer to paper than the MI355X/B200 one** (0.60x vs 0.75x on paper; B200: 0.72x vs 1.12x), because both sides are below paper. MI355X is below paper because of the ROCm FP4 kernels (see above). **B300 is below paper because of its power limit:** at 1,100 W it runs FP4 at 1,099 MHz, 54% of its full clock, and reaches 51% of paper (`../b300-nodes/COMPARISON-b200-vs-b300.md`, "Why FP4 is 1.20x measured but 1.5x on paper").
- **B300 FP8 is 56% of paper,** the same as B200 and for the same reason (power limit, lowest clock of all precisions: 1,114 MHz). B300 FP8 equals B200 FP8 (2,524), so the FP8, BF16 and FP16 ratios are about the same as against B200.
- **FP64:** B300 has almost no FP64 hardware (1.25 TFLOP/s on paper, 0.03x of B200), so MI355X is 70x faster.
- The apple-to-apple notes above apply here too (tuned cuBLASLt vs fixed-shape RVS; NVFP4 vs MXFP4).

## 3. rocHPL vs NVIDIA HPL (FP64 Linpack, 1–8 GPUs and 2 nodes)

TFLOP/s, FP64. MI355X = rocHPL on ROCm 10.2, node6100-c1, 1–8 GPUs, from `results/rocky8-rocm10.2/node6100/rochpl.csv` (run `logs/node6100/rocky8-rocm10.2/rochpl/rochpl_20261202_182630`, 2026-12-02 13:26–13:53 EST; all 8 runs passed the residual check). 16 GPUs (2 nodes, node6100-c1 + node6101-c1 over Pollara): failed on 2026-12-11 (UCX `rc_verbs`: `ibv_create_srq() failed: Operation not supported`) and 2026-12-14 (UCX `ud_verbs`: `UD endpoint ... unhandled timeout error`), both in the N = 131,072 smoke run; the containers' upstream ionic provider lacks the SRQ support of AMD `libionic` ([`rocky8-network-check.md`](rocky8-network-check.md#6-rochpl-16-gpus-2-nodes)). B200 = NVIDIA HPL (NGC HPC-Benchmarks 25.04), from `../b200-nodes/results/hpl-b200.md` (run `../b200-nodes/hpl/out-hpl/run_20261109_162850`). Both: N ≈ 75% of HBM per GPU, residual check passed; B200 best of 2 runs, MI355X one run.

| GPUs | MI355X rocHPL (TFLOPS) | MI355X per GPU | B200 HPL (TFLOPS) | B200 per GPU | MI355X / B200 | MI355X % of FP64 GEMM | B200 % of FP64 GEMM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 62.2 | 62.2 | 34.8 | 34.8 | **1.79x** | 81% | 97% |
| 2 | 128.5 | 64.2 | 69.5 | 34.8 | **1.85x** | 83% | 97% |
| 3 | 195.2 | 65.1 | 103.9 | 34.6 | **1.88x** | 84% | 96% |
| 4 | 253.5 | 63.4 | 137.6 | 34.4 | **1.84x** | 82% | 96% |
| 5 | 328.3 | 65.7 | 171.7 | 34.3 | **1.91x** | 85% | 95% |
| 6 | 385.5 | 64.2 | 206.5 | 34.4 | **1.87x** | 83% | 96% |
| 7 | 460.8 | 65.8 | 239.4 | 34.2 | **1.92x** | 85% | 95% |
| 8 | 512.0 | 64.0 | 274.9 | 34.4 | **1.86x** | 83% | 96% |
| 16 (2 nodes) | failed (Pollara: UCX `rc_verbs` has no SRQ, `ud_verbs` times out) | — | 557.0 | 34.8 | — | — | 97% |

% of FP64 GEMM = HPL per GPU ÷ the FP64 GEMM measured in §2 (MI355X RVS 77, B200 cuBLASLt 36 TFLOP/s per GPU).

**How HPL differs from the FP64 GEMM in §2.**
- RVS and cuBLASLt run only a matrix multiply, each GPU alone.
- HPL solves a full dense system. It runs the same GEMM, plus panel factorization (small, serial work), row swaps and broadcasts between GPUs and nodes.
- So HPL lands below the GEMM rate. MI355X keeps 81–85% of its FP64 GEMM, B200 keeps 95–97%.
- MI355X / B200 is 1.79–1.92x on HPL (1–8 GPUs), against 2.14x on the FP64 GEMM and 2.12x on paper.

**Why MI355X HPL drops below its GEMM (81–85% at 1–8 GPUs) and B200 does not (95–97%).**
- HPL also does slow, memory-bound work (panel factorization, row swaps, triangular solves), and its GEMM has a thin shape (inner size = block size) that gets small near the end.
- Both GPUs have about 8 TB/s of memory bandwidth, so the slow work takes about the same time on each. But MI355X's FP64 GEMM is 2.1x faster (77 vs 36 TFLOP/s), so the slow work is a bigger share of its time. On B200 the long GEMM hides it.
- NVIDIA HPL uses a larger block size (1024 vs 512), which gives a larger GEMM shape. *Not measured:* NVIDIA HPL may also overlap the slow work with the GEMM better than rocHPL; this is a likely cause, not confirmed.
- **1 to 8 GPUs (MI355X):** 8 GPUs give 8.23x the 1-GPU result (103% scaling), because the total matrix is larger and the GEMM takes a larger share.
  - Per GPU does not rise steadily. Each 2 × Q grid (4, 6, 8 GPUs: 63.4–64.2 per GPU) gives 0.9–1.8 TFLOPS per GPU less than its 1 × Q neighbours (3, 5, 7 GPUs: 65.1–65.8).
  - *Not measured:* the row swaps between the two process rows of a 2 × Q grid are a likely cause.
  - B200 stays flat (95–97%).
- So the main cause is that the slow steps do not speed up with MI355X's 2.1x faster GEMM. How much comes from rocHPL tuning is not measured; a profile of each run (rocprofv3 for rocHPL, Nsight Systems for NVIDIA HPL) would confirm it.

**Apple-to-apple: nearly.**
- Same benchmark and the same rules (problem size, residual check); B200 is the best of 2 runs, MI355X one run.
- Each vendor's own build: rocHPL (rocBLAS) vs NVIDIA HPL (cuBLAS); NB and process grid are each vendor's default (512 vs 1024).
- MI355X has 288 GB per GPU, B200 178 GiB usable, so MI355X runs a larger N at the same 75%, which helps it a little.

---

## 4. Interconnect — RCCL vs NCCL, one node

| | Faster | By how much |
|---|---|---|
| **Intra-node bandwidth** (8 GPUs, large messages) | **B200** (NVLink 5 + NVSwitch) | • B200 1.7–2.1× faster on collectives<br>• B200 11× faster for one GPU pair (sendrecv) |
| **Intra-node latency** (8 GPUs, 8 B–1 MB) | **MI355X** (Infinity Fabric) | • MI355X 1.2–4.1× faster in all_reduce, all_gather, reduce_scatter<br>• B200 faster only in sendrecv at 1 MB (1.1×); broadcast at 1 KB, 64 KB, 1 MB (1.1–3.2×); alltoall at 64 KB (1.1×) |
| **Inter-node bandwidth** (2 nodes, large messages) | **Mixed** (Pollara with RCCL `NCCL_NET=IB` vs InfiniBand) | • MI355X 1.14× in all_reduce and 1.61× in alltoall, where NCCL is low<br>• B200 1.4× in reduce_scatter and 1.5× in sendrecv<br>• MI355X all_gather and broadcast failed (GPU memory fault on node6100-c1) |
| **Inter-node latency** (2 nodes, small messages) | **B200** (InfiniBand) | • 1 GPU per node: B200 1.3–1.7× faster<br>• 8 GPUs per node: B200 faster up to 64 KB (1.04–6.0×); MI355X 1.02–1.37× faster at 1 MB in all_reduce, all_gather, reduce_scatter, alltoall |

On paper: links inside one node 537.6 vs 900 GB/s per GPU (0.60x); network 400 vs 400 GB/s per node (1.00x); neither vendor publishes latency figures.

### 4.1 Bandwidth (large messages)

busbw (GB/s) at the largest message size, **8 GPUs in one node on both systems** (one process drives the 8 GPUs, which talk over XGMI / NVLink only). MI355X = RCCL 2.32.3, rccl-tests Rocky 8 build, run `logs/node6100/rocky8-rocm10.2/rccl/rccl_all_20261201_225732` (started 2026-12-01 17:57 EST; values in `results/rocky8-rocm10.2/node6100/rccl.csv`), max 8 GB; alltoall 4 GB. B200 = mean of 10 nodes (max 16 GiB).

| Collective | MI355X (RCCL) | MI355X on paper | MI355X % of paper | B200 (NCCL) | B200 on paper | B200 % of paper | MI355X / B200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| all_reduce | 395.1 | 537.6 | 73% | 839.4 | 900 | 93% | **0.47x** |
| all_gather | 389.4 | 537.6 | 72% | 681.6 | 900 | 76% | **0.57x** |
| reduce_scatter | 390.7 | 537.6 | 73% | 691.6 | 900 | 77% | **0.56x** |
| broadcast | 389.9 | 537.6 | 73% | 682.1 | 900 | 76% | **0.57x** |
| reduce | 328.6 | 537.6 | 61% | 687.5 | 900 | 76% | **0.48x** |
| gather | 424.6 | 537.6 | 79% | 718.0 | 900 | 80% | **0.59x** |
| scatter | 398.3 | 537.6 | 74% | 731.2 | 900 | 81% | **0.54x** |
| alltoall | 347.4 | 537.6 | 65% | 658.1 | 900 | 73% | **0.53x** |
| sendrecv | 60.3 | 76.8 | 79% | 668.6 | 900 | 74% | **0.09x** |

On paper = vendor peak per GPU, one direction, GB/s:
- **MI355X**: 7 Infinity Fabric (XGMI) links × 76.8 GB/s = **537.6 GB/s** per GPU; **sendrecv** uses one GPU pair = one link = **76.8 GB/s**.
- **B200**: NVLink 5 through NVSwitch = **900 GB/s** per GPU, for every collective (a pair can use all of it, so also for sendrecv).
- **Note on all_reduce (expected):** B200 reaches 93% of its link peak, above its ≈76% on the other collectives, because **NVLink SHARP** (the NVSwitch adds the data up inside the switch) can improve all_reduce on B200 nodes; NCCL uses it by default when available (not checked in the B200 logs). MI355X has no switch and no such in-network reduction.

**Apple-to-apple: close, not exact.**
- Same test design: one process driving 8 GPUs, 20 iterations after 5 warm-up, busbw at the largest size.
- Largest message differs (8 GB vs 16 GiB). Both curves are flat at that point, so the effect is small.
- The ratio reflects the hardware. MI355X connects the GPUs in a full mesh of XGMI links (537.6 GB/s per GPU in total, 76.8 GB/s per pair on paper). B200 connects all GPUs through NVSwitch (900 GB/s per GPU, any pair can use all of it). That is why sendrecv, which uses one pair of GPUs, is 0.09x.

### 4.2 Latency (8 GPUs, small messages)

rccl-tests (MI355X, Rocky 8 build) / nccl-tests (B200), 8 B–4 MB, 1000 iterations + 100 warm-up, one MPI rank per GPU, NUMA-bound. Time per call in µs, lower is better; speed = B200 time ÷ MI355X time (>1: MI355X faster). Default = median of 3 default runs (MI355X: node6100-c1, `logs/node6100/rocky8-rocm10.2/rccl/lat_1node_20261202_185351`, 2026-12-02 13:53 EST; B200: node5700-c1, node5801-c1).

> **Mixed** with default settings, 8 B–1 MB. sendrecv: **mixed** (0.87–1.27x); all_reduce: **MI355X faster** (1.19–4.06x); all_gather: **MI355X faster** (2.35–2.69x); reduce_scatter: **MI355X faster** (1.41–1.47x); broadcast: **mixed** (0.32–1.06x); alltoall: **mixed** (0.92–1.72x).

| collective | bytes | MI355X (XGMI) | B200 (NVLink) | MI355X / B200 speed | best fixed setting¹, MI355X (µs) | best fixed setting¹, B200 (µs) |
|---|---:|---:|---:|---:|---:|---:|
| sendrecv | 8 B | 7.1 | 9.0 | 1.27x | 7.4 <sup>c</sup> | 8.3 <sup>a</sup> |
| sendrecv | 1 KB | 8.2 | 8.9 | 1.09x | 7.6 <sup>a</sup> | 8.4 <sup>a</sup> |
| sendrecv | 64 KB | 14.2 | 15.3 | 1.08x | 14.3 <sup>b</sup> | 14.1 <sup>a</sup> |
| sendrecv | 1 MB | 31.1 | 27.0 | 0.87x | 31.0 <sup>c</sup> | 25.1 <sup>a</sup> |
| all_reduce | 8 B | 15.6 | 18.5 | 1.19x | 14.3 <sup>a</sup> | 17.0 <sup>d</sup> |
| all_reduce | 1 KB | 6.3 | 25.2 | 4.00x | 6.6 <sup>c</sup> | 23.4 <sup>d</sup> |
| all_reduce | 64 KB | 6.6 | 26.8 | 4.06x | 6.6 <sup>c</sup> | 25.2 <sup>d</sup> |
| all_reduce | 1 MB | 21.5 | 28.1 | 1.31x | 21.9 <sup>c</sup> | 26.1 <sup>d</sup> |
| all_gather | 1 KB | 5.9 | 15.9 | 2.69x | 6.1 <sup>c</sup> | 15.9 <sup>c</sup> |
| all_gather | 64 KB | 6.7 | 17.6 | 2.63x | 7.0 <sup>c</sup> | 17.5 <sup>c</sup> |
| all_gather | 1 MB | 7.8 | 18.3 | 2.35x | 7.8 <sup>c</sup> | 18.2 <sup>c</sup> |
| reduce_scatter | 1 KB | 10.8 | 15.9 | 1.47x | 10.6 <sup>c</sup> | 15.6 <sup>c</sup> |
| reduce_scatter | 64 KB | 11.9 | 17.1 | 1.44x | 11.8 <sup>c</sup> | 16.9 <sup>a</sup> |
| reduce_scatter | 1 MB | 12.8 | 18.0 | 1.41x | 12.8 <sup>c</sup> | 17.8 <sup>c</sup> |
| broadcast | 8 B | 6.5 | 6.9 | 1.06x | 6.6 <sup>a</sup> | 6.3 <sup>a</sup> |
| broadcast | 1 KB | 7.8 | 7.4 | 0.95x | 7.9 <sup>a</sup> | 7.1 <sup>c</sup> |
| broadcast | 64 KB | 15.7 | 12.0 | 0.76x | 15.8 <sup>c</sup> | 11.4 <sup>c</sup> |
| broadcast | 1 MB | 39.0 | 12.3 | 0.32x | 20.5 <sup>a</sup> | 11.8 <sup>c</sup> |
| alltoall | 1 KB | 5.7 | 9.8 | 1.72x | 5.7 <sup>a</sup> | 9.1 <sup>d</sup> |
| alltoall | 64 KB | 12.1 | 11.1 | 0.92x | 12.1 <sup>b</sup> | 10.4 <sup>d</sup> |
| alltoall | 1 MB | 13.5 | 17.7 | 1.31x | 13.2 <sup>b</sup> | 16.4 <sup>d</sup> |

¹ Fastest of the fixed settings: <sup>a</sup> `NCCL_ALGO=Ring NCCL_PROTO=LL`, <sup>b</sup> `NCCL_ALGO=Tree NCCL_PROTO=LL`, <sup>c</sup> `NCCL_PROTO=LL`, <sup>d</sup> `NCCL_NVLS_ENABLE=0`.

**Run-to-run spread of the default runs** (min–max of the 3 runs on MI355X; over all runs and nodes on B200, µs):

| collective | bytes | MI355X | B200 |
|---|---:|---:|---:|
| sendrecv | 8 B | 7.0–7.6 | 8.8–9.9 |
| sendrecv | 1 KB | 7.9–8.8 | 8.8–9.8 |
| all_reduce | 8 B | 15.1–16.4 | 17.7–19.7 |
| all_reduce | 1 KB | 6.2–6.5 | 24.3–27.2 |

**MI355X latency: RCCL path.**
- **Measured** (debug run `logs/node6100/rocky8-rocm10.2/rccl/why_1node_20261202_185926`, `digest.txt`, `NCCL_DEBUG=INFO`): with default settings, RCCL 2.32.3 selects the DDA-IPC path for all_reduce (205 calls), all_gather (169) and alltoall (169) at small and medium sizes.
- **Measured:** with `NCCL_ALGO=Ring` or `NCCL_ALGO=Tree` set (with `NCCL_PROTO=LL`), all_reduce, all_gather and reduce_scatter take up to several times the default time. For example, all_reduce 64 B rises from 6.3 µs to 16.3–16.5 µs, and all_reduce 4M reaches 83.5 µs with Tree/LL.
- **Deduction:** with `NCCL_ALGO` set, RCCL leaves the DDA-IPC path, which makes the forced settings slower; no debug run with `NCCL_ALGO` was made on node6100-c1. So on MI355X with ROCm 10.2, do not set `NCCL_ALGO` for 1-node runs; the default settings give the latencies used here.

> [!NOTE]
> Inside one node, NVIDIA NVLink with NVSwitch has the higher bandwidth: AMD Infinity Fabric reaches only 0.47–0.59x of its collective bandwidth. For small messages MI355X has the lower latency in all_reduce, all_gather and reduce_scatter.

### 4.3 Two nodes

MI355X: node6100-c1 + node6101-c1 (Rocky 8 containers), 8 Pollara rails per node, RCCL 2.32.3 with `NCCL_NET=IB` (log: `NET/IB/0-7/GDRDMA`), upstream rdma-core 66.0 ionic provider. RCCL's default transport (IB-CAST) fails in the containers, because the upstream provider lacks `ionic_dv_qp_set_gda`, an AMD `libionic` call. Details: [`rocky8-network-check.md`](rocky8-network-check.md). B200: NCCL, 8 NDR InfiniBand rails.

**Bandwidth.** busbw (GB/s), 2 nodes × 8 GPUs, one rank per GPU. MI355X: 2026-12-14 (job 33069387), `results/rocky8-rocm10.2/2node-pollara-rerun/rccl_2node.csv`; most MI355X runs ended before 16 GiB with a GPU memory fault on node6100-c1, so the ratio uses the MI355X peak. B200: at 16 GiB, mean of the 4 healthy node pairs (`../b200-nodes/out-nccl-2node/summary.md`).

| Collective | MI355X peak (@size) | MI355X at largest size reached | ceiling | MI355X % of ceiling | B200 (NCCL) | B200 % of ceiling | MI355X / B200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| all_reduce | 264.8 (512M) | 236.4 (4G) | 400 | 66% | 233.1 | 58% | **1.14x** |
| all_gather | failed (Pollara: GPU memory fault on node6100-c1) | — | 400 | — | 375.4 | 94% | — |
| reduce_scatter | 269.6 (512M) | 239.6 (16G) | 400 | 67% | 382.4 | 96% | **0.71x** |
| broadcast | failed (Pollara: GPU memory fault on node6100-c1) | — | 400 | — | 359.1 | 90% | — |
| alltoall | 78.5 (512M) | 76.6 (2G) | 93.75 | 84% | 48.9 | 52% | **1.61x** |
| sendrecv | 33.2 (8M) | 18.7 (512M) | 50 | 66% | 48.8 | 98% | **0.68x** |

Ceiling per node and direction: 400 GB/s for the ring collectives; alltoall 93.75 GB/s and sendrecv 50 GB/s (one rail per GPU), as in [`../mi355x-vs-b200-interconnect.md`](../mi355x-vs-b200-interconnect.md#22-measured-bandwidth-large-messages).

- MI355X reaches 66-67% of the network in all_reduce and reduce_scatter, and 66% of one rail in sendrecv. Raw RDMA from GPU memory reaches 98.0% on all 8 rails at once (3,136.77 Gb/s), so the network is not the limit. Deduction: the container software limits RCCL (no `libionic`, no IB-CAST transport); the GPU memory faults on node6100-c1 have no known cause.
- all_reduce (1.14x) and alltoall (1.61x) are higher on MI355X because NCCL is low there (58%, 52%), not because MI355X is near its ceiling.
- MI355X PPN scaling (all_reduce peak): 43.5, 48.8, 119.5, 264.8 GB/s at 1, 2, 4, 8 GPUs per node.

**Latency.** µs per call, out-of-place, 1000 iterations + 100 warm-up; speed = B200 time ÷ MI355X time (>1: MI355X faster). MI355X: 2026-12-11 15:11-15:17 EST (job 32536097), `NCCL_NET=IB`, `results/rocky8-rocm10.2/2node/rccl_lat.md`. B200: node5600-c1 + node5601-c1, 2026-10-13, default NCCL, `../b200-nodes/out-nccl-lat/25690497/nccl_lat.md`.

2 nodes × 1 GPU (only the network between the GPUs):

| collective | bytes | MI355X (Pollara) | B200 (InfiniBand) | MI355X / B200 speed |
|---|---:|---:|---:|---:|
| sendrecv | 8 | 32.5 | 21.2 | 0.65x |
| sendrecv | 1K | 32.5 | 21.0 | 0.65x |
| sendrecv | 64K | 42.7 | 28.8 | 0.67x |
| sendrecv | 1M | 69.8 | 52.2 | 0.75x |
| all_reduce | 8 | 21.9 | 14.5 | 0.66x |
| all_reduce | 1K | 22.6 | 14.6 | 0.65x |
| all_reduce | 64K | 39.7 | 24.0 | 0.60x |
| all_reduce | 1M | 91.1 | 57.6 | 0.63x |

2 nodes × 8 GPUs:

| collective | bytes | MI355X (Pollara) | B200 (InfiniBand) | MI355X / B200 speed |
|---|---:|---:|---:|---:|
| sendrecv | 8 | 28.7 | 15.6 | 0.54x |
| sendrecv | 1K | 28.8 | 15.6 | 0.54x |
| sendrecv | 64K | 32.3 | 20.4 | 0.63x |
| sendrecv | 1M | 60.2 | 32.7 | 0.54x |
| all_reduce | 8 | 32.6 | 31.3 | 0.96x |
| all_reduce | 1K | 35.0 | 33.7 | 0.96x |
| all_reduce | 64K | 45.9 | 39.4 | 0.86x |
| all_reduce | 1M | 63.7 | 82.3 | 1.29x |
| all_gather | 1K | 44.0 | 29.7 | 0.68x |
| all_gather | 64K | 44.4 | 34.0 | 0.77x |
| all_gather | 1M | 60.8 | 83.1 | 1.37x |
| reduce_scatter | 1K | 60.2 | 29.7 | 0.49x |
| reduce_scatter | 64K | 46.4 | 33.6 | 0.72x |
| reduce_scatter | 1M | 72.4 | 93.9 | 1.30x |
| broadcast | 8 | 45.7 | 8.0 | 0.18x |
| broadcast | 1K | 24.6 | 8.3 | 0.34x |
| broadcast | 64K | 101.1 | 16.9 | 0.17x |
| broadcast | 1M | 123.9 | 70.9 | 0.57x |
| alltoall | 1K | 44.3 | 28.9 | 0.65x |
| alltoall | 64K | 44.9 | 30.5 | 0.68x |
| alltoall | 1M | 61.0 | 62.3 | 1.02x |

- MI355X all_reduce at 2 nodes × 8 GPUs has no 4 MB value: the run ended after 1 MB with a GPU memory fault on node6100-c1.
- Raw network, one rail, 8 B, no GPU: Pollara `ib_write_lat` 5.19-5.21 µs from the Rocky 8 containers; InfiniBand 1.19-1.49 µs (`../b200-nodes/out-nccl-lat/25690497/ib_lat.md`). The slower RoCE path explains part of the 2 nodes × 1 GPU gap.
- At 1 MB MI355X is faster in all_reduce, all_gather, reduce_scatter and alltoall (1.02-1.37x). Deduction: the faster step inside the node (XGMI, §4.2) outweighs the slower network at that size.

**Apple-to-apple: partly.** Same tests, sizes and rank layout. Differences: RoCE v2 vs InfiniBand; RCCL runs `NCCL_NET=IB` with an upstream provider instead of its default IB-CAST transport with AMD `libionic`; MI355X one run per point.

---

## 5. Training — Primus / Megatron-LM vs Megatron-LM

Not run on Rocky 8.

## 6. Inference — Kimi-K3

Not run on Rocky 8.

---

## Quick summary: results far from what the specs on paper predict

On paper, MI355X / B200 is 1.12x for FP4/FP8/BF16 compute, 2.12x for FP64, 0.60x for GPU-to-GPU links in one node (537.6 vs 900 GB/s), 1.00x for the network between nodes and 1.00x for memory bandwidth.

**Results as expected from the specs on paper**, one per section (measured MI355X / B200 vs on paper; % of each GPU's own peak):

- **1. RVS vs gpu-fryer:** BF16 1.17x vs 1.12x on paper; both GPUs 64–67% of peak.
- **2. RVS vs cuBLASLt:** BF16 1.22x and FP16 1.20x vs 1.12x; FP64 2.14x vs 2.12x (both ≈97–98% of peak).
- **3. rocHPL vs HPL:** 1.79–1.92x vs 2.12x FP64 on paper; below the paper ratio because MI355X keeps 81–85% of its FP64 GEMM in HPL, B200 95–97%.
- **4. Interconnect, one node (bandwidth):** most collectives 0.53–0.59x vs 0.60x link bandwidth on paper; both GPUs 61–93% of their link peak. all_reduce 0.47x and reduce 0.48x are also expected, because B200 is helped by NVLink SHARP (in-switch reduction).
- **4. Interconnect, latency:** no latency on the spec sheets. Inside one node MI355X is faster for small messages in all_reduce, all_gather and reduce_scatter (1.19–4.06x).

**Results far from the specs on paper:**

| Result | Which GPU is off | Measured | On paper | Likely reason (one sentence) |
|---|---|---|---|---|
| **FP4 GEMM** (§2) | MI355X (low) | MI355X 41% of its peak (1 GPU and 8 GPUs, one process per GPU), B200 63%; ratio **0.71–0.72x** | 1.12x | ROCm software: the FP4 kernels in ROCm's hipBLASLt are less mature than its FP8/BF16 kernels (75%/67% of peak), and cuBLASLt was tuned while RVS was not. |
| **FP6 GEMM** (§2) | MI355X (low) | MI355X 12% of its peak | — (not on B200) | Same ROCm software cause as FP4: the FP6 kernels are even less developed. |
| **Collectives across 2 nodes** (§4.3) | MI355X (low) | MI355X 66–67% of 400 GB/s (all_reduce, reduce_scatter), sendrecv 66% of one rail; B200 96% / 98%; reduce_scatter **0.71x**, sendrecv **0.68x** | 1.00x | Container software: no AMD `libionic`, so RCCL runs `NCCL_NET=IB` on an upstream provider and faults on node6100-c1; raw RDMA reaches 98% of the 8 rails. |
| **FP8 GEMM on B200 with cuBLASLt** (§2) | B200 (low) | B200 56% of peak (gpu-fryer: 89%); ratio **1.49x** | 1.12x | Power limit: all precisions run at the ≈1,000 W cap, and FP8 uses the most power per cycle, so it gets the lowest clock (1,131 MHz). The kernel itself is ≈97% efficient per clock. gpu-fryer's 89% is inflated by its constant test data (every FP8 value clamped to 448), as the 1-GPU check in §2 confirms. |

## Apple-to-apple?

**Short answer.** No table here is an exact apple-to-apple comparison. Each one runs the same kind of test, but the tools, matrix sizes or build differ. The closest matches are rocHPL vs NVIDIA HPL and the 1-node RCCL vs NCCL latency (same tests, same message sizes).

| Comparison | Apple-to-apple? | Main differences |
|---|---|---|
| 1. RVS vs gpu-fryer | ❌ No | different tools; RVS reports the peak sample of a 30 s run, gpu-fryer the converged mean of a 300 s run; B200 "FP32" runs on tensor cores (TF32), MI355X FP32 is true FP32 |
| 2. RVS vs cuBLASLt | ❌ No | RVS uses one fixed shape (8192×8192×16384); cuBLASLt picks the fastest of 28 shapes and up to 8 algorithms per shape (tuned in B200's favour); B200 TF32 vs MI355X FP32 |
| 3. rocHPL vs NVIDIA HPL | ✅ Nearly | same benchmark and rules; each vendor's own build, NB 512 vs 1024; MI355X one run, B200 best of 2 |
| 4. Interconnect: bandwidth, 1 node | ⚠️ Close | same test (rccl-tests / nccl-tests, 8 GPUs, 20 iterations, busbw at the largest size); max size 8 GB vs 16 GiB; different link design (XGMI mesh vs NVSwitch) |
| 4. Interconnect: latency, 1 node | ✅ Yes | same tests (rccl-tests / nccl-tests, 8 B–4 MB, 1000 iterations, one rank per GPU); only the links (XGMI vs NVLink) and library differ |
| 4. Interconnect: bandwidth, 2 nodes | ⚠️ Partly | same test, 16 ranks, max 16 GiB; RoCE v2 vs InfiniBand; MI355X on `NCCL_NET=IB` with an upstream ionic provider, most runs ended early with a GPU memory fault, so MI355X peak vs B200 at 16 GiB |
| 4. Interconnect: latency, 2 nodes | ✅ Yes | same tests and sizes; RoCE v2 vs InfiniBand; MI355X on `NCCL_NET=IB` |
