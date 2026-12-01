# ROCm 10.2 vs ROCm 7.14 on MI355X

ROCm 10.2.0 against the current ROCm 7.14 results. All ROCm 10.2 tests so far are 1-node tests and ran on node6101 (8× MI355X) on 2026-11-30 (times are US Eastern, EST). node6100 is held back and ran no ROCm 10.2 job, so the 2-node tests are pending. Same scripts and settings; only the ROCm user-space stack differs. Higher is better unless the table says otherwise. Change = (10.2 − 7.14) / 7.14; within ±3% counts as about the same.

Baselines (node of each side): MX check, 7.14 and 10.2 both on node6101, same job; RVS, RCCL 1-node bandwidth and RCCL 1-node latency, 7.14 runs on node6101; rocHPL, 7.14 run on node6100 (there is no ROCm 7.14 rocHPL run on node6101); 2-node tests, 7.14 on node6100 + node6101.

Plan: [`../../rocm-10.2/plan-new-version.txt`](../../rocm-10.2/plan-new-version.txt). Scripts: [`../../rocm-10.2/`](../../rocm-10.2/).

## Summary

- **hipBLASLt MX GEMM:** median 0.0% over 7 points; 0 faster, 0 slower, 7 about the same.
- **RVS GEMM:** median -0.2% over 9 points; 1 faster, 0 slower, 8 about the same. Largest gain: fp4 8 GPUs (+3.0%).
- **rocHPL:** median -1.1% over 8 points (1-8 GPUs; 10.2 on node6101, 7.14 on node6100); 0 faster, 2 slower, 6 about the same. Largest loss: 8 GPUs (-3.7%). 16 GPUs: pending: 2-node tests not run yet.
- **RCCL bandwidth, 1 node:** median -0.1% over 10 points; 0 faster, 0 slower, 10 about the same.
- **RCCL bandwidth, 2 nodes:** pending: 2-node tests not run yet.
- **RCCL latency, 1 node:** median -5.3% over 21 points; 6 faster, 13 slower, 2 about the same. Largest gain: all_gather 1M (+33.9%). Largest loss: reduce_scatter 1K (-67.2%).
- **Why 1-node latency changed:** real, not noise. RCCL 2.32.3 runs all_reduce (except 8 B), all_gather, reduce_scatter and alltoall through a DDA-IPC path; RCCL 2.30.4 (7.14) logs no such path for all_reduce, all_gather and alltoall. `RCCL_DDA_ENABLE=0` does not restore 7.14 (it is more than 10% slower than both versions at 11 of 21 points), so DDA's share cannot be measured with that switch. sendrecv 8, sendrecv 1K, broadcast 1K: within 2-5% with DDA on or off, a separate change. reduce_scatter (42-70% slower) is not explained.
- **RVS FP32 (-1.9% at 8 GPUs):** hipBLASLt 1.5.0 picks an FP32 kernel that is 1.8% slower than its own fastest candidate for this shape (measured, §2). Whether 7.14 uses that faster kernel was not traced.
- **RCCL latency, 2 nodes:** pending: 2-node tests not run yet.
- **Why 2-node all_reduce differs:** pending: 2-node tests not run yet.
- **RCCL latency, 2 nodes, 1 GPU/node:** pending: 2-node tests not run yet.
- **MX correctness:** every MX case passed on both versions.
- **Not affected, not rerun:** network-only tests, Primus training and Kimi-K3 inference.

## Versions

| | Current | New |
|---|---|---|
| ROCm | 7.14.0 | 10.2.0 |
| HIP | 7.14.60850-0000000 | 7.17.26434-0000000 |
| hipBLASLt | 1.4.1 | 1.5.0 |
| RCCL | 2.30.4 | 2.32.3 |
| rocBLAS | 5.5.0 | 5.8.0 |
| AMD clang | 23.0.0git | 24.0.0git |
| amdgpu driver (host, not changed) | 6.19.14.31400100 | 6.19.14.31400100 |
| RVS | 1.7.8, commit c82e4aeb | same commit, built against 10.2 |
| rocHPL / Open MPI / UCX | rocHPL d76d0c3, Open MPI 5.0.8, UCX 1.18.0 | same versions, rebuilt against 10.2 |

hipBLASLt changes version in 10.2 (1.4.1 to 1.5.0), as do rocBLAS (5.5.0 to 5.8.0), RCCL (2.30.4 to 2.32.3), HIP and the compiler. So the GEMM, rocHPL and RCCL results can all differ. Versions are read from the installs on node6101 (`results/rocm-10.2/node6101/versions.txt`).

## What the update affects

| Result | Uses | Affected? | Rerun here |
|---|---|---|---|
| RVS GEMM, all precisions (§1, §3 of `mi355x-vs-b200.md`) | RVS `gst` → hipBLASLt | Yes | Yes |
| hipBLASLt MX GEMM correctness (MXFP8, MXFP4) | hipBLASLt | Yes | Yes (both stacks) |
| rocHPL FP64 (§2, `rochpl-vs-rvs.md`) | rocBLAS + HIP + Open MPI/UCX | Yes | Yes, 1-8 GPUs; 16 GPUs pending |
| RCCL bandwidth and latency, 1 and 2 nodes (§4, interconnect and latency files) | RCCL | Yes | Yes, 1 node; 2 nodes pending |
| Network alone (`ib_write_bw`, `ib_lat`) | perftest, host memory, no ROCm | No | No |
| Training, Primus / Megatron-LM (§5) | container with its own ROCm | No | No |
| Inference, Kimi-K3 (§6, Kimi files) | containers with their own ROCm | No | No |

## 1. hipBLASLt MX GEMM correctness (MXFP8, MXFP6, MXFP4)

`hipblaslt-bench -v` (result checked against a CPU reference), AMD's own bench from each release's gfx950 test tarball, 1 GPU. Scale mode 3 = MX block scaling (one E8M0 scale per 32 elements). Check at 2048×2048×2048 (PASS = error within the bench's own tolerance); speed at 8192×8192×8192. Both versions ran in the same job on node6101, 2026-11-30 11:40–11:43 EST (`logs/node6101/rocm10.2/mx/mx_20261130_164012`).

The FP8 × FP4 and FP4 × FP8 rows test MX GEMMs where B is packed more densely than A.

| Case | A × B | 7.14 check (error ≤ limit) | 7.14 TFLOPS | 10.2 check | 10.2 TFLOPS | Change |
|---|---|---|---:|---|---:|---:|
| MXFP8 (E4M3) | f8_r × f8_r | PASS (0.0036 ≤ 0.1) | 2,022.3 | PASS (0.0036 ≤ 0.1) | 2,023.2 | 0.0% |
| MXBF8 (E5M2) | bf8_r × bf8_r | PASS (0.0037 ≤ 0.01) | 2,050.2 | PASS (0.0037 ≤ 0.01) | 2,008.1 | -2.1% |
| MXFP6 (E2M3) | f6_r × f6_r | PASS (0.0035 ≤ 0.01) | 1,257.7 | PASS (0.0035 ≤ 0.01) | 1,252.0 | -0.5% |
| MXBF6 (E3M2) | bf6_r × bf6_r | PASS (0.0037 ≤ 0.01) | 1,255.3 | PASS (0.0037 ≤ 0.01) | 1,260.9 | +0.4% |
| MXFP4 (E2M1) | f4_r × f4_r | PASS (0.004 ≤ 0.01) | 3,270.8 | PASS (0.004 ≤ 0.01) | 3,252.0 | -0.6% |
| FP8 x FP4 | f8_r × f4_r | PASS (0.0038 ≤ 0.01) | 2,204.1 | PASS (0.0038 ≤ 0.01) | 2,228.1 | +1.1% |
| FP4 x FP8 | f4_r × f8_r | PASS (0.0038 ≤ 0.01) | 2,261.2 | PASS (0.0038 ≤ 0.01) | 2,266.5 | +0.2% |

Two 10.2 repeat runs on node6101 (2026-12-01) give MXBF8 2,052.86 and 2,041.12 TFLOPS (1.6–2.2% above the table) and MXFP4 3,278.01 and 3,286.64. So the -2.1% for MXBF8 is the size of the run-to-run spread. All 7 cases pass in both runs.

## 2. RVS GEMM (hipBLASLt), TFLOPS

Same RVS `gst` settings as §1/§3 of `mi355x-vs-b200.md` (level-5 matrix sizes, 30 s per test, peak of the 3 s samples). FP4, FP6 and FP8 are the MX formats. Both sides on node6101: 10.2 full sweep `sweep_20261130_164338` (11:44–12:51 EST), 7.14 sweep `sweep_20261002_080350`.

| Precision | 8 GPUs, 7.14 | 8 GPUs, 10.2 | Change | 1 GPU, 7.14 | 1 GPU, 10.2 | Change |
|---|---:|---:|---:|---:|---:|---:|
| FP4 | 17,099.5 | 17,620.8 | +3.0% | 3,989.8 | 3,973.1 | -0.4% |
| FP6 | 9,913.7 | 9,845.7 | -0.7% | 1,240.9 | 1,241.2 | 0.0% |
| BF6 | 9,915.2 | 9,914.3 | 0.0% | 1,240.9 | 1,242.0 | +0.1% |
| FP8 | 29,312.9 | 29,504.4 | +0.7% | 3,628.8 | 3,622.8 | -0.2% |
| BF8 | 26,600.0 | 26,547.9 | -0.2% | 3,342.0 | 3,291.9 | -1.5% |
| FP16 | 12,484.6 | 12,412.9 | -0.6% | 1,519.6 | 1,522.7 | +0.2% |
| BF16 | 13,200.5 | 13,120.8 | -0.6% | 1,631.1 | 1,624.5 | -0.4% |
| FP32 | 1,228.8 | 1,206.0 | -1.9% | 154.1 | 151.8 | -1.5% |
| FP64 | 615.0 | 616.5 | +0.2% | 77.2 | 77.7 | +0.7% |

All 72 points (1–8 GPUs × precisions): median change -0.1%, range -5.4% to +12.5%.

**FP32 is 1.5–1.9% slower on 10.2.** Repeat runs on node6101 (2026-12-01, 10.2 twice and 7.14 once, `logs/node6101/recheck/run_20261201_155251`) give both values again within 0.4% (10.2 N = 8: 1,205.3 and 1,205.4; 7.14 N = 8: 1,228.8).
- **Measured** (1 GPU, 8192³ FP32, RVS with hipBLASLt log and rocprofv3 trace, plus hipblaslt-bench; `p2_blas/rocm10.2/` in that run dir): RVS runs the hipBLASLt kernel `Cijk_Alik_Bljk_S_B_Bias_HA_S_SAV_UserArgs_MT80x256x32_MI16x16x1_...` (solution index 82381), mean 7.250 ms per call. hipblaslt-bench picks the same kernel and gives 151.70–151.71 TFLOPS.
- **Measured:** hipblaslt-bench timed all 96 candidate solutions for this shape. The first-ranked one gives 151.95 TFLOPS; the fastest gives 154.64 TFLOPS, 1.8% more.
- **Deduction:** the FP32 drop comes from the kernel that hipBLASLt 1.5.0 selects. The 7.14 kernel (hipBLASLt 1.4.1) was not traced. Why the heuristic ranks this kernel first is not known.

## 3. rocHPL FP64 Linpack, TFLOPS

Same rocHPL commit, N, NB (512) and process grids as the ROCm 7.14 run (`rochpl_20261020_204342`, reported in `rochpl-vs-rvs.md`). Each run must pass HPL's residual check. The 10.2 run (`rochpl_20261130_184321`, 13:43–14:11 EST) is on node6101; the 7.14 run is on node6100, and no 7.14 rocHPL run exists on node6101. So each change also contains any node-to-node difference; the -2.9% to -3.7% at 4, 6 and 8 GPUs cannot be assigned to ROCm 10.2 alone (a deduction). Two 10.2 repeat runs on node6101 (2026-12-01) give 243.9/244.1, 370.0/369.9 and 496.8/496.4 at 4, 6 and 8 GPUs, within 0.2% of the table.

| GPUs | P×Q | N (7.14 / 10.2) | 7.14 | 10.2 | Change | Passed (7.14 / 10.2) |
|---:|---|---|---:|---:|---:|---|
| 1 | 1×1 | 163840 / 163840 | 60.1 | 60.9 | +1.3% | yes / yes |
| 2 | 1×2 | 231424 / 231424 | 124.1 | 123.3 | -0.6% | yes / yes |
| 3 | 1×3 | 284160 / 284160 | 188.6 | 187.2 | -0.7% | yes / yes |
| 4 | 2×2 | 327680 / 327680 | 251.2 | 243.9 | -2.9% | yes / yes |
| 5 | 1×5 | 366080 / 366080 | 318.6 | 315.3 | -1.0% | yes / yes |
| 6 | 2×3 | 402432 / 402432 | 383.9 | 370.3 | -3.5% | yes / yes |
| 7 | 1×7 | 433664 / 433664 | 448.1 | 443.2 | -1.1% | yes / yes |
| 8 | 2×4 | 462848 / 462848 | 515.4 | 496.4 | -3.7% | yes / yes |
| 16 | 4×4 | 655360 / pending | 976.7 | pending: 2-node tests not run yet | | yes / pending |

## 4. RCCL bandwidth (bus bandwidth, GB/s)

### 4.1 One node, 8 GPUs

rccl-tests, default RCCL settings, peak bus bandwidth over message sizes up to 8 GB. Both sides on node6101: 10.2 full sweep `rccl_all_20261130_175253` (12:52–13:42 EST), 7.14 `rccl_all_20261002_103010`.

| Collective | 7.14 | 10.2 | Change |
|---|---:|---:|---:|
| all_gather | 389.7 | 388.4 | -0.3% |
| all_reduce | 397.7 | 395.9 | -0.4% |
| alltoall | 347.5 | 347.7 | +0.1% |
| alltoallv | 220.4 | 218.8 | -0.7% |
| broadcast | 389.7 | 390.2 | +0.1% |
| gather | 448.9 | 448.0 | -0.2% |
| reduce | 348.2 | 346.2 | -0.6% |
| reduce_scatter | 408.6 | 410.0 | +0.3% |
| scatter | 431.0 | 433.1 | +0.5% |
| sendrecv | 60.8 | 60.9 | 0.0% |

### 4.2 Two nodes, 16 GPUs

rccl-tests over the 8 RoCE rails (RCCL NET/IB), 8 GPUs per node, peak bus bandwidth and bus bandwidth at 1 GB. 10.2: pending: 2-node tests not run yet.

| Collective | Peak, 7.14 | Peak, 10.2 | Change | 1 GB, 7.14 | 1 GB, 10.2 | Change |
|---|---:|---:|---:|---:|---:|---:|
| all_gather | 380.0 | pending | | 380.0 | pending | |
| all_reduce | 384.6 | pending | | 384.6 | pending | |
| alltoall | 77.8 | pending | | 77.4 | pending | |
| broadcast | 364.6 | pending | | 331.6 | pending | |
| reduce_scatter | 372.2 | pending | | 372.2 | pending | |
| sendrecv | 32.1 | pending | | 32.0 | pending | |

## 5. RCCL latency (time per call, µs, lower is better)

rccl-tests, 1000 iterations + 100 warm-up, no data check. In the Change column a positive number means 10.2 is faster.

### 5.1 One node, 8 GPUs (median of the three default runs)

Both sides on node6101: 10.2 `lat_1node_20261130_163051` (11:30–11:39 EST), 7.14 `lat_1node_20261014_222717`.

| Collective | Size | 7.14 (µs) | 10.2 (µs) | Change (lower time = positive) |
|---|---:|---:|---:|---:|
| sendrecv | 8 | 6.2 | 7.1 | -14.5% |
| sendrecv | 1K | 6.4 | 8.1 | -26.6% |
| sendrecv | 64K | 13.4 | 13.9 | -3.7% |
| sendrecv | 1M | 29.5 | 29.9 | -1.4% |
| all_reduce | 8 | 14.6 | 15.1 | -3.4% |
| all_reduce | 1K | 5.0 | 6.2 | -24.0% |
| all_reduce | 64K | 6.5 | 6.5 | 0.0% |
| all_reduce | 1M | 17.4 | 20.4 | -17.2% |
| all_gather | 1K | 7.8 | 5.9 | +24.4% |
| all_gather | 64K | 9.1 | 6.4 | +29.7% |
| all_gather | 1M | 11.8 | 7.8 | +33.9% |
| reduce_scatter | 1K | 6.1 | 10.2 | -67.2% |
| reduce_scatter | 64K | 7.1 | 11.4 | -60.6% |
| reduce_scatter | 1M | 8.7 | 12.5 | -43.7% |
| broadcast | 8 | 5.6 | 6.5 | -16.1% |
| broadcast | 1K | 5.7 | 7.6 | -33.3% |
| broadcast | 64K | 15.0 | 15.8 | -5.3% |
| broadcast | 1M | 41.7 | 38.9 | +6.7% |
| alltoall | 1K | 7.7 | 5.6 | +27.3% |
| alltoall | 64K | 10.4 | 11.7 | -12.5% |
| alltoall | 1M | 14.2 | 12.8 | +9.9% |

#### 5.1.1 Why the 1-node numbers changed

**Main factors for small-message latency in one node:** (1) fixed cost per call (kernel launch, set-up, final sync), which dominates at 8 B-1 KB; (2) algorithm (ring, tree, direct), which sets how many steps and GPU-to-GPU handshakes a call needs; (3) protocol (LL, LL128, Simple); (4) number of channels; (5) implementation path (copy through RCCL buffers, or read peer GPU memory directly); (6) the tuning table that picks algorithm and protocol per size.

**Same in 7.14 and 10.2** (debug logs, rank 0, node6101, `logs/node6101/rocm10.2/rccl/why_1node_20261130_191439`): channels (112 coll / 64 p2p / 8 p2p per peer); algorithm and protocol where logged (all_reduce 8 B: TREE/LL on both; broadcast: RING/LL up to 256K and RING/SIMPLE at 512K and 1M on both); the four 1-node rows of RCCL's gfx950 tuning table (all_reduce, 0 B-2 MB). 10.2 loads three more rows, all for 2 nodes x 8 GPUs (all_reduce, 32-224 MB), so the table does not explain these changes.

**What differs and why:**
- **Implementation path (5):** RCCL 2.32.3 selects a DDA-IPC path for all_reduce, all_gather and alltoall ("impl selected: algo DDA-IPC": all_reduce 205 of rank 0's 218 calls, the other 13 are 8 B calls on the TREE/LL kernel; all_gather and alltoall 169 calls each, the other 49 are 0-byte calls on a "Direct" path). RCCL 2.30.4 (7.14) prints no such lines. With DDA-IPC each GPU reads the other 7 GPUs' buffers directly in one step, instead of passing data around a ring in 7 steps with a handshake each. This is the likely reason all_gather is 23-34% faster (1K-1M) and alltoall 23% faster at 1K and 9% at 1M: with `RCCL_DDA_ENABLE=0` these points are slower than 7.14 (a deduction from the timing; the path was not profiled).
- **DDA-IPC is not faster at every size:** all_reduce 1K is 24% slower and all_reduce 1M 18% slower than 7.14, and alltoall 64K is 12% slower (11.7 vs 10.4 µs; with DDA off it is 10.4 µs, the same as 7.14). The logs show which path runs, not why it is slower at these sizes.
- **reduce_scatter, not explained:** 42-70% slower (1K-1M). A later debug run (node6101, 2026-12-01) shows that RCCL 2.32.3 also runs reduce_scatter on DDA-IPC ("ReduceScatter impl selected: algo DDA-IPC"). 7.14 was not in that run. Why it is slower is not known. With `RCCL_DDA_ENABLE=0` it is slower still (86-138% slower than 7.14).
- **Forced `NCCL_ALGO=Ring|Tree NCCL_PROTO=LL` (measured, 2026-12-01 debug run):** on 10.2 the setting turns DDA-IPC off for all_reduce, all_gather and reduce_scatter, which then run ring/tree kernels or the Direct path and take up to 3.9 times the default time. That leaving DDA-IPC causes the extra time is a deduction. Details: [`rccl-lat-1node-rocm10.2-why.md` §3](rccl-lat-1node-rocm10.2-why.md#3-forced-nccl_algo-settings).
- **Fixed cost per call (1), probably:** sendrecv 8 B (15%), sendrecv 1K (25%) and broadcast 1K (32%) are slower. Channels are the same, broadcast uses the same algorithm and protocol, and the change is about the same with DDA on or off (19%, 22%, 39%), so it points to a higher per-call cost in RCCL 2.32.3 or HIP 7.17 (a deduction, not measured directly).

**Notes:** this is not noise: the three default runs in §5.1 agree within 6.5% of their median at every point (7.14: within 4.8%), while the changes above are 9-70%; the 9% (alltoall 1M) is close to that spread. `RCCL_DDA_ENABLE=0` does not restore 7.14: it falls back to a path more than 10% slower than both versions at 11 of 21 points (in all_reduce, all_gather, reduce_scatter, alltoall), so it cannot show how much DDA explains. The table below is from same-day timing runs on node6101, 2026-11-30 14:14-14:20 EST (7.14: `logs/node6101/rocm7.14/rccl/rccl_2node_why1n_default_20261130_191640`; 10.2: `logs/node6101/rocm10.2/rccl/rccl_2node_why1n_default_20261130_191812` and `..._nodda_20261130_191934`). Details and RCCL's choices: [`rccl-lat-1node-rocm10.2-why.md`](rccl-lat-1node-rocm10.2-why.md).

| Collective | Size | 7.14 (µs) | 10.2 (µs) | 10.2, DDA off (µs) |
|---|---:|---:|---:|---:|
| sendrecv | 8 | 6.2 | 7.1 | 7.3 |
| sendrecv | 1K | 6.5 | 8.1 | 7.9 |
| all_reduce | 1K | 5.0 | 6.2 | 16.7 |
| all_reduce | 1M | 17.4 | 20.4 | 35.5 |
| all_gather | 1K | 7.8 | 6.0 | 8.8 |
| all_gather | 64K | 8.9 | 6.5 | 10.6 |
| all_gather | 1M | 11.8 | 7.8 | 15.7 |
| reduce_scatter | 1K | 6.0 | 10.2 | 14.3 |
| reduce_scatter | 64K | 7.1 | 11.4 | 15.2 |
| reduce_scatter | 1M | 8.7 | 12.4 | 16.2 |
| broadcast | 1K | 5.8 | 7.6 | 8.0 |
| alltoall | 1K | 7.4 | 5.7 | 8.7 |
| alltoall | 64K | 10.4 | 11.7 | 10.4 |
| alltoall | 1M | 14.1 | 12.9 | 15.6 |

2-node all_reduce correctness on ROCm 10.2 (rccl-tests data check for 10 RCCL settings) and the choice of setting for the 10.2 all_reduce rows in 5.2: pending: 2-node tests not run yet. The 7.14 rows use RCCL's default setting.

### 5.2 Two nodes, 8 GPUs per node (default setting; setting for 10.2 all_reduce pending)

10.2: pending: 2-node tests not run yet. 7.14: node6100 + node6101.

| Collective | Size | 7.14 (µs) | 10.2 (µs) | Change (lower time = positive) |
|---|---:|---:|---:|---:|
| sendrecv | 8 | 20.7 | pending | |
| sendrecv | 1K | 20.4 | pending | |
| sendrecv | 64K | 23.2 | pending | |
| sendrecv | 1M | 49.1 | pending | |
| all_reduce | 8 | 27.9 | pending | |
| all_reduce | 1K | 30.6 | pending | |
| all_reduce | 64K | 41.9 | pending | |
| all_reduce | 1M | 66.5 | pending | |
| all_gather | 1K | 36.1 | pending | |
| all_gather | 64K | 38.2 | pending | |
| all_gather | 1M | 54.5 | pending | |
| reduce_scatter | 1K | 35.6 | pending | |
| reduce_scatter | 64K | 43.3 | pending | |
| reduce_scatter | 1M | 55.0 | pending | |
| broadcast | 8 | 15.9 | pending | |
| broadcast | 1K | 10.1 | pending | |
| broadcast | 64K | 45.5 | pending | |
| broadcast | 1M | 60.1 | pending | |
| alltoall | 1K | 36.9 | pending | |
| alltoall | 64K | 36.6 | pending | |
| alltoall | 1M | 46.6 | pending | |

#### 5.2.1 Why the 2-node numbers changed

**pending: 2-node tests not run yet.** node6100 is held back (since 2026-11-30), so the 2-node latency runs and the 2-node "why" runs (`rocm-10.2/run_rccl_why_2node.sh`, stage 3 of `rocm-10.2/run_all_node6100.sh`) have not started.

**Main factors for small-message latency across 2 nodes:** the same as in one node (fixed cost per call, algorithm, protocol, channels, tuning table), plus the network: the NIC and the switch hop between nodes (8 RoCE rails), and RCCL's CPU proxy thread that drives the network sends.

**Same in 7.14 and 10.2:** pending: 2-node tests not run yet.

**What differs and why:** pending: 2-node tests not run yet.

**Details (all_reduce checks):** pending: 2-node tests not run yet (default algorithm and protocol per size, data check with the default setting and with Tree/LL forced, both versions at the same setting, 7.14 with the chosen setting vs its default, `RCCL_DDA_ENABLE=0`).

Same-day runs with the same settings on both versions, correctness checks and RCCL's choices: [`rccl-lat-2node-rocm10.2-why.md`](rccl-lat-2node-rocm10.2-why.md) (pending).

### 5.3 Two nodes, 1 GPU per node (default setting)

10.2: pending: 2-node tests not run yet. 7.14: node6100 + node6101.

| Collective | Size | 7.14 (µs) | 10.2 (µs) | Change (lower time = positive) |
|---|---:|---:|---:|---:|
| sendrecv | 8 | 27.4 | pending | |
| sendrecv | 1K | 27.8 | pending | |
| sendrecv | 64K | 37.0 | pending | |
| sendrecv | 1M | 63.1 | pending | |
| all_reduce | 8 | 20.4 | pending | |
| all_reduce | 1K | 21.0 | pending | |
| all_reduce | 64K | 36.9 | pending | |
| all_reduce | 1M | 67.7 | pending | |
