# MI355X (amd-ubuntu) vs NVIDIA B200

Written 2026-10-07, updated 2026-10-08. Every ratio is **MI355X / B200**: above 1 means MI355X is higher. For latency (TPOT = time per output token) a ratio above 1 means MI355X is **slower**.

$\color{red}{\textsf{Red}}$ = a result far from what the specs on paper predict; each is explained in the **Quick summary** at the end of the file. (Red text renders on GitHub; other viewers show the `$\color{red}...$` code.)

| | MI355X (this directory) | B200 |
|---|---|---|
| Nodes | node6100, node6101: 8 × MI355X (288 GB) each | node5500–5502, node5600–5802: 8 × B200 (180 GB) each |
| Network | 8 × 400G AMD Pollara RoCEv2 per node (400 GB/s) | 8 × 400G NDR InfiniBand per node (400 GB/s) |
| Software | host ROCm 7.2.4 for RVS (ROCm Validation Suite) and RCCL; apptainer containers (Primus, Megatron-LM, ATOM, vLLM) | CUDA 13.x, NGC containers, vLLM |
| Sources | `results/ubuntu/{rvs,rccl,rccl_2node,sendrecv-check,primus,megatron_ref,kimi,kimi-amd-recipe}.md` | `../b200-nodes/out-gpu-fryer/`, `../cuBLASLt/summary.md`, `../b200-nodes/out-nccl-{1node,2node}/`, `../b200-nodes/output-megatron/`, `../b200-kimi/results/` |

## Summary

| Area | MI355X / B200 | Apple-to-apple? |
|---|---|---|
| BF16 GEMM | 1.15–1.20x | ❌ |
| FP8 GEMM | 0.93x (vs gpu-fryer) or 1.48x (vs cuBLASLt) | ❌ |
| FP4 GEMM | 0.56x (ROCm 7.2.4), 0.72x (ROCm 7.14) | ❌ |
| FP64 GEMM | 2.14x | ❌ |
| Collectives inside one node | 0.47–0.59x (sendrecv 0.09x) | ⚠️ close |
| Collectives across 2 nodes | 0.99–1.03x; all_reduce 1.63x; alltoall 1.83x; sendrecv 0.59x (0.96x with `NCCL_NCHANNELS_PER_NET_PEER=4`) | ✅ nearly |
| Training, 7B, 1–8 GPUs | 1.12–1.19x | ❌ different model/settings |
| Kimi-K3, per GPU | 1.05–1.51x (matched), up to 2.43x (best configs) | ⚠️ 8 vs 16 GPUs |
| Kimi-K3, single-user speed (TPOT) | B200 1.4–1.9x faster | ⚠️ 8 vs 16 GPUs |
| Kimi-K3, vLLM recipe 2 (vLLM v0.29.0) | per GPU 1.21–1.45x; B200 1.4–1.6x faster per user | ⚠️ 8 vs 16 GPUs, different `max-num-seqs` |

---

## 1. RVS vs gpu-fryer (GEMM stress test, all 8 GPUs at once)

TFLOP/s per GPU. MI355X = RVS `gst`, N = 8, mean of node6100 and node6101 (aggregate / 8). B200 = gpu-fryer mean of node5500–5502 (the 7 newer nodes are within 1%).

| Precision | MI355X (RVS) | MI355X on paper | MI355X % of paper | B200 (gpu-fryer) | B200 on paper | B200 % of paper | MI355X / B200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 1,672 | 2,516 | 66% | 1,450 | 2,250 | 64% | **1.15x** |
| FP8 | 3,748 | 5,033 | 74% | 4,018 | 4,500 | 89% | **0.93x** |
| FP32 (MI355X) / TF32 (B200) | 154 | 157.3 | 98% | 751 | 1,100 | 68% | 0.20x *(not comparable: B200 uses TF32 tensor cores, MI355X runs true FP32)* |

On paper = vendor datasheet peak per GPU, dense (no sparsity), TFLOP/s.

**Apple-to-apple: no.**
- Different tools: RVS `gst` (hipBLASLt) vs gpu-fryer (cuBLASLt).
- RVS runs 30 s and reports the **peak** per-GPU sample. gpu-fryer runs 300 s and reports the **converged mean**. This favours RVS by a few percent.
- Matrix shapes are not the same: RVS uses 8192×8192×16384, gpu-fryer uses its own fixed shape.
- "FP32" means a different operation on each GPU (see the table). MI355X has no TF32.

## 2. RVS vs cuBLASLt (GEMM throughput, all 8 GPUs at once)

TFLOP/s per GPU. MI355X = RVS `gst` N = 8 as above. B200 = `../cuBLASLt` **sustained** (60 s at the tuned shape), node5802-c1.

| Precision | MI355X (RVS) | MI355X on paper | MI355X % of paper | B200 (cuBLASLt) | B200 on paper | B200 % of paper | MI355X / B200, measured | MI355X / B200, on paper |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP4 | 3,195 | 10,066 | $\color{red}{\textsf{32\\%}}$ | 5,708 | 9,000 | 63% | $\color{red}{\textbf{0.56x}}$ | 1.12x |
| FP4, ROCm 7.14, one process per GPU | ≈4,100 | 10,066 | $\color{red}{\textsf{41\\%}}$ | 5,708 | 9,000 | 63% | $\color{red}{\textbf{0.72x}}$ | 1.12x |
| FP8 | 3,748 | 5,033 | 74% | 2,524 | 4,500 | $\color{red}{\textsf{56\\%}}$ | $\color{red}{\textbf{1.48x}}$ | 1.12x |
| BF16 | 1,672 | 2,516 | 66% | 1,396 | 2,250 | 62% | **1.20x** | 1.12x |
| FP16 | 1,572 | 2,516 | 62% | 1,322 | 2,250 | 59% | **1.19x** | 1.12x |
| FP64 | 77 | 78.6 | 98% | 36 | 37 | 97% | **2.14x** | 2.12x |
| FP32 (MI355X) / TF32 (B200) | 154 | 157.3 | 98% | 720 | 1,100 | 65% | 0.21x *(not comparable)* | — |
| FP6 | 1,283 | 10,066 | $\color{red}{\textsf{13\\%}}$ | — | — | — | — *(not run on B200)* | — |

On paper = vendor datasheet peak per GPU, dense (no sparsity), TFLOP/s. MI355X FP6 runs at the FP4 rate on paper. AMD measured the MI355X matrix cores directly at 8,389 TFLOPS for FP6, 91% of the FP4 rate (AMD analysis, December 2026).

**Apple-to-apple: no.**
- cuBLASLt is **tuned**: it tries 28 shapes and up to 8 algorithms per shape and keeps the fastest. RVS runs one fixed shape with the library's default choice. This favours B200.
- The two B200 tools disagree on FP8: gpu-fryer gives 4,018 and cuBLASLt 2,524 (56% of datasheet). The FP8 ratio therefore depends on which B200 number is used (0.93x vs 1.48x).
- FP4 formats differ: MI355X uses MXFP4 (32-element blocks), B200 uses NVFP4 (16-element blocks).
- MI355X FP4 on ROCm 7.14 is ≈28% faster than on 7.2.4 when each GPU has its own process (see `vs-amd-cloud/rvs.md`). With one RVS process for all 8 GPUs, 7.14 drops to ≈2,280 per GPU: a profile (2026-10-08) shows the FP4 kernel runs at full speed, but the GPUs sit idle 37–70% of the time because one process cannot launch work fast enough (`vs-amd-cloud/rvs-fp4-recheck.md`).

**Results far from paper** (in the order of the table at the end of the file):

- **Why MI355X FP4 is far below paper (0.56x measured vs 1.12x on paper):** MI355X reaches only 32% of its FP4 peak (B200: 63%). Its FP8 reaches 74% and BF16 66% in the same test. **The likely cause is the ROCm software: the FP4 GEMM kernels in ROCm's hipBLASLt library are less mature than its FP8/BF16 kernels, not the hardware.** Evidence: upgrading ROCm alone (7.2.4 → 7.14) lifts FP4 from 32% to ≈41% (≈4,100) on the same GPUs. **It is not power or clocks:** in the fp4 recheck (2026-10-08) the GPUs ran at 1.6–2.1 GHz and 260–800 W during FP4, well below MI355X's 1,400 W limit (`vs-amd-cloud/rvs-fp4-recheck.md`). **It is not MX block scaling either:** the scaled MFMA instruction uses the same matrix-core datapath as the unscaled one, so scaling costs zero matrix-core cycles, and hipBLASLt has no FP4/FP6 kernels without scaling, because FP4 (E2M1) without a block scale covers only ±6 (AMD analysis, December 2026).
  - The test favours B200: cuBLASLt picks the best of many shapes and algorithms; RVS runs one fixed shape.
- **Why MI355X FP6 is only 13% of paper:** on paper FP6 runs at the FP4 rate, but RVS measures it at 40% of FP4 (1,283 vs 3,195). **The likely cause is the same as for FP4, the ROCm software: hipBLASLt's FP6 GEMM kernels are even less mature than its FP4 ones, not the hardware.** Evidence: fp6 and bf6 give the same number, and ROCm 7.14 does not improve it. AMD's analysis (December 2026) confirms this: hipBLASLt reaches about 1,250 TFLOPS for FP6, about 15% of the 8,389 TFLOPS the matrix cores reach directly; hardware counters show the FP4 and FP6 kernels use the same number of matrix-core cycles, so the extra FP6 time is spent outside the matrix math; MX block scaling costs zero matrix-core cycles (the scaled MFMA instruction uses the same datapath); and the FP6 rate is the same from ROCm 7.2.1 to 10.2.0.
- **Why B200 FP8 is only 56% of paper with cuBLASLt:** **all tensor-core precisions run at the ≈1,000 W power limit, and FP8 uses the most power per clock cycle, so it gets the lowest clock** (1,131 MHz, 58% of the 1,965 MHz maximum; FP4, BF16 and TF32 run at 1,300–1,360 MHz; `../cuBLASLt/summary.md` §3). Per clock, the FP8 kernel is efficient (≈97% of paper), so the low number is the clock, not a bad kernel. gpu-fryer reaches 89% on FP8, which at the same power would need ≈1,750 MHz; its clocks were not logged, so this is unexplained. Check jobs are queued (`../cuBLASLt/job-fp8-check.sh`): clocks and power for gpu-fryer FP8, and cuBLASLt FP8 with zero-filled instead of random data.

> [!NOTE]
> **Author's comment:** In my test, MI355X FP4 GEMM (ROCm 7.14) is only 0.72x of B200, against 1.12x on paper. The likely reason is that ROCm's FP4 libraries are not fully optimized yet, so a newer ROCm release is worth testing. In the other precisions MI355X is faster than B200, as expected; FP64 is 2.14x faster.

## 3. RCCL vs NCCL — one node, 8 GPUs

> **On paper, the B200 node is better than the MI355X node for GPU-to-GPU traffic inside one node: 900 vs 537.6 GB/s per GPU (1.67×), and any two B200 GPUs can use all of it, while two MI355X GPUs share one 76.8 GB/s link.**

busbw (GB/s) at the largest message size, **8 GPUs in one node on both systems** (one rank per GPU, the GPUs talk over XGMI / NVLink only). MI355X = mean of node6100 and node6101 (max 8 GB; alltoall 4 GB). B200 = mean of 10 nodes (max 16 GiB).

| Collective | GPUs (each system) | MI355X (RCCL) | MI355X on paper | MI355X % of paper | B200 (NCCL) | B200 on paper | B200 % of paper | MI355X / B200 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all_reduce | 8 (1 node) | 393.8 | 537.6 | 73% | 839.4 | 900 | 93% | **0.47x** |
| all_gather | 8 (1 node) | 388.0 | 537.6 | 72% | 681.6 | 900 | 76% | **0.57x** |
| reduce_scatter | 8 (1 node) | 386.5 | 537.6 | 72% | 691.6 | 900 | 77% | **0.56x** |
| broadcast | 8 (1 node) | 386.9 | 537.6 | 72% | 682.1 | 900 | 76% | **0.57x** |
| reduce | 8 (1 node) | 328.3 | 537.6 | 61% | 687.5 | 900 | 76% | **0.48x** |
| gather | 8 (1 node) | 425.0 | 537.6 | 79% | 718.0 | 900 | 80% | **0.59x** |
| scatter | 8 (1 node) | 397.1 | 537.6 | 74% | 731.2 | 900 | 81% | **0.54x** |
| alltoall | 8 (1 node) | 342.9 | 537.6 | 64% | 658.1 | 900 | 73% | **0.52x** |
| sendrecv | 8 (1 node) | 60.5 | 76.8 | 79% | 668.6 | 900 | 74% | **0.09x** |

On paper = vendor peak per GPU, one direction, GB/s:
- **MI355X**: 7 Infinity Fabric (XGMI) links × 76.8 GB/s = **537.6 GB/s** per GPU; **sendrecv** uses one GPU pair = one link = **76.8 GB/s**.
- **B200**: NVLink 5 through NVSwitch = **900 GB/s** per GPU, for every collective (a pair can use all of it, so also for sendrecv).
- **Note on all_reduce (expected):** B200 reaches 93% of its link peak, above its ≈76% on the other collectives, because **NVLink SHARP** (the NVSwitch adds the data up inside the switch) can improve all_reduce on B200 nodes; NCCL uses it by default when available (not checked in the B200 logs). MI355X has no switch and no such feature, so its 73% is normal for it, and the ratio (0.47x) falls a little below the 0.60x link ratio on paper.

**Apple-to-apple: close, not exact.**
- Same test design: one process driving 8 GPUs, 20 iterations after 5 warm-up, busbw at the largest size.
- Largest message differs (8 GB vs 16 GiB). Both curves are flat at that point, so the effect is small.
- The ratio reflects the hardware: MI355X connects the GPUs in a full mesh of XGMI links (537.6 GB/s per GPU in total, 76.8 GB/s per pair on paper). B200 connects all GPUs through NVSwitch (900 GB/s per GPU, any pair can use all of it). That is why sendrecv, which uses one pair of GPUs, is 0.09x.
- MI355X with 5–7 GPUs drops to ≈47 GB/s (see `ubuntu/rccl.md`); B200 has no such dip.

> [!NOTE]
> **Author's comment:** Inside one node, NVIDIA NVLink with NVSwitch is faster: AMD Infinity Fabric reaches only 0.47–0.59x of its collective bandwidth.

### 3.1 GPU links on paper: AMD Infinity Fabric (XGMI) vs NVIDIA NVLink 5

Vendor specs ("on paper") for the links between the 8 GPUs inside one node. Measured numbers are in the table above.

| | MI355X node | B200 node (HGX B200) |
|---|---|---|
| Link | AMD **Infinity Fabric (XGMI)** | NVIDIA **NVLink 5** |
| Links per GPU | 7 | 18 |
| Speed per link, per direction | 76.8 GB/s | 50 GB/s |
| Per GPU, per direction | **537.6 GB/s** (7 × 76.8) | **900 GB/s** (18 × 50) |
| Per GPU, both directions | 1,075 GB/s | 1,800 GB/s |
| Topology | **full mesh**: each GPU has one direct link to each of the other 7, no switch | **switched**: every GPU connects to NVSwitch chips |
| One GPU pair can use | one link: **76.8 GB/s** | all of it: **900 GB/s** |
| Reduction inside the fabric | none | NVLink SHARP in the NVSwitch |
| GPUs in one link domain | 8 | 8 |
| Measured, one pair (sendrecv) | 60.5 GB/s = 79% of one link | 668.6 GB/s = 74% of 900 |
| Measured, all_reduce, 8 GPUs | 393.8 GB/s = 73% of 537.6 | 839.4 GB/s = 93% of 900 |

**Same on paper:** 8 GPUs in one link domain, GPU-to-GPU traffic never leaves the node. **Different:** B200 has 1.67× the link bandwidth per GPU, any pair of B200 GPUs can use all of it (MI355X: one link per pair, 1/7 of the total), and only B200 can reduce data inside the fabric. This is why MI355X is 0.47–0.59× on collectives and 0.09× on sendrecv in one node.

## 4. RCCL vs NCCL — two nodes, 16 GPUs (8 per node)

busbw (GB/s) at the largest message size (16 GiB; alltoall 4 GB on MI355X), **16 GPUs on both systems: 2 nodes × 8 GPUs, one rank per GPU**. Both clusters have 8 × 400G rails per node = 400 GB/s (specs in §4.1). B200 = mean of the 4 healthy new node pairs.

| Collective | GPUs (each system) | MI355X (RCCL) | MI355X ceiling | MI355X % of ceiling | B200 (NCCL) | B200 ceiling | B200 % of ceiling | MI355X / B200 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all_reduce | 16 (2 nodes × 8) | 380.9 | 400 | 95% | $\color{red}{\textsf{233.1}}$ | 400 | $\color{red}{\textsf{58\\%}}$ | $\color{red}{\textbf{1.63x}}$ |
| all_gather | 16 (2 nodes × 8) | 376.7 | 400 | 94% | 375.4 | 400 | 94% | 1.00x |
| reduce_scatter | 16 (2 nodes × 8) | 378.5 | 400 | 95% | 382.4 | 400 | 96% | 0.99x |
| broadcast | 16 (2 nodes × 8) | 369.9 | 400 | 92% | 359.1 | 400 | 90% | 1.03x |
| alltoall | 16 (2 nodes × 8) | 89.6 | 400¹ | $\color{red}{\textsf{22\\%}}$ | 48.9 | 400¹ | $\color{red}{\textsf{12\\%}}$ | **1.83x** |
| sendrecv | 16 (2 nodes × 8) | $\color{red}{\textsf{28.6}}$ | **50**² | $\color{red}{\textsf{57\\%}}$ | 48.8 | **50**² | 98% | $\color{red}{\textbf{0.59x}}$ |
| sendrecv, `NCCL_NCHANNELS_PER_NET_PEER=4` (MI355X only) | 16 (2 nodes × 8) | 46.9 | **50**² | 94% | 48.8 | **50**² | 98% | 0.96x |

Ceiling = what the network can carry for that pattern, per node and direction:
- **400 GB/s** (8 rails × 50 GB/s) for the ring/tree collectives, which spread their traffic over all 8 rails.
- ² **50 GB/s for sendrecv**: each GPU sends to one partner, and a GPU pair that crosses the nodes uses one rail (400 Gb/s = 50 GB/s). The slowest pair sets the busbw, so the ceiling is one rail, not 8.
- ¹ alltoall: 400 GB/s is an upper bound; only half of each GPU's partners are on the other node, so the exact ceiling depends on how the library splits the traffic.

**Apple-to-apple: nearly.** Same test, 16 ranks (one per GPU), same message range, same network speed. Differences: RoCEv2 (AMD Pollara) vs InfiniBand (NVIDIA), RCCL vs NCCL. reduce, gather and scatter were not run on MI355X across 2 nodes.
- all_gather, reduce_scatter and broadcast are equal: both fill the network.

**Results far from paper** (in the order of the table at the end of the file):

- **Why B200 all_reduce is only 58% of the network (MI355X / B200 1.63x vs 1.00x on paper):** RCCL reaches 95% while NCCL stays at 58%, though the other NCCL collectives reach 92–96% on the same network. **So the likely cause is NCCL's all_reduce algorithm, not the network** (which algorithm NCCL picked was not logged). **SHARP should improve it:** the InfiniBand switches add the data up, so each GPU sends it once instead of twice (2.2x on a reference cluster). It could not be tested here: the fabric has no SHARP Aggregation Manager (`sharp_am`) running, a switch-side setting the admins can enable (`../b200-nodes/sharp.md`).
- **Why MI355X sendrecv is only 57% of one rail (0.59x vs 1.00x on paper):** B200 reaches its one-rail ceiling (98%). **It is not the driver or system setup:** GPUDirect RDMA is on (RCCL log: `via NET/IB/<n>/GDRDMA` on all 8 rails; on AMD it needs no extra module like B200's `nv_peermem`), and the other collectives use the same GPU-to-NIC path at 92–95% of 400 GB/s, which rules out ACS. **Tested 2026-10-08 (`ubuntu/sendrecv-check.md`): the cause is RCCL's default of too few channels per network peer for point-to-point traffic. With `NCCL_NCHANNELS_PER_NET_PEER=4` (or 8) sendrecv reaches 46.9 GB/s = 94% of one rail, 0.96x of B200.** More queue pairs per connection, a larger chunk size or PXN routing did not help (57–58%), and raw RDMA reaches 98% on the same and on crossed rails, so the network itself is fine.
- **Why alltoall is far below 400 GB/s on both (MI355X 22%, B200 12%):** **both libraries' alltoall uses only about one or two links' worth of bandwidth across the nodes (an algorithm limit of alltoall at this scale, expected on both systems).** Every GPU sends a small piece to each of 15 partners, so the traffic is many small transfers instead of one large stream per rail. MI355X is still 1.83x faster than B200 here.

> [!NOTE]
> **Author's comment:** Between two nodes, AMD Pollara (Ethernet) performs the same as NVIDIA InfiniBand in most collectives, and MI355X is faster in alltoall and all_reduce. B200 all_reduce could improve with SHARP (data reduced inside the InfiniBand switch), which was not used here.

### 4.1 Network on paper: AMD Pollara (Ethernet) vs NVIDIA InfiniBand

Vendor specs ("on paper"), plus what is set on these clusters. Measured numbers are in the table above and in `ubuntu/net.md`.

| | MI355X nodes (node6100/6101) | B200 nodes |
|---|---|---|
| NIC | AMD Pensando **Pollara 400** AI NIC (`ionic` driver) | NVIDIA **ConnectX-7** (MT4129, `mlx5` driver) |
| Network type | **Ethernet**. Pollara is sold as Ultra Ethernet (UEC 1.0) ready; **here it runs RoCEv2** (RDMA over Converged Ethernet), not the UEC transport | **InfiniBand NDR** |
| Speed per NIC | 400 Gb/s = 50 GB/s per direction | 400 Gb/s = 50 GB/s per direction |
| NICs per node | 8, one per GPU (rails 0–3 on CPU socket 0, 4–7 on socket 1) | 8, one per GPU |
| Per node | 3.2 Tb/s = 400 GB/s per direction | 3.2 Tb/s = 400 GB/s per direction |
| Host link | PCIe Gen5 x16 | PCIe Gen5 x16 |
| GPU-direct RDMA | yes | yes (GPUDirect RDMA) |
| Loss handling | Ethernet, lossy by default; UEC-style multipath (packet spraying), selective retransmit and programmable congestion control (P4-programmable NIC) | lossless link layer (credit-based flow control); adaptive routing in the switch |
| In-network reduction | none | SHARP v3 in the Quantum-2 switches (tested in `../b200-nodes/out-nccl-2node-sharp/`) |
| Switch | Ethernet switch (model not recorded) | NVIDIA Quantum-2 NDR |
| MTU | 4096 (RoCE) | 4096 (IB) |
| Measured, one rail | `ib_write_bw` 392 Gb/s = 98% of line rate | nccl sendrecv 48.8 GB/s = 98% of one rail |

**Same on paper:** line rate per NIC and per node, NICs per GPU, PCIe Gen5. **Different:** Ethernet (RoCEv2) vs InfiniBand, and only the B200 network can reduce data inside the switch (SHARP). The UEC features of Pollara are not used in these runs.

## 5. Training — Primus / Megatron-LM vs Megatron-LM

### 5.1 Single node, 1–8 GPUs, BF16, TFLOP/s per GPU

MI355X = Primus v26.5 Megatron llama2-7B, mean of node6100 and node6101. B200 = Megatron-LM GPT-7B, node5500.

**Yes, the Primus runs use Megatron-LM:** Primus is AMD's launcher, and these runs train with its Megatron-LM backend (the copy bundled in the image at `third_party/Megatron-LM`, with AMD's patches and fused kernels).

| GPUs | MI355X (Primus llama2-7B) | MI355X % of BF16 paper (2,516) | B200 (Megatron GPT-7B) | B200 % of BF16 paper (2,250) | MI355X / B200 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1,166 | 46% | 989 | 44% | **1.18x** |
| 2 | 1,131 | 45% | 983 | 44% | **1.15x** |
| 3 | 1,135 | 45% | 970 | 43% | **1.17x** |
| 4 | 1,148 | 46% | 967 | 43% | **1.19x** |
| 5 | 1,095 | 44% | 967 | 43% | **1.13x** |
| 6 | 1,091 | 43% | 969 | 43% | **1.13x** |
| 7 | 1,087 | 43% | 969 | 43% | **1.12x** |
| 8 | 1,153 | 46% | 967 | 43% | **1.19x** |

**% of BF16 paper is measured against the dense BF16 datasheet peak** (no sparsity: MI355X 2,516, B200 2,250 TFLOP/s; the same "on paper" values as in §2), **not against the measured GEMM**. It is the model FLOPs utilisation (MFU): Megatron's TFLOP/s/GPU divided by that peak. Against the measured BF16 GEMM in §2 (MI355X RVS 1,672, B200 cuBLASLt 1,396), training at 1 GPU reaches ≈70% on both (1,166 / 1,672 and 989 / 1,396).

B200 at 8 GPUs on the other nodes: node5501 964, node5502 975. B200 across 2 nodes (16 GPUs): 958–967; not run on MI355X.

**Apple-to-apple: no.** Both are 7B dense models in BF16, data-parallel (TP = PP = 1), no recompute, and both report Megatron's own TFLOP/s/GPU, but:

| | MI355X | B200 |
|---|---|---|
| Model | llama2-7B: 32 layers, hidden 4096, FFN 11008 | GPT-7B: 36 layers, hidden 4096, FFN 14336 |
| Sequence length | 4096 | 2048 |
| Micro / global batch | 4 / 32 × N (8 steps of accumulation) | 4 / 128 × N (32 steps) |
| Software | Primus v26.5 (AMD-tuned Megatron with fused kernels), distributed optimizer | NGC Megatron-LM |
| Iterations | 50 | 100 |

The longer sequence on MI355X gives more work per step, which tends to raise TFLOP/s. So the 1.12–1.19x is a mix of hardware and software tuning.

> [!NOTE]
> **Author's comment:** With BF16, Primus Megatron-LM on MI355X is about 1.12–1.19x faster than Megatron-LM on B200. The two models have the same number of parameters but are not the same model, so this is not an exact apples-to-apples comparison.

### 5.2 GPT-15.6B (megatron-ref), 8 GPUs

| Run | MI355X | MI355X % of BF16 paper | B200 | B200 % of BF16 paper | MI355X / B200 |
|---|---:|---:|---:|---:|---:|
| MI355X GPT-15.6B vs B200 GPT-7B (table 5.1) | 575 | $\color{red}{\textsf{23\\%}}$ | 967 | 43% | 0.59x |

% of BF16 paper = against the dense BF16 datasheet peak (MI355X 2,516, B200 2,250), not the measured GEMM, as in 5.1.

**Apple-to-apple: no.** `../b200-nodes` has no GPT-15.6B run, so the model is different (15.6B, seq 4096 vs 7B, seq 2048). The MI355X run also has fused RoPE turned off, which costs speed (it is ≈27% below the 790.4 measured on Dell Cloud MI355X). Use table 5.1 for training.

**Results far from paper** (in the order of the table at the end of the file):

- **Why MI355X GPT-15.6B is only 23% of BF16 paper (vs 43–46% for the 7B models in 5.1):** **the likely cause is the software settings of this run, not the hardware: fused RoPE is turned off (it crashes on gfx950 in this image), and other settings are not tuned.** The same model runs ≈27% faster on Dell Cloud MI355X (790.4), and Primus llama2-7B on the same GPUs reaches 43–46% (not profiled).

## 6. Inference — Kimi-K3

### 6.1 Matched settings (`max-num-seqs` 64)

MI355X = ATOM (same images as amd-cloud), 1 node, 8 GPUs, TP8. B200 = vLLM, 2 nodes, 16 GPUs, TP8 × PP2 (the 1.56 TB model does not fit in one B200 node). Both: Kimi-K3 MXFP4, ISL/OSL 1024/1024, fp8 KV cache, prefix caching off, no expert parallelism.

| Users | MI355X tok/s | B200 tok/s | total ratio | **per-GPU ratio** | MI355X TPOT ms | B200 TPOT ms | TPOT ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 45.5 | 86.7 | 0.52x | 1.05x | 21.8 | 11.2 | $\color{red}{\textsf{1.94x}}$ |
| 2 | 86.7 | 165.2 | 0.52x | 1.05x | 22.8 | 11.9 | $\color{red}{\textsf{1.92x}}$ |
| 4 | 152.9 | 280.8 | 0.54x | 1.09x | 25.2 | 13.6 | $\color{red}{\textsf{1.85x}}$ |
| 8 | 285.4 | 475.3 | 0.60x | 1.20x | 27.3 | 15.4 | $\color{red}{\textsf{1.77x}}$ |
| 16 | 506.2 | 801.8 | 0.63x | 1.26x | 30.8 | 18.7 | $\color{red}{\textsf{1.65x}}$ |
| 32 | 830.8 | 1,209.3 | 0.69x | 1.37x | 37.5 | 25.3 | $\color{red}{\textsf{1.48x}}$ |
| 64 | 1,281.7 | 1,696.4 | 0.76x | **1.51x** | 49.1 | 35.9 | $\color{red}{\textsf{1.37x}}$ |

**Results far from paper** (in the order of the table at the end of the file):

- **Why one user's answer streams 1.4–1.9x faster on B200 (TPOT ratio 1.37–1.94x, vs 1.00x memory bandwidth on paper):** **not measured; the most likely cause is software: per-step kernel and launch overhead in ATOM/vLLM on ROCm, since both GPUs have the same 8 TB/s memory bandwidth on paper.** The gap shrinks as users increase (1.94x at 1 user, 1.37x at 64), which fits a fixed per-step overhead. B200 is faster per user even though it adds a network hop per token (pipeline parallelism over 2 nodes).

Per-GPU ratio = (MI355X tok/s / 8) / (B200 tok/s / 16). No % of paper column here: tokens per second has no single datasheet ceiling (decode is limited by memory traffic per token, which depends on the model and batch); the B200 report estimates HBM use at ≈21–23% of peak at 64 users (`../b200-kimi/results/kimi-k3-base-b200.md`).

### 6.2 Best result of each system at the same number of users

MI355X: vLLM recipe 1 (speculative decoding) up to 64 users, ATOM with larger `max-num-seqs` above. B200: vLLM baseline up to 64 users, `max-num-seqs` 256 / 512 above (speculative decoding does not start on B200 because it does not work with pipeline parallelism).

| Users | MI355X tok/s (config) | B200 tok/s (config) | total ratio | **per-GPU ratio** | MI355X TPOT ms | B200 TPOT ms |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 71 (recipe) | 86.7 (base) | 0.82x | 1.64x | $\color{red}{\textsf{15.4}}$ | 11.2 |
| 4 | 212 (recipe) | 280.8 (base) | 0.75x | 1.51x | $\color{red}{\textsf{18.8}}$ | 13.6 |
| 8 | 353 (recipe) | 475.3 (base) | 0.74x | 1.49x | $\color{red}{\textsf{22.0}}$ | 15.4 |
| 64 | 1,344 (recipe) | 1,696.4 (base) | 0.79x | 1.58x | $\color{red}{\textsf{45.6}}$ | 35.9 |
| 128 | 1,845 (ATOM, 256) | 1,836.9 (cap 256) | 1.00x | 2.01x | $\color{red}{\textsf{68.9}}$ | 68.9 |
| 256 | 2,602 (ATOM, 256) | 2,308.5 (cap 256) | **1.13x** | 2.25x | $\color{red}{\textsf{98.5}}$ | 110.2 |
| 512 | 3,562 (ATOM, 512) | 2,929.4 (cap 512) | **1.22x** | 2.43x | $\color{red}{\textsf{143.5}}$ | 167.0 |

### 6.3 vLLM recipe 2 (vLLM v0.29.0) vs B200

MI355X = AMD's Kimi-K3 recipe from `amd-kimi-k3-recipe.pdf` (`vllm/vllm-openai-rocm:v0.29.0`, TP8, `max-num-seqs` 128, no speculative decoding), run on node6101 on 2026-10-07. B200 = the same vLLM baseline as in 6.1 (TP8 × PP2, `max-num-seqs` 64). ISL/OSL 1024/1024. Detail: `ubuntu/kimi-amd-recipe.md`.

| Users | MI355X tok/s | B200 tok/s | total ratio | **per-GPU ratio** | MI355X TPOT ms | B200 TPOT ms | TPOT ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 54 | 86.7 | 0.62x | 1.24x | 18.1 | 11.2 | $\color{red}{\textsf{1.62x}}$ |
| 2 | 100 | 165.2 | 0.61x | 1.21x | 19.0 | 11.9 | $\color{red}{\textsf{1.60x}}$ |
| 4 | 183 | 280.8 | 0.65x | 1.30x | 20.7 | 13.6 | $\color{red}{\textsf{1.52x}}$ |
| 8 | 315 | 475.3 | 0.66x | 1.32x | 23.8 | 15.4 | $\color{red}{\textsf{1.55x}}$ |
| 16 | 523 | 801.8 | 0.65x | 1.31x | 28.5 | 18.7 | $\color{red}{\textsf{1.52x}}$ |
| 32 | 852 | 1,209.3 | 0.70x | 1.41x | 35.2 | 25.3 | $\color{red}{\textsf{1.39x}}$ |
| 64 | 1,228 | 1,696.4 | 0.72x | 1.45x | 49.7 | 35.9 | $\color{red}{\textsf{1.38x}}$ |

- **Per GPU, MI355X with vLLM recipe 2 serves 1.21–1.45x more tokens than B200**; in total one MI355X node gives 0.61–0.72x of two B200 nodes.
- **One user's answer streams 1.4–1.6x faster on B200** (TPOT); the reason is the same as in 6.1.
- The comparison of this vLLM recipe 2 with the older MI355X recipes (vLLM recipe 1, ATOM) is in `ubuntu/kimi-recipe-old-vs-new.md`.
- AMD's own workload in the PDF (ISL/OSL 128K/1K) was also run on node6100 with this same recipe (0.56–0.82x of AMD's published numbers at 1–4 users, equal or better from 8 users), but there is no B200 run of it.

**Apple-to-apple: partly.**
- Same: model and weights, input/output lengths, `max-num-seqs` (table 6.1), KV-cache type, prefix caching off, median TPOT.
- Different and unavoidable: **8 GPUs vs 16 GPUs**. B200 needs two nodes and pipeline parallelism, which adds a network hop per token and blocks speculative decoding.
- Different by choice: engine (ATOM / vLLM recipe 1 on MI355X, vLLM on B200), software versions.
- Reading: **one user's answer streams ≈1.4–1.9x faster on B200** (lower TPOT). **Per GPU, MI355X serves 1.05–2.4x more tokens**, and with 256 users or more one MI355X node beats two B200 nodes in total.

---

## Quick summary: results far from what the specs on paper predict

On paper, MI355X / B200 is 1.12x for FP4/FP8/BF16 compute, 2.12x for FP64, 0.60x for GPU-to-GPU links in one node (537.6 vs 900 GB/s), 1.00x for the network between nodes and 1.00x for memory bandwidth.

**Results as expected from the specs on paper**, one per section (measured MI355X / B200 vs on paper; % of each GPU's own peak):

- **1. RVS vs gpu-fryer:** BF16 1.15x vs 1.12x on paper; both GPUs ≈65% of peak.
- **2. RVS vs cuBLASLt:** BF16 1.20x and FP16 1.19x vs 1.12x; FP64 2.14x vs 2.12x (both ≈97–98% of peak).
- **3. RCCL vs NCCL, one node:** Most collectives 0.48–0.59x vs 0.60x link bandwidth on paper; both GPUs 61–81% of their link peak. all_reduce 0.47x is also expected: B200 is helped by NVLink SHARP (in-switch reduction).
- **4. RCCL vs NCCL, two nodes:** all_gather, reduce_scatter, broadcast 0.99–1.03x vs 1.00x network; both 90–96% of 400 GB/s.
- **5. Training:** 7B models 1.12–1.19x vs 1.12x BF16; both use 43–46% of BF16 peak.
- **6. Kimi-K3:** Model fits in one MI355X node but needs two B200 nodes, as 288 vs 180 GB per GPU predicts; per-GPU throughput at 1–4 users 1.05–1.09x vs 1.00x memory bandwidth.

**Results far from the specs on paper:**

| Result | Which GPU is off | Measured | On paper | Likely reason (one sentence) |
|---|---|---|---|---|
| **FP4 GEMM** (§2) | MI355X (low) | MI355X 32% of its peak, B200 63%; ratio **0.56x** | 1.12x | ROCm software: the FP4 kernels in ROCm's hipBLASLt are less mature (ROCm 7.14 alone lifts MI355X to 41%), and cuBLASLt was tuned while RVS was not. |
| **FP6 GEMM** (§2) | MI355X (low) | MI355X 13% of its peak | — (not on B200) | Same ROCm software cause as FP4: the FP6 kernels are even less developed. |
| **FP8 GEMM on B200 with cuBLASLt** (§2) | B200 (low) | B200 56% of peak (gpu-fryer: 89%); ratio **1.48x** | 1.12x | Power limit: all precisions run at the ≈1,000 W cap, and FP8 uses the most power per cycle, so it gets the lowest clock (1,131 MHz); the kernel itself is ≈97% efficient per clock. Why gpu-fryer gets 89% is being checked. |
| **all_reduce across 2 nodes** (§4) | B200 (low) | MI355X 95%, B200 58% of 400 GB/s; ratio **1.63x** | 1.00x | Likely NCCL's all_reduce algorithm, not the network (other NCCL collectives reach 92–96%). SHARP should help but is not enabled on the fabric (no `sharp_am`). |
| **sendrecv across 2 nodes** (§4) | MI355X (low) | MI355X 57%, B200 98% of one 50 GB/s link; ratio **0.59x** | 1.00x RCCL setting (tested): by default RCCL uses too few channels per network peer for point-to-point; `NCCL_NCHANNELS_PER_NET_PEER=4` lifts it to 94% (0.96x of B200). |
| **alltoall across 2 nodes** (§4) | both (low) | MI355X 22%, B200 12% of 400 GB/s | 1.00x | Both libraries' alltoall uses only about one or two links' worth of bandwidth (algorithm limit, expected). |
| **GPT-15.6B training** (§5.2) | MI355X (low) | MI355X 23% of BF16 peak vs 43–46% for the 7B models | — | Fused RoPE is turned off (it crashes on gfx950 in this image), plus other untuned settings; ≈27% below Dell Cloud MI355X on the same model. |
| **Kimi-K3 single-user speed** (§6) | MI355X (slow) | B200 1.4–1.9x faster per user (TPOT) | 1.00x (same 8 TB/s memory bandwidth) | Not measured; most likely software (per-step kernel and launch overhead in ATOM/vLLM on ROCm), since memory bandwidth on paper is the same. |

## Apple-to-apple?

**Short answer.** No table here is an exact apple-to-apple comparison. Each one runs the same kind of test, but the tools, matrix sizes, models or GPU counts differ. The closest matches are 2-node RCCL vs NCCL (same 400 GB/s network, same message sizes) and Kimi-K3 (same model, same serving settings, but B200 needs 16 GPUs where MI355X needs 8).

| Comparison | Apple-to-apple? | Main differences |
|---|---|---|
| 1. RVS vs gpu-fryer | ❌ No | different tools; RVS reports the peak sample of a 30 s run, gpu-fryer the converged mean of a 300 s run; B200 "FP32" runs on tensor cores (TF32), MI355X FP32 is true FP32 |
| 2. RVS vs cuBLASLt | ❌ No | RVS uses one fixed shape (8192×8192×16384); cuBLASLt picks the fastest of 28 shapes and up to 8 algorithms per shape (tuned in B200's favour); B200 TF32 vs MI355X FP32; RVS `gst` uses only hipBLASLt's default kernel choice, not the best of its candidate kernels; the large square shape is the one where hipBLASLt performs best, so RVS MX results (FP4, FP6) overstate MX performance for model and decode GEMMs (AMD analysis, December 2026) |
| 3. RCCL vs NCCL, 1 node | ⚠️ Close | same test (rccl-tests / nccl-tests, 8 GPUs, 20 iterations, busbw at the largest size); max size 8 GB vs 16 GiB; different link design (XGMI mesh vs NVSwitch) |
| 4. RCCL vs NCCL, 2 nodes | ✅ Nearly | same test, 16 ranks, max 16 GiB, same 8 × 400G network; only the NIC type (RoCE vs IB) and library differ |
| 5. Primus vs Megatron (training) | ❌ No | different model (llama2-7B, seq 4096 vs GPT-7B, seq 2048), batch size and framework build |
| 6. Kimi-K3 inference | ⚠️ Partly | same model, ISL/OSL 1024/1024, `max-num-seqs` 64, fp8 KV cache, concurrency 1–64; but 8 GPUs (TP8) vs 16 GPUs (TP8 × PP2), ATOM vs vLLM |
