# AMD MI355X vs NVIDIA B200: interconnect (RCCL vs NCCL)

Every ratio is **MI355X / B200**: above 1 means MI355X is faster (higher bandwidth or lower latency). MI355X = RCCL 2.32.3 on ROCm 10.2.0; 1-node results from node6101 (2026-11-30), 2-node results (node6100 + node6101) pending; B200 = NCCL on the B200 nodes.

**pending: 2-node tests not run yet.** node6100 is held back (since 2026-11-30), so the 2-node RCCL bandwidth and latency runs and the 2-node all_reduce check runs (`rocm-10.2/run_all_node6100.sh`, stages 1 and 2) have not started; `logs/node6100/rocm10.2/` holds only an empty `slurm/` directory. All ROCm 10.2 1-node tests ran on node6101.

- [Quick summary](#quick-summary)
- [1. Intra-node (8 GPUs in one node)](#1-intra-node-8-gpus-in-one-node): 1.1 on paper, 1.2 measured bandwidth, 1.3 measured latency
- [2. Inter-node (2 nodes, 16 GPUs)](#2-inter-node-2-nodes-16-gpus): 2.1 on paper, 2.2 measured bandwidth, 2.3 measured latency
- [Appendix A. Pollara: RoCEv2 vs Ultra Ethernet](#appendix-a-pollara-rocev2-vs-ultra-ethernet)

## Quick summary

Which is faster and by how much. Here N× faster is the faster side's speed over the slower side's; the sections below give the same results as MI355X / B200 ratios.

| | Faster | By how much |
|---|---|---|
| **Intra-node bandwidth** (8 GPUs, large messages), §1.2 | **B200** (NVLink 5 + NVSwitch) | • B200 1.7–2.1× faster on collectives<br>• B200 11× faster for one GPU pair (sendrecv) |
| **Intra-node latency** (8 GPUs, 8 B–1 MB), §1.3 | **MI355X** (Infinity Fabric) | • MI355X 1.2–4.2× faster in all_reduce, all_gather, reduce_scatter; alltoall at 1 KB and 1 MB (1.4–1.8×)<br>• B200 faster only in sendrecv at 1 MB (1.1×); broadcast at 1 KB, 64 KB, 1 MB (1.0–3.1×); alltoall at 64 KB (1.1×) |
| **Inter-node bandwidth** (2 nodes, large messages), §2.2 | pending: 2-node tests not run yet | pending: 2-node tests not run yet |
| **Inter-node latency** (2 nodes, small messages), §2.3 | pending: 2-node tests not run yet (network alone, no GPU: InfiniBand) | • Network alone (no GPU, network-only test, not rerun): InfiniBand 1.8–5× faster<br>• GPU tests (1 and 8 GPUs per node): pending: 2-node tests not run yet |

On paper: links inside one node 537.6 vs 900 GB/s per GPU (0.60x, §1.1); network 400 vs 400 GB/s per node (1.00x, §2.1); neither vendor publishes latency figures.

## 1. Intra-node (8 GPUs in one node)

### 1.1 On paper: AMD Infinity Fabric (XGMI) vs NVIDIA NVLink 5

> **On paper, the B200 node is better than the MI355X node for GPU-to-GPU traffic inside one node: 900 vs 537.6 GB/s per GPU (1.67×), and any two B200 GPUs can use all of it, while two MI355X GPUs share one 76.8 GB/s link.**

Vendor specs ("on paper") for the links between the 8 GPUs inside one node. Measured numbers are in §1.2 (bandwidth) and §1.3 (latency).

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
| Measured, one pair (sendrecv, §1.2) | 60.6 GB/s = 79% of one link | 668.6 GB/s = 74% of 900 |
| Measured, all_reduce, 8 GPUs (§1.2) | 394.8 GB/s = 73% of 537.6 | 839.4 GB/s = 93% of 900 |
| Latency on paper | not published by AMD | not published by NVIDIA |
| Measured latency, sendrecv 8 B, 8 GPUs (§1.3) | 7.1 µs | 9.0 µs |
| Measured latency, all_reduce 1 KB, 8 GPUs (§1.3) | 6.2 µs | 25.2 µs |

**Same on paper:** 8 GPUs in one link domain, GPU-to-GPU traffic never leaves the node. **Different:** B200 has 1.67× the link bandwidth per GPU, any pair of B200 GPUs can use all of it (MI355X: one link per pair, 1/7 of the total), and only B200 can reduce data inside the fabric. This is why MI355X is 0.47–0.59× on collectives and 0.09× on sendrecv in one node. Neither vendor publishes a latency figure for these links; for small messages the measured time is mostly software and synchronization, not the link (§1.3).

### 1.2 Measured bandwidth (large messages)

busbw (GB/s) at the largest message size, **8 GPUs in one node on both systems** (one rank per GPU, the GPUs talk over XGMI / NVLink only). MI355X = RCCL 2.32.3 on ROCm 10.2.0, node6101 only (node6100 has no ROCm 10.2 run), full run `logs/node6101/rocm10.2/rccl/rccl_all_20261130_175253` (started 2026-11-30 12:52 EST; values in `results/rocm-10.2/node6101/rccl.csv`), max 8 GB; alltoall 4 GB. B200 = mean of 10 nodes (max 16 GiB).

| Collective | MI355X (RCCL) | MI355X on paper | MI355X % of paper | B200 (NCCL) | B200 on paper | B200 % of paper | MI355X / B200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| all_reduce | 394.8 | 537.6 | 73% | 839.4 | 900 | 93% | **0.47x** |
| all_gather | 388.0 | 537.6 | 72% | 681.6 | 900 | 76% | **0.57x** |
| reduce_scatter | 389.5 | 537.6 | 72% | 691.6 | 900 | 77% | **0.56x** |
| broadcast | 390.2 | 537.6 | 73% | 682.1 | 900 | 76% | **0.57x** |
| reduce | 329.6 | 537.6 | 61% | 687.5 | 900 | 76% | **0.48x** |
| gather | 424.9 | 537.6 | 79% | 718.0 | 900 | 80% | **0.59x** |
| scatter | 397.6 | 537.6 | 74% | 731.2 | 900 | 81% | **0.54x** |
| alltoall | 347.7 | 537.6 | 65% | 658.1 | 900 | 73% | **0.53x** |
| sendrecv | 60.6 | 76.8 | 79% | 668.6 | 900 | 74% | **0.09x** |

On paper = vendor peak per GPU, one direction, GB/s:
- **MI355X**: 7 Infinity Fabric (XGMI) links × 76.8 GB/s = **537.6 GB/s** per GPU; **sendrecv** uses one GPU pair = one link = **76.8 GB/s**.
- **B200**: NVLink 5 through NVSwitch = **900 GB/s** per GPU, for every collective (a pair can use all of it, so also for sendrecv).
- **Note on all_reduce (expected):** B200 reaches 93% of its link peak, above its ≈76% on the other collectives, because **NVLink SHARP** (the NVSwitch adds the data up inside the switch) can improve all_reduce on B200 nodes; NCCL uses it by default when available (not checked in the B200 logs). MI355X has no switch and no such in-network reduction.

**Apple-to-apple: close, not exact.**
- Same test design: one process driving 8 GPUs, 20 iterations after 5 warm-up, busbw at the largest size.
- Largest message differs (8 GB vs 16 GiB). Both curves are flat at that point, so the effect is small.
- The ratio reflects the hardware: MI355X connects the GPUs in a full mesh of XGMI links (537.6 GB/s per GPU in total, 76.8 GB/s per pair on paper). B200 connects all GPUs through NVSwitch (900 GB/s per GPU, any pair can use all of it). That is why sendrecv, which uses one pair of GPUs, is 0.09x.

> [!NOTE]
> Inside one node, NVIDIA NVLink with NVSwitch is faster: AMD Infinity Fabric reaches only 0.47–0.59x of its collective bandwidth.

<!-- INTRA-LAT-BEGIN (auto: rccl-tests/compare_lat_1node.py) -->
### 1.3 Measured latency (8 GPUs, small messages)

rccl-tests (MI355X, ROCm 10.2) / nccl-tests (B200), 8 B–4 MB, 1000 iterations + 100 warm-up, one rank per GPU, NUMA-bound, each run started only after all GPUs read 0 % use. Time per call in µs, lower is better; speed = B200 time ÷ MI355X time (>1: MI355X faster). Default = median of 3 default runs per node (MI355X: node6101; B200: node5700-c1, node5801-c1).

> **Mixed** with default settings, 8 B–1 MB. sendrecv: **mixed** (0.91–1.26x); all_reduce: **MI355X faster** (1.23–4.15x); all_gather: **MI355X faster** (2.35–2.73x); reduce_scatter: **MI355X faster** (1.44–1.55x); broadcast: **mixed** (0.32–1.07x); alltoall: **mixed** (0.95–1.75x).

| collective | bytes | MI355X (XGMI) | B200 (NVLink) | MI355X / B200 speed | best fixed setting¹, MI355X (µs) | best fixed setting¹, B200 (µs) |
|---|---:|---:|---:|---:|---:|---:|
| sendrecv | 8 B | 7.1 | 9.0 | 1.26x | 7.1 <sup>c</sup> | 8.3 <sup>a</sup> |
| sendrecv | 1 KB | 8.1 | 8.9 | 1.10x | 8.0 <sup>c</sup> | 8.4 <sup>a</sup> |
| sendrecv | 64 KB | 13.9 | 15.3 | 1.09x | 13.9 <sup>b</sup> | 14.1 <sup>a</sup> |
| sendrecv | 1 MB | 29.9 | 27.0 | 0.91x | 29.8 <sup>a</sup> | 25.1 <sup>a</sup> |
| all_reduce | 8 B | 15.1 | 18.5 | 1.23x | 14.1 <sup>a</sup> | 17.0 <sup>d</sup> |
| all_reduce | 1 KB | 6.2 | 25.2 | 4.04x | 6.4 <sup>c</sup> | 23.4 <sup>d</sup> |
| all_reduce | 64 KB | 6.5 | 26.8 | 4.15x | 6.8 <sup>c</sup> | 25.2 <sup>d</sup> |
| all_reduce | 1 MB | 20.4 | 28.1 | 1.38x | 20.4 <sup>c</sup> | 26.1 <sup>d</sup> |
| all_gather | 1 KB | 5.9 | 15.9 | 2.68x | 6.2 <sup>c</sup> | 15.9 <sup>c</sup> |
| all_gather | 64 KB | 6.4 | 17.6 | 2.73x | 6.4 <sup>c</sup> | 17.5 <sup>c</sup> |
| all_gather | 1 MB | 7.8 | 18.3 | 2.35x | 7.8 <sup>c</sup> | 18.2 <sup>c</sup> |
| reduce_scatter | 1 KB | 10.2 | 15.9 | 1.55x | 10.3 <sup>c</sup> | 15.6 <sup>c</sup> |
| reduce_scatter | 64 KB | 11.4 | 17.1 | 1.50x | 11.4 <sup>c</sup> | 16.9 <sup>a</sup> |
| reduce_scatter | 1 MB | 12.5 | 18.0 | 1.44x | 12.4 <sup>c</sup> | 17.8 <sup>c</sup> |
| broadcast | 8 B | 6.5 | 6.9 | 1.07x | 6.5 <sup>a</sup> | 6.3 <sup>a</sup> |
| broadcast | 1 KB | 7.6 | 7.4 | 0.97x | 7.7 <sup>a</sup> | 7.1 <sup>c</sup> |
| broadcast | 64 KB | 15.8 | 12.0 | 0.76x | 15.8 <sup>c</sup> | 11.4 <sup>c</sup> |
| broadcast | 1 MB | 38.9 | 12.3 | 0.32x | 20.2 <sup>a</sup> | 11.8 <sup>c</sup> |
| alltoall | 1 KB | 5.6 | 9.8 | 1.75x | 5.4 <sup>b</sup> | 9.1 <sup>d</sup> |
| alltoall | 64 KB | 11.7 | 11.1 | 0.95x | 11.6 <sup>b</sup> | 10.4 <sup>d</sup> |
| alltoall | 1 MB | 12.8 | 17.7 | 1.38x | 12.8 <sup>a</sup> | 16.4 <sup>d</sup> |

¹ Fastest of the fixed settings: <sup>a</sup> `NCCL_ALGO=Ring NCCL_PROTO=LL`, <sup>b</sup> `NCCL_ALGO=Tree NCCL_PROTO=LL`, <sup>c</sup> `NCCL_PROTO=LL`, <sup>d</sup> `NCCL_NVLS_ENABLE=0`.

**Run-to-run spread of the default runs** (min–max over all runs and nodes, µs):

| collective | bytes | MI355X | B200 |
|---|---:|---:|---:|
| sendrecv | 8 B | 7.0–7.2 | 8.8–9.9 |
| sendrecv | 1 KB | 8.1–8.4 | 8.8–9.8 |
| all_reduce | 8 B | 15.0–15.8 | 17.7–19.7 |
| all_reduce | 1 KB | 6.1–6.6 | 24.3–27.2 |

All nodes, settings and sizes: [`latency-1node-mi355x-rocm10.2-vs-b200.md`](latency-1node-mi355x-rocm10.2-vs-b200.md).

MI355X data is from node6101 only: node6100 has no ROCm 10.2 latency run (held back; its 1-node Slurm jobs 31091843 and 31091844 did not run: the node was DOWN at submit, and the jobs were cancelled on 2026-11-30 at 16:30 EST at user request, `rocm-10.2/plan-new-version.txt`).

Sources: `logs/node6101/rocm10.2/rccl/lat_1node_20261130_163051` (2026-11-30 11:30–11:39 EST), `../b200-nodes/out-nccl-lat-1node/25863885`, `../b200-nodes/out-nccl-lat-1node/25863886`. Updated 2026-11-30.
<!-- INTRA-LAT-END -->

## 2. Inter-node (2 nodes, 16 GPUs)

### 2.1 On paper: AMD Pollara (Ethernet) vs NVIDIA InfiniBand

Vendor specs ("on paper"), plus what is set on these clusters. Measured numbers are in §2.2 (bandwidth), §2.3 (latency) and `results/ubuntu/net.md`. The two "Measured" Pollara rows below are network-only tests (perftest, no GPU; `results/ubuntu/net.md`, `results/node6100/ib_lat.md`). They do not use the host ROCm and were not rerun for ROCm 10.2.

| | MI355X nodes (node6100/6101) | B200 nodes |
|---|---|---|
| NIC | AMD Pensando **Pollara 400** AI NIC (`ionic` driver) | NVIDIA **ConnectX-7** (MT4129, `mlx5` driver) |
| Network type | **Ethernet**. Pollara is sold as Ultra Ethernet (UEC 1.0) ready; **here it runs RoCEv2** (RDMA over Converged Ethernet), not the UEC transport (see [Appendix A](#appendix-a-pollara-rocev2-vs-ultra-ethernet)) | **InfiniBand NDR** |
| Speed per NIC | 400 Gb/s = 50 GB/s per direction | 400 Gb/s = 50 GB/s per direction |
| NICs per node | 8, one per GPU (rails 0–3 on CPU socket 0, 4–7 on socket 1) | 8, one per GPU |
| Per node | 3.2 Tb/s = 400 GB/s per direction | 3.2 Tb/s = 400 GB/s per direction |
| Host link | PCIe Gen5 x16 | PCIe Gen5 x16 |
| GPU-direct RDMA | yes | yes |
| Loss handling | Ethernet, lossy by default; UEC-style multipath (packet spraying), selective retransmit and programmable congestion control (P4-programmable NIC) | lossless link layer (credit-based flow control); adaptive routing in the switch |
| In-network reduction | none | SHARP v3 in the Quantum-2 switches (tested in `../b200-nodes/out-nccl-2node-sharp/`) |
| Switch | Ethernet switch (model not recorded) | NVIDIA Quantum-2 NDR |
| MTU (maximum transmission unit: largest packet size on the link, bytes) | 4096 (RoCE) | 4096 (IB) |
| Measured, one rail | `ib_write_bw` 392 Gb/s = 98% of line rate | nccl sendrecv 48.8 GB/s = 98% of one rail |
| Latency on paper (NIC, switch) | not published by AMD | not published by NVIDIA ("ultra-low latency") |
| Measured latency, one rail, no GPU (`ib_write_lat` 8 B, one way, §2.3) | 5.21 µs | 1.33 µs |

**Same on paper:** line rate per NIC and per node, NICs per GPU, PCIe Gen5. **Different:** Ethernet (RoCEv2) vs InfiniBand, and only the B200 network can reduce data inside the switch (SHARP). The UEC features of Pollara are not used in these runs. Neither vendor publishes a latency figure; measured, one rail with no GPU, Pollara is about 4× slower than InfiniBand (5.2 vs 1.3 µs one way).

### 2.2 Measured bandwidth (large messages)

**pending: 2-node tests not run yet.** The 2-node bandwidth runs (`rocm-10.2/run_all_node6100.sh` stage 1 `rccl2`, then the bandwidth extras in stage 2 `rocm-10.2/run_2node_fix_rocm10.2.sh`) have not started. The B200 column is the same B200 baseline as before.

**Compared: MI355X (RCCL 2.32.3, ROCm 10.2.0, node6100 + node6101) vs B200 (NCCL, mean of the 4 healthy node pairs), 2 nodes × 8 GPUs, one rank per GPU.** busbw (GB/s) at the largest message size (16 GiB; MI355X alltoall 4 GB). Both have 8 × 400G rails per node = 400 GB/s (§2.1). RCCL is AMD's version of NCCL and reads the same `NCCL_*` setting names, so the `NCCL_*` variables below are RCCL settings on MI355X. MI355X rows will use RCCL's defaults unless a setting is named; the named setting will be the fastest one tested for that collective.

| Collective | MI355X (RCCL) | MI355X ceiling | MI355X % of ceiling | B200 (NCCL) | B200 ceiling | B200 % of ceiling | MI355X / B200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| all_reduce | pending | 400 | pending | 233.1 | 400 | 58% | pending |
| all_gather | pending | 400 | pending | 375.4 | 400 | 94% | pending |
| reduce_scatter | pending | 400 | pending | 382.4 | 400 | 96% | pending |
| broadcast | pending | 400 | pending | 359.1 | 400 | 90% | pending |
| alltoall | pending | 93.75 | pending | 48.9 | 93.75 | 52% | pending |
| sendrecv | pending | 50 | pending | 48.8 | 50 | 98% | pending |

Ceiling = what the network can carry for that pattern, per node and direction. **400 GB/s** for the ring/tree collectives: up to 8 rings, one per rail, together use the whole network of the node. sendrecv and alltoall use no ring, so their ceiling is what one GPU can send over its own rail:
- **alltoall, 93.75 GB/s:** each GPU sends half of its data straight to the other node over its own rail (50 GB/s), so the call runs at up to 100 GB/s; in busbw units that is 100 × 15/16. It is an upper bound: protocol overhead makes the real ceiling about 5% lower.
- **sendrecv, 50 GB/s:** each GPU pair that crosses the nodes uses one rail, and the slowest pair sets the busbw.
- **MI355X settings to be tested** (`run_2node_fix_rocm10.2.sh`, part D): alltoall and sendrecv with defaults and with `NCCL_NET=IB`; sendrecv with `NCCL_NCHANNELS_PER_NET_PEER=4`, with and without `NCCL_NET=IB`. Results: pending: 2-node tests not run yet.

**all_reduce, small and medium messages, data check: pending: 2-node tests not run yet.** `run_2node_fix_rocm10.2.sh` (part A) runs all_reduce on 2 nodes × 8 GPUs, 8 B to 4 MB, data check on, 100 iterations, for 10 RCCL settings; `pick_fix_rocm10.2.py` then picks the setting used for all_reduce latency in §2.3. Table layout and status: [`node6100/fix_check.md`](node6100/fix_check.md).

| RCCL setting | sizes with wrong results | 8 | 1K | 32K | 64K | 256K | 1M | 4M |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| default | pending | | | | | | | |
| `NCCL_NET=IB` | pending | | | | | | | |
| `NCCL_ALGO=Ring` | pending | | | | | | | |
| `NCCL_ALGO=Tree` | pending | | | | | | | |
| `NCCL_PROTO=Simple` | pending | | | | | | | |
| `NCCL_PROTO=LL` | pending | | | | | | | |
| `NCCL_PROTO=LL128` | pending | | | | | | | |
| `RCCL_MSCCLPP_ENABLE=0` | pending | | | | | | | |
| `RCCL_MSCCL_ENABLE=0` | pending | | | | | | | |
| `NCCL_ALGO=Ring NCCL_PROTO=LL` | pending | | | | | | | |

**Apple-to-apple: nearly.** Same test, 16 ranks, same message range, same network speed. Differences: RoCEv2 (AMD Pollara) vs InfiniBand (NVIDIA), RCCL vs NCCL. reduce, gather and scatter are not part of the MI355X 2-node runs.

**Results far from paper** (B200 side only; MI355X pending: 2-node tests not run yet):

- **B200 all_reduce reaches only 58% of the 400 GB/s ceiling:** other NCCL collectives reach 90–96% on the same network, so **the likely cause is NCCL's all_reduce algorithm, not the network** (deduction; the algorithm NCCL picked was not logged). **SHARP should help:** the switches add the data up, so each GPU sends it once instead of twice. It could not be tested: the fabric has no SHARP Aggregation Manager (`sharp_am`).
- **B200 alltoall reaches only 52% of the 93.75 GB/s ceiling:** NCCL's alltoall sends a separate piece directly to each of the 15 other GPUs and reaches only half of the ceiling. **Likely too few channels per network peer** (deduction). Not tested on B200; `NCCL_NCHANNELS_PER_NET_PEER=4` would be the first setting to try.

<!-- LATENCY-BEGIN (auto: rccl-tests/compare_lat.py) -->
### 2.3 Measured latency (small messages)

MI355X ROCm 10.2.0 (RCCL 2.32.3, AMD Pollara RoCEv2) vs B200 (NCCL, NVIDIA InfiniBand). Time per call in µs, lower is better; speed = B200 time ÷ MI355X time (>1: MI355X faster). MI355X will be the fastest of RCCL's default, `NCCL_NET=IB` and the all_reduce setting chosen from the check runs (§2.2) that gives correct results (all settings in [`node6100/rccl_lat.md`](node6100/rccl_lat.md)).

#### Raw network, no GPU: Pollara vs InfiniBand

Network-only test (perftest `ib_write_lat` / `ib_send_lat`, host RDMA, no GPU, no ROCm library). It does not depend on the host ROCm and was not rerun for ROCm 10.2. Pollara data: `results/node6100/ib_lat.md` (node6100 → node6101, 2026-10-13, logs `logs/node6100/net/ib_lat_20261013_014209`).

> **InfiniBand is faster.** Pollara is 0.20–0.56x the speed of InfiniBand (perftest one-way latency, median of the 8 rails).

| test | bytes | AMD Pollara (RoCEv2) | NVIDIA InfiniBand (ConnectX-7) | Pollara / InfiniBand speed |
|---|---:|---:|---:|---:|
| ib_write_lat | 8 | 5.21 | 1.33 | 0.26x |
| ib_write_lat | 4K | 6.34 | 2.33 | 0.37x |
| ib_write_lat | 64K | 7.97 | 4.48 | 0.56x |
| ib_send_lat | 8 | 6.72 | 1.36 | 0.20x |
| ib_send_lat | 4K | 7.91 | 2.33 | 0.30x |
| ib_send_lat | 64K | 9.28 | 4.46 | 0.48x |

#### Main result: 2 nodes × 1 GPU and 2 nodes × 8 GPUs, same tests

**pending: 2-node tests not run yet.** The 2-node latency runs (`rocm-10.2/run_rccl_lat_2node_rocm10.2.sh`, from stage 1 `lat2` of `rocm-10.2/run_all_node6100.sh` and again from `run_2node_fix_rocm10.2.sh` part C) have not started. The B200 columns are the same B200 baseline as before.

**2 nodes × 1 GPU** (one GPU per node, so only the network is between them):

| collective | bytes | MI355X (Pollara) | B200 (InfiniBand) | MI355X / B200 speed |
|---|---:|---:|---:|---:|
| sendrecv | 8 | pending | 21.2 | pending |
| sendrecv | 1K | pending | 21.0 | pending |
| sendrecv | 64K | pending | 28.8 | pending |
| sendrecv | 1M | pending | 52.2 | pending |
| all_reduce | 8 | pending | 14.5 | pending |
| all_reduce | 1K | pending | 14.6 | pending |
| all_reduce | 64K | pending | 24.0 | pending |
| all_reduce | 1M | pending | 57.6 | pending |

**2 nodes × 8 GPUs, network part only** (network part = 2-node time − 1-node time, same test and size; this removes the step among the 8 GPUs inside each node):

| collective | bytes | network part, Pollara | network part, InfiniBand | Pollara / InfiniBand speed | whole call, MI355X / B200 speed |
|---|---:|---:|---:|---:|---:|
| sendrecv | 8 | pending | 6.6 | pending | pending |
| sendrecv | 1K | pending | 6.5 | pending | pending |
| sendrecv | 64K | pending | 5.2 | pending | pending |
| sendrecv | 1M | pending | 5.6 | pending | pending |
| all_reduce | 8 | pending | 12.9 | pending | pending |
| all_reduce | 1K | pending | 8.6 | pending | pending |
| all_reduce | 64K | pending | 12.3 | pending | pending |
| all_reduce | 1M | pending | 54.1 | pending | pending |

**Only in 2 nodes × 8 GPUs** (other collectives; speed only, >1: MI355X faster):

| collective | 256 B | 64 KB | 1 MB |
|---|---:|---:|---:|
| all_gather | pending | pending | pending |
| reduce_scatter | pending | pending | pending |
| broadcast | pending | pending | pending |
| alltoall | pending | pending | pending |

Sources: MI355X pending; B200 `../b200-nodes/out-nccl-lat/25690497`.
<!-- LATENCY-END -->

## Appendix A. Pollara: RoCEv2 vs Ultra Ethernet

**RoCEv2 and Ultra Ethernet are different protocols.** RoCEv2 is the InfiniBand transport carried in UDP/IP packets over Ethernet (an IBTA standard from 2014). Ultra Ethernet Transport (UET, UEC 1.0) is a new transport written from scratch for AI and HPC; it also runs over UDP/IP Ethernet, but it does not reuse the InfiniBand transport. A RoCEv2 NIC and a UET NIC cannot talk to each other with RDMA.

| | RoCEv2 | Ultra Ethernet Transport (UEC 1.0) |
|---|---|---|
| Origin | InfiniBand transport over Ethernet (IBTA) | new design (Ultra Ethernet Consortium, 2025) |
| Software interface | RDMA verbs (queue pairs) | libfabric |
| Connections | one queue pair per peer, state kept for each | short-lived, set up on demand, so it scales to very many peers |
| Packet order | must arrive in order | may arrive out of order (ordered delivery is optional) |
| Paths | one path per connection | packets sprayed over many paths |
| Loss recovery | go-back-N | selective retransmission |
| Congestion control | DCQCN, needs ECN and PFC (lossless) tuned in the switches | new sender- and receiver-based schemes, works on a lossy network |
| Security | none in the protocol | optional encryption built in |

**What "UEC ready" means: Pollara 400 sits in between.** It speaks standard RoCEv2, so it works with other NICs and switches, and its P4-programmable packet pipeline adds some UET-style features in firmware (listed below). It does not run the full UET protocol.

**What runs on node6100/6101.** Standard RoCEv2. Checked on node6100: all 8 NICs (`ionic_0`–`ionic_7`, firmware 1.117.5-a-196) use RoCE v2 GIDs (`NCCL_IB_GID_INDEX=1`), and RCCL opens them through the normal verbs path (`NET/IB/<n>/GDRDMA`, or `NET/IB-CAST` with RCCL's default on ROCm 7.14; the ROCm 10.2 transport is pending: 2-node tests not run yet). Nothing in our runs turns on the UEC-style features, so every result in this file is plain RoCEv2.

**Pollara features beyond plain RoCEv2, and how to turn them on.** The NIC hardware has them (AMD's description, not tested here):

| Feature | What it changes vs plain RoCEv2 |
|---|---|
| Packet spray | one connection's packets use many paths instead of one |
| Out-of-order placement | every packet carries its memory address, so packets can be written to GPU memory in any order |
| Selective retransmission | only lost packets are resent, not everything after them |
| Path-aware congestion avoidance | traffic is steered away from busy paths |

AMD's own figure: about 25% more all_reduce bandwidth than plain RoCEv2 (vendor test).

**Would they help on these two nodes? Probably only a little.** With 2 nodes, 8 rails and no other traffic there is little to spray around and almost no packet loss, and plain RoCEv2 already reaches 98% of the line rate per rail in the network-only test (`ib_write_bw`, §2.1); the RCCL 2-node results on ROCm 10.2 are pending (§2.2). The latency gap (5.2 vs 1.3 µs one way, §2.3) is not expected to change much either. The features mainly help large fabrics with several switch tiers, many jobs and congestion, so they matter more if more Pollara nodes are added.

Turning them on needs root and switch access, so **we do it with our admin accounts, using software and settings from AMD** (`nicctl` needs root):

| Needed | Who | Now on node6100/6101 |
|---|---|---|
| Firmware and driver with the features | AMD provides, we install | firmware 1.117.5-a-196, `ionic` driver 26.08.17.001 |
| NIC settings (transport mode, congestion control) | we, with `nicctl` (root) | defaults |
| Switch settings (ECN, QoS marking, per-packet load balancing) | we, with the network team | not checked |
| RCCL network plugin for Pensando NICs (AMD's ANP plugin) | AMD provides, we install | not installed; RCCL uses its built-in `NET/IB` |

**Our next steps:**
1. Ask AMD which firmware, driver, `nicctl` and switch settings enable these features on Pollara 400, and whether the ANP RCCL plugin is needed (the plugin name and `nicctl` options above are from memory; AMD should confirm them).
2. Install and configure them on node6100 and node6101 during a maintenance window.
3. Rerun §2.2 and §2.3 to measure the difference.

**Next step by AMD: Vulcano 800G AI NIC** (successor, PCIe Gen6, 800 Gb/s), announced for 2026 with the MI400 "Helios" rack. AMD says it is UEC 1.0 compliant (the full UEC transport, not only "ready") and will support AMD's Multipath Reliable Connection (MRC) transport. Shipping status not confirmed as of 2026-10.

Sources: [AMD Pollara 400 product brief](https://www.amd.com/content/dam/amd/en/documents/pensando-technical-docs/product-briefs/pensando-pollara-400-product-brief.pdf), [AMD blog: Transforming AI networks with Pollara 400](https://www.amd.com/en/blogs/2024/transforming-ai-networks-with-amd-pensando-pollar.html), [AMD blog: Vulcano 800 AI NIC](https://www.amd.com/en/blogs/2026/amd-pensando-vulcano-800-ai-nic-scale-out-and-across.html), [ServeTheHome: Vulcano 800G NIC and UEC plans](https://www.servethehome.com/amd-vulcano-800g-nic-coming-as-amd-outlines-its-ualink-and-uec-scale-plans/).

