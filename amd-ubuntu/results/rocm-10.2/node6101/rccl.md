# RCCL Collective Communications — MI355X x8, XGMI

System: 8 x AMD Instinct MI355X (gfx950), ROCm 10.2.0 (RCCL 2.32.3), XGMI all-to-all (K8 mesh, every pair 1 hop). Built natively for gfx950 with no `HSA_OVERRIDE_GFX_VERSION`, unlike the Dell Cloud gfx942-alias run.

Node: **node6101**. Short run, N=8 only, all 10 collectives, default settings (`rocm-10.2/run_1node_extra_rocm10.2.sh`). The full run (N=2–8 and the config sweep), also on node6101, is in [`../node6100/rccl.md`](../node6100/rccl.md).

Source runs: rccl_all_20261130_162705 (2026-11-30 11:27–11:30 EST). All 10 collectives ended with rc=0, and every log reports `Out of bounds values : 0 OK` (no wrong results).

`busbw` is steady-state bytes crossing the wire per unit time, normalized for each algorithm's theoretical data movement -- the comparable metric across N and across collectives. All figures below are busbw at the top message size.

> **Headline: this run measures N=8 only, so it cannot show the non-power-of-2 cliff.** The full run on the same node ([`../node6100/rccl.md`](../node6100/rccl.md)) shows the cliff on ROCm 10.2: 77-81% lower busbw at N=5/6/7 for the ring-based collectives. At N=8 the two runs agree within 1.2% for every collective (this run vs the full run's collective sweep: all_reduce 396.0 vs 394.8, gather 428.7 vs 424.9, reduce 325.7 vs 329.6 GB/s). Root-cause analysis of the cliff lives in the Dell Cloud writeups — [`summary-power2.md`](../../../../amd-benchmarks/dell-cloud/rccl-tests/summary-power2.md) (the investigation), [`summary-rccl.md`](../../../../amd-benchmarks/dell-cloud/rccl-tests/summary-rccl.md) (measured vs fabric spec), and [`notes-amd.md`](../../../../amd-benchmarks/dell-cloud/rccl-tests/notes-amd.md) (why it shipped).

## 1. Measured results

### 1.1 Full collective sweep

| collective | N=8 | cliff |
|---|---:|---:|
| all_gather | 388.4 | - |
| all_reduce | 396.0 | - |
| alltoall | 347.7 | - |
| alltoallv | 219.5 | - |
| broadcast | 390.9 | - |
| gather | 428.7 | - |
| reduce | 325.7 | - |
| reduce_scatter | 390.0 | - |
| scatter | 396.5 | - |
| sendrecv | 60.4 | - |

![RCCL busbw vs GPU count — the non-power-of-2 cliff](rccl_busbw.png)

The figure is from the full N=2–8 run on this node (rccl_all_20261130_175253, [`../node6100/rccl.md`](../node6100/rccl.md)), not from this N=8 run. Blue = ring-based collectives (need a complete ring across the mesh); orange = pairwise-sendrecv collectives (route directly to/from a root, no ring required). The shaded band is N=5,6,7. In that run the ring-based collectives drop 3.6-4.4x from N=4 to N=5 and recover at N=8; `sendrecv` stays at 58.8-60.8 GB/s for every N. Regenerate with `rccl-tests/plot_rccl_busbw.py results/rocm-10.2/node6101/rccl.csv results/rocm-10.2/node6101/rccl_busbw.png`.

### 1.1a Dell Cloud vs amd-ubuntu — full sweep (busbw GB/s at top message size)

Same silicon, same fabric (8 x MI355X, XGMI 4th gen K8 mesh) on both hosts; the only difference is software (ROCm 7.2.3 + gfx942 alias on Dell Cloud vs ROCm 10.2.0 native gfx950 here). Each cell is `Dell / AMD (AMD÷Dell)`.

| Collective | N=2 | N=3 | N=4 | N=5 | N=6 | N=7 | N=8 |
|---|---|---|---|---|---|---|---|
| all_gather | - | - | - | - | - | - | 365.8/388.4 (1.06x) |
| all_reduce | - | - | - | - | - | - | 381.3/396.0 (1.04x) |
| alltoall‡ | - | - | - | - | - | - | 360.9/347.7 (0.96x) |
| broadcast | - | - | - | - | - | - | 377.3/390.9 (1.04x) |
| gather | - | - | - | - | - | - | 444.1/428.7 (0.97x) |
| reduce | - | - | - | - | - | - | 358.5/325.7 (0.91x) |
| reduce_scatter | - | - | - | - | - | - | 407.7/390.0 (0.96x) |
| scatter | - | - | - | - | - | - | 426.4/396.5 (0.93x) |
| sendrecv | - | - | - | - | - | - | 53.2/60.4 (1.14x) |

‡ measured here at a smaller top message size than Dell Cloud's 8 GiB (both sides cap `alltoall`/`alltoallv` early to survive the N=5 OOM that killed Dell Cloud's alltoallv run — see run-rccl-all.sh `ALLTOALL_MAX`). busbw plateaus well before 8 GiB for every collective measured (Dell Cloud's own finding, summary-rccl.md §1.1), so the smaller cap should still land in the flat region, but it is not a strictly identical measurement and is flagged rather than presented as one.

Ratio ranges from **0.91x** (`reduce` N=8) to **1.14x** (`sendrecv` N=8). Bold cells are >1.5x or <0.85x — outside what run-to-run noise on identical hardware would explain; none here.

### 1.2 Infinity Fabric paper spec vs measured ceilings

Each GPU has 7 xGMI links wired point-to-point to the other 7 GPUs. On-node bandwidth telemetry reports N/A on this driver build, so these are AMD's published MI350-series peaks:

| Quantity | Spec |
|---|---:|
| Per xGMI link, bidirectional | **153.6 GB/s** |
| Per xGMI link, per direction | 76.8 GB/s |
| Per-GPU aggregate (x7 links), bidirectional | **1075.2 GB/s** |
| Per-GPU aggregate (x7 links), per direction | 537.6 GB/s |

The comparable ceiling depends on how many links the *specific* collective engages: sendrecv lights one link per pair, while a ring at N drives min(N, 7) links concurrently. Comparing every row to the full 7-link aggregate would understate small-N results.

| Collective | N | Measured (GB/s) | Ceiling (GB/s) | Basis | Achieved |
|---|---:|---:|---:|---|---:|
| all_gather | 8 | 388.39 | 537.6 | 7-link ring x 1 direction | 72% |
| all_reduce | 8 | 396.03 | 537.6 | 7-link ring x 1 direction | 74% |
| alltoall | 8 | 347.68 | 537.6 | 7 concurrent pairwise links | 65% |
| alltoallv | 8 | 219.53 | 537.6 | 7 concurrent pairwise links | 41% |
| broadcast | 8 | 390.91 | 537.6 | 7-link ring x 1 direction | 73% |
| gather | 8 | 428.72 | 537.6 | 7 concurrent pairwise links | 80% |
| reduce | 8 | 325.69 | 537.6 | 7-link ring x 1 direction | 61% |
| reduce_scatter | 8 | 390.00 | 537.6 | 7-link ring x 1 direction | 73% |
| scatter | 8 | 396.48 | 537.6 | 7 concurrent pairwise links | 74% |
| sendrecv | 8 | 60.44 | 76.8 | 1 link x 1 direction | 79% |

Rows below 25% of their ceiling are bolded: at that level the arity is not constructing a usable communication pattern, rather than merely running inefficiently. None are below 25% at N=8.

### 1.3 Interconnect comparison — Dell Cloud vs amd-ubuntu vs NVIDIA reference

Dell Cloud and amd-ubuntu are the **same fabric on the same silicon** (8 x MI355X, XGMI 4th gen, K8 direct mesh); only the software stack differs. The NVIDIA rows are **published spec only** in this table (the measured B200 NCCL numbers are in [`../mi355x-rocm10.2-vs-b200-interconnect.md`](../mi355x-rocm10.2-vs-b200-interconnect.md)).

| Machine | Fabric | Topology | Per-link (bidir) | Per-GPU aggregate (bidir) | Per-GPU (per direction) | Measured AllReduce N=8 | % of ceiling |
|---|---|---|---|---:|---:|---:|---:|
| Dell Cloud — 8x MI355X | Infinity Fabric (XGMI) 4th gen | direct mesh (K8, 1 hop) | 153.6 GB/s x7 | 1075.2 GB/s | 537.6 GB/s | 381.27 GB/s | 71% |
| **amd-ubuntu (this host)** — 8x MI355X | Infinity Fabric (XGMI) 4th gen | direct mesh (K8, 1 hop) | 153.6 GB/s x7 | 1075.2 GB/s | 537.6 GB/s | **396.03 GB/s** | 74% |
| NVIDIA H100 SXM (ref) — 8x GPU | NVLink 4 + NVSwitch | switched all-to-all | 25 GB/s x 18 links | 900.0 GB/s | 450.0 GB/s | _not measured (spec only)_ | — |
| NVIDIA B200 SXM (ref) — 8x GPU | NVLink 5 + NVSwitch | switched all-to-all | 50 GB/s x 18 links | 1800.0 GB/s | 900.0 GB/s | _spec only here_ | — |

Reading:

- **B200's NVLink 5 has ~1.67x the per-GPU fabric bandwidth of MI355X's XGMI** (1800 vs 1075 GB/s bidirectional). H100's NVLink 4 is slightly *below* MI355X (900 GB/s) — the dell-cloud readme's "comparable to NVLink 4" characterisation is right for H100 and wrong for B200.
- **The architectural difference matters more than the headline number.** NVIDIA routes through an NVSwitch, so any subset of GPUs gets full switched all-to-all bandwidth. AMD's mesh is direct point-to-point, which is why ring construction — and therefore the collective arity N — determines how much of the fabric is reachable.
- That is the root of the non-power-of-2 cliff: in the full ROCm 10.2 run on this node all_reduce reaches 46.5-46.9 GB/s at N=5/6/7 against 393.3 GB/s at N=8 ([`../node6100/rccl.md`](../node6100/rccl.md)); Dell Cloud measured ~38 GB/s at N=5/6/7. A switched fabric has no equivalent failure mode, which is why NVIDIA stopped seeing these cliffs after DGX-1/P100 and why AMD's structural fix is UALink in MI400 rather than more MSCCL plans.

### 1.4 Same-silicon comparison vs Dell Cloud

Both hosts are 8 x MI355X. Dell Cloud ran ROCm 7.2.3 with the gfx942 alias; this host runs ROCm 10.2.0 with native gfx950 code objects.

| Collective | N | Dell Cloud | amd-ubuntu | AMD/Dell |
|---|---:|---:|---:|---:|
| all_reduce | 4 | 166.48 | - | - |
| all_reduce | 8 | 381.27 | 396.03 | **1.04x** |
| gather | 8 | 444.15 | 428.72 | **0.97x** |
| reduce_scatter | 8 | 407.69 | 390.00 | **0.96x** |
| scatter | 8 | 426.40 | 396.48 | **0.93x** |
| sendrecv | 2 | 59.21 | - | - |

"-" = not measured in this N=8 run; the N=2 and N=4 values are in [`../node6100/rccl.md`](../node6100/rccl.md) §1.4.

## 3. How to read the cliff column

`X% down` means the worst non-power-of-2 N is that much below the mean of the power-of-2 Ns. This run has only N=8, so the column shows "-".

- If the `default` config cliffs but `tree`/`ring`/`no_mscll` do not, the recovering knob is a one-env-var workaround and should be adopted.
- If nothing recovers it, the gap is missing RCCL tuning for those arities on gfx950 — RCCL has failed to construct a valid ring, and the fix is upstream. On ROCm 10.2 no config recovers it ([`../node6100/rccl.md`](../node6100/rccl.md) §2).
- Either way the attribution to the *algorithm layer* rests on RVS `pbqt` (peer-to-peer XGMI) and `pebb` (PCIe) runs coming back clean. Without that, a cliff could equally be a bad link. These RVS tests were not run on ROCm 10.2: the RVS runs on node6101 used only the GEMM module (`gst`).

This matters for training: a Ring AllReduce at N=8 is the realistic upper bound for data-parallel gradient sync on this box — no Megatron dist-opt tuning can exceed it.

## 4. Reference

### 4.1 RCCL algorithm selection

| Collective | Ring | Tree | PAT | MSCCL | Pairwise sendrecv |
|---|---|---|---|---|---|
| AllReduce | Default large | Default small (degraded on mesh) | — | If plan exists | — |
| AllGather | Default | Falls back to Ring | Available | If plan exists | — |
| ReduceScatter | Default | Falls back to Ring | Available | If plan exists | — |
| Broadcast | Default large | Default small | — | — | — |
| Reduce | Default large | Default small | — | — | — |
| Gather / Scatter | — | — | — | — | Default |
| AllToAll | — | — | — | If plan exists | Default |
| SendRecv | — | — | — | — | Direct |

- **NVLS** (in-network reduction) is not applicable on AMD until UALink ships. **PAT** is a switched-fabric path, not active on an xGMI mesh.
- Forcing `NCCL_ALGO=Tree` on AllGather / ReduceScatter is silently equivalent to Ring.
- MSCCL plans ship in `share/rccl/msccl-algorithms/` of a ROCm install; the ROCm 10.2 install here has no such directory, so everything falls through to Ring or pairwise sendrecv.
- RCCL 2.32.3 also has paths that this table does not list: DDA-IPC for all_reduce, all_gather and alltoall, and Direct for all_gather and alltoall. They show in the 1-node latency debug runs ([`../rccl-lat-1node-rocm10.2-why.md`](../rccl-lat-1node-rocm10.2-why.md) §2). This bandwidth run uses `NCCL_DEBUG=WARN`, so it does not log which path runs.

### 4.2 Configuration knobs

| Variable | Value used here | Effect |
|---|---|---|
| `NCCL_ALGO` | `Ring,Tree` | Algorithm pool. `Tree` only affects AllReduce / Broadcast / Reduce. |
| `NCCL_PROTO` | `Simple,LL,LL128` | Wire protocol; `Simple` is effectively the default at large message size. |
| `RCCL_MSCCL_ENABLE` | `1` | Toggle MSCCL plan dispatch. |
| `NCCL_P2P_DISABLE` | `0` | `1` forces host-SHM staging; debug only. |
| `NCCL_SHM_DISABLE` | `0` | Leave on. |
| `NCCL_IB_DISABLE` | `1` | Single-node run, no IB. |
| `NCCL_SOCKET_IFNAME` | `lo` | Bootstrap over loopback. |
| `NCCL_DEBUG` | `WARN` | `INFO` prints algorithm + channel count per call. |
| `HSA_OVERRIDE_GFX_VERSION` | **unset** | Deliberately native gfx950; the gfx942 alias would undercount. |

### 4.3 Process model caveat

rccl-tests runs **one process driving N GPUs** (`-g N`, `MPI=0`), while real training and Primus' `benchmark rccl` run **N processes with 1 GPU each**. These take different code paths inside RCCL. If Primus' collective numbers disagree with these, the process model is the first suspect.

## 5. Source data

| What | Where |
|---|---|
| Raw rccl-tests stdout | `logs/node6101/rocm10.2/rccl/rccl_all_20261130_162705/<coll>_n8.log` |
| Config sweep logs | not part of this run; see `logs/node6101/rocm10.2/rccl/rccl_tests_20261130_181248/` ([`../node6100/rccl.md`](../node6100/rccl.md)) |
| Per-run summary | `logs/node6101/rocm10.2/rccl/rccl_all_20261130_162705/rccl_summary.txt` |
| This table as CSV | not kept in `results/` (`results/rocm-10.2/node6101/rccl.csv` holds the full run); values are in the run summary above |
| Figure | `results/rocm-10.2/node6101/rccl_busbw.png` (full run) |
