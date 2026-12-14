# Pollara network check from the Rocky 8 containers (node6100-c1 + node6101-c1)

Question: can the 8 AMD Pensando Pollara NICs of each node be used from the Rocky Linux 8.10 Slurm containers? Nodes: node6100-c1 and node6101-c1, 8 x MI355X each, ROCm 10.2 Rocky 8 builds (`amd-software/rocky8`). The containers see the 8 Pollara NICs (kernel driver ionic 26.08.17, RoCE v2, 400 Gb/s each), but their rdma-core has no ionic user-space provider, and AMD's `libionic` is not installed. We built upstream rdma-core 66.0 with a PCI-ID match patch for the ionic provider, perftest and OSU 7.5 (`rocky8-rocm10.2/build_net_rocky8.sh`, logs `logs/rocky8-netcheck/build/`). MPI: Open MPI 5.0.8 + UCX 1.18 (`amd-software/rocky8/ompi-5.0.8-rocm10.2`), started through Slurm (no ssh). All times are US Eastern (EST).

Runs used:

| run | date, time (EST) | Slurm job | script | logs |
|---|---|---|---|---|
| A. raw RDMA (perftest), host memory | 2026-12-10 10:49-10:58 | 32524153 | `rocky8-rocm10.2/run_netcheck_rocky8.sh` | `logs/rocky8-netcheck/run_20261210_154943/` |
| A. raw RDMA, GPU memory | 2026-12-10 10:58-11:01 | 32525276 | same | `logs/rocky8-netcheck/run_20261210_155856/` |
| A. OSU, first run | 2026-12-11 12:44-12:46 | 32536088 | same | `logs/rocky8-netcheck/run_20261211_174432/` |
| B. 2-node RCCL and rocHPL | 2026-12-11 12:46-15:21 | 32536097 | `rocky8-rocm10.2/run_2node_rocky8.sh` | `logs/node6100/rocky8-rocm10.2/2node/` |
| D. Pollara rerun: OSU, RCCL, rocHPL | 2026-12-14 11:04-12:08 | 33069387 | `rocky8-rocm10.2/run_pollara_rerun_rocky8.sh` | `logs/node6100/rocky8-rocm10.2/2node-pollara-rerun/` |

Results: `results/rocky8-rocm10.2/netcheck/` (`netcheck.csv`, rows "RoCEv2 ionic"; `inventory.txt`; `POLLARA_OK`), `results/rocky8-rocm10.2/2node/`, `results/rocky8-rocm10.2/2node-pollara-rerun/`. The runs in `logs/rocky8-netcheck/aborted/` are not used.

## Summary

**Works:**

- Raw RDMA on all 8 rails, both directions of the test: `ib_write_bw` 363.44-392.18 Gb/s per rail (90.9-98.0% of 400 Gb/s), `ib_write_lat` 5.19-5.21 µs, `ib_send_lat` 6.72-7.01 µs.
- 8 rails at once from GPU memory: 3,136.77 Gb/s, 98.0% of 3,200 Gb/s. GPUDirect RDMA works with the upstream provider.
- RCCL over the 8 rails with `NCCL_NET=IB` (RCCL's standard IB transport): latency runs (2026-12-11) and bandwidth runs (2026-12-14) give data. Peak bus bandwidth at 16 ranks: all_reduce 264.8 GB/s, reduce_scatter 269.6 GB/s (66-67% of 400 GB/s per node).

**Fails:**

- RCCL with its default transport (IB-CAST): every 2-node run fails. The upstream ionic provider has no `ionic_dv_qp_set_gda`; RCCL then gets `IBV_WC_REM_ACCESS_ERR` on all 8 rails. Runs that do not exit hang until the timeout (2 h 21 min 44 s lost).
- UCX `rc_verbs` (OSU, rocHPL): `ibv_create_srq() failed: Operation not supported`. Open MPI then has no pml.
- UCX `ud_verbs` (OSU, rocHPL rerun): `UD endpoint ... unhandled timeout error` at the first MPI collective. Cause not known.
- So OSU and rocHPL 16 GPUs have no result over Pollara.
- RCCL with `NCCL_NET=IB`: 11 of 12 bandwidth runs and 1 of 8 2-node latency runs end with a GPU memory access fault. All 34 fault reports are on node6100-c1. all_gather and broadcast fault before the first message. Cause not known.

**What the admin should install:** AMD's `libionic` user-space provider (matching the ionic 26.08.17 driver) in the container images. RCCL's IB-CAST transport needs its GDA calls, and UCX `rc_verbs` needs SRQ support. The full list is in [`admin-actions-rocky8.md`](admin-actions-rocky8.md).

## 1. Inventory

From `results/rocky8-rocm10.2/netcheck/inventory.txt` (2026-12-10, job 32524153) and `logs/rocky8-netcheck/precheck_manual_20261210_1029.txt`.

| item | node6100-c1 | node6101-c1 | node6102-c1 | node6103-c1 |
|---|---|---|---|---|
| ionic devices in `/sys/class/infiniband` | 8: rocep6s0, rocep57s0, rocep171s0, rocep216s0, roceP1p6s0, roceP1p56s0, roceP1p169s0, roceP1p214s0 | same 8 | same names listed | same names listed |
| kernel driver | ionic 26.08.17.001, ionic_rdma 26.08.17.001 | same | not recorded | not recorded |
| link state, rate | all 8 ACTIVE, LINK_UP, 400 Gb/sec, Ethernet | same | not recorded | not recorded |
| GID index 1 | RoCE v2, IPv4-mapped `::ffff:172.25.61.x` | same | not recorded | not recorded |
| NUMA of the NICs | rails 0000:* on NUMA 0, rails 0001:* on NUMA 1 | same | not recorded | not recorded |
| container rdma-core | rdma-core / libibverbs 2604.0.7 (provider `libmlx5` only) | libibverbs 48.0 (no ionic provider) | libibverbs 48 (`libibverbs.so.1.14.48.0`) | libibverbs 48 (`libibverbs.so.1.14.48.0`) |
| perftest in the image | yes (`/usr/bin/ib_write_bw`) | no | no | no |
| `ibv_devices`, container rdma-core | only the non-ionic port | no `ibv_devices` binary | no binary | no binary |
| `ibv_devices`, rdma-core 66.0 (ours) | 8 ionic devices + 1 | 8 ionic devices + 1 | not run | not run |

- Firmware of rocep6s0 (node6100-c1): 1.117.5-a-196. `ibv_devinfo` with rdma-core 66.0 reports `max_srq: 256`.
- Rail pairs: node6100-c1 rail r talks to node6101-c1 rail r in the same /27 subnet (for example rocep6s0: 172.25.61.33 and 172.25.61.34).
- Our build: rdma-core 66.0 (1 try), perftest (built with our own pciutils 3.13.0 because the image has no `pciutils-devel`), OSU 7.5. `ibv_devices`: 9 devices, ionic PORT_ACTIVE 9 (`logs/rocky8-netcheck/build/BUILD.txt`, 2026-12-10 10:42-10:45 EST).

## 2. perftest per rail (host memory)

2026-12-10 10:50-10:56 EST, node6100-c1 -> node6101-c1, one rail at a time, GID index 1. `ib_write_bw` / `ib_read_bw`: 1 MiB, 4 QPs, 10 s. Latency: 8 B, typical (median) one-way value. Line rate 400 Gb/s.

| rail | ib_write_bw (Gb/s) | % of 400 | ib_read_bw (Gb/s) | % of 400 | ib_write_lat (µs) | ib_send_lat (µs) |
|---|---:|---:|---:|---:|---:|---:|
| rocep6s0 | 363.44 | 90.9% | 387.99 | 97.0% | 5.20 | 6.72 |
| rocep57s0 | 392.16 | 98.0% | 392.18 | 98.0% | 5.21 | 7.01 |
| rocep171s0 | 392.18 | 98.0% | 392.19 | 98.0% | 5.19 | 6.99 |
| rocep216s0 | 391.92 | 98.0% | 365.30 | 91.3% | 5.21 | 6.86 |
| roceP1p6s0 | 392.16 | 98.0% | 386.30 | 96.6% | 5.20 | 6.73 |
| roceP1p56s0 | 389.39 | 97.3% | 382.14 | 95.5% | 5.19 | 6.98 |
| roceP1p169s0 | 388.75 | 97.2% | 370.39 | 92.6% | 5.20 | 7.01 |
| roceP1p214s0 | 392.14 | 98.0% | 387.59 | 96.9% | 5.19 | 7.01 |

- All 8 rails pass (`POLLARA_OK`). Write bandwidth is 97.2-98.0% of line rate on 7 rails; rocep6s0 gives 90.9%. Read bandwidth is 91.3-98.0%.
- Each test ran once. Whether the lower values (rocep6s0 write, rocep216s0 read) repeat is not known.
- One rail from GPU memory (rocep6s0, GPU 0, `--use_rocm`, 2026-12-10 11:01 EST): `ib_write_bw` 392.17 Gb/s (98.0%), `ib_write_lat` 8.51 µs (host memory: 5.20 µs).

## 3. 8 rails at once

`ib_write_bw` on all 8 rails at the same time, 1 MiB, 4 QPs per rail. Host memory: 2026-12-10 10:56 EST. GPU memory: GPU i with rail i in PCI order, 2026-12-10 11:00 EST. Line rate 8 x 400 = 3,200 Gb/s.

| rail | host memory (Gb/s) | GPU memory (Gb/s) |
|---|---:|---:|
| rocep6s0 | 260.02 | 392.18 |
| rocep57s0 | 157.19 | 392.17 |
| rocep171s0 | 298.44 | 392.18 |
| rocep216s0 | 247.28 | 392.18 |
| roceP1p6s0 | 183.64 | 392.18 |
| roceP1p56s0 | 392.23 | 392.18 |
| roceP1p169s0 | 186.67 | 391.52 |
| roceP1p214s0 | 392.23 | 392.18 |
| **sum** | **2,117.7 (66.2%)** | **3,136.77 (98.0%)** |

- GPU memory: every rail runs at 97.9-98.0% of line rate at the same time. The 8 Pollara NICs reach the full node bandwidth from the containers.
- Host memory: 157.19-392.23 Gb/s per rail, 66.2% in total. The 8 perftest processes were not bound to the NUMA node of their NIC (`run_netcheck_rocky8.sh`, function `agg`). Deduction: host buffers on the far CPU socket limit some rails. This is a test setup effect, not a NIC limit; the GPU-memory run shows the NICs at line rate.

## 4. OSU (MPI point-to-point, one rail)

OSU 7.5 `osu_latency`, `osu_bw`, `osu_bibw`, 1 rank per node, one rail (rocep6s0), GID index 1, host (H) and GPU (D) buffers. Each case retried once.

### 4.1 First run (2026-12-11, job 32536088): failed

All 6 cases (3 tests x H/D) failed twice with UCX `rc_verbs`. Error lines (`logs/rocky8-netcheck/run_20261211_174432/osu_rc_rocep6s0_osu_latency_HH_try1.txt`):

```
UCX  ERROR rocep6s0: ibv_create_srq() failed: Operation not supported
UCX  ERROR uct_iface_open(rc_verbs/rocep6s0:1) failed: Input/output error
pml_ucx.c:313  Error: Failed to create UCP worker
No components were able to be opened in the pml framework.
```

Two causes were considered:

- Our script did not set `pml_ucx_devices`. Open MPI's default filter accepts only mlx* devices. The rerun (4.2) sets `--mca pml_ucx_devices any --mca pml_ucx_tls any`.
- The log shows `ibv_create_srq() failed` in all 12 first-run files before the pml error. UCX did open `rc_verbs` on rocep6s0 and failed at the shared receive queue. The rerun with the device filter fixed fails with the same line. So the SRQ error is the cause of the `rc_verbs` failure; the device filter alone does not explain it.

### 4.2 Rerun (2026-12-14 11:05-11:12 EST, job 33069387): failed

`results/rocky8-rocm10.2/2node-pollara-rerun/osu_pollara.csv`, logs `logs/node6100/rocky8-rocm10.2/2node-pollara-rerun/osu/`. 300 s cap per run.

| UCX transport | buffers | osu_latency | osu_bw | osu_bibw | error line (both tries) |
|---|---|---|---|---|---|
| rc_verbs | H H | failed | failed | failed | `rocep6s0: ibv_create_srq() failed: Operation not supported`, then `Failed to create UCP worker` (rc=1, about 1 s) |
| rc_verbs | D D | failed | failed | failed | same |
| ud_verbs | H H | failed | failed | failed | `ud_ep.c:278  Fatal: UD endpoint 0x... to <no debug data>: unhandled timeout error` (rc=134, about 33 s) |
| ud_verbs | D D | failed | failed | failed | same |

- No OSU number exists over Pollara.
- `ud_verbs`: the fatal error comes inside `MPI_Barrier` (call stack: `PMPI_Barrier` -> `mca_coll_han_comm_create_new` -> allreduce -> `mca_pml_ucx_send`), before the first message size. No UD packet reached the peer, or no reply came back. The cause is not known. perftest uses RC queue pairs, which work (section 2); UD was not tested with perftest.
- The `value` column of `osu_pollara.csv` holds part of a backtrace line for the `ud_verbs` 8 B rows. This is a parser artifact of the script; the status of those rows is FAILED.

## 5. RCCL, 2 nodes

8 ionic rails, `NCCL_IB_HCA` = the 8 rails, `NCCL_IB_GID_INDEX=1`, rccl-tests MPI build (`build-mpi-rocm10.2-rocky8`), RCCL 2.32.3, mpirun started through Slurm. RCCL lists the rails as `NET/IB : Using [0]rocep6s0:1/RoCE ... [7]roceP1p214s0:1/RoCE`.

### 5.1 Default transport (IB-CAST): failed (2026-12-11, job 32536097)

Bandwidth smoke run (all_reduce, 16 ranks, 8 B-1 GiB, 12:46-12:47 EST, `logs/node6100/rocky8-rocm10.2/2node/rccl/rccl_2node_smoke_20261211_174635/`): no busbw; stage `1-rccl2` rc=1, the sweep was not started. Lines from `all_reduce_ppn8_np16.log` and `nccl_info_all_reduce.p8.log`:

```
NCCL INFO dlvsym failed on ionic_dv_qp_set_gda - .../rdma-core-66.0/lib64/libibverbs/libionic-rdmav65.so: undefined symbol: ionic_dv_qp_set_gda, version IONIC_1.0
NCCL WARN NET/IB-CAST : ionic_dv_qp_set_gda is unavailable or failed; IB-CAST QPs are created without GDA receive mode. Upgrade libionic for full IB-CAST support.
NCCL WARN NET/IB: Got completion from peer ... with status=IBV_WC_REM_ACCESS_ERR(10) opcode=IBV_WC_SEND(0) vendor_err=9 ... hca roceP1p169s0
Test NCCL failure .../common.cu.cpp:544 'remote process exited or there was a network error / '
```

`IBV_WC_REM_ACCESS_ERR` appears on all 8 rails (21-27 lines per rail over the smoke run and the default latency runs).

Latency runs with the default transport (`logs/node6100/rocky8-rocm10.2/2node/rccl/`):

| run | start-end (EST) | time lost | result per collective |
|---|---|---:|---|
| `rccl_2node_lat_default_2n_ppn1_20261211_174827` | 12:48:27-13:28:47 | 40 min 20 s | sendrecv rc=124 (timeout), all_reduce rc=3 |
| `rccl_2node_lat_default_2n_ppn8_20261211_182848` | 13:28:48-15:10:12 | 1 h 41 min 24 s | sendrecv, all_gather, alltoall rc=124 (timeout); all_reduce, reduce_scatter, broadcast rc=3 |

- No value from either run. Together they cost 2 h 21 min 44 s of the job.
- The stage `2-lat2` reports rc=0 (`driver/CHAIN.txt`), although these runs failed. The stage is **partly failed**: the `NCCL_NET=IB` runs below have data.
- Cause: the upstream ionic provider (rdma-core 66.0) does not export the AMD-specific call `ionic_dv_qp_set_gda` (log: "undefined symbol"). RCCL's IB-CAST transport warns and creates its queue pairs without GDA receive mode. Deduction: the remote-access errors follow from that, since the same rails work with `NCCL_NET=IB`. AMD's `libionic` provides these calls.

### 5.2 Latency with `NCCL_NET=IB` (2026-12-11 15:11-15:17 EST, job 32536097)

1000 iterations + 100 warm-up, NUMA-bound ranks, µs per call (out-of-place). Source: `results/rocky8-rocm10.2/2node/rccl_lat.md`, runs `rccl_2node_lat_netib_2n_ppn1_20261211_201156`, `rccl_2node_lat_netib_2n_ppn8_20261211_201224`, `rccl_2node_lat_netib_1n_ppn8_20261211_201604`. "1 node" = node6100-c1 alone, XGMI only, for reference.

| collective | bytes | 2 nodes, 1 GPU/node | 2 nodes, 8 GPU/node | 1 node, 8 GPU/node |
|---|---:|---:|---:|---:|
| sendrecv | 8 | 32.5 | 28.7 | 7.5 |
| sendrecv | 1K | 32.5 | 28.8 | 8.1 |
| sendrecv | 64K | 42.7 | 32.3 | 14.3 |
| sendrecv | 1M | 69.8 | 60.2 | 31.4 |
| sendrecv | 4M | 158.9 | 133.7 | 96.4 |
| all_reduce | 8 | 21.9 | 32.6 | 15.3 |
| all_reduce | 1K | 22.6 | 35.0 | 6.2 |
| all_reduce | 64K | 39.7 | 45.9 | 6.4 |
| all_reduce | 1M | 91.1 | 63.7 | 21.2 |
| all_reduce | 4M | 187.8 | failed (GPU memory fault) | 38.3 |
| all_gather | 1K | – | 44.0 | 6.1 |
| all_gather | 1M | – | 60.8 | 7.9 |
| reduce_scatter | 1K | – | 60.2 | 11.4 |
| reduce_scatter | 1M | – | 72.4 | 13.1 |
| broadcast | 8 | – | 45.7 | 6.7 |
| broadcast | 1M | – | 123.9 | 38.8 |
| alltoall | 1K | – | 44.3 | 5.6 |
| alltoall | 1M | – | 61.0 | 13.4 |

All sizes are in `results/rocky8-rocm10.2/2node/rccl_lat.md`. Transport: `NET/IB/0-7/GDRDMA` (GPUDirect RDMA on all 8 rails).

- 7 of 8 2-node collective runs and all 6 1-node runs pass (rc=0). all_reduce at 2 nodes x 8 GPUs ends after 1M with rc=134: `Memory access fault by GPU node-2 ... on address (nil)` on node6100-c1, GPU 0, kernel `ncclDevKernel_Generic_2`.
- 2 nodes x 1 GPU: sendrecv 32.5 µs at 8 B. The raw rail latency is 5.20 µs (`ib_write_lat`) and 6.72-7.01 µs (`ib_send_lat`), so RCCL adds about 25 µs.

### 5.3 Bandwidth with `NCCL_NET=IB` (2026-12-14 11:12-12:04 EST, job 33069387)

Source: `results/rocky8-rocm10.2/2node-pollara-rerun/rccl_2node.{md,csv}`, runs `rccl_2node_smoke_20261214_161236`, `rccl_2node_all_20261214_161300` (PPN 8), `rccl_2node_ppn_20261214_164107` (PPN 1, 2, 4). In-place bus bandwidth, GB/s. Max message 16 GiB. Line rate 8 x 400 Gb/s = 400 GB/s per node.

Smoke run (all_reduce, 16 ranks, 8 B-1 GiB): rc=0, 285.11 GB/s at 1 GiB.

| collective | PPN | ranks | 1M | 64M | 1G | peak busbw | @size | largest size reached | rc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all_reduce | 1 | 2 | 11.6 | 40.5 | 43.3 | 43.5 | 4G | 4G | 134 |
| all_reduce | 2 | 4 | 12.5 | 48.7 | 48.7 | 48.8 | 512M | 1G | 134 |
| all_reduce | 4 | 8 | 18.2 | 118.6 | 107.1 | 119.5 | 256M | 8G | 134 |
| all_reduce | 8 | 16 | 32.5 | 191.2 | 248.2 | **264.8** | 512M | 4G | 134 |
| all_gather | 1 | 2 | – | – | – | failed | – | none | 134 |
| all_gather | 2 | 4 | 7.5 | 48.7 | – | 48.9 | 512M | 512M | 134 |
| all_gather | 4 | 8 | 17.9 | 118.4 | 108.0 | 119.5 | 128M | 8G | 134 |
| all_gather | 8 | 16 | – | – | – | failed | – | none | 134 |
| reduce_scatter | 8 | 16 | 14.5 | 168.2 | 252.6 | **269.6** | 512M | 16G (239.6) | 0 |
| alltoall | 8 | 16 | 17.4 | 73.1 | 75.8 | 78.5 | 512M | 2G | 134 |
| broadcast | 8 | 16 | – | – | – | failed | – | none | 134 |
| sendrecv | 8 | 16 | 15.3 | 18.1 | – | 33.2 | 8M | 512M | 134 |

- Transport: `NET/IB/0-7/GDRDMA` on all 8 rails.
- PPN 8: all_reduce 264.8 GB/s and reduce_scatter 269.6 GB/s peak, 66-67% of 400 GB/s. alltoall 78.5 GB/s. sendrecv 33.2 GB/s (66% of one rail, 50 GB/s).
- PPN scaling (all_reduce peak): 43.5 (PPN 1), 48.8 (PPN 2), 119.5 (PPN 4), 264.8 GB/s (PPN 8).
- Only reduce_scatter PPN 8 ran to 16 GiB (rc=0). The 11 other runs end with rc=134 after a GPU memory access fault on node6100-c1, at the size after "largest size reached". all_gather (PPN 1, 8) and broadcast (PPN 8) fault before the first message, in kernel `__amd_rocclr_fillBufferUnAligned` (buffer fill of the test) at address 0x0. The others fault in `ncclDevKernel_Generic_2`, for example `Memory access fault by GPU node-3 ... on address 0x100000000. Reason: Write access to a read-only page.` (`rccl_2node_all_20261214_161300/all_reduce_ppn8_np16.log`).
- All 33 fault reports of this run, and the one of 5.2, are on node6100-c1 (GPU index 0-7). None is on node6101-c1. The 1-node RCCL runs on node6100-c1 (no network) have no fault. The cause is not known. Deduction: the faults are linked to the 2-node path on node6100-c1 (GPU memory registered with the NIC through the upstream provider); this is not proven.
- The peak values are below the line rate. Whether the faults, the provider or the missing IB-CAST transport limit the bandwidth is not known.

## 6. rocHPL, 16 GPUs (2 nodes)

rocHPL d76d0c3 (`build-rocm10.2-rocky8`), 4 x 4 grid, NB 512, 8 ionic rails as UCX devices, `UCX_IB_GID_INDEX=1`.

| run | date, time (EST) | UCX transport | N | result | error line |
|---|---|---|---:|---|---|
| B, `rochpl_2node_20261211_201805` | 2026-12-11 15:18-15:20 | `rc_verbs` | 131,072 | failed, rc=1, wall 153 s | `UCX  ERROR rocep216s0: ibv_create_srq() failed: Operation not supported`, `pml_ucx.c:313  Error: Failed to create UCP worker` |
| D, `rochpl_2node_20261214_170528`, try 1 | 2026-12-14 12:05-12:06 | `ud_verbs` | 131,072 | failed, rc=134 | `ud_ep.c:278  Fatal: UD endpoint 0x... to <no debug data>: unhandled timeout error` (16 lines, one per rank) |
| D, try 2 | 2026-12-14 12:06-12:07 | `ud_verbs` | 131,072 | failed, rc=134 | same |
| D, N = 460,800 | – | `ud_verbs` | 460,800 | not run (smoke failed twice) | – |

- No rocHPL 16-GPU result over Pollara. `results/rocky8-rocm10.2/2node-pollara-rerun/rochpl_2node.csv` was not written, because the script exits before it when the smoke run fails twice.
- The causes are the same as for OSU (section 4): no SRQ in the upstream provider for `rc_verbs`, and UD endpoint timeouts for `ud_verbs`.

## 7. Watchdog

`rocky8-rocm10.2/watchdog_rocky8.sh` writes `logs/rocky8-netcheck/HANG_*.txt` when a job writes no log for 2 h. No `HANG_*.txt` file exists. `logs/rocky8-netcheck/watchdog.log`: watched jobs 32536099 and 32705309 from 2026-12-11 20:28 EST, exit at 23:18 EST ("no listed job left"); watched job 33069387 from 2026-12-14 11:05 EST. No job was cancelled by the watchdog. The default-transport latency runs of 5.1 hung for up to 30 min each, but the job kept writing logs, so the 2 h limit was not reached (job 32536097 was not watched).

## 8. Failures and causes

| test | error line | cause | fix |
|---|---|---|---|
| OSU first run, `rc_verbs` (2026-12-11) | `ibv_create_srq() failed: Operation not supported`; `No components were able to be opened in the pml framework.` | upstream ionic provider: no SRQ (log); also our script left the Open MPI default device filter `pml_ucx_devices` (mlx* only) | install AMD `libionic`; keep `--mca pml_ucx_devices any` |
| OSU rerun, `rc_verbs` (2026-12-14) | `rocep6s0: ibv_create_srq() failed: Operation not supported` | same SRQ limit; the filter fix does not help | install AMD `libionic` |
| OSU rerun, `ud_verbs` | `ud_ep.c:278  Fatal: UD endpoint ... unhandled timeout error` | not known: UD traffic does not complete at the first barrier | test UD with perftest; retry after `libionic` is installed |
| RCCL 2-node bandwidth, default transport | `ionic_dv_qp_set_gda is unavailable or failed; IB-CAST QPs are created without GDA receive mode. Upgrade libionic ...`; `status=IBV_WC_REM_ACCESS_ERR(10)` | upstream provider has no `ionic_dv_qp_set_gda` (log: undefined symbol); deduction: IB-CAST without GDA fails | install AMD `libionic`; until then `NCCL_NET=IB` |
| RCCL 2-node latency, default transport | same lines; runs hang, rc=124 / rc=3 | same | same; 2 h 21 min 44 s lost to the timeouts |
| RCCL with `NCCL_NET=IB` (11 of 12 bandwidth runs, 1 of 8 2-node latency runs) | `Memory access fault by GPU node-N ... Reason: Write access to a read-only page` / `Reason: Unknown`, only on node6100-c1 | not known | rerun after `libionic` is installed; check node6100-c1 GPUs if the faults remain |
| rocHPL 16 GPUs, `rc_verbs` (2026-12-11) | `ibv_create_srq() failed: Operation not supported`; `Failed to create UCP worker` | no SRQ in the upstream provider | install AMD `libionic` |
| rocHPL 16 GPUs, `ud_verbs` (2026-12-14) | `Fatal: UD endpoint ... unhandled timeout error` | not known (as OSU `ud_verbs`) | retry with `rc_verbs` after `libionic` is installed |

The causes "no SRQ" and "no GDA call" are from the log lines. That AMD's `libionic` provides both is a deduction from the RCCL message ("Upgrade libionic") and from the Ubuntu nodes, where RCCL uses IB-CAST with `libionic` (see [`rocky8-vs-ubuntu.md`](rocky8-vs-ubuntu.md#setup)). It was not tested in the containers.
