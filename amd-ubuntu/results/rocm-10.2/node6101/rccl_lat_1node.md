# RCCL latency inside one node, node6101 (MI355X)

rccl-tests, 1000 iterations + 100 warm-up per size, no data check, NUMA-bound ranks, ROCm 10.2.0 (RCCL 2.32.3), 2026-11-30 11:30–11:39 EST. Time per call in µs (out-of-place). "1 node" columns are XGMI only (no network) for reference; the difference to the 2-node columns is what the network adds (2-node columns: pending, 2-node tests not run yet).

Runs: `logs/node6101/rocm10.2/rccl/lat_1node_20261130_163051` (one run per column, in the order shown: r1, `NCCL_PROTO=LL`, `NCCL_ALGO=Ring NCCL_PROTO=LL`, r2, `NCCL_ALGO=Tree NCCL_PROTO=LL`, r3). node6100 is held back and ran no ROCm 10.2 job. [`../node6100/rccl_lat_1node.md`](../node6100/rccl_lat_1node.md) shows this same node6101 run. Two repeat runs on node6101 (2026-12-01, `logs/node6101/recheck/run_20261201_155251`) give the same forced-setting times within 3.3% at 64 B–4M.

**Forced settings are slower for all_reduce, all_gather and reduce_scatter.** With `NCCL_ALGO=Ring` or `Tree` (and `NCCL_PROTO=LL`) these take up to 3.9 times the default time (all_reduce 8K: 24.5 µs Tree/LL vs 6.3–6.6 µs default).
- **Measured** (debug run, node6101, 2026-12-01): with `NCCL_ALGO` set, RCCL does not select its DDA-IPC path. all_reduce runs the RING/LL or TREE/LL kernel, reduce_scatter runs RING/LL (Ring) or RING/SIMPLE (Tree), and all_gather runs the Direct path. With the default setting, all three use DDA-IPC (all_reduce except 8 B).
- **Deduction:** leaving DDA-IPC causes the extra time. The Ring/LL times match the `RCCL_DDA_ENABLE=0` times within 3% at 8 of 9 compared points. Details: [`../rccl-lat-1node-rocm10.2-why.md`](../rccl-lat-1node-rocm10.2-why.md#3-forced-nccl_algo-settings).

## sendrecv

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 7.0 | 7.1 | 7.2 | 7.1 | 7.6 | 7.2 |
| 64 | 8.0 | 8.1 | 8.2 | 8.0 | 8.1 | 8.2 |
| 1K | 8.1 | 8.0 | 8.1 | 8.1 | 8.0 | 8.4 |
| 8K | 9.8 | 9.9 | 9.8 | 9.7 | 9.8 | 10.0 |
| 64K | 13.9 | 14.0 | 14.0 | 13.9 | 13.9 | 14.1 |
| 1M | 29.8 | 29.8 | 29.8 | 29.9 | 29.9 | 29.9 |
| 4M | 91.4 | 91.4 | 91.3 | 91.4 | 91.5 | 91.6 |

## all_reduce

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 15.0 | 15.2 | 14.1 | 15.1 | 15.5 | 15.8 |
| 64 | 6.3 | 6.6 | 16.5 | 6.3 | 15.3 | 6.5 |
| 1K | 6.1 | 6.4 | 21.5 | 6.2 | 16.7 | 6.6 |
| 8K | 6.4 | 6.4 | 22.0 | 6.3 | 24.5 | 6.6 |
| 64K | 6.5 | 6.8 | 23.7 | 6.3 | 19.9 | 6.6 |
| 1M | 20.4 | 20.4 | 35.4 | 20.4 | 36.3 | 20.4 |
| 4M | 37.0 | 37.1 | 53.0 | 37.1 | 79.6 | 37.1 |

## all_gather

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | – | – | – | – | – | – |
| 64 | – | – | – | – | – | – |
| 1K | 5.9 | 6.2 | 8.8 | 6.1 | 8.7 | 5.9 |
| 8K | 6.1 | 6.1 | 8.8 | 6.0 | 8.8 | 5.9 |
| 64K | 6.4 | 6.4 | 10.5 | 6.5 | 10.6 | 6.3 |
| 1M | 7.8 | 7.8 | 15.6 | 7.8 | 15.7 | 7.8 |
| 4M | 16.0 | 16.2 | 22.0 | 16.1 | 21.9 | 16.1 |

## reduce_scatter

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | – | – | – | – | – | – |
| 64 | – | – | – | – | – | – |
| 1K | 10.3 | 10.3 | 13.9 | 10.2 | 23.6 | 10.2 |
| 8K | 10.4 | 10.4 | 14.2 | 10.3 | 23.7 | 10.3 |
| 64K | 11.5 | 11.4 | 15.2 | 11.4 | 24.7 | 11.4 |
| 1M | 12.4 | 12.4 | 16.1 | 12.5 | 27.0 | 12.5 |
| 4M | 19.2 | 19.2 | 30.9 | 19.2 | 37.5 | 19.3 |

## broadcast

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 6.5 | 6.5 | 6.5 | 6.4 | 9.4 | 6.5 |
| 64 | 7.7 | 7.8 | 7.8 | 7.7 | 9.2 | 7.6 |
| 1K | 7.8 | 7.8 | 7.7 | 7.4 | 9.2 | 7.6 |
| 8K | 9.0 | 9.0 | 8.9 | 9.0 | 9.9 | 8.9 |
| 64K | 15.7 | 15.8 | 15.9 | 15.9 | 26.4 | 15.8 |
| 1M | 38.9 | 20.3 | 20.2 | 39.1 | 39.0 | 38.9 |
| 4M | 65.7 | 36.0 | 35.8 | 65.9 | 65.9 | 65.8 |

## alltoall

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | – | – | – | – | – | – |
| 64 | – | – | – | – | – | – |
| 1K | 5.6 | 6.0 | 5.6 | 5.6 | 5.4 | 5.7 |
| 8K | 6.7 | 6.8 | 6.7 | 6.7 | 6.7 | 6.9 |
| 64K | 11.6 | 11.8 | 11.7 | 11.8 | 11.6 | 11.7 |
| 1M | 12.8 | 12.8 | 12.8 | 12.8 | 12.8 | 12.9 |
| 4M | 20.8 | 20.8 | 20.7 | 20.7 | 20.8 | 20.8 |
