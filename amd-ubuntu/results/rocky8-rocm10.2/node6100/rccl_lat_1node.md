# RCCL latency inside one node, node6100 (MI355X)

rccl-tests, 1000 iterations + 100 warm-up per size, no data check, NUMA-bound ranks, 2026-12-02. Time per call in µs (out-of-place). "1 node" columns are XGMI only (no network) for reference; the difference to the 2-node columns is what the network adds.

Runs: `/orcd/data/orcd/022/benchmarks/amd-ubuntu/logs/node6100/rocky8-rocm10.2/rccl/lat_1node_20261202_185351`

## sendrecv

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 7.1 | 7.4 | 18.2 | 7.0 | 7.5 | 7.6 |
| 64 | 8.1 | 8.0 | 7.3 | 7.9 | 8.4 | 8.4 |
| 1K | 8.8 | 8.5 | 7.6 | 7.9 | 8.0 | 8.2 |
| 8K | 10.2 | 10.1 | 20.9 | 9.8 | 10.2 | 10.3 |
| 64K | 14.8 | 14.5 | 24.9 | 14.1 | 14.3 | 14.2 |
| 1M | 31.5 | 31.0 | 63.3 | 30.5 | 31.3 | 31.1 |
| 4M | 96.4 | 94.8 | 192.0 | 93.5 | 95.5 | 95.3 |

## all_reduce

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 15.6 | 16.3 | 14.3 | 16.4 | 16.2 | 15.1 |
| 64 | 6.2 | 6.6 | 16.5 | 6.2 | 16.3 | 6.5 |
| 1K | 6.5 | 6.6 | 22.2 | 6.3 | 17.7 | 6.2 |
| 8K | 6.4 | 6.4 | 22.7 | 6.8 | 24.9 | 6.3 |
| 64K | 6.8 | 6.6 | 24.3 | 6.6 | 21.0 | 6.5 |
| 1M | 21.8 | 21.9 | 37.0 | 21.5 | 37.5 | 21.0 |
| 4M | 39.6 | 38.8 | 55.4 | 38.5 | 83.5 | 37.9 |

## all_gather

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | – | – | – | – | – | – |
| 64 | – | – | – | – | – | – |
| 1K | 6.0 | 6.1 | 9.0 | 5.8 | 9.2 | 5.9 |
| 8K | 6.0 | 5.8 | 9.2 | 5.7 | 9.0 | 5.8 |
| 64K | 6.7 | 7.0 | 10.8 | 6.6 | 11.1 | 7.0 |
| 1M | 7.8 | 7.8 | 16.4 | 8.0 | 16.0 | 7.8 |
| 4M | 16.6 | 16.9 | 22.7 | 16.2 | 22.6 | 16.8 |

## reduce_scatter

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | – | – | – | – | – | – |
| 64 | – | – | – | – | – | – |
| 1K | 10.8 | 10.6 | 14.6 | 10.8 | 25.5 | 10.7 |
| 8K | 10.8 | 10.6 | 15.2 | 10.8 | 25.1 | 10.9 |
| 64K | 12.0 | 11.8 | 15.9 | 11.8 | 25.6 | 11.9 |
| 1M | 12.8 | 12.8 | 16.6 | 12.8 | 27.8 | 12.8 |
| 4M | 19.5 | 19.7 | 32.2 | 19.8 | 38.9 | 20.1 |

## broadcast

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 6.8 | 6.8 | 6.6 | 6.4 | 9.7 | 6.5 |
| 64 | 8.0 | 8.0 | 7.9 | 7.8 | 9.5 | 7.8 |
| 1K | 7.9 | 7.9 | 7.9 | 7.8 | 9.4 | 7.8 |
| 8K | 8.9 | 9.1 | 9.3 | 8.8 | 10.2 | 9.0 |
| 64K | 15.9 | 15.8 | 15.9 | 15.7 | 27.0 | 15.6 |
| 1M | 39.7 | 20.6 | 20.5 | 39.0 | 39.6 | 38.9 |
| 4M | 67.1 | 37.0 | 36.6 | 65.9 | 67.3 | 65.9 |

## alltoall

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | – | – | – | – | – | – |
| 64 | – | – | – | – | – | – |
| 1K | 5.7 | 5.8 | 5.7 | 5.6 | 6.0 | 5.9 |
| 8K | 7.0 | 7.4 | 7.3 | 7.4 | 7.0 | 7.2 |
| 64K | 12.0 | 12.2 | 12.4 | 12.7 | 12.1 | 12.1 |
| 1M | 13.5 | 13.4 | 13.7 | 13.4 | 13.2 | 13.5 |
| 4M | 21.2 | 21.8 | 21.6 | 21.7 | 21.4 | 21.6 |
