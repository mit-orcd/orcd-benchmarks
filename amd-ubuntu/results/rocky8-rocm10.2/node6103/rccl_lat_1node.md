# RCCL latency inside one node, node6103 (MI355X)

rccl-tests, 1000 iterations + 100 warm-up per size, no data check, NUMA-bound ranks, 2026-12-10. Time per call in µs (out-of-place). "1 node" columns are XGMI only (no network) for reference; the difference to the 2-node columns is what the network adds.

Runs: `/orcd/data/orcd/022/benchmarks/amd-ubuntu/logs/node6103/rocky8-rocm10.2/rccl/lat_1node_20261210_174706`

## sendrecv

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 7.2 | 7.2 | 7.7 | 7.1 | 7.1 | 7.2 |
| 64 | 8.1 | 8.0 | 8.0 | 8.1 | 8.3 | 8.0 |
| 1K | 8.1 | 8.1 | 7.9 | 8.2 | 8.2 | 8.2 |
| 8K | 9.9 | 9.9 | 9.8 | 9.8 | 9.8 | 9.9 |
| 64K | 14.0 | 14.0 | 14.0 | 13.9 | 13.9 | 14.1 |
| 1M | 29.8 | 29.9 | 29.9 | 29.9 | 29.9 | 29.9 |
| 4M | 91.6 | 91.6 | 91.5 | 91.7 | 91.5 | 91.6 |

## all_reduce

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 15.4 | 16.0 | 14.1 | 14.8 | 15.1 | 15.2 |
| 64 | 6.3 | 6.3 | 17.1 | 6.4 | 14.8 | 6.5 |
| 1K | 5.9 | 5.9 | 22.5 | 6.3 | 16.1 | 6.5 |
| 8K | 6.0 | 6.1 | 22.9 | 6.4 | 24.1 | 6.6 |
| 64K | 6.2 | 6.2 | 23.8 | 6.3 | 20.1 | 6.6 |
| 1M | 20.2 | 20.4 | 35.7 | 20.3 | 36.4 | 20.3 |
| 4M | 37.1 | 37.1 | 53.1 | 36.9 | 80.0 | 36.9 |

## all_gather

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | – | – | – | – | – | – |
| 64 | – | – | – | – | – | – |
| 1K | 6.0 | 5.8 | 8.9 | 6.0 | 8.7 | 6.0 |
| 8K | 6.1 | 5.9 | 8.8 | 5.7 | 8.9 | 5.9 |
| 64K | 6.4 | 7.1 | 10.4 | 6.4 | 10.5 | 6.3 |
| 1M | 7.8 | 7.8 | 15.6 | 7.8 | 15.6 | 7.8 |
| 4M | 16.1 | 16.0 | 22.1 | 16.1 | 22.1 | 16.2 |

## reduce_scatter

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | – | – | – | – | – | – |
| 64 | – | – | – | – | – | – |
| 1K | 10.2 | 10.2 | 14.2 | 10.3 | 23.5 | 10.2 |
| 8K | 10.3 | 10.3 | 14.3 | 10.3 | 23.6 | 10.3 |
| 64K | 11.4 | 11.3 | 15.1 | 11.4 | 24.4 | 11.4 |
| 1M | 12.4 | 12.4 | 16.2 | 12.4 | 27.0 | 12.3 |
| 4M | 19.2 | 19.1 | 30.9 | 19.1 | 37.3 | 19.1 |

## broadcast

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 6.3 | 6.5 | 6.4 | 6.5 | 9.4 | 6.5 |
| 64 | 7.7 | 7.7 | 7.6 | 7.7 | 9.3 | 7.9 |
| 1K | 7.7 | 7.6 | 7.6 | 7.7 | 9.2 | 7.8 |
| 8K | 9.0 | 8.9 | 8.8 | 9.0 | 10.0 | 9.0 |
| 64K | 15.8 | 15.9 | 15.8 | 15.8 | 26.4 | 15.8 |
| 1M | 39.1 | 20.3 | 20.2 | 38.9 | 38.9 | 39.1 |
| 4M | 66.0 | 36.0 | 36.0 | 65.7 | 65.7 | 65.9 |

## alltoall

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | – | – | – | – | – | – |
| 64 | – | – | – | – | – | – |
| 1K | 5.7 | 5.5 | 5.6 | 5.8 | 6.1 | 5.6 |
| 8K | 6.8 | 6.7 | 6.7 | 6.8 | 6.8 | 6.7 |
| 64K | 11.8 | 11.7 | 11.7 | 11.8 | 11.8 | 11.5 |
| 1M | 12.8 | 12.8 | 12.8 | 12.8 | 12.8 | 12.8 |
| 4M | 20.7 | 20.7 | 20.7 | 20.8 | 20.8 | 20.6 |
