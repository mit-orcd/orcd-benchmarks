# RCCL latency inside one node, node6101 (MI355X)

rccl-tests, 1000 iterations + 100 warm-up per size, no data check, NUMA-bound ranks, 2026-12-12. Time per call in µs (out-of-place). "1 node" columns are XGMI only (no network) for reference; the difference to the 2-node columns is what the network adds.

Runs: `/orcd/data/orcd/022/benchmarks/amd-ubuntu/logs/node6101/rocky8-rocm10.2/rccl/lat_1node_20261212_032734`

## sendrecv

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 7.0 | 7.0 | 7.0 | 7.2 | 7.1 | 7.2 |
| 64 | 7.9 | 8.0 | 8.1 | 8.2 | 8.2 | 8.1 |
| 1K | 8.0 | 7.8 | 8.0 | 8.3 | 8.2 | 8.0 |
| 8K | 9.7 | 9.8 | 9.8 | 9.9 | 9.8 | 9.9 |
| 64K | 13.9 | 14.0 | 13.9 | 14.0 | 13.9 | 14.0 |
| 1M | 29.9 | 29.9 | 29.9 | 30.0 | 29.9 | 30.1 |
| 4M | 91.6 | 91.5 | 91.7 | 91.7 | 91.7 | 91.7 |

## all_reduce

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 15.7 | 15.8 | 13.8 | 15.5 | 15.7 | 15.4 |
| 64 | 6.3 | 6.2 | 16.6 | 8.3 | 15.6 | 6.3 |
| 1K | 6.0 | 6.1 | 21.7 | 8.0 | 16.8 | 6.1 |
| 8K | 6.1 | 6.1 | 22.1 | 7.6 | 24.0 | 6.4 |
| 64K | 6.3 | 6.3 | 23.8 | 7.7 | 20.0 | 6.5 |
| 1M | 20.2 | 20.3 | 35.5 | 20.3 | 36.4 | 20.3 |
| 4M | 37.1 | 37.1 | 53.1 | 37.2 | 79.9 | 37.1 |

## all_gather

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | – | – | – | – | – | – |
| 64 | – | – | – | – | – | – |
| 1K | 5.7 | 7.0 | 8.7 | 8.3 | 8.6 | 6.2 |
| 8K | 5.9 | 6.0 | 8.7 | 8.1 | 8.8 | 5.9 |
| 64K | 6.4 | 6.3 | 10.4 | 7.9 | 10.4 | 6.4 |
| 1M | 7.8 | 7.8 | 15.6 | 7.9 | 15.8 | 7.8 |
| 4M | 16.1 | 16.2 | 22.0 | 16.2 | 22.0 | 16.2 |

## reduce_scatter

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | – | – | – | – | – | – |
| 64 | – | – | – | – | – | – |
| 1K | 10.3 | 10.3 | 13.2 | 10.4 | 23.7 | 10.2 |
| 8K | 10.4 | 10.4 | 13.7 | 10.4 | 23.9 | 10.4 |
| 64K | 11.4 | 11.4 | 14.9 | 11.5 | 24.6 | 11.2 |
| 1M | 12.4 | 12.4 | 16.2 | 12.5 | 27.1 | 12.4 |
| 4M | 19.2 | 19.1 | 31.2 | 19.2 | 37.4 | 19.1 |

## broadcast

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 6.6 | 6.5 | 6.4 | 6.4 | 9.3 | 6.6 |
| 64 | 7.7 | 7.7 | 7.5 | 7.8 | 9.2 | 7.7 |
| 1K | 7.6 | 7.7 | 7.4 | 7.7 | 9.1 | 7.6 |
| 8K | 8.8 | 9.0 | 8.9 | 8.9 | 9.9 | 8.8 |
| 64K | 15.8 | 15.8 | 15.7 | 16.0 | 26.6 | 15.8 |
| 1M | 39.1 | 20.4 | 20.3 | 39.2 | 39.1 | 39.0 |
| 4M | 65.8 | 36.0 | 36.1 | 66.0 | 65.9 | 65.8 |

## alltoall

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | – | – | – | – | – | – |
| 64 | – | – | – | – | – | – |
| 1K | 5.6 | 6.5 | 5.6 | 5.5 | 6.0 | 6.5 |
| 8K | 6.9 | 6.9 | 6.8 | 6.9 | 6.7 | 6.8 |
| 64K | 11.7 | 11.8 | 11.6 | 11.7 | 11.6 | 11.8 |
| 1M | 12.8 | 12.8 | 12.8 | 12.9 | 12.8 | 12.8 |
| 4M | 20.8 | 20.9 | 20.7 | 20.8 | 20.8 | 20.7 |
