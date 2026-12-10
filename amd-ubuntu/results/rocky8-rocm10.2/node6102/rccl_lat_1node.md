# RCCL latency inside one node, node6102 (MI355X)

rccl-tests, 1000 iterations + 100 warm-up per size, no data check, NUMA-bound ranks, 2026-12-10. Time per call in µs (out-of-place). "1 node" columns are XGMI only (no network) for reference; the difference to the 2-node columns is what the network adds.

Runs: `/orcd/data/orcd/022/benchmarks/amd-ubuntu/logs/node6102/rocky8-rocm10.2/rccl/lat_1node_20261210_174706`

## sendrecv

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 7.1 | 7.0 | 7.2 | 7.1 | 7.1 | 7.0 |
| 64 | 8.0 | 8.1 | 8.0 | 7.9 | 8.5 | 7.9 |
| 1K | 8.0 | 7.9 | 8.3 | 8.0 | 8.0 | 7.8 |
| 8K | 9.7 | 9.8 | 9.8 | 9.8 | 9.8 | 9.9 |
| 64K | 13.8 | 13.9 | 13.9 | 13.9 | 13.9 | 13.8 |
| 1M | 29.9 | 29.9 | 29.9 | 30.0 | 29.9 | 29.9 |
| 4M | 91.8 | 91.7 | 91.8 | 91.8 | 91.7 | 91.5 |

## all_reduce

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 15.1 | 16.1 | 13.5 | 15.4 | 15.1 | 15.9 |
| 64 | 6.2 | 6.2 | 16.2 | 6.3 | 14.8 | 6.1 |
| 1K | 6.0 | 6.1 | 21.1 | 6.0 | 16.0 | 6.2 |
| 8K | 6.0 | 6.1 | 21.8 | 6.2 | 23.6 | 6.2 |
| 64K | 6.3 | 6.2 | 23.8 | 6.4 | 20.2 | 6.2 |
| 1M | 20.2 | 20.4 | 35.4 | 20.3 | 36.4 | 20.3 |
| 4M | 37.0 | 37.2 | 53.3 | 37.0 | 80.0 | 37.0 |

## all_gather

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | – | – | – | – | – | – |
| 64 | – | – | – | – | – | – |
| 1K | 5.7 | 5.6 | 8.8 | 5.8 | 8.9 | 5.7 |
| 8K | 5.8 | 5.6 | 8.8 | 6.0 | 9.0 | 5.6 |
| 64K | 6.5 | 6.3 | 10.5 | 6.4 | 10.7 | 6.4 |
| 1M | 7.8 | 7.8 | 15.6 | 7.8 | 15.6 | 7.8 |
| 4M | 16.1 | 16.0 | 22.1 | 16.1 | 22.0 | 16.1 |

## reduce_scatter

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | – | – | – | – | – | – |
| 64 | – | – | – | – | – | – |
| 1K | 10.2 | 10.1 | 14.0 | 10.1 | 23.5 | 10.2 |
| 8K | 10.2 | 10.2 | 14.2 | 10.2 | 23.6 | 10.4 |
| 64K | 11.3 | 11.3 | 15.1 | 11.4 | 24.5 | 11.4 |
| 1M | 12.3 | 12.4 | 16.2 | 12.4 | 26.9 | 12.4 |
| 4M | 19.1 | 19.2 | 30.9 | 19.1 | 37.4 | 19.2 |

## broadcast

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 6.5 | 6.5 | 6.5 | 6.4 | 9.1 | 6.4 |
| 64 | 7.8 | 7.7 | 7.7 | 7.8 | 9.0 | 7.8 |
| 1K | 7.8 | 7.6 | 7.8 | 7.7 | 9.0 | 7.7 |
| 8K | 8.9 | 8.8 | 8.8 | 8.9 | 9.6 | 9.1 |
| 64K | 15.7 | 15.7 | 15.8 | 15.7 | 26.1 | 15.8 |
| 1M | 39.1 | 20.3 | 20.2 | 39.0 | 39.0 | 39.1 |
| 4M | 66.0 | 36.0 | 36.1 | 65.8 | 66.0 | 66.0 |

## alltoall

| bytes | 1 node, 8 GPU/node, default, run 1 | 1 node, 8 GPU/node, NCCL_PROTO=LL | 1 node, 8 GPU/node, NCCL_ALGO=Ring NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 2 | 1 node, 8 GPU/node, NCCL_ALGO=Tree NCCL_PROTO=LL | 1 node, 8 GPU/node, default, run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | – | – | – | – | – | – |
| 64 | – | – | – | – | – | – |
| 1K | 5.6 | 5.5 | 6.6 | 5.8 | 5.6 | 5.4 |
| 8K | 6.8 | 6.7 | 6.7 | 6.7 | 6.9 | 6.7 |
| 64K | 11.8 | 11.6 | 11.7 | 11.6 | 11.8 | 11.6 |
| 1M | 12.8 | 12.8 | 12.8 | 12.8 | 12.9 | 12.8 |
| 4M | 20.8 | 20.6 | 20.8 | 20.8 | 20.8 | 20.8 |
