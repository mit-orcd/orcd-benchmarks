# RCCL latency, node6100 + node6101

rccl-tests, 1000 iterations + 100 warm-up per size, no data check, NUMA-bound ranks, 2026-12-11. Time per call in µs (out-of-place). "1 node" columns are XGMI only (no network) for reference; the difference to the 2-node columns is what the network adds.

Runs: `/orcd/data/orcd/022/benchmarks/amd-ubuntu/logs/node6100/rocky8-rocm10.2/2node/rccl/lat_2node_20261211_174826`

## sendrecv

| bytes | 1 node, 8 GPU/node | 2 nodes, 1 GPU/node, NCCL_NET=IB | 2 nodes, 8 GPU/node, NCCL_NET=IB | 1 node, 8 GPU/node, NCCL_NET=IB |
|---:|---:|---:|---:|---:|
| 8 | 7.5 | 32.5 | 28.7 | 7.5 |
| 64 | 8.0 | 32.5 | 28.6 | 8.4 |
| 1K | 8.4 | 32.5 | 28.8 | 8.1 |
| 8K | 10.2 | 32.8 | 29.1 | 10.4 |
| 64K | 14.7 | 42.7 | 32.3 | 14.3 |
| 1M | 31.2 | 69.8 | 60.2 | 31.4 |
| 4M | 95.7 | 158.9 | 133.7 | 96.4 |

## all_reduce

| bytes | 1 node, 8 GPU/node | 2 nodes, 1 GPU/node, NCCL_NET=IB | 2 nodes, 8 GPU/node, NCCL_NET=IB | 1 node, 8 GPU/node, NCCL_NET=IB |
|---:|---:|---:|---:|---:|
| 8 | 15.6 | 21.9 | 32.6 | 15.3 |
| 64 | 6.3 | 21.9 | 32.6 | 6.4 |
| 1K | 6.1 | 22.6 | 35.0 | 6.2 |
| 8K | 6.5 | 29.7 | 38.9 | 6.4 |
| 64K | 6.5 | 39.7 | 45.9 | 6.4 |
| 1M | 21.4 | 91.1 | 63.7 | 21.2 |
| 4M | 38.7 | 187.8 | – | 38.3 |

## all_gather

| bytes | 1 node, 8 GPU/node | 2 nodes, 8 GPU/node, NCCL_NET=IB | 1 node, 8 GPU/node, NCCL_NET=IB |
|---:|---:|---:|---:|
| 8 | – | – | – |
| 64 | – | – | – |
| 1K | 6.9 | 44.0 | 6.1 |
| 8K | 5.9 | 45.0 | 5.9 |
| 64K | 6.6 | 44.4 | 6.8 |
| 1M | 8.2 | 60.8 | 7.9 |
| 4M | 16.6 | 111.6 | 16.5 |

## reduce_scatter

| bytes | 1 node, 8 GPU/node | 2 nodes, 8 GPU/node, NCCL_NET=IB | 1 node, 8 GPU/node, NCCL_NET=IB |
|---:|---:|---:|---:|
| 8 | – | – | – |
| 64 | – | – | – |
| 1K | 10.7 | 60.2 | 11.4 |
| 8K | 10.8 | 122.4 | 11.1 |
| 64K | 11.9 | 46.4 | 12.6 |
| 1M | 13.1 | 72.4 | 13.1 |
| 4M | 20.1 | 261.0 | 19.8 |

## broadcast

| bytes | 1 node, 8 GPU/node | 2 nodes, 8 GPU/node, NCCL_NET=IB | 1 node, 8 GPU/node, NCCL_NET=IB |
|---:|---:|---:|---:|
| 8 | 6.9 | 45.7 | 6.7 |
| 64 | 7.7 | 24.3 | 7.9 |
| 1K | 8.1 | 24.6 | 8.0 |
| 8K | 8.9 | 26.5 | 9.5 |
| 64K | 15.8 | 101.1 | 15.5 |
| 1M | 38.9 | 123.9 | 38.8 |
| 4M | 66.3 | 183.0 | 65.7 |

## alltoall

| bytes | 1 node, 8 GPU/node | 2 nodes, 8 GPU/node, NCCL_NET=IB | 1 node, 8 GPU/node, NCCL_NET=IB |
|---:|---:|---:|---:|
| 8 | – | – | – |
| 64 | – | – | – |
| 1K | 5.0 | 44.3 | 5.6 |
| 8K | 18.3 | 44.0 | 7.5 |
| 64K | 22.8 | 44.9 | 12.8 |
| 1M | 35.4 | 61.0 | 13.4 |
| 4M | 43.3 | 111.7 | 21.8 |
