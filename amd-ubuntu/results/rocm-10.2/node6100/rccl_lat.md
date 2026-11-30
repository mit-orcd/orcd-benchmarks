# RCCL latency, node6100 + node6101

rccl-tests, 1000 iterations + 100 warm-up per size, no data check, NUMA-bound ranks. Time per call in µs (out-of-place). "1 node" columns are XGMI only (no network) for reference; the difference to the 2-node columns is what the network adds.

**pending: 2-node tests not run yet.** node6100 is held back (since 2026-11-30), so the 2-node latency runs (`rocm-10.2/run_all_node6100.sh`, stage 1 `lat2`, and the second latency run in stage 2 `run_2node_fix_rocm10.2.sh`) have not started; `logs/node6100/rocm10.2/` holds only an empty `slurm/` directory. The "1 node" columns belong to the same run and are pending too; the separate 1-node latency run on node6101 is in [`rccl_lat_1node.md`](rccl_lat_1node.md).

Settings: default and `NCCL_NET=IB`, plus a third setting "chosen fix": the all_reduce setting that `rocm-10.2/pick_fix_rocm10.2.py` will pick from the 2-node check runs ([`fix_check.md`](fix_check.md)). No setting is chosen yet, so the third column set has no setting name.

Runs: pending.

## sendrecv

| bytes | 2 nodes, 1 GPU/node | 2 nodes, 8 GPU/node | 1 node, 8 GPU/node | 2 nodes, 1 GPU/node, NCCL_NET=IB | 2 nodes, 8 GPU/node, NCCL_NET=IB | 1 node, 8 GPU/node, NCCL_NET=IB | 2 nodes, 1 GPU/node, chosen fix | 2 nodes, 8 GPU/node, chosen fix | 1 node, 8 GPU/node, chosen fix |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 64 | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 1K | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 8K | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 64K | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 1M | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 4M | pending | pending | pending | pending | pending | pending | pending | pending | pending |

## all_reduce

| bytes | 2 nodes, 1 GPU/node | 2 nodes, 8 GPU/node | 1 node, 8 GPU/node | 2 nodes, 1 GPU/node, NCCL_NET=IB | 2 nodes, 8 GPU/node, NCCL_NET=IB | 1 node, 8 GPU/node, NCCL_NET=IB | 2 nodes, 1 GPU/node, chosen fix | 2 nodes, 8 GPU/node, chosen fix | 1 node, 8 GPU/node, chosen fix |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 64 | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 1K | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 8K | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 64K | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 1M | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 4M | pending | pending | pending | pending | pending | pending | pending | pending | pending |

## all_gather

| bytes | 2 nodes, 8 GPU/node | 1 node, 8 GPU/node | 2 nodes, 8 GPU/node, NCCL_NET=IB | 1 node, 8 GPU/node, NCCL_NET=IB | 2 nodes, 8 GPU/node, chosen fix | 1 node, 8 GPU/node, chosen fix |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | pending | pending | pending | pending | pending | pending |
| 64 | pending | pending | pending | pending | pending | pending |
| 1K | pending | pending | pending | pending | pending | pending |
| 8K | pending | pending | pending | pending | pending | pending |
| 64K | pending | pending | pending | pending | pending | pending |
| 1M | pending | pending | pending | pending | pending | pending |
| 4M | pending | pending | pending | pending | pending | pending |

## reduce_scatter

| bytes | 2 nodes, 8 GPU/node | 1 node, 8 GPU/node | 2 nodes, 8 GPU/node, NCCL_NET=IB | 1 node, 8 GPU/node, NCCL_NET=IB | 2 nodes, 8 GPU/node, chosen fix | 1 node, 8 GPU/node, chosen fix |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | pending | pending | pending | pending | pending | pending |
| 64 | pending | pending | pending | pending | pending | pending |
| 1K | pending | pending | pending | pending | pending | pending |
| 8K | pending | pending | pending | pending | pending | pending |
| 64K | pending | pending | pending | pending | pending | pending |
| 1M | pending | pending | pending | pending | pending | pending |
| 4M | pending | pending | pending | pending | pending | pending |

## broadcast

| bytes | 2 nodes, 8 GPU/node | 1 node, 8 GPU/node | 2 nodes, 8 GPU/node, NCCL_NET=IB | 1 node, 8 GPU/node, NCCL_NET=IB | 2 nodes, 8 GPU/node, chosen fix | 1 node, 8 GPU/node, chosen fix |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | pending | pending | pending | pending | pending | pending |
| 64 | pending | pending | pending | pending | pending | pending |
| 1K | pending | pending | pending | pending | pending | pending |
| 8K | pending | pending | pending | pending | pending | pending |
| 64K | pending | pending | pending | pending | pending | pending |
| 1M | pending | pending | pending | pending | pending | pending |
| 4M | pending | pending | pending | pending | pending | pending |

## alltoall

| bytes | 2 nodes, 8 GPU/node | 1 node, 8 GPU/node | 2 nodes, 8 GPU/node, NCCL_NET=IB | 1 node, 8 GPU/node, NCCL_NET=IB | 2 nodes, 8 GPU/node, chosen fix | 1 node, 8 GPU/node, chosen fix |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | pending | pending | pending | pending | pending | pending |
| 64 | pending | pending | pending | pending | pending | pending |
| 1K | pending | pending | pending | pending | pending | pending |
| 8K | pending | pending | pending | pending | pending | pending |
| 64K | pending | pending | pending | pending | pending | pending |
| 1M | pending | pending | pending | pending | pending | pending |
| 4M | pending | pending | pending | pending | pending | pending |
