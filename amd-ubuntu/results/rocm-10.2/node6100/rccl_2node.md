# RCCL 2-node (node6100 + node6101, 8x MI355X each)

**pending: 2-node tests not run yet.** node6100 is held back (since 2026-11-30), so the 2-node RCCL bandwidth runs (`rocm-10.2/run_all_node6100.sh`, stage 1 `rccl2`) have not started; `logs/node6100/rocm10.2/` holds only an empty `slurm/` directory.

Source: pending.

Transport / NICs seen by RCCL: pending.

In-place bus bandwidth (GB/s). `lat` is the in-place time of the smallest message (µs).

| collective | PPN | ranks | lat (µs) | 1M | 64M | 1G | 16G | peak busbw | @size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all_gather | 1 | 2 | pending | pending | pending | pending | pending | pending | pending |
| all_reduce | 1 | 2 | pending | pending | pending | pending | pending | pending | pending |
| all_gather | 2 | 4 | pending | pending | pending | pending | pending | pending | pending |
| all_reduce | 2 | 4 | pending | pending | pending | pending | pending | pending | pending |
| all_gather | 4 | 8 | pending | pending | pending | pending | pending | pending | pending |
| all_reduce | 4 | 8 | pending | pending | pending | pending | pending | pending | pending |
| all_gather | 8 | 16 | pending | pending | pending | pending | pending | pending | pending |
| all_reduce | 8 | 16 | pending | pending | pending | pending | pending | pending | pending |
| alltoall | 8 | 16 | pending | pending | pending | pending | pending | pending | pending |
| broadcast | 8 | 16 | pending | pending | pending | pending | pending | pending | pending |
| reduce_scatter | 8 | 16 | pending | pending | pending | pending | pending | pending | pending |
| sendrecv | 8 | 16 | pending | pending | pending | pending | pending | pending | pending |

Reference: 8 × 400 Gb/s NICs per node = 400 GB/s/node unidirectional line rate. For all_reduce, busbw is directly comparable to that per-node link rate.
