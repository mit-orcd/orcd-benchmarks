# RCCL 2-node (node6100 + node6101, 8x MI355X each)

Source: /orcd/data/orcd/022/benchmarks/amd-ubuntu/logs/node6100/rocky8-rocm10.2/2node-pollara-rerun/rccl/rccl_2node_all_20261214_161300, /orcd/data/orcd/022/benchmarks/amd-ubuntu/logs/node6100/rocky8-rocm10.2/2node-pollara-rerun/rccl/rccl_2node_ppn_20261214_164107

Transport / NICs seen by RCCL: **IB**

In-place bus bandwidth (GB/s). `lat` is the in-place time of the smallest message (µs).

| collective | PPN | ranks | lat (µs) | 1M | 64M | 1G | 16G | peak busbw | @size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all_gather | 1 | 2 | no data | | | | | | |
| all_reduce | 1 | 2 | 22.9 | 11.6 | 40.5 | 43.3 | - | **43.5** | 4G |
| all_gather | 2 | 4 | 0.2 | 7.5 | 48.7 | - | - | **48.9** | 512M |
| all_reduce | 2 | 4 | 23.4 | 12.5 | 48.7 | 48.7 | - | **48.8** | 512M |
| all_gather | 4 | 8 | 0.2 | 17.9 | 118.4 | 108.0 | - | **119.5** | 128M |
| all_reduce | 4 | 8 | 57.7 | 18.2 | 118.6 | 107.1 | - | **119.5** | 256M |
| all_gather | 8 | 16 | no data | | | | | | |
| all_reduce | 8 | 16 | 52.6 | 32.5 | 191.2 | 248.2 | - | **264.8** | 512M |
| alltoall | 8 | 16 | 0.2 | 17.4 | 73.1 | 75.8 | - | **78.5** | 512M |
| broadcast | 8 | 16 | no data | | | | | | |
| reduce_scatter | 8 | 16 | 0.2 | 14.5 | 168.2 | 252.6 | 239.6 | **269.6** | 512M |
| sendrecv | 8 | 16 | 25.1 | 15.3 | 18.1 | - | - | **33.2** | 8M |

Reference: 8 × 400 Gb/s NICs per node = 400 GB/s/node unidirectional line rate. For all_reduce, busbw is directly comparable to that per-node link rate.
