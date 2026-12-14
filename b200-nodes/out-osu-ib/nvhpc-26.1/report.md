# CUDA-aware OSU MPI p2p on B200: nvhpc/26.1 HPC-X OpenMPI 4.1.9a1

- Generated: 2026-11-18 13:25:06 by `analyze-osu-ompi508.py` (job `job-osu-nvhpc261.sh`)
- Job 29558402, run 2026-11-18 13:22:27 EST, partition `mit_testing`, no QoS; nodes picked by Slurm: node5502-c1 (other jobs on node: 7), node5600-c1 (other jobs on node: 6)
- 1 rank (1 core) per node, `mpirun -np 2 --map-by ppr:1:node`, host memory; settings per row (default = no UCX/MCA tuning)
- OSU Micro-Benchmarks 7.5-1 built against each module (`../mpi-p2p/install/r8-nvhpc-26.1`)
- Max bandwidth: one MPI pair uses one NDR rail, 400 Gb/s = **50 GB/s per direction** (100 GB/s bidirectional). "Close to max" = at least 90% of that.

## Verdict

- nvhpc/26.1 HPC-X OpenMPI, host buffers (H H), default settings: **Works, close to max bandwidth**: osu_bw peak 92.3 GB/s = 185% of 50 GB/s.
- nvhpc/26.1 HPC-X OpenMPI, host buffers (H H), with `UCX_NET_DEVICES=mlx5_4:1`: **Works, close to max bandwidth**: osu_bw peak 48.7 GB/s = 97% of 50 GB/s.
- nvhpc/26.1 HPC-X OpenMPI, GPU buffers (D D, CUDA-aware), default settings: **Works, close to max bandwidth**: osu_bw peak 45.0 GB/s = 90% of 50 GB/s.
- nvhpc/26.1 HPC-X OpenMPI, GPU buffers (D D, CUDA-aware), with `UCX_NET_DEVICES=mlx5_4:1`: **Works, but NOT close to max bandwidth**: osu_bw peak 18.9 GB/s = only 38% of 50 GB/s.
- nvhpc/26.1 HPC-X OpenMPI, GPU buffers (D D, CUDA-aware), with `UCX_NET_DEVICES=mlx5_4:1,mlx5_7:1,mlx5_8:1,mlx5_9:1,mlx5_10:1,mlx5_13:1,mlx5_14:1,mlx5_15:1`: **Works, close to max bandwidth**: osu_bw peak 45.4 GB/s = 91% of 50 GB/s.

## Results

| Module | Settings | Open MPI | osu_latency 8 B (µs) | osu_bw peak (GB/s) | % of 50 GB/s | osu_bibw peak (GB/s) | % of 100 GB/s | All tests OK |
|---|---|---|---:|---:|---:|---:|---:|---|
| nvhpc/26.1 HPC-X OpenMPI, host buffers (H H) | default | 4.1.9a1 | 1.87 | 92.3 | 185% | 169.4 | 169% | yes |
| nvhpc/26.1 HPC-X OpenMPI, host buffers (H H) | UCX_NET_DEVICES=mlx5_4:1 | 4.1.9a1 | 2.24 | 48.7 | 97% | 90.2 | 90% | yes |
| nvhpc/26.1 HPC-X OpenMPI, GPU buffers (D D, CUDA-aware) | default | 4.1.9a1 | 10.15 | 45.0 | 90% | 71.3 | 71% | yes |
| nvhpc/26.1 HPC-X OpenMPI, GPU buffers (D D, CUDA-aware) | UCX_NET_DEVICES=mlx5_4:1 | 4.1.9a1 | 11.46 | 18.9 | 38% | 34.8 | 35% | yes |
| nvhpc/26.1 HPC-X OpenMPI, GPU buffers (D D, CUDA-aware) | UCX_NET_DEVICES=mlx5_4:1,mlx5_7:1,mlx5_8:1,mlx5_9:1,mlx5_10:1,mlx5_13:1,mlx5_14:1,mlx5_15:1 | 4.1.9a1 | 10.15 | 45.4 | 91% | 73.2 | 73% | yes |

OSU reports bandwidth in MB/s (10^6 B/s); shown here as GB/s.

## Failures and preflight

- `nvhpc-HH` (default) preflight node5502-c1: libraries OK
- `nvhpc-HH` (default) preflight node5600-c1: libraries OK
- `nvhpc-HH` (UCX_NET_DEVICES=mlx5_4:1) preflight node5502-c1: libraries OK
- `nvhpc-HH` (UCX_NET_DEVICES=mlx5_4:1) preflight node5600-c1: libraries OK
- `nvhpc-DD` (default) preflight node5502-c1: libraries OK
- `nvhpc-DD` (default) preflight node5600-c1: libraries OK
- `nvhpc-DD` (UCX_NET_DEVICES=mlx5_4:1) preflight node5502-c1: libraries OK
- `nvhpc-DD` (UCX_NET_DEVICES=mlx5_4:1) preflight node5600-c1: libraries OK
- `nvhpc-DD` (UCX_NET_DEVICES=mlx5_4:1,mlx5_7:1,mlx5_8:1,mlx5_9:1,mlx5_10:1,mlx5_13:1,mlx5_14:1,mlx5_15:1) preflight node5502-c1: libraries OK
- `nvhpc-DD` (UCX_NET_DEVICES=mlx5_4:1,mlx5_7:1,mlx5_8:1,mlx5_9:1,mlx5_10:1,mlx5_13:1,mlx5_14:1,mlx5_15:1) preflight node5600-c1: libraries OK

## Context

CUDA-aware MPI test: 1 core + 1 B200 per node (Slurm picks the GPU). `D D`
runs use `osu_* -d cuda D D` (send and receive buffers in GPU memory, data moved
by UCX with GPUDirect RDMA). With default settings UCX may also use the
node-local HCAs mlx5_0-3 and abort with a UD timeout (see
`../ompi-5.0.8/report.md`). The "8 NDR HCAs" row lets UCX choose among
mlx5_4/7/8/9/10/13/14/15, so it can use the HCA nearest the GPU; the
`mlx5_4:1` row may cross PCIe/CPU sockets if the GPU is far from mlx5_4.

GPUs given by Slurm: node5502-c1 CUDA_VISIBLE_DEVICES=0 0, 00000000:9D:00.0 ; node5600-c1 CUDA_VISIBLE_DEVICES=0 0, 00000000:9D:00.0 

## Bandwidth by message size (GB/s)

| Size (B) | nvhpc-HH/default bw | nvhpc-HH/default bibw | nvhpc-HH/UCX_NET_DEVICES=mlx5_4:1 bw | nvhpc-HH/UCX_NET_DEVICES=mlx5_4:1 bibw | nvhpc-DD/default bw | nvhpc-DD/default bibw | nvhpc-DD/UCX_NET_DEVICES=mlx5_4:1 bw | nvhpc-DD/UCX_NET_DEVICES=mlx5_4:1 bibw | nvhpc-DD/UCX_NET_DEVICES=mlx5_4:1,mlx5_7:1,mlx5_8:1,mlx5_9:1,mlx5_10:1,mlx5_13:1,mlx5_14:1,mlx5_15:1 bw | nvhpc-DD/UCX_NET_DEVICES=mlx5_4:1,mlx5_7:1,mlx5_8:1,mlx5_9:1,mlx5_10:1,mlx5_13:1,mlx5_14:1,mlx5_15:1 bibw |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 65536 | 43.0 | 80.9 | 42.6 | 69.4 | 36.5 | 55.7 | 12.0 | 20.6 | 36.7 | 57.2 |
| 131072 | 47.2 | 97.4 | 45.4 | 81.4 | 39.4 | 61.5 | 17.4 | 29.4 | 39.8 | 62.8 |
| 262144 | 55.0 | 117.1 | 47.1 | 80.9 | 41.8 | 65.3 | 18.1 | 33.6 | 42.2 | 66.6 |
| 524288 | 69.3 | 156.9 | 47.9 | 76.3 | 43.5 | 68.3 | 18.5 | 34.1 | 43.8 | 69.9 |
| 1048576 | 91.1 | 160.8 | 48.3 | 78.7 | 44.4 | 69.6 | 18.7 | 34.5 | 44.8 | 71.2 |
| 2097152 | 91.6 | 161.5 | 48.5 | 78.3 | 44.7 | 70.9 | 18.8 | 34.7 | 45.1 | 72.7 |
| 4194304 | 91.9 | 164.1 | 48.6 | 82.1 | 44.8 | 71.1 | 18.9 | 34.8 | 45.2 | 73.0 |
| 8388608 | 92.2 | 169.4 | 48.6 | 90.2 | 44.9 | 71.3 | 18.9 | 34.7 | 45.4 | 73.1 |
| 16777216 | 92.3 | 163.6 | 48.7 | 87.1 | 45.0 | 71.3 | 18.9 | 34.3 | 45.4 | 73.2 |

Raw output: `osu-nvhpc261-29558402.out`
