# Which IB HCAs UCX picks: nvhpc/26.1 HPC-X OpenMPI on B200 (default settings)

- Job 29559737 (`../../job-osu-nvhpc261-devs.sh`), 2026-11-18, node5502-c1 + node5601-c1 (picked by Slurm), 1 core + 1 B200 per node, `--bind-to none`, HPC-X 2.25.1 (UCX 1.21.0), no `UCX_NET_DEVICES`, `UCX_PROTO_INFO=y`. Raw log: `devs-29559737.out`.

| Test | HCAs UCX selected (lines in UCX protocol table) | Result |
|---|---|---|
| osu_latency, host buffers | **mlx5_0** (14) for small/eager messages, mlx5_4 (12) | **crash**: `ud_ep.c:298 Fatal: UD endpoint ... unhandled timeout error` |
| osu_bw, host buffers | **mlx5_0** (14), mlx5_4 (12) | **crash**, same error |
| osu_latency, GPU buffers (`-d cuda D D`) | mlx5_4 (110), mlx5_7 (110) | OK, 8 B 10.5 µs |
| osu_bw, GPU buffers | mlx5_4 (109), mlx5_7 (110) | OK, 4 MiB 42.2 GB/s |

Conclusion: HPC-X UCX **does** pick the node-local HCA mlx5_0 with default settings.
For host buffers UCX ranks HCAs by distance to the process's CPU, so whether
mlx5_0 is chosen depends on which core Slurm gives the rank. Job 29558402
(node5502-c1 + node5600-c1) happened to avoid it and worked; this job did not and
crashed with the same UD timeout as `openmpi/4.1.4`. For GPU buffers UCX ranks
HCAs by distance to the GPU and chose NDR HCAs (mlx5_4/7), which is why the
CUDA-aware runs worked.

So the nvhpc/26.1 MPI needs the same workaround as the other modules on B200:
`UCX_NET_DEVICES=mlx5_4:1,mlx5_7:1,mlx5_8:1,mlx5_9:1,mlx5_10:1,mlx5_13:1,mlx5_14:1,mlx5_15:1`
(all 8 NDR HCAs, so UCX can still pick the one closest to the GPU), or the
admin-side fix for mlx5_0-3.
