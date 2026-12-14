# OSU MPI p2p on B200: openmpi/4.1.4 with UCX_NET_DEVICES=mlx5_4:1

- Generated: 2026-11-18 13:01:20 by `analyze-osu-ompi508.py` (job `job-osu-ucxdev.sh`)
- Job 29555458, run 2026-11-18 12:46:28 EST, partition `mit_testing`, no QoS; nodes picked by Slurm: node5502-c1 (other jobs on node: 9), node5600-c1 (other jobs on node: 6)
- 1 rank (1 core) per node, `mpirun -np 2 --map-by ppr:1:node`, host memory; settings per row (default = no UCX/MCA tuning)
- OSU Micro-Benchmarks 7.5-1 built against each module (`../mpi-p2p/install/r8-4.1.4`)
- Max bandwidth: one MPI pair uses one NDR rail, 400 Gb/s = **50 GB/s per direction** (100 GB/s bidirectional). "Close to max" = at least 90% of that.

## Verdict

- default `openmpi/4.1.4`, default settings: **Does not work.** No test completed.
- default `openmpi/4.1.4`, with `UCX_NET_DEVICES=mlx5_4:1`: **Works, close to max bandwidth**: osu_bw peak 49.5 GB/s = 99% of 50 GB/s.

## Results

| Module | Settings | Open MPI | osu_latency 8 B (µs) | osu_bw peak (GB/s) | % of 50 GB/s | osu_bibw peak (GB/s) | % of 100 GB/s | All tests OK |
|---|---|---|---:|---:|---:|---:|---:|---|
| default `openmpi/4.1.4` | default | 4.1.4 | — | — | — | — | — | no |
| default `openmpi/4.1.4` | UCX_NET_DEVICES=mlx5_4:1 | 4.1.4 | 2.02 | 49.5 | 99% | 95.9 | 96% | yes |

OSU reports bandwidth in MB/s (10^6 B/s); shown here as GB/s.

## Failures and preflight

- `ompi414` (default) preflight node5502-c1: libraries OK
- `ompi414` (default) preflight node5600-c1: libraries OK
- `ompi414` (default) osu_latency: [node5502-c1:3352821:0:3352821]       ud_ep.c:278  Fatal: UD endpoint 0x150ec010 to <no debug data>: unhandled timeout error
- `ompi414` (default) osu_bw: [node5600-c1:740812:0:740812]       ud_ep.c:278  Fatal: UD endpoint 0x31309010 to <no debug data>: unhandled timeout error
- `ompi414` (default) osu_bibw: [node5502-c1:3353042:0:3353042]       ud_ep.c:278  Fatal: UD endpoint 0x3b816010 to <no debug data>: unhandled timeout error
- `ompi414` (UCX_NET_DEVICES=mlx5_4:1) preflight node5502-c1: libraries OK
- `ompi414` (UCX_NET_DEVICES=mlx5_4:1) preflight node5600-c1: libraries OK

## Context

With default settings, UCX on B200 also uses the node-local HCAs mlx5_0-3
(100 Gb/s, own subnet manager, same `fe80::` subnet prefix as the NDR fabric),
which cannot reach other nodes, and MPI aborts with `UD endpoint ... unhandled
timeout error` (see `../ompi-5.0.8/report.md`). This test restricts UCX to the
NDR HCA `mlx5_4` with `UCX_NET_DEVICES=mlx5_4:1` in the job script, using the
same `openmpi/4.1.4` module and OSU build; the default row is the control on
the same node pair.

## Bandwidth by message size (GB/s)

| Size (B) | ompi414/default bw | ompi414/default bibw | ompi414/UCX_NET_DEVICES=mlx5_4:1 bw | ompi414/UCX_NET_DEVICES=mlx5_4:1 bibw |
|---:|---:|---:|---:|---:|
| 65536 | — | — | 43.6 | 74.7 |
| 131072 | — | — | 46.6 | 84.3 |
| 262144 | — | — | 48.1 | 92.2 |
| 524288 | — | — | 48.8 | 95.9 |
| 1048576 | — | — | 49.2 | 92.6 |
| 2097152 | — | — | 49.4 | 87.7 |
| 4194304 | — | — | 49.5 | 89.3 |
| 8388608 | — | — | 49.5 | 87.1 |
| 16777216 | — | — | 49.5 | 85.4 |

Raw output: `osu-ucxdev-29555458.out`
