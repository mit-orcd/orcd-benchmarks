# Admin actions for the Rocky 8 containers (node6100-c1 .. node6103-c1)

Items found during the Rocky 8 ROCm 10.2 tests, 2026-12-01 to 2026-12-14. Times are US Eastern (EST). Details of the network items: [`rocky8-network-check.md`](rocky8-network-check.md).

## Needed

| # | item | nodes | why it is needed | suggested fix | our workaround |
|---|---|---|---|---|---|
| 1 | No AMD `libionic` (Pollara user-space verbs provider) in the images. The containers see the 8 Pollara NICs (kernel driver ionic 26.08.17), but the image rdma-core cannot open them | all four | RCCL's default 2-node transport, IB-CAST, calls `ionic_dv_qp_set_gda` from `libionic`; without it, 2-node RCCL fails (`IBV_WC_REM_ACCESS_ERR`) or hangs unless every job sets `NCCL_NET=IB`. UCX `rc_verbs` needs SRQ (`ibv_create_srq() failed: Operation not supported`), so MPI (OSU, rocHPL 16 GPUs) cannot use Pollara. On Ubuntu with AMD's stack, IB-CAST and `rc_verbs` worked (ROCm 7.14, 2026-10) | install AMD `libionic` matching ionic 26.08.17 in the images | upstream rdma-core 66.0 with a PCI-ID match patch (`amd-software/rocky8/rdma-core-66.0`); RCCL with `NCCL_NET=IB` works over the 8 rails. No workaround for MPI over Pollara (UCX `ud_verbs` also times out; it did on Ubuntu too, so `libionic` is not expected to fix UD) |
| 2 | GPU memory access faults in 2-node runs: 45 reports in the RCCL and rocHPL logs of 2026-12-11 and 2026-12-14, all on node6100-c1, none on node6101-c1. Faults hit different collectives and message sizes from run to run, in RCCL kernels and in buffer fills | node6100-c1 | the faults abort 2-node RCCL runs (all_gather, broadcast, all_reduce above 4 GiB) at random. They remained with MPI's UCX disabled (`--mca pml ob1`, 2026-12-14), so the network library is not the likely cause. After one fault (2026-12-11) the node was drained: "Kill task failed (JobId=32536097 StepId=batch)", 3 processes left in the job cgroup | check node6100-c1 now: `dmesg` (amdgpu, RAS), `amd-smi` (RAS/ECC counters, firmware); compare with node6101-c1. After a GPU fault, check for leftover GPU processes before resuming the node | none; results above 4 GiB on 2 nodes are incomplete |
| 3 | No 2-node network for node6102-c1 and node6103-c1 | node6102-c1, node6103-c1 | needed before any 2-node test on these nodes | enable the Pollara links for these nodes | 1-node tests only |
| 4 | `libxpmem.so.0` missing | node6101-c1, node6102-c1, node6103-c1 | the Rocky 8 Open MPI / UCX build links against it; MPI does not start without it | install libxpmem in the images | copied from node6100-c1 (rpm libxpmem-2604.0.2-1) to `amd-software/rocky8/deps/lib64/` (`libxpmem.README` there) |
| 5 | Images differ: rdma-core / libibverbs 2604.0.7 (DOCA) with perftest on node6100-c1; libibverbs 48 without perftest on the others | all four | different user-space RDMA stacks give different behavior per node; node6100-c1 is also the only node with GPU faults (item 2) | use one image on all nodes | own rdma-core 66.0 and perftest on the shared file system, used on all nodes |

## Resolved or optional

| # | item | nodes | why it was needed | suggested fix | our workaround |
|---|---|---|---|---|---|
| 6 | `/dev/kfd` and `/dev/dri/renderD*` were 0660 root:993 on 2026-12-04. Fixed by 2026-12-10 (0666, `logs/rocky8-netcheck/precheck_manual_20261210_1029.txt`) | node6101-c1 | without access no GPU work runs; the 1-node run of 2026-12-04 is invalid (`logs/node6101/invalid-20261204/README.txt`) | keep MODE 0666 across container restarts (udev rule) | reran on 2026-12-11 |
| 7 | No perftest (node6101-c1..node6103-c1) and no `pciutils-devel` | all four | raw RDMA tests (`ib_write_bw`, `ib_write_lat`) | optional: install perftest and pciutils-devel | built pciutils 3.13.0 and perftest ourselves (`logs/rocky8-netcheck/build/`) |
| 8 | `/orcd/data/orcd/022` not mounted on 2026-12-03 15:26 EST (automount failed). Mounted since | node6100-c1, node6101-c1 | all software and results are on this file system | check the automount if it happens again | a waiter job checked the mount every 30 min (`rocky8-rocm10.2/wait_mount_submit.sh`) |
| 9 | ssh between containers fails ("Host key verification failed") | all tested | `mpirun` uses ssh by default to start remote ranks | optional: enable ssh host keys, or keep srun as the supported launch | MPI ranks started through Slurm (mpirun with srun) |
| 10 | node6100-c1 drained on 2026-12-11 20:11 EST after a GPU memory fault (see item 2). Resumed by 2026-12-14 | node6100-c1 | the node is unusable while drained | see item 2 | none |
