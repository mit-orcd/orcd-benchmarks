**pending: 2-node tests not run yet.** The 2-node all_reduce check runs (10 RCCL settings, data check on, 100 iterations) and the setting choice need node6100 + node6101. node6100 is held back (since 2026-11-30), so `rocm-10.2/run_all_node6100.sh` (stage 2, `run_2node_fix_rocm10.2.sh`) has not started; `logs/node6100/rocm10.2/` holds only an empty `slurm/` directory. No setting is chosen yet for ROCm 10.2.

| RCCL setting | sizes with wrong results | 8 | 1K | 32K | 64K | 256K | 1M | 4M |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| default | pending | pending | pending | pending | pending | pending | pending | pending |
| `NCCL_NET=IB` | pending | pending | pending | pending | pending | pending | pending | pending |
| `NCCL_ALGO=Ring` | pending | pending | pending | pending | pending | pending | pending | pending |
| `NCCL_ALGO=Tree` | pending | pending | pending | pending | pending | pending | pending | pending |
| `NCCL_PROTO=Simple` | pending | pending | pending | pending | pending | pending | pending | pending |
| `NCCL_PROTO=LL` | pending | pending | pending | pending | pending | pending | pending | pending |
| `NCCL_PROTO=LL128` | pending | pending | pending | pending | pending | pending | pending | pending |
| `RCCL_MSCCLPP_ENABLE=0` | pending | pending | pending | pending | pending | pending | pending | pending |
| `RCCL_MSCCL_ENABLE=0` | pending | pending | pending | pending | pending | pending | pending | pending |
| `NCCL_ALGO=Ring NCCL_PROTO=LL` | pending | pending | pending | pending | pending | pending | pending | pending |
