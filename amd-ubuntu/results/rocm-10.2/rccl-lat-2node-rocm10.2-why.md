# Why 2-node all_reduce latency differs between ROCm 7.14 and 10.2 (MI355X)

node6100 + node6101, 2 nodes × 8 MI355X, 8 RoCE rails (RCCL NET/IB). Run dir: pending. Script: [`../../rocm-10.2/run_rccl_why_2node.sh`](../../rocm-10.2/run_rccl_why_2node.sh). Question from [`rocm10.2-vs-rocm7.14.md`](rocm10.2-vs-rocm7.14.md) §5.2: does 2-node all_reduce latency differ between the two versions, and is RCCL's default correct across nodes? Here both versions run the same settings, back to back.

**pending: 2-node tests not run yet.** node6100 is held back (since 2026-11-30), so `rocm-10.2/run_all_node6100.sh` (stage 3 runs `run_rccl_why_2node.sh`) has not started; `logs/node6100/rocm10.2/` holds only an empty `slurm/` directory.

## Answer

pending: 2-node tests not run yet.

## 1. Latency (time per call, µs, out-of-place, lower is better)

rccl-tests all_reduce, 1000 iterations + 100 warm-up, no data check, NUMA-bound ranks; one run per column. Change = (10.2 − 7.14) / 7.14, so a negative number means 10.2 is faster.

| Size | default, 7.14 | default, 10.2 | Change | `NCCL_PROTO=LL128`, 7.14 | `NCCL_PROTO=LL128`, 10.2 | Change | `NCCL_ALGO=Tree NCCL_PROTO=LL`, 7.14 | `NCCL_ALGO=Tree NCCL_PROTO=LL`, 10.2 | Change | `NCCL_ALGO=Ring NCCL_PROTO=LL`, 7.14 | `NCCL_ALGO=Ring NCCL_PROTO=LL`, 10.2 | Change | `RCCL_DDA_ENABLE=0`, 10.2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 1K | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 8K | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 64K | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 256K | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 1M | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |

## 2. Correctness (data check on, 20 iterations, 8 B to 1 MB)

| Setting | 7.14: sizes with wrong results | 10.2: sizes with wrong results |
|---|---|---|
| default | pending | pending |
| `NCCL_PROTO=LL128` | pending | pending |
| `NCCL_ALGO=Tree NCCL_PROTO=LL` | pending | pending |
| `NCCL_ALGO=Ring NCCL_PROTO=LL` | pending | pending |
| `RCCL_DDA_ENABLE=0` | not planned | pending |

## 3. What RCCL picks by default (debug run, rank 0)

`NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,TUNING,COLL`, 2 iterations.

| Size | 7.14 | 10.2 |
|---:|---|---|
| 8 | pending | pending |
| 1K | pending | pending |
| 8K | pending | pending |
| 64K | pending | pending |
| 256K | pending | pending |
| 1M | pending | pending |
