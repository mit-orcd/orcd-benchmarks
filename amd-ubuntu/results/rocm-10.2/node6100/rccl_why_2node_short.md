#### 5.2.1 Why the 2-node numbers changed

**pending: 2-node tests not run yet.** node6100 is held back (since 2026-11-30), so the 2-node latency runs and the 2-node "why" runs (`rocm-10.2/run_rccl_why_2node.sh`, stage 3 of `rocm-10.2/run_all_node6100.sh`) have not started.

**Main factors for small-message latency across 2 nodes:** the same as in one node (fixed cost per call, algorithm, protocol, channels, tuning table), plus the network: the NIC and the switch hop between nodes (8 RoCE rails), and RCCL's CPU proxy thread that drives the network sends.

**Same in 7.14 and 10.2:** pending: 2-node tests not run yet.

**What differs and why:** pending: 2-node tests not run yet.

**Details (all_reduce checks):** pending: 2-node tests not run yet (default algorithm and protocol per size, data check with the default setting and with Tree/LL forced, both versions at the same setting, `RCCL_DDA_ENABLE=0`).

Same-day runs with the same settings on both versions, correctness checks and RCCL's choices: [`rccl-lat-2node-rocm10.2-why.md`](../rccl-lat-2node-rocm10.2-why.md) (pending).
