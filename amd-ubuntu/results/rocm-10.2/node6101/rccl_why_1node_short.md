#### 5.1.1 Why the 1-node numbers changed

**Main factors for small-message latency in one node:** (1) fixed cost per call (kernel launch, set-up, final sync), which dominates at 8 B-1 KB; (2) algorithm (ring, tree, direct), which sets how many steps and GPU-to-GPU handshakes a call needs; (3) protocol (LL, LL128, Simple); (4) number of channels; (5) implementation path (copy through RCCL buffers, or read peer GPU memory directly); (6) the tuning table that picks algorithm and protocol per size.

**Same in 7.14 and 10.2** (debug logs, rank 0, node6101): channels (112 / 64 / 8); algorithm and protocol where logged (all_reduce 8 B: TREE/LL on both; broadcast: RING/LL up to 64K and RING/SIMPLE at 1M on both); the four 1-node rows of RCCL's gfx950 tuning table (all_reduce, 0 B-2 MB). 10.2 loads three more rows, all for 2 nodes x 8 GPUs (all_reduce, 32-224 MB), so the table does not explain these changes.

**What differs and why:**
- **Implementation path (5):** RCCL 2.32.3 selects a DDA-IPC path for all_reduce, all_gather and alltoall ("impl selected: algo DDA-IPC": all_reduce 205 of rank 0's 218 calls, the other 13 are 8 B calls on the TREE/LL kernel; all_gather and alltoall 169 calls each, the other 49 are 0-byte calls on a "Direct" path). RCCL 2.30.4 (7.14) prints no such lines. With DDA-IPC each GPU reads the other 7 GPUs' buffers directly in one step, instead of passing data around a ring in 7 steps with a handshake each. This is the likely reason all_gather is 23-34% faster (1K-1M) and alltoall 23% faster at 1K and 9% at 1M: with `RCCL_DDA_ENABLE=0` these points are slower than 7.14 (a deduction from the timing; the path was not profiled).
- **DDA-IPC is not faster at every size:** all_reduce 1K is 24% slower and all_reduce 1M 18% slower than 7.14, and alltoall 64K is 12.5% slower (11.7 vs 10.4 µs; with DDA off it is 10.4 µs, the same as 7.14). The logs show which path runs, not why it is slower at these sizes.
- **reduce_scatter, not explained:** 42-70% slower (1K-1M). A later debug run (node6101, 2026-12-01) shows that RCCL 2.32.3 also runs reduce_scatter on DDA-IPC ("ReduceScatter impl selected: algo DDA-IPC"). 7.14 was not in that run. Why it is slower is not known. With `RCCL_DDA_ENABLE=0` it is slower still (86-138% slower than 7.14).
- **Forced `NCCL_ALGO=Ring|Tree NCCL_PROTO=LL` (measured, 2026-12-01 debug run):** on 10.2 the setting turns DDA-IPC off for all_reduce, all_gather and reduce_scatter, which then run ring/tree kernels or the Direct path and take up to 3.9 times the default time. That leaving DDA-IPC causes the extra time is a deduction. Details: [`rccl-lat-1node-rocm10.2-why.md` §3](../rccl-lat-1node-rocm10.2-why.md#3-forced-nccl_algo-settings).
- **Fixed cost per call (1), probably:** sendrecv 8 B (15%), sendrecv 1K (25%) and broadcast 1K (32%) are slower. Channels are the same, broadcast uses the same algorithm and protocol, and the change is about the same with DDA on or off (19%, 22%, 39%), so it points to a higher per-call cost in RCCL 2.32.3 or HIP 7.17 (a deduction, not measured directly).

**Notes:** this is not noise: the three default runs in §5.1 agree within 6.5% of their median at every point (7.14: within 4.8%), while the changes above are 9-70%; the 9% (alltoall 1M) is close to that spread. `RCCL_DDA_ENABLE=0` does not restore 7.14: it falls back to a path more than 10% slower than both versions at 11 of 21 points (in all_reduce, all_gather, reduce_scatter, alltoall), so it cannot show how much DDA explains. Details, same-day timing (2026-11-30 14:14-14:20 EST, node6101) and RCCL's choices: [`rccl-lat-1node-rocm10.2-why.md`](../rccl-lat-1node-rocm10.2-why.md).

| Collective | Size | 7.14 (µs) | 10.2 (µs) | 10.2, DDA off (µs) |
|---|---:|---:|---:|---:|
| sendrecv | 8 | 6.2 | 7.1 | 7.3 |
| sendrecv | 1K | 6.5 | 8.1 | 7.9 |
| all_reduce | 1K | 5.0 | 6.2 | 16.7 |
| all_reduce | 1M | 17.4 | 20.4 | 35.5 |
| all_gather | 1K | 7.8 | 6.0 | 8.8 |
| all_gather | 64K | 8.9 | 6.5 | 10.6 |
| all_gather | 1M | 11.8 | 7.8 | 15.7 |
| reduce_scatter | 1K | 6.0 | 10.2 | 14.3 |
| reduce_scatter | 64K | 7.1 | 11.4 | 15.2 |
| reduce_scatter | 1M | 8.7 | 12.4 | 16.2 |
| broadcast | 1K | 5.8 | 7.6 | 8.0 |
| alltoall | 1K | 7.4 | 5.7 | 8.7 |
| alltoall | 64K | 10.4 | 11.7 | 10.4 |
| alltoall | 1M | 14.1 | 12.9 | 15.6 |
