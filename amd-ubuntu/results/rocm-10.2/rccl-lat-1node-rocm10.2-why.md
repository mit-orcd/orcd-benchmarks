# Why RCCL latency inside one node changed from ROCm 7.14 to 10.2 (MI355X)

node6101, 8× MI355X, one node (XGMI only). node6100 is held back (no ROCm 10.2 job ran on it), so this ran on node6101, the node of all ROCm 10.2 1-node tests, 2026-11-30 14:14-14:20 EST. Run dir: `logs/node6101/rocm10.2/rccl/why_1node_20261130_191439` (7.14 timing run: `logs/node6101/rocm7.14/rccl/rccl_2node_why1n_default_20261130_191640`). Script: [`../../rocm-10.2/run_rccl_why_1node.sh`](../../rocm-10.2/run_rccl_why_1node.sh). Question from [`rocm10.2-vs-rocm7.14.md`](rocm10.2-vs-rocm7.14.md) §5.1: are the changes of up to 67% noise between runs, or did RCCL change how it runs these collectives?

## Answer

**The changes are real.** RCCL 2.32.3 runs all_reduce (except 8 B), all_gather, reduce_scatter and alltoall through a DDA-IPC path; RCCL 2.30.4 (7.14) logs no such path for all_reduce, all_gather and alltoall (reduce_scatter not logged on 7.14). sendrecv 8 B and 1K and broadcast 1K changed separately (fixed cost per call, probably). Why reduce_scatter is slower is not known. Forcing `NCCL_ALGO` on 10.2 turns DDA-IPC off (§3).

**Main factors for small-message latency in one node:** (1) fixed cost per call (kernel launch, set-up, final sync), which dominates at 8 B-1 KB; (2) algorithm (ring, tree, direct), which sets how many steps and GPU-to-GPU handshakes a call needs; (3) protocol (LL, LL128, Simple); (4) number of channels; (5) implementation path (copy through RCCL buffers, or read peer GPU memory directly); (6) the tuning table that picks algorithm and protocol per size.

**Same in 7.14 and 10.2** (debug logs, rank 0, node6101): channels (112 / 64 / 8); algorithm and protocol where logged (all_reduce 8 B: TREE/LL on both; broadcast: RING/LL up to 64K and RING/SIMPLE at 1M on both); the four 1-node rows of RCCL's gfx950 tuning table (all_reduce, 0 B-2 MB). 10.2 loads three more rows, all for 2 nodes x 8 GPUs (all_reduce, 32-224 MB), so the table does not explain these changes.

**What differs and why:**
- **Implementation path (5):** RCCL 2.32.3 selects a DDA-IPC path for all_reduce, all_gather and alltoall ("impl selected: algo DDA-IPC": all_reduce 205 of rank 0's 218 calls, the other 13 are 8 B calls on the TREE/LL kernel; all_gather and alltoall 169 calls each, the other 49 are 0-byte calls on a "Direct" path). RCCL 2.30.4 (7.14) prints no such lines. With DDA-IPC each GPU reads the other 7 GPUs' buffers directly in one step, instead of passing data around a ring in 7 steps with a handshake each. This is the likely reason all_gather is 23-34% faster (1K-1M) and alltoall 23% faster at 1K and 9% at 1M: with `RCCL_DDA_ENABLE=0` these points are slower than 7.14 (a deduction from the timing; the path was not profiled).
- **DDA-IPC is not faster at every size:** all_reduce 1K is 24% slower and all_reduce 1M 18% slower than 7.14, and alltoall 64K is 12.5% slower (11.7 vs 10.4 µs; with DDA off it is 10.4 µs, the same as 7.14). The logs show which path runs, not why it is slower at these sizes.
- **reduce_scatter, not explained:** 42-70% slower (1K-1M). Path measured in a later debug run (node6101, 2026-12-01, `logs/node6101/recheck/run_20261201_155251/p2_rccl/rocm10.2/default/reduce_scatter`, 8 B–4 MB): RCCL 2.32.3 logs "ReduceScatter impl selected: algo DDA-IPC" 193 times in one rank's log, and "RCCL DIRECT REDUCE-SCATTER disabled due to PXN being disabled" 49 times. 7.14 was not in that run. Why reduce_scatter is slower than 7.14 is not known. With `RCCL_DDA_ENABLE=0` it is slower still (86-138% slower than 7.14).
- **Fixed cost per call (1), probably:** sendrecv 8 B (15%), sendrecv 1K (25%) and broadcast 1K (32%) are slower. Channels are the same, broadcast uses the same algorithm and protocol, and the change is about the same with DDA on or off (19%, 22%, 39%), so it points to a higher per-call cost in RCCL 2.32.3 or HIP 7.17 (a deduction, not measured directly).

**Notes:**
- Not noise: the three default runs in §5.1 of [`rocm10.2-vs-rocm7.14.md`](rocm10.2-vs-rocm7.14.md) agree within 6.5% of their median on 10.2 and within 4.8% on 7.14 (both node6101). The changes are 9-70%; the 9% (alltoall 1M) is close to that spread. The same-day timing in §1 changes at the same points in the same direction. Two more 10.2 runs on node6101 (2026-12-01) repeat the default times within 3.4% at 64 B–4M.
- `RCCL_DDA_ENABLE=0` does not restore 7.14. It falls back to a path more than 10% slower than both versions at 11 of 21 points (in all_reduce, all_gather, reduce_scatter, alltoall), so it cannot show how much DDA explains.

## 1. Timing, same day (time per call, µs, out-of-place, lower is better)

rccl-tests, 1000 iterations + 100 warm-up, no data check, NUMA-bound ranks; one run per column, back to back. Change = (7.14 − 10.2) / 7.14: negative = 10.2 slower (worse), positive = 10.2 faster (better).

| Collective | Size | DDA on 10.2 | 7.14 | 10.2 | 10.2, `RCCL_DDA_ENABLE=0` | 10.2 vs 7.14 | DDA off vs 7.14 |
|---|---:|---|---:|---:|---:|---:|---:|
| sendrecv | 8 | no | 6.2 | 7.1 | 7.3 | -15.3% | -18.7% |
| sendrecv | 1K | no | 6.5 | 8.1 | 7.9 | -24.6% | -22.0% |
| sendrecv | 64K | no | 13.4 | 13.9 | 13.8 | -3.6% | -2.8% |
| sendrecv | 1M | no | 29.5 | 29.9 | 29.8 | -1.0% | -1.0% |
| all_reduce | 8 | yes | 14.8 | 15.0 | 15.5 | -1.5% | -4.7% |
| all_reduce | 1K | yes | 5.0 | 6.2 | 16.7 | -23.8% | -234.4% |
| all_reduce | 64K | yes | 6.5 | 6.5 | 23.9 | 0.0% | -267.0% |
| all_reduce | 1M | yes | 17.4 | 20.4 | 35.5 | -17.6% | -104.8% |
| all_gather | 1K | yes | 7.8 | 6.0 | 8.8 | +22.8% | -13.5% |
| all_gather | 64K | yes | 8.9 | 6.5 | 10.6 | +27.1% | -18.3% |
| all_gather | 1M | yes | 11.8 | 7.8 | 15.7 | +33.9% | -33.2% |
| reduce_scatter | 1K | yes (2026-12-01 debug run) | 6.0 | 10.2 | 14.3 | -70.2% | -137.6% |
| reduce_scatter | 64K | yes (2026-12-01 debug run) | 7.1 | 11.4 | 15.2 | -60.3% | -114.6% |
| reduce_scatter | 1M | yes (2026-12-01 debug run) | 8.7 | 12.4 | 16.2 | -42.0% | -85.5% |
| broadcast | 8 | no | 6.2 | 6.5 | 6.5 | -4.0% | -4.7% |
| broadcast | 1K | no | 5.8 | 7.6 | 8.0 | -32.3% | -39.1% |
| broadcast | 64K | no | 15.2 | 15.8 | 15.7 | -3.7% | -3.0% |
| broadcast | 1M | no | 41.7 | 39.0 | 39.2 | +6.7% | +6.0% |
| alltoall | 1K | yes | 7.4 | 5.7 | 8.7 | +23.3% | -16.6% |
| alltoall | 64K | yes | 10.4 | 11.7 | 10.4 | -12.5% | -0.1% |
| alltoall | 1M | yes | 14.1 | 12.9 | 15.6 | +8.8% | -10.5% |

## 2. What RCCL picks (debug runs, rank 0)

`NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,TUNING,COLL,ENV`, 8 B to 1 MB, 5 iterations; separate from the timing runs because debug output slows every call.

| Collective | Stack | Channels (coll / p2p / p2p per peer) | Implementation lines | DDA path by size | Algo/proto lines |
|---|---|---|---|---|---|
| sendrecv | 7.14 | 112 / 64 / 8 | none | none | not logged |
| sendrecv | 10.2 | 112 / 64 / 8 | none | none | not logged |
| all_reduce | 7.14 | 112 / 64 / 8 | none | none | 8: TREE/LL |
| all_reduce | 10.2 | 112 / 64 / 8 | DDA-IPC ×205 | yes, sizes not logged | 8: TREE/LL |
| all_gather | 7.14 | 112 / 64 / 8 | none | none | not logged |
| all_gather | 10.2 | 112 / 64 / 8 | DDA-IPC ×169, Direct ×49 | yes, sizes not logged | not logged |
| broadcast | 7.14 | 112 / 64 / 8 | none | none | 8: RING/LL; 1K: RING/LL; 64K: RING/LL; 1M: RING/SIMPLE |
| broadcast | 10.2 | 112 / 64 / 8 | none | none | 8: RING/LL; 1K: RING/LL; 64K: RING/LL; 1M: RING/SIMPLE |
| alltoall | 7.14 | 112 / 64 / 8 | none | none | not logged |
| alltoall | 10.2 | 112 / 64 / 8 | DDA-IPC ×169, Direct ×49 | yes, sizes not logged | not logged |

Both versions load RCCL's gfx950 tuning table: 7.14 from `share/rccl/tuner/rccl_tuner_gfx950.csv` (4 rows), 10.2 from a copy built into `librccl` (`<embedded>/rccl_tuner_gfx950.csv`, 7 rows). The 4 rows for 1 node x 8 GPUs (all_reduce, 0 B-2 MB) are the same in both. The 3 rows only in 10.2 are for 2 nodes x 16 ranks (all_reduce, 32-52 MB, 52-112 MB, 112-224 MB), so the table does not explain these 1-node changes.

`RCCL_DDA_ENABLE` and related settings (`RCCL_DDA_THRESHOLD`, `RCCL_DDA_LL_*`, `RCCL_DDA_LL128_*`) exist in RCCL 2.32.3 (strings in `librccl.so.1`). 7.14's `librccl.so.1` (RCCL 2.30.4) also contains `RCCL_DDA_ENABLE` and `RCCL_DDA_THRESHOLD`, but no `RCCL_DDA_LL*` strings, and it logs no DDA lines (none of the collectives). The 2.32.3 strings include `RCCL_DDA_LL128_AG_THREADS`, `RCCL_DDA_LL128_AR_THREADS`, `RCCL_DDA_LL128_A2A_THREADS` and `RCCL_DDA_LL128_RS_THREADS`. The 2026-12-01 debug run confirms a DDA-IPC path for reduce_scatter (§1, reduce_scatter bullet).

## 3. Forced `NCCL_ALGO` settings

**On 10.2, `NCCL_ALGO=Ring` or `Tree` (with `NCCL_PROTO=LL`) turns DDA-IPC off for all_reduce, all_gather and reduce_scatter (measured).** These collectives then take up to 3.9 times the default time (timing: [`node6101/rccl_lat_1node.md`](node6101/rccl_lat_1node.md)).

Debug run: node6101, 2026-12-01, `logs/node6101/recheck/run_20261201_155251/p2_rccl/rocm10.2/{ringll,treell}`, `NCCL_DEBUG=INFO`, 8 B–4 MB, 5 iterations. Counts are lines in one rank's log.

| Collective | Default (DDA-IPC) | `NCCL_ALGO=Ring NCCL_PROTO=LL` | `NCCL_ALGO=Tree NCCL_PROTO=LL` |
|---|---|---|---|
| all_reduce | "impl selected: algo DDA-IPC" (§2) | "Taking kernel-based collective path" ×242; RING/LL at every size | TREE/LL at every size |
| all_gather | "impl selected: algo DDA-IPC" (§2) | "AllGather impl selected: algo Direct" ×242 | same as Ring/LL |
| reduce_scatter | "impl selected: algo DDA-IPC" ×193 | RING/LL at every size | RING/SIMPLE at every size; "Optimal algorithm is not found in collCostTable, Setting it a default" ×193 |

- **Measured:** the setting replaces the DDA-IPC path with RCCL's ring/tree kernels (all_reduce, reduce_scatter) or the Direct path (all_gather).
- **Measured:** Tree/LL reduce_scatter runs RING/SIMPLE, not TREE/LL.
- **Deduction:** leaving DDA-IPC causes the extra time. The Ring/LL times match the `RCCL_DDA_ENABLE=0` times of §1 within 3% at 8 of 9 points (all_gather and reduce_scatter 1K, 64K, 1M; all_reduce 64K, 1M). They do not match at all_reduce 1K (21.5 vs 16.7 µs).
- **Deduction:** Tree/LL reduce_scatter (23.6–37.5 µs) is slower than Ring/LL (13.9–30.9 µs) because it runs RING/SIMPLE.

## 4. Debug lines only one version prints (rank 0, numbers replaced by #)

### sendrecv

Only in 10.2:
```
  218  Launch P#P kernel: gridDim.x=# blockDim.x=# (p#pnChannels=#, p#pnChannelsPerPeer=#, nChannels=#, nWorkBatches=#)
  121  RCCL P#P SendRecv protocol=LL dir=recv bytes=# nChannels=#
  121  RCCL P#P SendRecv protocol=LL dir=send bytes=# nChannels=#
   97  RCCL P#P SendRecv protocol=Simple dir=recv bytes=# nChannels=#
   97  RCCL P#P SendRecv protocol=Simple dir=send bytes=# nChannels=#
    4  Send: opCount f# sendbuff (nil) recvbuff #x# acc (nil) count # datatype # op # root # comm #x# [nranks=#] stream #x# task # globalrank #
    4  Send: opCount #b# sendbuff (nil) recvbuff #x# acc (nil) count # datatype # op # root # comm #x# [nranks=#] stream #x# task # globalrank #
    4  Recv: opCount #c# sendbuff (nil) recvbuff #x# acc (nil) count # datatype # op # root # comm #x# [nranks=#] stream #x# task # globalrank #
    4  Send: opCount #e# sendbuff (nil) recvbuff #x# acc (nil) count # datatype # op # root # comm #x# [nranks=#] stream #x# task # globalrank #
    4  Recv: opCount #f# sendbuff (nil) recvbuff #x# acc (nil) count # datatype # op # root # comm #x# [nranks=#] stream #x# task # globalrank #
```

Only in 7.14:
```
    2  (IB-CAST) AINIC detected: QP scheduler disabled by default (set NCCL_IB_QP_SCHED_ENABLE=# or NCCL_NET=ib-cast to override)
    2  Found /sys/memory_peers/amdkfd/version
    1  ncclOsDlopen(libnccl-env.so) failed: libnccl-env.so: cannot open shared object file: No such file or directory
    1  ENV/Plugin: Could not find: libnccl-env.so
    1  Kernel version #.#
    1  Skipping /proc/config.gz (zcat available, file not found)
    1  RCCL version : #.#.#-HEAD:#b#ab#
    1  ncclOsDlopen(librccl-net.so) failed: librccl-net.so: cannot open shared object file: No such file or directory
    1  NET/IB : AINIC RoCEv# optimizations enabled: CTS Inline Data: Enabled; CTS Offload: Enabled; IB Use Inline: enabled; GDR Flush: disabled
    1  ncclOsDlopen(libnccl-gin.so) failed: libnccl-gin.so: cannot open shared object file: No such file or directory
```

### all_reduce

Only in 10.2:
```
  218  rcclSelectAllReduce: graph=# symkRequested=# symSuppressedByMax=# symEligible=# symMaxR#=#
  205  AllReduce impl selected: algo DDA-IPC
   13  AR CE-registered disqualified: ceAvailable=#(graphAllowed=# bufOk=# opOk=# countDiv=# archEnabled=#) ceRegInWindow=# hasSysmem=# CTAPolicy=# force=#
   13  Taking kernel-based collective path
   13  Config minCTAs=# is ignored because value out of bound min/max=[#, #]
   13  Config maxCTAs=# is ignored because value out of bound min/max=[#, #]
   13  Config nvlsCTAs=# is ignored because value out of bound min/max=[#, #]
   13  AllReduce: # Bytes -> Algo TREE proto LL channel{Lo..Hi}={#..#} cgaClusterSize #
   13  Launch COLL kernel: gridDim.x=# blockDim.x=# (p#pnChannels=#, p#pnChannelsPerPeer=#, nChannels=#, nWorkBatches=#)
    2  Found peer memory client /sys/memory_peers/amdkfd
```

Only in 7.14:
```
   13  AllReduce: # Bytes -> Algo TREE proto LL channel{Lo..Hi}={#..#}
    2  (IB-CAST) AINIC detected: QP scheduler disabled by default (set NCCL_IB_QP_SCHED_ENABLE=# or NCCL_NET=ib-cast to override)
    2  Found /sys/memory_peers/amdkfd/version
    1  ncclOsDlopen(libnccl-env.so) failed: libnccl-env.so: cannot open shared object file: No such file or directory
    1  ENV/Plugin: Could not find: libnccl-env.so
    1  Kernel version #.#
    1  Skipping /proc/config.gz (zcat available, file not found)
    1  RCCL version : #.#.#-HEAD:#b#ab#
    1  ncclOsDlopen(librccl-net.so) failed: librccl-net.so: cannot open shared object file: No such file or directory
    1  NET/IB : AINIC RoCEv# optimizations enabled: CTS Inline Data: Enabled; CTS Offload: Enabled; IB Use Inline: enabled; GDR Flush: disabled
```

### all_gather

Only in 10.2:
```
  169  AllGather impl selected: algo DDA-IPC
   49  AG CE-scratch disqualified: ceScratch=# hasSysmem=# ddaScratch=#x# totalBytes=# ddaScratchBytes=# forceCeScratch=# agCeNonRegWindow=#
   49  AG CE-registered disqualified: ceAvailable=# hasSysmem=# symEligible=# ceRegWindow=#
   49  AllGather impl selected: algo Direct
   49  RCCL DIRECT ALLGATHER count = #, msgSize = #, comm = #x#, stream = #x#, rank = #, sendbuff = #x#, recvbuff = #x#
    2  Found peer memory client /sys/memory_peers/amdkfd
    2  Broadcast |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |   
    2  Reduce |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #
    2  ReduceScatter |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# 
    2  Broadcast |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |
```

Only in 7.14:
```
   49  AllGather: opCount # sendbuff #x# recvbuff #x# acc (nil) count # datatype # op # root # comm #x# [nranks=#] stream #x# task # globalrank #
    2  (IB-CAST) AINIC detected: QP scheduler disabled by default (set NCCL_IB_QP_SCHED_ENABLE=# or NCCL_NET=ib-cast to override)
    2  Found /sys/memory_peers/amdkfd/version
    1  ncclOsDlopen(libnccl-env.so) failed: libnccl-env.so: cannot open shared object file: No such file or directory
    1  ENV/Plugin: Could not find: libnccl-env.so
    1  Kernel version #.#
    1  Skipping /proc/config.gz (zcat available, file not found)
    1  RCCL version : #.#.#-HEAD:#b#ab#
    1  ncclOsDlopen(librccl-net.so) failed: librccl-net.so: cannot open shared object file: No such file or directory
    1  NET/IB : AINIC RoCEv# optimizations enabled: CTS Inline Data: Enabled; CTS Offload: Enabled; IB Use Inline: enabled; GDR Flush: disabled
```

### broadcast

Only in 10.2:
```
  218  Taking kernel-based collective path
  218  Config minCTAs=# is ignored because value out of bound min/max=[#, #]
  218  Config maxCTAs=# is ignored because value out of bound min/max=[#, #]
  218  Config nvlsCTAs=# is ignored because value out of bound min/max=[#, #]
  218  Launch COLL kernel: gridDim.x=# blockDim.x=# (p#pnChannels=#, p#pnChannelsPerPeer=#, nChannels=#, nWorkBatches=#)
  193  Broadcast: # Bytes -> Algo RING proto LL channel{Lo..Hi}={#..#} cgaClusterSize #
   25  Broadcast: # Bytes -> Algo RING proto SIMPLE channel{Lo..Hi}={#..#} cgaClusterSize #
    5  Broadcast: opCount e# sendbuff #x# recvbuff #x# acc (nil) count # datatype # op # root # comm #x# [nranks=#] stream #x# task # globalrank #
    5  Broadcast: opCount f# sendbuff #x# recvbuff #x# acc (nil) count # datatype # op # root # comm #x# [nranks=#] stream #x# task # globalrank #
    5  Broadcast: opCount #a# sendbuff #x# recvbuff #x# acc (nil) count # datatype # op # root # comm #x# [nranks=#] stream #x# task # globalrank #
```

Only in 7.14:
```
  193  Broadcast: # Bytes -> Algo RING proto LL channel{Lo..Hi}={#..#}
   25  Broadcast: # Bytes -> Algo RING proto SIMPLE channel{Lo..Hi}={#..#}
    9  Broadcast: opCount #b sendbuff #x# recvbuff #x# acc (nil) count # datatype # op # root # comm #x# [nranks=#] stream #x# task # globalrank #
    9  Broadcast: opCount #d sendbuff #x# recvbuff #x# acc (nil) count # datatype # op # root # comm #x# [nranks=#] stream #x# task # globalrank #
    9  Broadcast: opCount #f sendbuff #x# recvbuff #x# acc (nil) count # datatype # op # root # comm #x# [nranks=#] stream #x# task # globalrank #
    2  (IB-CAST) AINIC detected: QP scheduler disabled by default (set NCCL_IB_QP_SCHED_ENABLE=# or NCCL_NET=ib-cast to override)
    2  Found /sys/memory_peers/amdkfd/version
    1  ncclOsDlopen(libnccl-env.so) failed: libnccl-env.so: cannot open shared object file: No such file or directory
    1  ENV/Plugin: Could not find: libnccl-env.so
    1  Kernel version #.#
```

### alltoall

Only in 10.2:
```
  169  AlltoAll impl selected: algo DDA-IPC
   49  A#A CE-registered disqualified: CTAPolicy=# hasSysmem=# ceAvailable=#
   49  AlltoAll impl selected: algo Direct
    2  Found peer memory client /sys/memory_peers/amdkfd
    2  Broadcast |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |   
    2  Reduce |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #
    2  ReduceScatter |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# 
    2  Broadcast |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |
    2  Reduce |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |
    2  ReduceScatter |     #.#/   #.# |     #.#/   #.# |     #.#/   #.# |
```

Only in 7.14:
```
    2  (IB-CAST) AINIC detected: QP scheduler disabled by default (set NCCL_IB_QP_SCHED_ENABLE=# or NCCL_NET=ib-cast to override)
    2  Found /sys/memory_peers/amdkfd/version
    1  ncclOsDlopen(libnccl-env.so) failed: libnccl-env.so: cannot open shared object file: No such file or directory
    1  ENV/Plugin: Could not find: libnccl-env.so
    1  Kernel version #.#
    1  Skipping /proc/config.gz (zcat available, file not found)
    1  RCCL version : #.#.#-HEAD:#b#ab#
    1  ncclOsDlopen(librccl-net.so) failed: librccl-net.so: cannot open shared object file: No such file or directory
    1  NET/IB : AINIC RoCEv# optimizations enabled: CTS Inline Data: Enabled; CTS Offload: Enabled; IB Use Inline: enabled; GDR Flush: disabled
    1  ncclOsDlopen(libnccl-gin.so) failed: libnccl-gin.so: cannot open shared object file: No such file or directory
```

