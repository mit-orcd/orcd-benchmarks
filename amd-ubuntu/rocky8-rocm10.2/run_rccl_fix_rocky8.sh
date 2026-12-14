#!/usr/bin/env bash
# RCCL 2-node all_gather + broadcast on node6100-c1 + node6101-c1 over Pollara (NCCL_NET=IB, 8 ionic rails, GID 1),
# 2026-12-14. Fix for the GPU memory faults ("Memory access fault ... address (nil)" in __amd_rocclr_fillBufferUnAligned)
# of 2026-12-11/14: mpirun without UCX (pml ob1, no osc ucx / coll ucc), so UCX memory hooks are not loaded.
# MPI only starts the ranks; RCCL moves the data over Pollara. Run 1: 8 B..16 GiB. Only if run 1 fails: run 2, 8 B..4 GiB.
# Logs: logs/node6100/rocky8-rocm10.2/2node-rccl-fix/ (driver/CHAIN.txt, rccl/).
set -uo pipefail
A=/orcd/data/orcd/022/benchmarks/amd-ubuntu; SW=/orcd/data/orcd/022/benchmarks/amd-software
RC=$SW/rocky8/rdma-core-66.0; POK=$A/results/rocky8-rocm10.2/netcheck/POLLARA_OK
LOGD=$A/logs/node6100/rocky8-rocm10.2/2node-rccl-fix; mkdir -p "$LOGD/driver"; ST=$LOGD/driver/CHAIN.txt
say() { echo "[$(TZ=America/New_York date '+%F %T %Z')] $*" | tee -a "$ST"; }
export NET_IF=mv0 GPU_LOCKS_HELD=1 SKIP_SSH_CHECK=1 ROCM_STACK=10.2 PMIX_MCA_gds=hash
export OUT_LOGS=$LOGD OUT_RESULTS=$LOGD/results HOSTS="node6100-c1 node6101-c1" PEER=node6101-c1
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
source "$A/common/env.sh"
export LD_LIBRARY_PATH=$RC/lib64:$SW/rocky8/deps/lib64:$LD_LIBRARY_PATH
export IB_HCA=$(paste -sd, "$POK") GID=1 EXTRA_ENV="NCCL_NET=IB"
export EXTRA_MPI="--mca pml ob1 --mca osc ^ucx --mca coll ^ucc,hcoll"
export COLLECTIVES="all_gather broadcast" PPN_LIST=8
say "start job ${SLURM_JOB_ID:-none}: IB_HCA=$IB_HCA EXTRA_ENV=$EXTRA_ENV EXTRA_MPI=$EXTRA_MPI"
ok() { local d; d=$(cat "$LOG_ROOT/rccl/CURRENT_2NODE_DIR.txt"); grep -a -q "via NET/IB" "$d"/nccl_info_*.log || { say "not on NET/IB: $d"; return 1; }
  ! grep -aE "^(all_gather|broadcast) " "$d/rccl_summary.txt" | grep -qvE " rc=0$"; }
for MAXB in 16G 4G; do
  say "run MAX_BYTES=$MAXB start"
  MAX_BYTES=$MAXB OUT_TAG=fix_$MAXB bash "$A/rccl-tests/run-rccl-2node.sh" > "$LOGD/driver/run_$MAXB.log" 2>&1
  d=$(cat "$LOG_ROOT/rccl/CURRENT_2NODE_DIR.txt"); say "run MAX_BYTES=$MAXB done: $(grep -aE '^(all_gather|broadcast|transport)' "$d/rccl_summary.txt" | tr -s ' ' | tr '\n' ';')"
  say "memory faults: $(grep -a -c 'Memory access fault' "$d"/*_ppn8_np16.log | tr '\n' ' ')"
  ok && { say "PASS at MAX_BYTES=$MAXB"; break; }
  say "FAIL at MAX_BYTES=$MAXB"
done
say "DONE"
