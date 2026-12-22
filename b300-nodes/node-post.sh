#!/bin/bash
# Run at the end of every node5901-c1 job (inside the job, on mit_testing):
#   1. check that the job produced a usable result (compare-nodes.py --check)
#   2. if not, resubmit it ONCE ($RESUBMIT, with RETRY=1); a second failure is only reported
#   3. rebuild the per-benchmark summaries and node-comparison.md (flock: jobs may end together)
# Usage: node-post.sh <kind>    kind: probe gpu-fryer nccl ibwrite cublaslt megatron sweep
DIR=/orcd/data/orcd/022/benchmarks/b300-nodes
cd "$DIR" || exit 1
KIND=$1
LOG=$DIR/slurm-logs/node5901-retries.log
ID=${SLURM_ARRAY_JOB_ID:+${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} = }$SLURM_JOB_ID
if ! python3 compare-nodes.py --check "$KIND" "$SLURM_JOB_ID"; then
   if [ "${RETRY:-0}" = 0 ] && [ -n "$RESUBMIT" ]; then
      echo "$(date '+%F %T') $KIND job $ID: no usable result, resubmitting once" >> "$LOG"
      RETRY=1 eval "$RESUBMIT" >> "$LOG" 2>&1
   else
      echo "$(date '+%F %T') $KIND job $ID: no usable result after the retry; not retrying again" >> "$LOG"
   fi
fi
flock "$DIR/.analyze.lock" bash -c "'$DIR/analyze-all.sh' > /dev/null 2>&1; python3 '$DIR/compare-nodes.py'"
