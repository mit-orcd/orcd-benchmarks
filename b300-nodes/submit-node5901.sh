#!/bin/bash
# Run the same single-node B300 tests as on node5900-c1 on a new node (default
# node5901-c1), all in Slurm on mit_testing, and build node-comparison.md.
# No dependencies between the benchmark jobs (all --exclusive on the one node, so
# Slurm runs them back to back, short tests first). Every job ends with node-post.sh:
# check its result, resubmit once on failure, rebuild node-comparison.md. A last
# small CPU job (afterany) rebuilds the report once more at the end.
# Usage: ./submit-node5901.sh [node]
DIR=/orcd/data/orcd/022/benchmarks/b300-nodes
cd "$DIR" || exit 1
NODE=${1:-node5901-c1}
mkdir -p slurm-logs out-ibwrite out-gpu-fryer out-nccl-1node output-megatron output-max-sweep
LOG=slurm-logs/submit-node5901-$(date +%Y%m%d-%H%M%S).log
IDS=()

sub () {  # label, then the sbatch command (also used as the one retry)
   local label=$1; shift
   local cmd="cd $DIR && $*"
   local id
   id=$(RESUBMIT="$cmd" bash -c "$cmd")
   echo "$label: job $id" | tee -a "$LOG"
   IDS+=("${id%%;*}")
}
G="-p mit_testing -w $NODE -N 1 --exclusive --parsable --export=ALL"

export NODE_POST=probe;   sub probe     "sbatch $G -J probe-b300 job-probe.sh"
unset NODE_POST
sub gpu-fryer "sbatch $G --gpus-per-node=b300:8 --mem=80GB -t 60 -J gpu-fryer-$NODE -o slurm-logs/%x-%J.out --wrap \"cd $DIR && ./run-gpu-fryer.sh 300; ./node-post.sh gpu-fryer\""
sub nccl      "sbatch $G --gpus-per-node=b300:8 --mem=80GB -t 60 -J nccl-1node-$NODE -o slurm-logs/%x-%J.out --wrap \"cd $DIR && ./run-nccl-1node.sh all ''; ./node-post.sh nccl\""
export NODE_POST=ibwrite; sub ibwrite   "sbatch $G -J ibwrite-1node job-ibwrite-1node.sh"
unset NODE_POST
# arrays: one task at a time (%1); the retry of a task resubmits that one index
IDS+=($(sbatch $G --array=1-7%1 job-node-cublaslt.sh | tee >(sed 's/^/cuBLASLt array 1-7: job /' >> "$LOG")))
IDS+=($(sbatch $G --array=1-8%1  -t 05:00:00 --mem=200GB -J n5901-meg-ref   job-node-megatron.sh ref   | tee >(sed 's/^/Megatron ref array 1-8: job /' >> "$LOG")))
IDS+=($(sbatch $G --array=1-30%1 -t 00:45:00 --mem=0     -J n5901-meg-sweep job-node-megatron.sh sweep | tee >(sed 's/^/Megatron sweep array 1-30: job /' >> "$LOG")))
DEP=$(IFS=:; echo "${IDS[*]}")
F=$(sbatch --parsable -p mit_testing -c 1 --mem=2G -t 15 --dependency=afterany:$DEP -J n5901-final-report \
    -o slurm-logs/%x-%J.out \
    --wrap "cd $DIR && flock .analyze.lock bash -c './analyze-all.sh > /dev/null 2>&1; python3 compare-nodes.py'")
sleep 1
echo "final report: job $F (after $DEP)" | tee -a "$LOG"
echo "submission log: $LOG"
