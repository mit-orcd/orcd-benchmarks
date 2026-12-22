#!/bin/bash
# cuBLASLt GEMM benchmark (../cuBLASLt/job-lt-bench.sh) on one B300 node, as a Slurm array:
# task 1-7 = fp4 fp8 bf16 fp16 tf32 fp64 int8, one at a time (%1), mit_testing.
# Results: ../cuBLASLt/results/b300/<prec>-<node>-<jobid>/ (same layout as the old runs).
# Submit: sbatch --array=1-7%1 -w node5901-c1 job-node-cublaslt.sh
#SBATCH -p mit_testing
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --exclusive
#SBATCH --gres=gpu:b300:8
#SBATCH -t 60
#SBATCH -J n5901-cublaslt
#SBATCH -o slurm-logs/%x-%A_%a.out
DIR=/orcd/data/orcd/022/benchmarks/b300-nodes
LT=/orcd/data/orcd/022/benchmarks/cuBLASLt
PRECS=(fp4 fp8 bf16 fp16 tf32 fp64 int8)
PREC=${PRECS[$((SLURM_ARRAY_TASK_ID-1))]}
export RESUBMIT="cd $DIR && sbatch --array=$SLURM_ARRAY_TASK_ID -w $SLURMD_NODENAME --export=ALL job-node-cublaslt.sh"
echo "===== $SLURMD_NODENAME cuBLASLt $PREC (task $SLURM_ARRAY_TASK_ID, retry=${RETRY:-0}) ====="
SLURM_SUBMIT_DIR=$LT bash "$LT/job-lt-bench.sh" b300 "$PREC"
"$DIR/node-post.sh" cublaslt
