#!/bin/bash
# Repeat ib_write_bw (~1 min) and NCCL all collectives (~9 min) N times on a B300 node,
# mit_testing, no dependencies. Each job runs node-post.sh at its end (check, one retry,
# rebuild node-comparison.md); repeats appear in sections 3 and 4, beside the first run.
# Usage: ./submit-node5901-repeat.sh [node] [repeats]     (default node5901-c1, 3)
DIR=/orcd/data/orcd/022/benchmarks/b300-nodes
cd "$DIR" || exit 1
NODE=${1:-node5901-c1}; N=${2:-3}
LOG=slurm-logs/submit-node5901-repeat-$(date +%Y%m%d-%H%M%S).log
G="-p mit_testing -w $NODE -N 1 --exclusive --parsable --export=ALL"
sub () { local cmd="cd $DIR && $2"; echo "$1: job $(RESUBMIT="$cmd" bash -c "$cmd")" | tee -a "$LOG"; }
export NODE_POST=ibwrite
for i in $(seq $N); do sub "ibwrite repeat $i" "sbatch $G -J ibwrite-1node job-ibwrite-1node.sh"; done
unset NODE_POST
for i in $(seq $N); do sub "nccl repeat $i" "sbatch $G --gpus-per-node=b300:8 --mem=80GB -t 60 -J nccl-1node-$NODE -o slurm-logs/%x-%J.out --wrap \"cd $DIR && ./run-nccl-1node.sh all ''; ./node-post.sh nccl\""; done
