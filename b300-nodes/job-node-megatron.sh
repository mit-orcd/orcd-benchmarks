#!/bin/bash
# Megatron-LM on one B300 node as a Slurm array (one task at a time, %1), mit_testing.
#   ref   : tasks 1-8  = the ~7B reference config (run-1node-b300.sh) on 1..8 GPUs
#   sweep : tasks 1-30 = the max-throughput grid (run-1node-max-tuned.sh), same order as
#           job-megatron-max-sweep.sh: bf16 then fp8; 5b mb 4/8/16 x none/selective/full,
#           13b mb 2/4/8 x none/full
# Every task allocates all 8 GPUs (array tasks share one GRES request); ref task N runs
# torchrun with N processes, so it uses GPUs 0..N-1. Output names match the analyzers:
#   output-megatron/megatron-1node-<node>-g<N>.<jobid>
#   output-max-sweep/max-b300-<node>-<model>-mb<m>-<recompute>-<prec>.<jobid>
# At the end each task runs node-post.sh (check, one retry, update node-comparison.md).
#
# Submit (NODE defaults to node5901-c1):
#   sbatch --array=1-8%1  -t 05:00:00 --mem=200GB -w node5901-c1 job-node-megatron.sh ref
#   sbatch --array=1-30%1 -t 00:45:00 --mem=0     -w node5901-c1 job-node-megatron.sh sweep
#SBATCH -p mit_testing
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --exclusive
#SBATCH --gpus-per-node=b300:8
#SBATCH -o slurm-logs/%x-%A_%a.out

MODE=${1:?ref|sweep}
DIR=/orcd/data/orcd/022/benchmarks/b300-nodes
MEG=/orcd/data/orcd/022/benchmarks/megatron-lm
NODE=$SLURMD_NODENAME
T=$SLURM_ARRAY_TASK_ID
if [ "$MODE" = ref ]; then
   OUT=$DIR/output-megatron/megatron-1node-$NODE-g$T.$SLURM_JOB_ID
   RUN=("$DIR/run-1node-b300.sh" "$T")
   LABEL="gpus_per_node=$T"
else
   GRID=()
   for prec in bf16 fp8; do
      for mb in 4 8 16; do for rc in none selective full; do GRID+=("5b $mb $rc $prec"); done; done
      for mb in 2 4 8;  do for rc in none full;           do GRID+=("13b $mb $rc $prec"); done; done
   done
   read -r model mb rc prec <<< "${GRID[$((T-1))]}"
   OUT=$DIR/output-max-sweep/max-b300-$NODE-$model-mb$mb-$rc-$prec.$SLURM_JOB_ID
   RUN=("$DIR/run-1node-max-tuned.sh" 8 "$model" "$mb" "$rc" "$prec")
   LABEL="args=8 $model $mb $rc $prec"
fi
if [ "$MODE" = ref ]; then LIM="-t 05:00:00 --mem=200GB"; else LIM="-t 00:45:00 --mem=0"; fi
export RESUBMIT="cd $DIR && sbatch --array=$T $LIM -w $NODE -J $SLURM_JOB_NAME --export=ALL job-node-megatron.sh $MODE"

(
module load apptainer/1.4.2 2>/dev/null || echo "apptainer module failed; using system binary"
cd "$MEG/Megatron-LM"
echo "===== node=$NODE $LABEL (array $SLURM_ARRAY_JOB_ID task $T, retry=${RETRY:-0}) ====="
# temp files and caches in the user scratch dir, never /tmp
SCR=$(readlink -f "$HOME/orcd/scratch")/tmp/megatron-$SLURM_JOB_ID
mkdir -p "$SCR/tmp" "$SCR/apptainer"
export APPTAINER_TMPDIR=$SCR/apptainer APPTAINERENV_SCR=$SCR
srun -n 1 apptainer exec \
    --nv --contain --cleanenv \
    --workdir "$SCR" \
    --bind "$MEG" --bind "$DIR" --bind "$SCR" \
    "$MEG/imag/pytorch_26.02-py3.sif" \
    "${RUN[@]}"
rm -rf "$SCR"
) > "$OUT" 2>&1
"$DIR/node-post.sh" $([ "$MODE" = ref ] && echo megatron || echo sweep)
