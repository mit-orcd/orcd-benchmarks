#!/bin/bash
# Push after the Rocky 8 ROCm 10.2 tests and write-up (pipeline_rocky8.sh on node6101; AMD nodes cannot push).
# If logs/node6100/rocky8-rocm10.2/DONE_all is not there yet, resubmit itself 1 h later (up to 36 times).
#   sbatch --begin=now+8hours rocky8-rocm10.2/job-push-rocky8.sh
#SBATCH -p mit_quicktest
#SBATCH -N 1
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH -t 15
#SBATCH -J rocky8-push
#SBATCH -o /orcd/data/orcd/022/benchmarks/amd-ubuntu/logs/launch/%x-%j.out
set -uo pipefail
B=/orcd/data/orcd/022/benchmarks
DONE=$B/amd-ubuntu/logs/node6100/rocky8-rocm10.2/DONE_all
ST=$B/amd-ubuntu/logs/node6100/rocky8-rocm10.2/state
N=${1:-0}
if [[ ! -f $DONE ]]; then
  (( N < 48 )) && sbatch --begin=now+1hour "$B/amd-ubuntu/rocky8-rocm10.2/job-push-rocky8.sh" $((N + 1))
  echo "[$(date -Iseconds)] DONE_all not there yet (try $N)"; exit 0
fi
MSG="ROCm 10.2 on node6100 under Rocky 8 (Slurm, own builds): results and Rocky 8 vs Ubuntu comparison

$(cat "$DONE")

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
$B/sync-and-push.sh "$MSG"; rc=$?
if [[ $rc -ne 0 ]]; then
  echo "push from $(hostname -s) failed (rc=$rc); retry on login009"
  ssh -o BatchMode=yes login009 "$B/sync-and-push.sh $(printf %q "$MSG")"; rc=$?
fi
echo "[$(TZ=America/New_York date '+%F %T %Z')] push rc=$rc (Slurm job $SLURM_JOB_ID)" | tee -a "$ST"
