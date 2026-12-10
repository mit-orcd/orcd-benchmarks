#!/bin/bash
# Waiter: /orcd/data/orcd/022 is not mounted inside the node6100-c1 / node6101-c1 containers (2026-12-03 15:26 EST:
# automount of hstor013-n1:/group/orcd/022 fails, the 022 directory is empty). Every 30 min a 1-min probe job
# per node checks /orcd/data/orcd/022/benchmarks; when both nodes see it, submit the chain:
#   slurm_tests_node6101.sbatch -> slurm_tests_2node.sbatch -> slurm_writeup_6101_2node.sbatch (afterany).
# Resubmits itself (up to 144 times = 3 days). State: logs/node6101/rocky8-rocm10.2/WAITER.txt
#   sbatch rocky8-rocm10.2/wait_mount_submit.sh
#SBATCH -J rocky8-wait-mount
#SBATCH -p mit_testing
#SBATCH --exclude=node6100-c1,node6101-c1
#SBATCH -N 1
#SBATCH -c 1
#SBATCH --mem=1G
#SBATCH -t 30
#SBATCH -o /orcd/data/orcd/022/benchmarks/amd-ubuntu/logs/launch/%x-%j.out
set -uo pipefail
A=/orcd/data/orcd/022/benchmarks/amd-ubuntu; H=$A/rocky8-rocm10.2
W=$A/logs/node6101/rocky8-rocm10.2/WAITER.txt; mkdir -p "$(dirname "$W")"
N=${1:-0}
say() { echo "[$(TZ=America/New_York date '+%F %T %Z')] $*" | tee -a "$W"; }
[[ -f $A/logs/node6101/rocky8-rocm10.2/STOP ]] && { say "STOP file, exit"; exit 0; }
ok=1
for n in node6100-c1 node6101-c1; do
  timeout 600 sbatch --wait -Q -p mit_testing -w "$n" -N1 -n1 -t 2 -J rocky8-probe --chdir=/tmp -o /dev/null \
    --wrap 'test -d /orcd/data/orcd/022/benchmarks/amd-software/rocky8' || ok=0
done
if (( ok )); then
  j1=$(sbatch --parsable "$H/slurm_tests_node6101.sbatch") &&
  j2=$(sbatch --parsable --dependency=afterany:$j1 "$H/slurm_tests_2node.sbatch") &&
  j3=$(sbatch --parsable --dependency=afterany:$j2 "$H/slurm_writeup_6101_2node.sbatch")
  say "mount OK on both nodes (try $N): submitted 1-node $j1, 2-node $j2, write-up $j3"
  exit 0
fi
if (( N < 144 )); then
  j=$(sbatch --parsable --begin=now+30minutes "$H/wait_mount_submit.sh" $((N + 1)))
  say "try $N: /orcd/data/orcd/022 not visible on node6100-c1 and/or node6101-c1; next check job $j in 30 min"
else
  say "try $N: still not mounted after 3 days, giving up"
fi
