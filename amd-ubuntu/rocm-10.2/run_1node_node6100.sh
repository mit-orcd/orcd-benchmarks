#!/usr/bin/env bash
# ROCm 10.2: all 1-node tests on node6100, run inside a Slurm job on node6100-c1 (partition mit_testing;
# slurm_1node_node6100.sbatch). Same tests and settings as the ROCm 10.1 1-node tests on node6100. No 2-node
# tests (run_all_node6100.sh, only when the user asks).
#   0. preflight: GPUs, /dev/kfd, network interface, binaries load (ldd), venv python. Fails -> stop.
#   1. run_rocm10.2_all.sh with STAGES="mx rvs rccl lat1 hpl": MX GEMM check (7.14 and 10.2), RVS sweep
#      N = 1-8 x 9 precisions, RCCL 1-node bandwidth and latency, rocHPL 1-8 GPUs
#   2. fp4_multiproc_rocm10.2.sh
#   3. run_rccl_why_1node.sh (7.14 and 10.2 on this node)
#   4. md files with node6100 as the main 1-node node; node6100-vs-node6101 file
# Writes logs/node6100/rocm10.2/driver/DONE_1node (first line "preflight failed" when it stopped early).
set -uo pipefail
A=/orcd/data/orcd/022/benchmarks/amd-ubuntu
H=$A/rocm-10.2
SW=/orcd/data/orcd/022/benchmarks/amd-software
PY=$SW/venv/bin/python
DRV=$A/logs/node6100/rocm10.2/driver; mkdir -p "$DRV"
ST=$DRV/CHAIN1.txt
rm -f "$DRV/DONE_1node"
say() { echo "[$(date -Iseconds)] $*" | tee -a "$ST"; }
HN=$(hostname -s)
say "node6100 1-node chain start on $HN (Slurm job ${SLURM_JOB_ID:-none})"
[[ ${HN%-c1} == node6100 ]] || { say "ABORT: not node6100"; echo "preflight failed: wrong node $HN" > "$DRV/DONE_1node"; exit 1; }
# same environment as the ssh runs: all 8 GPUs, no Slurm GPU selection
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL

# ---- 0. preflight ---------------------------------------------------------------------------------
PF=$DRV/preflight.txt
{
  echo "host=$HN os=$(. /etc/os-release; echo "$PRETTY_NAME") kernel=$(uname -r) driver=$(cat /sys/module/amdgpu/version 2>/dev/null)"
  echo "groups=$(id -Gn)"
  echo "inband=$(getent hosts "$HN.inband")  local_ips=$(hostname -I 2>/dev/null)"
  ip -br addr show eno17695np0 2>&1
} > "$PF" 2>&1
bad=()
[[ -r /dev/kfd && -w /dev/kfd ]] || bad+=("/dev/kfd not accessible")
ip link show eno17695np0 >/dev/null 2>&1 || bad+=("no interface eno17695np0")
[[ -f $SW/rocm-10.2.0.READY ]] || bad+=("ROCm 10.2 not installed")
ng=$("$SW/rocm-10.2.0/bin/rocminfo" 2>/dev/null | grep -c "Name: *gfx950")
echo "rocminfo gfx950 agents (10.2): $ng" >> "$PF"; (( ng == 8 )) || bad+=("rocminfo shows $ng gfx950 GPUs, not 8")
for b in "$SW/rvs-10.2.0/bin/rvs" "$SW/rvs-7.14.0/bin/rvs" "$SW/ompi-5.0.8-rocm10.2/openmpi/bin/mpirun" \
         /orcd/data/orcd/022/benchmarks/amd-software/src/rccl-tests/build-rocm10.2/all_reduce_perf \
         /orcd/data/orcd/022/benchmarks/amd-software/src/rccl-tests/build-mpi-rocm10.2/all_reduce_perf \
         /orcd/data/orcd/022/benchmarks/rochpl/build-rocm10.2/rocHPL/bin/rochpl "$PY"; do
  [[ -e $b ]] || { echo "missing (not checked): $b" >> "$PF"; continue; }
  nf=$( (export ROCM_STACK=10.2; source $SW/env.sh >/dev/null 2>&1; ldd "$b" 2>&1) | grep -c "not found")
  echo "ldd $b: $nf libs not found" >> "$PF"; (( nf == 0 )) || bad+=("$b: $nf libraries not found")
done
"$PY" -c "import sys" 2>>"$PF" || bad+=("venv python does not run")
if (( ${#bad[@]} )); then
  say "ABORT preflight: ${bad[*]} (details logs/node6100/rocm10.2/driver/preflight.txt)"
  echo "preflight failed: ${bad[*]}" > "$DRV/DONE_1node"; exit 1
fi
say "preflight OK ($(head -1 "$PF"))"

stage() {  # $1 name  $2 script
  say "$1 start ($2)"
  bash "$H/$2" > "$DRV/chain_$1.log" 2>&1
  say "$1 rc=$? (log logs/node6100/rocm10.2/driver/chain_$1.log)"
  sleep 30
}
export STAGES="mx rvs rccl lat1 hpl"
stage 1-main     run_rocm10.2_all.sh
unset STAGES
stage 2-fp4multi fp4_multiproc_rocm10.2.sh
stage 3-why1node run_rccl_why_1node.sh

# ---- 4. md files (node6100 = main 1-node node) ----------------------------------------------------
export NODE1=node6100
$PY "$H/compare_rocm10.2.py" > "$DRV/md_compare.log" 2>&1; say "4. compare rc=$?"
$PY "$H/make_rocm10.2_vs_b200.py" > "$DRV/md_make_vs_b200.log" 2>&1; say "4. make_rocm10.2_vs_b200 rc=$?"
bash "$H/fill_hpl_b200.sh" > "$DRV/md_hpl_b200.log" 2>&1; say "4. B200 HPL section rc=$?"
$PY "$H/compare_nodes_rocm10.2.py" > "$DRV/md_nodes.log" 2>&1; say "4. node6100 vs node6101 rc=$? ($(tail -1 "$DRV/md_nodes.log"))"
date -Iseconds > "$DRV/DONE_1node"
say "node6100 1-node chain DONE"
