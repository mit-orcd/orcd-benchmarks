#!/usr/bin/env bash
# ROCm 10.2: all 1-node tests on node6101 (node6100 is held back until the user asks; 2026-11-30).
# Same tests and settings as the ROCm 10.1 1-node tests (which ran on node6100):
#   0. wait for run_node6101_extras.sh (install, RVS N = 1 and 8, RCCL 1-node bandwidth + latency)
#   1. run_rocm10.2_all.sh with STAGES="mx rvs rccl hpl": MX GEMM check (7.14 and 10.2), RVS sweep
#      N = 1-8 x 9 precisions, RCCL 1-node bandwidth (run_part_b.sh), rocHPL 1-8 GPUs
#      (1-node latency already ran in the extras)
#   2. fp4_multiproc_rocm10.2.sh
#   3. run_rccl_why_1node.sh (7.14 and 10.2 on this node, same settings, RCCL debug logs)
#   4. md files: compare_rocm10.2.py, make_rocm10.2_vs_b200.py, B200 HPL section
# 2-node tests: run_all_node6100.sh, started only when the user says node6100 is ready.
# Writes logs/node6101/rocm10.2/driver/DONE_1node.
#   ./launch.sh node6101 rocm-10.2/run_1node_node6101.sh
set -uo pipefail
A=/orcd/data/orcd/022/benchmarks/amd-ubuntu
H=$A/rocm-10.2
SW=/orcd/data/orcd/022/benchmarks/amd-software
PY=$SW/venv/bin/python
DRV=$A/logs/node6101/rocm10.2/driver; mkdir -p "$DRV"
ST=$DRV/CHAIN1.txt
rm -f "$DRV/DONE_1node"
say() { echo "[$(date -Iseconds)] $*" | tee -a "$ST"; }
[[ $(hostname -s) == node6101 ]] || { say "ABORT: run from node6101"; exit 1; }
say "1-node chain start; waiting for the extras (DONE_extra)"
for i in $(seq 1 144); do [[ -f $DRV/DONE_extra ]] && break; sleep 300; done
[[ -f $DRV/DONE_extra ]] || { say "ABORT: extras not done after 12 h"; echo "extras not done" > "$DRV/DONE_1node"; exit 1; }
if grep -q "install failed" "$DRV/DONE_extra"; then say "ABORT: install failed"; echo "install failed" > "$DRV/DONE_1node"; exit 1; fi

stage() {  # $1 name  $2 script
  say "$1 start ($2)"
  bash "$H/$2" > "$DRV/chain_$1.log" 2>&1
  say "$1 rc=$? (log logs/node6101/rocm10.2/driver/chain_$1.log)"
  sleep 30
}
export STAGES="mx rvs rccl hpl"
stage 1-main     run_rocm10.2_all.sh
unset STAGES
stage 2-fp4multi fp4_multiproc_rocm10.2.sh
stage 3-why1node run_rccl_why_1node.sh

# ---- 4. md files ----------------------------------------------------------------------------------
$PY "$H/compare_rocm10.2.py" > "$DRV/md_compare.log" 2>&1; say "4. compare rc=$?"
$PY "$H/make_rocm10.2_vs_b200.py" > "$DRV/md_make_vs_b200.log" 2>&1; say "4. make_rocm10.2_vs_b200 rc=$?"
bash "$H/fill_hpl_b200.sh" > "$DRV/md_hpl_b200.log" 2>&1; say "4. B200 HPL section rc=$?"
date -Iseconds > "$DRV/DONE_1node"
say "1-node chain DONE"
