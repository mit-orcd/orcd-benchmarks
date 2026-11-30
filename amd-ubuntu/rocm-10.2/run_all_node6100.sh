#!/usr/bin/env bash
# ROCm 10.2: the 2-node tests, run from node6100 (node6101 joins). Start ONLY when the user says node6100
# is ready (held back since 2026-11-30). All 1-node tests ran on node6101 (run_1node_node6101.sh).
# Same tests and settings as for ROCm 10.1:
#   1. run_rocm10.2_all.sh with STAGES="hpl16 rccl2 lat2": rocHPL 16 GPUs, RCCL 2-node bandwidth + latency
#   2. run_2node_fix_rocm10.2.sh: 2-node all_reduce check runs (10 settings), setting choice, latency again,
#      bandwidth extras, make_rocm10.2_vs_b200.py
#   3. run_rccl_why_2node.sh (7.14 and 10.2 at the same settings)
#   4. md files again: compare_rocm10.2.py, make_rocm10.2_vs_b200.py, B200 HPL section
# Writes logs/node6100/rocm10.2/driver/ALLDONE. Started by: MODE=2node rocm-10.2/pipeline_login.sh
#   ./launch.sh node6100 rocm-10.2/run_all_node6100.sh
set -uo pipefail
A=/orcd/data/orcd/022/benchmarks/amd-ubuntu
H=$A/rocm-10.2
SW=/orcd/data/orcd/022/benchmarks/amd-software
PY=$SW/venv/bin/python
DRV=$A/logs/node6100/rocm10.2/driver; mkdir -p "$DRV"
ST=$DRV/CHAIN.txt
rm -f "$DRV/ALLDONE"
say() { echo "[$(date -Iseconds)] $*" | tee -a "$ST"; }
say "ROCm 10.2 2-node chain start on $(hostname -s)"
[[ $(hostname -s) == node6100 ]] || { say "ABORT: run from node6100"; echo "wrong node" > "$DRV/ALLDONE"; exit 1; }
[[ -f $SW/rocm-10.2.0.READY ]] || { say "ABORT: ROCm 10.2 not installed"; echo "install failed" > "$DRV/ALLDONE"; exit 1; }

stage() {  # $1 name  $2 script
  say "$1 start ($2)"
  bash "$H/$2" > "$DRV/chain_$1.log" 2>&1
  say "$1 rc=$? (log logs/node6100/rocm10.2/driver/chain_$1.log)"
  sleep 30
}
export STAGES="hpl16 rccl2 lat2"
stage 1-main      run_rocm10.2_all.sh
unset STAGES
stage 2-fix2node  run_2node_fix_rocm10.2.sh
stage 3-why2node  run_rccl_why_2node.sh

# ---- 4. md files --------------------------------------------------------------------------------
$PY "$H/compare_rocm10.2.py" > "$DRV/final_compare.log" 2>&1; say "4. compare rc=$?"
$PY "$H/make_rocm10.2_vs_b200.py" > "$DRV/final_make_vs_b200.log" 2>&1; say "4. make_rocm10.2_vs_b200 rc=$?"
bash "$H/fill_hpl_b200.sh" > "$DRV/final_hpl_b200.log" 2>&1; say "4. B200 HPL section rc=$?"
date -Iseconds > "$DRV/ALLDONE"
say "ROCm 10.2 2-node chain DONE"
