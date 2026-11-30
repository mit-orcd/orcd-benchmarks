#!/usr/bin/env bash
# ROCm 10.2 on node6101, as for ROCm 10.1: RVS N = 1 and 8 (run_rvs_node_rocm10.2.sh), then RCCL 1-node
# bandwidth + latency (run_1node_extra_rocm10.2.sh), so MI355X numbers can be the mean of both nodes.
# First runs the ROCm 10.2 install (amd-software/setup/install-rocm-10.2.sh, retried once) and set_versions.sh.
# Writes logs/node6101/rocm10.2/driver/DONE_extra.
#   ./launch.sh node6101 rocm-10.2/run_node6101_extras.sh
set -uo pipefail
A=/orcd/data/orcd/022/benchmarks/amd-ubuntu
H=$A/rocm-10.2
SW=/orcd/data/orcd/022/benchmarks/amd-software
DRV=$A/logs/node6101/rocm10.2/driver; mkdir -p "$DRV"
ST=$DRV/EXTRA.txt; rm -f "$DRV/DONE_extra"
say() { echo "[$(date -Iseconds)] $*" | tee -a "$ST"; }
[[ $(hostname -s) == node6101 ]] || { say "ABORT: run from node6101"; exit 1; }
# ---- install (node6100 was not reachable by ssh on 2026-11-29, so the install runs here) -------------
mkdir -p "$SW/setup/logs" /orcd/data/orcd/022/benchmarks/rochpl/setup/logs
rm -f "$SW/rocm-10.2.0.FAILED"
for try in 1 2; do
  [[ -f $SW/rocm-10.2.0.READY ]] && break
  say "install, try $try"
  bash "$SW/setup/install-rocm-10.2.sh" > "$SW/setup/logs/install-rocm-10.2.try$try.log" 2>&1
  say "install rc=$? (log amd-software/setup/logs/install-rocm-10.2.try$try.log)"
done
if [[ ! -f $SW/rocm-10.2.0.READY ]]; then
  say "ABORT: install failed twice. Last lines:"; tail -25 "$SW/setup/logs/install-rocm-10.2.try2.log" | tee -a "$ST"
  echo "install failed twice, see amd-software/setup/logs/install-rocm-10.2.try2.log" > "$SW/rocm-10.2.0.FAILED"
  echo "install failed" > "$DRV/DONE_extra"; exit 1
fi
bash "$H/set_versions.sh" 2>&1 | tee -a "$ST"
say "RVS N=1,8"; bash "$H/run_rvs_node_rocm10.2.sh" > "$DRV/rvs_node.log" 2>&1; say "RVS rc=$?"
say "RCCL 1-node bw + latency"; bash "$H/run_1node_extra_rocm10.2.sh" > "$DRV/1node_extra.log" 2>&1; say "RCCL rc=$?"
date -Iseconds > "$DRV/DONE_extra"
say "node6101 extras DONE"
