#!/usr/bin/env bash
# Fill §2 (B200 HPL) of results/rocm-10.2/mi355x-rocm10.2-vs-b200.md from the B200 HPL run and the
# ROCm 10.2 rocHPL results (results/rocm-10.2/$NODE1/rochpl.csv: 1-8 GPUs on $NODE1, 16 GPUs on
# node6100 + node6101 once the 2-node stage has run). The B200 md file is not rewritten (HPL_MD -> logs).
set -uo pipefail
A=/orcd/data/orcd/022/benchmarks/amd-ubuntu
PY=/orcd/data/orcd/022/benchmarks/amd-software/venv/bin/python
B200HPL=/orcd/data/orcd/022/benchmarks/b200-nodes/hpl/out-hpl/run_20261109_162850
R2=$A/results/rocm-10.2
# main 1-node node: NODE1, else node6100 once its 1-node chain is done, else node6101
NODE1=${NODE1:-$([[ -f $A/logs/node6100/rocm10.2/driver/DONE_1node ]] && echo node6100 || echo node6101)}
for f in "$R2/mi355x-rocm10.2-vs-b200.md" "$R2/$NODE1/rochpl.csv" "$B200HPL/summary.txt"; do
  [[ -f $f ]] || { echo "skip: $f missing"; exit 1; }
done
HPL_MD=$A/logs/$NODE1/rocm10.2/driver/hpl-b200-copy.md CMP_MD=$R2/mi355x-rocm10.2-vs-b200.md \
ROC_CSV=$R2/$NODE1/rochpl.csv ROC_LABEL="ROCm 10.2" ROC_SRC="\`$NODE1/rochpl.csv\`" \
  $PY /orcd/data/orcd/022/benchmarks/b200-nodes/hpl/analyze-hpl-b200.py "$B200HPL"
