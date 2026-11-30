#!/usr/bin/env bash
# ROCm 10.2, 2-node part: run ONLY when the user says node6100 is ready. Launches run_all_node6100.sh on
# node6100, waits, then the Claude md steps (see pipeline_login.sh).
#   ./launch.sh node6101 rocm-10.2/pipeline_2node.sh
MODE=2node exec bash /orcd/data/orcd/022/benchmarks/amd-ubuntu/rocm-10.2/pipeline_login.sh
