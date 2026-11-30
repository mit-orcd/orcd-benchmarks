#!/usr/bin/env bash
# Claude steps A and B only, on the current 1-node results (node6101); the tests are done, nothing is launched.
#   ./launch.sh node6101 rocm-10.2/pipeline_1node_md.sh
SKIP_LAUNCH=1 MODE=1node exec bash /orcd/data/orcd/022/benchmarks/amd-ubuntu/rocm-10.2/pipeline_login.sh
