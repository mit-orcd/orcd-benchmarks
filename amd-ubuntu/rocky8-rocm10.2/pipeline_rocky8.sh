#!/usr/bin/env bash
# Rocky 8 ROCm 10.2 write-up and push, in a 1-core Slurm job on mit_normal (slurm_writeup.sbatch):
#   1. wait until no rocky8-tests Slurm job is queued or running and DONE_tests exists, or a build
#      failure (amd-software/rocky8/FAILED), up to 2 days
#   2. compare_rocky8_tables.py -> logs/node6100/rocky8-rocm10.2/compare_tables.md
#   3. headless Claude writes results/rocky8-rocm10.2/rocky8-rocm10.2.md and rocky8-vs-ubuntu.md
#   4. fix md links; write logs/node6100/rocky8-rocm10.2/DONE_all
#   5. push with sync-and-push.sh (retry once on login009)
# Stop file: logs/node6100/rocky8-rocm10.2/STOP
#   sbatch --dependency=afterany:<last rocky8-tests job> rocky8-rocm10.2/slurm_writeup.sbatch
set -uo pipefail
B=/orcd/data/orcd/022/benchmarks; A=$B/amd-ubuntu; SW=$B/amd-software; H=$A/rocky8-rocm10.2
L=$A/logs/node6100/rocky8-rocm10.2; mkdir -p "$L"; ST=$L/state
RD=$A/results/rocky8-rocm10.2; mkdir -p "$RD"
PY=$SW/venv/bin/python
ENVF=$A/private/hyperloom/.env; CLAUDE_BIN=$HOME/.local/bin/claude
RX='hit your [a-z0-9-]* ?limit|usage limit reached|limit reached.{0,20}resets|rate_limit_error|out of extra usage|weekly limit reached|Error code: 429'
say() { echo "[$(TZ=America/New_York date '+%F %T %Z')] $*" | tee -a "$ST"; }
stopped() { [[ -f $L/STOP ]] && { say "STOP file found, exit"; echo "stopped" > "$L/DONE_all"; exit 0; }; }
rm -f "$L/DONE_all"
say "write-up pipeline start on $(hostname -s)"

# ---- 1. wait --------------------------------------------------------------------------------------------
for i in $(seq 1 288); do
  stopped
  [[ -f $SW/rocky8/FAILED ]] && break
  [[ -f $L/driver/DONE_tests && -z $(squeue -u "$USER" -h -n rocky8-tests -o %i 2>/dev/null) ]] && break
  (( i % 6 == 0 )) && say "waiting; build: $(tail -1 "$L/build/BUILD.txt" 2>/dev/null | cut -c1-120); tests: $(tail -1 "$L/driver/CHAIN.txt" 2>/dev/null | cut -c1-120)"
  sleep 600
done
if [[ -f $SW/rocky8/FAILED && ! -f $L/driver/DONE_tests ]]; then
  say "STOP: Rocky 8 build failed: $(cat "$SW/rocky8/FAILED")"; echo "build failed: $(cat "$SW/rocky8/FAILED")" > "$L/DONE_all"; exit 1
fi
[[ -f $L/driver/DONE_tests ]] || { say "ABORT: no DONE_tests after 2 days"; echo "tests not done" > "$L/DONE_all"; exit 1; }
say "tests done: $(cat "$L/driver/DONE_tests")"
if [[ $(cat "$L/driver/DONE_tests") != 20* ]]; then
  say "STOP: tests did not run ($(cat "$L/driver/DONE_tests"))"; echo "tests failed: $(cat "$L/driver/DONE_tests")" > "$L/DONE_all"; exit 1
fi

# ---- 2. tables ----------------------------------------------------------------------------------------------
$PY "$H/compare_rocky8_tables.py" > "$L/compare.log" 2>&1; say "tables rc=$? ($(tail -1 "$L/compare.log"))"

# ---- 3. Claude -------------------------------------------------------------------------------------------------
cat > "$L/prompt.txt" <<EOF
Working directory: $A (amd-ubuntu). Task: write three md files for the ROCm 10.2 tests on node6100 under
Rocky Linux 8, in results/rocky8-rocm10.2/.

Context. node6100 is in Slurm as node6100-c1: a Rocky Linux 8.10 container (glibc 2.28) on node6100, same
kernel and amdgpu driver as before. ROCm 10.2 user-space tools were rebuilt for Rocky 8 (amd-software/rocky8:
RVS c82e4aeb, UCX 1.18.0 + Open MPI 5.0.8, numactl 2.0.18, yaml-cpp 0.8.0; rccl-tests build-rocm10.2-rocky8 and
build-mpi-rocm10.2-rocky8; rocHPL d76d0c3 in rochpl/build-rocm10.2-rocky8; host compiler gcc 12.2.0, device code
ROCm 10.2 clang; build log logs/node6100/rocky8-rocm10.2/build/). Then the same ROCm 10.2 1-node tests as on
node6101 ran there (rocky8-rocm10.2/run_1node_rocky8.sh): MX GEMM check (10.2 only), RVS sweep N = 1-8 x 9
precisions, RCCL 1-node bandwidth and latency, rocHPL 1-8 GPUs, FP4 one process per GPU, 1-node "why" runs
(10.2 only: default and RCCL_DDA_ENABLE=0 timing, debug logs; digest in the why_1node_*/digest.txt).
Inputs:
- results/rocky8-rocm10.2/node6100/ (setup.txt, versions.txt, mx_check.csv, rvs_tflops.{md,csv}, rccl.{md,csv},
  rccl_lat_1node.md, rochpl.csv), logs/node6100/rocky8-rocm10.2/ (driver/CHAIN.txt, rvs/, rccl/, rochpl/, build/).
- Ubuntu side: results/rocm-10.2/node6101/ and logs/node6101/rocm10.2/ (ROCm 10.2, node6101, Ubuntu 24.04,
  2026-11-30), results/rocm-10.2/*.md for the layout of the 10.2 result files.
- Tables: logs/node6100/rocky8-rocm10.2/compare_tables.md (node6100 Rocky 8 vs node6101 Ubuntu). Its "7.14
  diff" columns and 7.14-based noise rule must NOT be used in file 2.
- Ubuntu ROCm 10.1 and 7.14 (for file 3 only): node6100 ROCm 10.1 (Ubuntu 24.04, 2026-10-27):
  results/rocm-10.1/node6100/ (mx_check.csv, rvs_tflops.{md,csv}, rccl.{md,csv}, rccl_lat_1node.md, rochpl.csv,
  versions.txt), logs/node6100/rocm10.1/; node6100 ROCm 7.14 (Ubuntu 24.04): results/node6100/rocm7.14/
  (rvs_tflops, rccl, rccl_lat_1node.md, rochpl.csv), logs/node6100/rocm7.14/. node6101 ROCm 10.1 data
  (results/rocm-10.1/node6101/) only where node6100 has no 10.1 row; then say so in the row.
- Run-to-run noise on node6101 (ROCm 10.2, 2 runs): results/rocm-10.2/recheck/recheck_data.csv (use only the
  10.2 columns).

Both files already exist from an earlier run in which RCCL latency, rocHPL and the why runs had failed.
Rewrite both files fully from the current data (logs/node6100/rocky8-rocm10.2/driver/CHAIN.txt lists every
stage run and its rc; use the latest run of each stage).

Write:
1. results/rocky8-rocm10.2/rocky8-rocm10.2.md: the ROCm 10.2 results on node6100 under Rocky 8. Layout: a setup
   table first (OS, glibc, host compiler, container, CPU/memory limits seen by the job, NUMA, network,
   kernel, driver, firmware, library versions), then one section per benchmark (MX check, RVS, FP4
   multi-process, RCCL bandwidth, RCCL latency, why runs, rocHPL) with tables and short notes. Only these
   results: do not mention Ubuntu, node6101, ROCm 10.1 or any comparison.
2. results/rocky8-rocm10.2/rocky8-vs-ubuntu.md: node6100
   (Rocky 8) vs node6101 (Ubuntu 24.04), both ROCm 10.2. Same layout as file 1: setup table with both nodes
   (what differs and what is the same), then one section per benchmark with: test | node6100 (Rocky 8) |
   node6101 (Ubuntu) | change | noise level | verdict (same within noise / differs). Change sign: negative =
   Rocky 8 worse, positive = Rocky 8 better (time: (Ubuntu - Rocky) / Ubuntu). No ROCm 7.14 anywhere in this
   file: no 7.14 columns, rows, noise sources or deductions. Noise rule, ROCm 10.2 only: run-to-run spread
   of the two ROCm 10.2 runs on node6101 (recheck_data.csv, |r1 - r2| / mean) + 2%, at least 2%; where a row
   has no recheck data, 2% plus the largest spread of the same benchmark in recheck_data.csv; say which.
   State the noise rule and where it comes from. For each "differs" row, say what the setup and logs show (container CPU/NUMA limits,
   MPI interface, build differences); mark deductions as deductions; "not known" when the logs do not
   show it. Short summary at the top. Do not mention ROCm 10.1 or 7.14.
3. results/rocky8-rocm10.2/rocm-10.2-vs-10.1-vs-7.14.md: node6100 Rocky 8 with ROCm 10.2 vs node6100 Ubuntu
   24.04 with ROCm 10.1 and with ROCm 7.14 (same hardware; OS and ROCm user-space stack differ). Same layout
   as file 2: short summary, setup table (OS, glibc, ROCm and library versions of the three runs, dates),
   one section per benchmark with: test | Rocky 8, 10.2 | Ubuntu, 10.1 | change vs 10.1 | Ubuntu, 7.14 |
   change vs 7.14 | noise level | verdict. Change sign: negative = Rocky 8 10.2 worse, positive = better
   (time: (old - new) / old). Noise rule as in file 2. Missing data: "not run" with the reason. For a
   "differs" row, say what the versions and logs show (for example the RCCL DDA-IPC path and the hipBLASLt
   1.5.0 FP32 kernel choice described in results/rocm-10.2/rocm10.2-vs-rocm10.1-*.md); mark deductions;
   "not known" when the logs do not show it.
4. If a test failed or did not run, say so with the reason from the logs, keep the section.
5. Check links: python3 common/fix_md_links.py results/rocky8-rocm10.2
6. Only create these three files (and only under results/rocky8-rocm10.2/). Print the files and one line each.
Style rules: short, simple sentences; precise technical terms, no figurative or vague wording; every number
from the files, never guessed; times in US Eastern time; paths relative to amd-ubuntu/. Never copy tokens or
keys. Do not run any benchmark, do not ssh, do not use git.
EOF
run_claude() {
  ( set -a; . "$ENVF"; set +a
    cd "$A" && env -i HOME="$HOME" PATH=/usr/bin:/bin CLAUDE_CODE_OAUTH_TOKEN="$CLAUDE_CODE_OAUTH_TOKEN" \
      CLAUDE_CONFIG_DIR="$SW/cache/claude-analysis" \
      timeout 10800 "$CLAUDE_BIN" -p --model claude-opus-5-5 --max-turns 300 \
        --allowedTools "Read,Grep,Glob,Write,Edit,Bash(ls:*),Bash(python3:*),Bash(head:*),Bash(tail:*),Bash(wc:*),Bash(grep:*),Bash(cat:*),Bash(diff:*),Bash(awk:*),Bash(sort:*),Bash(uniq:*)" \
        --permission-mode acceptEdits --add-dir "$B" --setting-sources "" \
        --strict-mcp-config --no-session-persistence <"$L/prompt.txt" ) >"$L/claude.out" 2>&1
}
mkdir -p "$SW/cache/claude-analysis"
ok=1 fails=0
for i in $(seq 1 24); do
  stopped; say "Claude write-up, try $i"
  run_claude; rc=$?
  if grep -qiE "$RX" "$L/claude.out"; then say "Claude: limit, retry in 60 min ($i/24)"; sleep 3600; continue; fi
  if [[ $rc -eq 0 && -s $RD/rocky8-rocm10.2.md && -s $RD/rocky8-vs-ubuntu.md && -s $RD/rocm-10.2-vs-10.1-vs-7.14.md ]]; then say "Claude write-up done"; ok=0; break; fi
  fails=$((fails + 1)); say "Claude: rc=$rc, $( (( fails >= 2 )) && echo 'failed twice, stop' || echo 'retry once')"
  (( fails >= 2 )) && break; sleep 60
done

# ---- 4. checks ------------------------------------------------------------------------------------------------
python3 "$A/common/fix_md_links.py" "$RD" > "$L/links.log" 2>&1; say "links: $(tail -1 "$L/links.log")"
say "rocky8-vs-ubuntu.md mentions of 7.14/10.1: $(grep -ciE '7\.14|10\.1\b' "$RD/rocky8-vs-ubuntu.md" 2>/dev/null)"
say "rocky8-rocm10.2.md mentions of Ubuntu/node6101/10.1: $(grep -ciE 'ubuntu|node6101|10\.1\b' "$RD/rocky8-rocm10.2.md" 2>/dev/null)"
echo "$(date -Iseconds) claude=$([[ $ok == 0 ]] && echo ok || echo failed)" > "$L/DONE_all"
say "write-up pipeline DONE ($(cat "$L/DONE_all"))"

# ---- 5. push ---------------------------------------------------------------------------------------------------
MSG="ROCm 10.2 on node6100 under Rocky 8 (Slurm): RCCL latency, rocHPL and why runs rerun; md files rewritten; new rocm-10.2-vs-10.1-vs-7.14.md
$(cat "$L/DONE_all")

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
$B/sync-and-push.sh "$MSG" > "$L/push.log" 2>&1; rc=$?
if [[ $rc -ne 0 ]]; then
  say "push from $(hostname -s) failed (rc=$rc), retry once on login009"
  ssh -o BatchMode=yes login009 "$B/sync-and-push.sh $(printf %q "$MSG")" >> "$L/push.log" 2>&1; rc=$?
fi
say "push rc=$rc: $(grep -m1 'pushed:' "$L/push.log" | cut -c1-120)"
