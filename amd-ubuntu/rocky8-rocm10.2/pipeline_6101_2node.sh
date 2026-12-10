#!/usr/bin/env bash
# Write-up and push after the node6101-c1 1-node tests and the node6100-c1 + node6101-c1 2-node tests
# (slurm_tests_node6101.sbatch, slurm_tests_2node.sbatch), in a 1-core Slurm job on mit_testing
# (slurm_writeup_6101_2node.sbatch, dependency afterany on the 2-node job):
#   1. check DONE_tests of both chains
#   2. headless Claude writes node6100-vs-node6101-rocky8.md and updates rocky8-rocm10.2.md,
#      rocky8-vs-ubuntu.md, mi355x-rocky8-rocm10.2-vs-b200.md (results/rocky8-rocm10.2/)
#   3. fix md links; logs/node6101/rocky8-rocm10.2/DONE_all
#   4. push with sync-and-push.sh (retry once on login009)
# Stop file: logs/node6101/rocky8-rocm10.2/STOP
set -uo pipefail
B=/orcd/data/orcd/022/benchmarks; A=$B/amd-ubuntu; SW=$B/amd-software; H=$A/rocky8-rocm10.2
L=$A/logs/node6101/rocky8-rocm10.2; mkdir -p "$L"; ST=$L/state
L2=$A/logs/node6100/rocky8-rocm10.2/2node
RD=$A/results/rocky8-rocm10.2
ENVF=$A/private/hyperloom/.env; CLAUDE_BIN=$HOME/.local/bin/claude
RX='hit your [a-z0-9-]* ?limit|usage limit reached|limit reached.{0,20}resets|rate_limit_error|out of extra usage|weekly limit reached|Error code: 429'
say() { echo "[$(TZ=America/New_York date '+%F %T %Z')] $*" | tee -a "$ST"; }
stopped() { [[ -f $L/STOP ]] && { say "STOP file found, exit"; echo "stopped" > "$L/DONE_all"; exit 0; }; }
rm -f "$L/DONE_all"
say "write-up pipeline (node6101-c1 + 2-node) start on $(hostname -s)"
say "node6101-c1 1-node: $(cat "$L/driver/DONE_tests" 2>/dev/null || echo 'no DONE_tests'); last: $(tail -1 "$L/driver/CHAIN.txt" 2>/dev/null | cut -c1-150)"
say "2-node: $(cat "$L2/driver/DONE_tests" 2>/dev/null || echo 'no DONE_tests'); last: $(tail -1 "$L2/driver/CHAIN.txt" 2>/dev/null | cut -c1-150)"
if [[ ! -f $L/driver/DONE_tests && ! -f $L2/driver/DONE_tests ]]; then
  say "STOP: neither test chain finished"; echo "tests did not run" > "$L/DONE_all"; exit 1
fi
stopped

cat > "$L/prompt.txt" <<EOF
Working directory: $A (amd-ubuntu). Task: write one new md file and update three md files in
results/rocky8-rocm10.2/, from two new test runs. Read the existing files first and keep their style.

Context. node6100 and node6101 (8x MI355X each) are now both in Slurm as Rocky Linux 8.10 containers
(node6100-c1, node6101-c1; glibc 2.28), with the same ROCm 10.2 Rocky 8 builds (amd-software/rocky8,
rccl-tests build-rocm10.2-rocky8 and build-mpi-rocm10.2-rocky8, rochpl/build-rocm10.2-rocky8).
Run A (new): the same 1-node tests as on node6100-c1 (rocky8-rocm10.2/run_1node_rocky8.sh), on node6101-c1:
  results/rocky8-rocm10.2/node6101/, logs/node6101/rocky8-rocm10.2/ (driver/CHAIN.txt lists every stage and rc).
Run B (new): 2-node tests on node6100-c1 + node6101-c1 (rocky8-rocm10.2/run_2node_rocky8.sh; read its header):
  RCCL 2-node bandwidth (16 ranks, PPN scaling), RCCL 2-node latency, rocHPL 16 GPUs.
  results/rocky8-rocm10.2/2node/ (setup_2node.txt, rccl_2node.{md,csv}, rccl_lat.md, rochpl_2node.csv),
  logs/node6100/rocky8-rocm10.2/2node/ (driver/CHAIN.txt, rccl/, rochpl/).
  The containers have no RDMA devices: RCCL used NET/Socket (TCP) on mv0 and rocHPL used UCX tcp on mv0.
  Check this in the logs (nccl_info_*.log "NET/Socket : Using", "NET/IB : No device found"; UCX lines) and
  state the transport that the logs show.
Existing data: node6100-c1 Rocky 8 1-node: results/rocky8-rocm10.2/node6100/, logs/node6100/rocky8-rocm10.2/.
  Ubuntu 24.04 ROCm 10.2 2-node (RoCE, 8 ionic rails): results/rocm-10.2/node6100/rccl_2node.md, rccl_lat.md,
  rocHPL 16 GPUs in results/rocm-10.2/*.md and logs/node6100/rocm10.2/rochpl/. B200 2-node: the B200 columns
  already in results/rocky8-rocm10.2/mi355x-rocky8-rocm10.2-vs-b200.md and results/rocm-10.2/mi355x-rocm10.2-vs-b200*.md.
  Noise: results/rocm-10.2/recheck/recheck_data.csv (10.2 columns only), rule as stated in rocky8-vs-ubuntu.md.

Write / update:
1. NEW results/rocky8-rocm10.2/node6100-vs-node6101-rocky8.md: node6100-c1 vs node6101-c1, both Rocky 8,
   ROCm 10.2, 1-node tests. Same layout, section order and rules as rocky8-vs-ubuntu.md: short summary; setup
   table (what differs, what is the same: setup.txt and versions.txt of both); sections MX, RVS, FP4 per process,
   rocHPL FP64, RCCL bandwidth, RCCL latency, why runs. Columns: test | node6100-c1 | node6101-c1 | change |
   noise level | verdict. change = node6101-c1 relative to node6100-c1: positive = node6101-c1 better,
   negative = worse (time: (node6100 - node6101) / node6100). Same noise rule and * convention as
   rocky8-vs-ubuntu.md; verdict "same within noise" / "better" / "worse"; write better/worse as
   \$\color{red}{\textbf{better}}\$ / \$\color{red}{\textbf{worse}}\$ when |change| > 10%, with the legend line
   in the noise rule, as in rocky8-vs-ubuntu.md. Then a short "2-node tests" section: they use both nodes
   together, results in rocky8-rocm10.2.md (link). No ROCm 10.1 or 7.14 and no Ubuntu in this file.
2. Decide "almost the same": every row same within noise, or every row outside noise has |change| <= 10%.
   If yes: add one sentence to the summary at the top of results/rocky8-rocm10.2/rocky8-rocm10.2.md saying that
   node6101-c1 and node6100-c1 give the same results under Rocky 8 with ROCm 10.2, with a link to
   node6100-vs-node6101-rocky8.md. If no: do not add it. Print which case, with the rows outside noise.
3. results/rocky8-rocm10.2/rocky8-rocm10.2.md: add a 2-node section (setup: hosts, Slurm launch, transport
   from the logs; tables for RCCL 2-node bandwidth incl. PPN scaling, RCCL 2-node latency, rocHPL 16 GPUs).
   Do not compare with Ubuntu or B200 in this file.
4. results/rocky8-rocm10.2/rocky8-vs-ubuntu.md: add a 2-node section, Rocky 8 (run B) vs Ubuntu ROCm 10.2 2-node,
   same columns and noise rule as the 1-node sections. State first that the transport differs (TCP on mv0 vs
   RoCE over 8 ionic rails) and that this explains differences where the logs show it; mark deductions. Update
   the summary at the top. No ROCm 7.14 or 10.1 anywhere.
5. results/rocky8-rocm10.2/mi355x-rocky8-rocm10.2-vs-b200.md: replace every 2-node "not run" (summary table,
   rocHPL 16 GPUs row, inter-node bandwidth and latency, the "Not run. 2-node RCCL tests need ..." text) with the
   run B results vs the B200 2-node numbers already used there, same table style. Say the MI355X 2-node runs
   used TCP on mv0 (no RDMA devices in the containers). Do not mention Ubuntu, ROCm 10.1 or other result files.
6. Do not change rocm-10.2-vs-10.1-vs-7.14.md or any file outside results/rocky8-rocm10.2/.
7. A test that failed or did not run: say so with the reason from the logs; keep the section.
8. Check links: python3 common/fix_md_links.py results/rocky8-rocm10.2
Style: short, simple sentences; precise technical terms, no figurative or vague wording; every number from the
files, never guessed; times in US Eastern time; paths relative to amd-ubuntu/. Never copy tokens or keys.
Do not run any benchmark, do not ssh, do not use git. At the end print the changed files, one line each, and the
"almost the same" decision.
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


mkdir -p "$SW/cache/claude-analysis"
ok=1 fails=0
for i in $(seq 1 24); do
  stopped; say "Claude write-up, try $i"
  run_claude; rc=$?
  if grep -qiE "$RX" "$L/claude.out"; then say "Claude: limit, retry in 60 min ($i/24)"; sleep 3600; continue; fi
  if [[ $rc -eq 0 && -s $RD/node6100-vs-node6101-rocky8.md ]]; then say "Claude write-up done"; ok=0; break; fi
  fails=$((fails + 1)); say "Claude: rc=$rc, $( (( fails >= 2 )) && echo 'failed twice, stop' || echo 'retry once')"
  (( fails >= 2 )) && break; sleep 60
done
say "Claude last lines: $(tail -5 "$L/claude.out" | tr '\n' ' ' | cut -c1-600)"

# ---- checks ----
python3 "$A/common/fix_md_links.py" "$RD" > "$L/links.log" 2>&1; say "links: $(tail -1 "$L/links.log")"
say "rocky8-vs-ubuntu.md mentions of 7.14/10.1: $(grep -ciE '7\.14|10\.1\b' "$RD/rocky8-vs-ubuntu.md" 2>/dev/null)"
say "node6100-vs-node6101-rocky8.md mentions of Ubuntu/7.14/10.1: $(grep -ciE 'ubuntu|7\.14|10\.1\b' "$RD/node6100-vs-node6101-rocky8.md" 2>/dev/null)"
echo "$(date -Iseconds) claude=$([[ $ok == 0 ]] && echo ok || echo failed); 6101: $(cat "$L/driver/DONE_tests" 2>/dev/null || echo none); 2node: $(cat "$L2/driver/DONE_tests" 2>/dev/null || echo none)" > "$L/DONE_all"
say "write-up pipeline DONE ($(cat "$L/DONE_all"))"
[[ $ok == 0 ]] || { say "no push: write-up failed"; exit 1; }

# ---- push ----
MSG="ROCm 10.2 under Rocky 8: node6101-c1 1-node tests, node6100-c1 + node6101-c1 2-node tests; new node6100-vs-node6101-rocky8.md
$(cat "$L/DONE_all")

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
$B/sync-and-push.sh "$MSG" > "$L/push.log" 2>&1; rc=$?
if [[ $rc -ne 0 ]]; then
  say "push from $(hostname -s) failed (rc=$rc), retry once on login009"
  ssh -o BatchMode=yes login009 "$B/sync-and-push.sh $(printf %q "$MSG")" >> "$L/push.log" 2>&1; rc=$?
fi
say "push rc=$rc: $(grep -m1 'pushed:' "$L/push.log" | cut -c1-120)"
