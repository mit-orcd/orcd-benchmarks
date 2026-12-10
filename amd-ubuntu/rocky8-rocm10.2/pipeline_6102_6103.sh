#!/usr/bin/env bash
# (slurm_writeup_6102_6103.sbatch, afterany on the two 1-node jobs, slurm_tests_1node.sbatch):
#   1. headless Claude writes node-comparison-rocky8.md (node6100 vs 6102, 6103) and adds one sentence to
#      rocky8-rocm10.2.md (results/rocky8-rocm10.2/)
#   2. fix md links; logs/rocky8-netcheck/writeup-6102-6103/DONE_all
#   3. push with sync-and-push.sh (retry once on login009)
# Stop file: logs/rocky8-netcheck/STOP
set -uo pipefail
B=/orcd/data/orcd/022/benchmarks; A=$B/amd-ubuntu; SW=$B/amd-software
L=$A/logs/rocky8-netcheck/writeup-6102-6103; mkdir -p "$L"; ST=$L/state
RD=$A/results/rocky8-rocm10.2
ENVF=$A/private/hyperloom/.env; CLAUDE_BIN=$HOME/.local/bin/claude
RX='hit your [a-z0-9-]* ?limit|usage limit reached|limit reached.{0,20}resets|rate_limit_error|out of extra usage|weekly limit reached|Error code: 429'
say() { echo "[$(TZ=America/New_York date '+%F %T %Z')] $*" | tee -a "$ST"; }
stopped() { [[ -f $A/logs/rocky8-netcheck/STOP ]] && { say "STOP file found, exit"; echo "stopped" > "$L/DONE_all"; exit 0; }; }
rm -f "$L/DONE_all"
say "write-up pipeline start on $(hostname -s)"
for n in 6102 6103; do say "node$n-c1 1-node: $(cat $A/logs/node$n/rocky8-rocm10.2/driver/DONE_tests 2>/dev/null || echo 'no DONE_tests'); last: $(tail -1 $A/logs/node$n/rocky8-rocm10.2/driver/CHAIN.txt 2>/dev/null | cut -c1-150)"; done
stopped

cat > "$L/prompt.txt" <<EOF
Working directory: $A (amd-ubuntu). Task: write one new md file and add one sentence to one md file in
results/rocky8-rocm10.2/, from new 1-node test runs. Read the existing files first and keep their style.

Context. node6100, node6102, node6103 (8x MI355X each) are Rocky Linux 8.10 containers in Slurm (node610X-c1,
glibc 2.28), all with the same ROCm 10.2 Rocky 8 builds (amd-software/rocky8). New runs (2026-12-10), the same
1-node tests as the existing node6100-c1 Rocky 8 run (rocky8-rocm10.2/run_1node_rocky8.sh):
  node6102-c1: results/rocky8-rocm10.2/node6102/, logs/node6102/rocky8-rocm10.2/ (driver/CHAIN.txt: stages, rc)
  node6103-c1: results/rocky8-rocm10.2/node6103/, logs/node6103/rocky8-rocm10.2/
Reference: node6100-c1 Rocky 8 run: results/rocky8-rocm10.2/node6100/, logs/node6100/rocky8-rocm10.2/.
Note: the node6102/6103 container images lack libxpmem.so.0 (the Rocky 8 Open MPI build needs it; node6100's
image has it), so amd-software/rocky8/deps/lib64/libxpmem.so.0 was added (libxpmem.README there) during the runs,
before their MPI stages. Mention this in the setup table.
Noise: results/rocm-10.2/recheck/recheck_data.csv (10.2 columns only), rule as stated in rocky8-vs-ubuntu.md.

Write / update:
1. NEW results/rocky8-rocm10.2/node-comparison-rocky8.md: node6100-c1 (reference) vs node6102-c1 and node6103-c1,
   all Rocky 8, ROCm 10.2, 1-node tests. Same section order and rules as rocky8-vs-ubuntu.md: short summary; setup
   table (what differs: setup.txt and versions.txt of the three nodes); sections MX, RVS, FP4 per process,
   rocHPL FP64, RCCL bandwidth, RCCL latency, why runs. Columns: test | node6100-c1 | node6102-c1 | change |
   node6103-c1 | change | noise level | verdict. change = node relative to node6100-c1: positive = better,
   negative = worse (time: (node6100 - node) / node6100). Same noise rule and * convention as rocky8-vs-ubuntu.md;
   verdict "same within noise" or names the nodes outside noise with better/worse; write better/worse as
   \$\color{red}{\textbf{better}}\$ / \$\color{red}{\textbf{worse}}\$ when |change| > 10%, with the legend line in
   the noise rule. Add one line: node6101-c1 and the 2-node tests will be added later. No ROCm 10.1 or 7.14 and no
   Ubuntu in this file. A stage that failed or did not run: show "failed"/"not run" with the reason from CHAIN.txt.
2. Decide "almost the same" per node: every row same within noise, or every row outside noise has |change| <= 10%.
   In the summary at the top of results/rocky8-rocm10.2/rocky8-rocm10.2.md add one sentence: if both are almost
   the same, that node6102-c1 and node6103-c1 give the same 1-node results as node6100-c1 under Rocky 8 with
   ROCm 10.2; otherwise name the node(s) and rows that differ. Link node-comparison-rocky8.md. Print the decision
   with the rows outside noise. Change nothing else in rocky8-rocm10.2.md.
3. Do not change any other file. Check links: python3 common/fix_md_links.py results/rocky8-rocm10.2
Style: short, simple sentences; precise technical terms, no figurative or vague wording; every number from the
files, never guessed; times in US Eastern time; paths relative to amd-ubuntu/. Never copy tokens or keys.
Do not run any benchmark, do not ssh, do not use git. At the end print the changed files and the decision.
EOF
run_claude() {
  ( set -a; . "$ENVF"; set +a
    cd "$A" && env -i HOME="$HOME" PATH=/usr/bin:/bin CLAUDE_CODE_OAUTH_TOKEN="$CLAUDE_CODE_OAUTH_TOKEN" \
      CLAUDE_CONFIG_DIR="$SW/cache/claude-analysis" \
      timeout 10800 "$CLAUDE_BIN" -p --model claude-opus-5-5 --max-turns 400 \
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
  if [[ $rc -eq 0 && -s $RD/node-comparison-rocky8.md ]]; then say "Claude write-up done"; ok=0; break; fi
  fails=$((fails + 1)); say "Claude: rc=$rc, $( (( fails >= 2 )) && echo 'failed twice, stop' || echo 'retry once')"
  (( fails >= 2 )) && break; sleep 60
done
say "Claude last lines: $(tail -8 "$L/claude.out" | tr '\n' ' ' | cut -c1-800)"

python3 "$A/common/fix_md_links.py" "$RD" > "$L/links.log" 2>&1; say "links: $(tail -1 "$L/links.log")"
say "node-comparison-rocky8.md mentions of Ubuntu/7.14/10.1: $(grep -ciE 'ubuntu|7\.14|10\.1\b' "$RD/node-comparison-rocky8.md" 2>/dev/null)"
echo "$(date -Iseconds) claude=$([[ $ok == 0 ]] && echo ok || echo failed); n6102=$(cat $A/logs/node6102/rocky8-rocm10.2/driver/DONE_tests 2>/dev/null); n6103=$(cat $A/logs/node6103/rocky8-rocm10.2/driver/DONE_tests 2>/dev/null)" > "$L/DONE_all"
say "write-up pipeline DONE ($(cat "$L/DONE_all"))"
[[ $ok == 0 ]] || { say "no push: write-up failed"; exit 1; }

MSG="Rocky 8 ROCm 10.2: 1-node tests on node6102-c1 and node6103-c1; new node-comparison-rocky8.md
$(cat "$L/DONE_all")

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
$B/sync-and-push.sh "$MSG" > "$L/push.log" 2>&1; rc=$?
if [[ $rc -ne 0 ]]; then
  say "push from $(hostname -s) failed (rc=$rc), retry once on login009"
  ssh -o BatchMode=yes login009 "$B/sync-and-push.sh $(printf %q "$MSG")" >> "$L/push.log" 2>&1; rc=$?
fi
say "push rc=$rc: $(grep -m1 'pushed:' "$L/push.log" | cut -c1-120)"
