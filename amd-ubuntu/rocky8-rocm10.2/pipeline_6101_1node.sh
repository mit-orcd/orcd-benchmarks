#!/usr/bin/env bash
# (slurm_writeup_6101.sbatch): node6101-c1 1-node results (job 32536099)
#   1. headless Claude adds node6101-c1 to node-comparison-rocky8.md and updates one sentence in
#      rocky8-rocm10.2.md (results/rocky8-rocm10.2/)
#   2. fix md links; logs/rocky8-netcheck/writeup-6101/DONE_all
#   3. push with sync-and-push.sh (retry once on login009)
# Stop file: logs/rocky8-netcheck/STOP
set -uo pipefail
B=/orcd/data/orcd/022/benchmarks; A=$B/amd-ubuntu; SW=$B/amd-software
L=$A/logs/rocky8-netcheck/writeup-6101; mkdir -p "$L"; ST=$L/state
RD=$A/results/rocky8-rocm10.2
ENVF=$A/private/hyperloom/.env; CLAUDE_BIN=$HOME/.local/bin/claude
RX='hit your [a-z0-9-]* ?limit|usage limit reached|limit reached.{0,20}resets|rate_limit_error|out of extra usage|weekly limit reached|Error code: 429'
say() { echo "[$(TZ=America/New_York date '+%F %T %Z')] $*" | tee -a "$ST"; }
stopped() { [[ -f $A/logs/rocky8-netcheck/STOP ]] && { say "STOP file found, exit"; echo "stopped" > "$L/DONE_all"; exit 0; }; }
rm -f "$L/DONE_all"
say "write-up pipeline start on $(hostname -s)"
for n in 6101; do say "node$n-c1 1-node: $(cat $A/logs/node$n/rocky8-rocm10.2/driver/DONE_tests 2>/dev/null || echo 'no DONE_tests'); last: $(tail -1 $A/logs/node$n/rocky8-rocm10.2/driver/CHAIN.txt 2>/dev/null | cut -c1-150)"; done
stopped

cat > "$L/prompt.txt" <<EOF
Working directory: $A (amd-ubuntu). Task: add node6101-c1 to results/rocky8-rocm10.2/node-comparison-rocky8.md and
update one sentence in results/rocky8-rocm10.2/rocky8-rocm10.2.md, from a new 1-node test run. Read both files first
and keep their style, rules, and soft wording ("normal ... most rows the same within noise").

Context. node6100-c1 .. node6103-c1 (8x MI355X each) are Rocky Linux 8.10 containers in Slurm (glibc 2.28), same
ROCm 10.2 Rocky 8 builds (amd-software/rocky8). New run: node6101-c1, Slurm job 32536099, 2026-12-11 20:12-23:12 ET,
the same 1-node tests (rocky8-rocm10.2/run_1node_rocky8.sh): results/rocky8-rocm10.2/node6101/,
logs/node6101/rocky8-rocm10.2/ (driver/CHAIN.txt: all 7 stages rc=0). node6101's run of 2026-12-04 is invalid
(no GPU access; archived in logs/node6101/invalid-20261204/): do not use it. node6101-c1 also lacks libxpmem.so.0 in
its image; amd-software/rocky8/deps/lib64/libxpmem.so.0 was used (as for node6102/6103).
Reference: node6100-c1 (results/rocky8-rocm10.2/node6100/). Noise: as already stated in node-comparison-rocky8.md.

Write / update:
1. node-comparison-rocky8.md: add node6101-c1 columns (node6101-c1 | change) right after node6100-c1 in every table,
   same rules (change vs node6100-c1, + better, - worse, time: (node6100 - node)/node6100; noise level; red
   better/worse when |change| > 10%); update verdicts to include node6101-c1; add node6101-c1 to the title, summary
   and setup table; remove the "node6101-c1 ... will be added later" line but keep a line that the 2-node tests are
   in rocky8-rocm10.2.md. Summary: state per node whether it is normal; for node6101-c1 name rows outside noise
   (e.g. rocHPL is lower in every row) with the numbers.
2. rocky8-rocm10.2.md: update the existing node sentence in the summary (about node6102-c1/node6103-c1, around
   line 15) so it covers node6101-c1, node6102-c1 and node6103-c1, same soft wording, link kept. Change nothing else.
3. Do not change any other file. Check links: python3 common/fix_md_links.py results/rocky8-rocm10.2
Style: short, simple sentences; precise technical terms, no figurative or vague wording; every number from the
files, never guessed; times in US Eastern time; paths relative to amd-ubuntu/. Never copy tokens or keys.
Do not run any benchmark, do not ssh, do not use git. At the end print the changed files and per-node verdict.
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
  if [[ $rc -eq 0 && -s $RD/node-comparison-rocky8.md && $(grep -c node6101-c1 $RD/node-comparison-rocky8.md) -gt 5 ]]; then say "Claude write-up done"; ok=0; break; fi
  fails=$((fails + 1)); say "Claude: rc=$rc, $( (( fails >= 2 )) && echo 'failed twice, stop' || echo 'retry once')"
  (( fails >= 2 )) && break; sleep 60
done
say "Claude last lines: $(tail -8 "$L/claude.out" | tr '\n' ' ' | cut -c1-800)"

python3 "$A/common/fix_md_links.py" "$RD" > "$L/links.log" 2>&1; say "links: $(tail -1 "$L/links.log")"
say "node-comparison-rocky8.md mentions of Ubuntu/7.14/10.1: $(grep -ciE 'ubuntu|7\.14|10\.1\b' "$RD/node-comparison-rocky8.md" 2>/dev/null)"
echo "$(date -Iseconds) claude=$([[ $ok == 0 ]] && echo ok || echo failed); n6102=$(cat $A/logs/node6102/rocky8-rocm10.2/driver/DONE_tests 2>/dev/null); n6103=$(cat $A/logs/node6103/rocky8-rocm10.2/driver/DONE_tests 2>/dev/null)" > "$L/DONE_all"
say "write-up pipeline DONE ($(cat "$L/DONE_all"))"
[[ $ok == 0 ]] || { say "no push: write-up failed"; exit 1; }

MSG="Rocky 8 ROCm 10.2: 1-node tests on node6101-c1; node6101-c1 added to node-comparison-rocky8.md
$(cat "$L/DONE_all")

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
$B/sync-and-push.sh "$MSG" > "$L/push.log" 2>&1; rc=$?
if [[ $rc -ne 0 ]]; then
  say "push from $(hostname -s) failed (rc=$rc), retry once on login009"
  ssh -o BatchMode=yes login009 "$B/sync-and-push.sh $(printf %q "$MSG")" >> "$L/push.log" 2>&1; rc=$?
fi
say "push rc=$rc: $(grep -m1 'pushed:' "$L/push.log" | cut -c1-120)"
