#!/usr/bin/env bash
# Write-up and push of the Pollara results (slurm_writeup_pollara.sbatch, afterany on the Pollara rerun job):
#   1. headless Claude writes rocky8-network-check.md, admin-actions-rocky8.md, adds node6101-c1 to
#      node-comparison-rocky8.md, updates rocky8-rocm10.2.md, rocky8-vs-ubuntu.md, mi355x-rocky8-rocm10.2-vs-b200.md
#      (prompt: prompt_pollara_writeup.txt). Pollara only, no TCP results.
#   2. fix md links   3. push with sync-and-push.sh (retry once on login009)
# Stop file: logs/rocky8-netcheck/STOP
set -uo pipefail
B=/orcd/data/orcd/022/benchmarks; A=$B/amd-ubuntu; SW=$B/amd-software
L=$A/logs/rocky8-netcheck/writeup-pollara; mkdir -p "$L"; ST=$L/state
RD=$A/results/rocky8-rocm10.2
ENVF=$A/private/hyperloom/.env; CLAUDE_BIN=$HOME/.local/bin/claude
RX='hit your [a-z0-9-]* ?limit|usage limit reached|limit reached.{0,20}resets|rate_limit_error|out of extra usage|weekly limit reached|Error code: 429'
say() { echo "[$(TZ=America/New_York date '+%F %T %Z')] $*" | tee -a "$ST"; }
stopped() { [[ -f $A/logs/rocky8-netcheck/STOP ]] && { say "STOP file found, exit"; echo "stopped" > "$L/DONE_all"; exit 0; }; }
rm -f "$L/DONE_all"
say "write-up pipeline start on $(hostname -s)"
for n in 6101 6102 6103; do say "node$n-c1 1-node: $(cat $A/logs/node$n/rocky8-rocm10.2/driver/DONE_tests 2>/dev/null || echo 'no DONE_tests'); last: $(tail -1 $A/logs/node$n/rocky8-rocm10.2/driver/CHAIN.txt 2>/dev/null | cut -c1-150)"; done
for d in 2node 2node-pollara-rerun; do [[ -d $A/logs/node6100/rocky8-rocm10.2/$d ]] && say "$d: $(cat $A/logs/node6100/rocky8-rocm10.2/$d/driver/DONE_tests 2>/dev/null || echo 'no DONE_tests'); last: $(tail -1 $A/logs/node6100/rocky8-rocm10.2/$d/driver/CHAIN.txt 2>/dev/null | cut -c1-150)"; done
say "netcheck: $(tail -1 $A/logs/rocky8-netcheck/latest/STATE.txt 2>/dev/null | cut -c1-200)"
stopped

sed "s|\$A|$A|g" "$A/rocky8-rocm10.2/prompt_pollara_writeup.txt" > "$L/prompt.txt"
for f in $A/logs/rocky8-netcheck/HANG_*.txt; do [[ -e $f ]] && say "hang report: $f"; done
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
  if [[ $rc -eq 0 && -s $RD/rocky8-network-check.md && -s $RD/admin-actions-rocky8.md ]]; then say "Claude write-up done"; ok=0; break; fi
  fails=$((fails + 1)); say "Claude: rc=$rc, $( (( fails >= 2 )) && echo 'failed twice, stop' || echo 'retry once')"
  (( fails >= 2 )) && break; sleep 60
done
say "Claude last lines: $(tail -8 "$L/claude.out" | tr '\n' ' ' | cut -c1-800)"

python3 "$A/common/fix_md_links.py" "$RD" > "$L/links.log" 2>&1; say "links: $(tail -1 "$L/links.log")"
say "rocky8-vs-ubuntu.md mentions of 7.14/10.1: $(grep -ciE '7\.14|10\.1\b' "$RD/rocky8-vs-ubuntu.md" 2>/dev/null)"
say "node-comparison-rocky8.md mentions of Ubuntu/7.14/10.1: $(grep -ciE 'ubuntu|7\.14|10\.1\b' "$RD/node-comparison-rocky8.md" 2>/dev/null)"
echo "$(date -Iseconds) claude=$([[ $ok == 0 ]] && echo ok || echo failed); pollara=$([[ -s $RD/netcheck/POLLARA_OK ]] && echo ok || echo no); rerun=$(tail -1 $A/logs/node6100/rocky8-rocm10.2/2node-pollara-rerun/driver/CHAIN.txt 2>/dev/null | cut -c1-80)" > "$L/DONE_all"
say "write-up pipeline DONE ($(cat "$L/DONE_all"))"
[[ $ok == 0 ]] || { say "no push: write-up failed"; exit 1; }

MSG="Rocky 8 ROCm 10.2: Pollara 2-node results and failures (node6100-c1 + node6101-c1), node6101-c1 1-node tests
New: rocky8-network-check.md, admin-actions-rocky8.md; node6101-c1 in node-comparison-rocky8.md. $(cat "$L/DONE_all")

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
$B/sync-and-push.sh "$MSG" > "$L/push.log" 2>&1; rc=$?
if [[ $rc -ne 0 ]]; then
  say "push from $(hostname -s) failed (rc=$rc), retry once on login009"
  ssh -o BatchMode=yes login009 "$B/sync-and-push.sh $(printf %q "$MSG")" >> "$L/push.log" 2>&1; rc=$?
fi
say "push rc=$rc: $(grep -m1 'pushed:' "$L/push.log" | cut -c1-120)"
