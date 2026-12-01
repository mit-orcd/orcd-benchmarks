#!/usr/bin/env bash
# ROCm 10.2 pipeline. Runs on node6101 (node6101 has the Claude CLI in its local $HOME, as for Hyperloom;
# a login-node copy was killed on 2026-11-30). Two modes:
#   MODE=1node (default, now): all 1-node tests on node6101. node6100 is held back until the user asks.
#     1. launch run_1node_node6101.sh on node6101 (it waits for run_node6101_extras.sh)
#     2. wait for logs/node6101/rocm10.2/driver/DONE_1node (check every 10 min, up to 48 h)
#   MODE=2node (only when the user says node6100 is ready):
#     1. launch run_all_node6100.sh on node6100 (2-node tests)
#     2. wait for logs/node6100/rocm10.2/driver/ALLDONE
#   then, both modes:
#     3. fix md links in results/rocm-10.2 (common/fix_md_links.py)
#     4. headless Claude, step A: make every results/rocm-10.2 md file match its results/rocm-10.1
#        counterpart in content and layout, with 10.2 numbers and analysis, no mention of 10.1
#     5. headless Claude, step B: the 10.2-vs-10.1 difference files results/rocm-10.2/rocm10.2-vs-rocm10.1-*.md
#     6. fix md links again; write logs/rocm10.2-pipeline/DONE_<mode>
# Claude limits: retry every 60 min (up to 24 times); any other failure: retry once, then stop.
# No git push (pushed only when the user asks).  Stop file: logs/rocm10.2-pipeline/STOP
#   ./launch.sh node6101 rocm-10.2/pipeline_login.sh                         (MODE=1node)
#   ./launch.sh node6101 rocm-10.2/pipeline_2node.sh                         (MODE=2node)
set -uo pipefail
B=/orcd/data/orcd/022/benchmarks; A=$B/amd-ubuntu; SW=$B/amd-software
D=$A/logs/rocm10.2-pipeline; mkdir -p "$D"
ST=$D/state
ENVF=$A/private/hyperloom/.env; CLAUDE_BIN=$HOME/.local/bin/claude
RX='hit your [a-z0-9-]* ?limit|usage limit reached|limit reached.{0,20}resets|rate_limit_error|out of extra usage|weekly limit reached|Error code: 429'
MODE=${MODE:-1node}
say() { echo "[$(TZ=America/New_York date '+%F %T %Z')] $*" | tee -a "$ST"; }
stopped() { [[ -f $D/STOP ]] && { say "STOP file found, exit"; exit 0; }; }
rm -f "$D/DONE_$MODE"
say "pipeline start on $(hostname -s), MODE=$MODE"

# ---- 1-2. launch and wait ------------------------------------------------------------------------
if [[ $MODE == 1node ]]; then
  MARK=$A/logs/node6101/rocm10.2/driver/DONE_1node; CH=$A/logs/node6101/rocm10.2/driver/CHAIN1.txt
  [[ ${SKIP_LAUNCH:-0} == 1 ]] || bash "$A/launch.sh" node6101 rocm-10.2/run_1node_node6101.sh 2>&1 | tee -a "$ST"
else
  MARK=$A/logs/node6100/rocm10.2/driver/ALLDONE; CH=$A/logs/node6100/rocm10.2/driver/CHAIN.txt
  if [[ ${SKIP_LAUNCH:-0} != 1 ]]; then
    bash "$A/launch.sh" node6100 rocm-10.2/run_all_node6100.sh 2>&1 | tee -a "$ST"
    [[ ${PIPESTATUS[0]} == 0 ]] || { say "ABORT: could not launch on node6100"; exit 1; }
  fi
fi
for i in $(seq 1 288); do
  stopped; [[ -f $MARK ]] && break
  (( i % 6 == 0 )) && say "waiting; $(tail -1 "$CH" 2>/dev/null | cut -c1-160)"
  sleep 600
done
[[ -f $MARK ]] || { say "ABORT: no $(basename "$MARK") after 48 h"; exit 1; }
say "tests done: $(cat "$MARK")"
if grep -q "install failed" "$MARK"; then
  say "install failed; no md files written"; touch "$D/DONE_$MODE"; exit 1
fi
if [[ $MODE == 1node ]]; then
  NOTE='Status: the 2-node tests (rocHPL 16 GPUs, RCCL 2-node bandwidth and latency, 2-node all_reduce check
runs and setting choice, 2-node "why" runs) have NOT run yet for 10.2, because node6100 is held back. In
every file keep those sections and write "pending: 2-node tests not run yet" there, with no numbers.
All 1-node tests on 10.2 ran on node6101; name that node wherever the 10.1 file names the node.'
else
  NOTE='Status: all tests are done now, including the 2-node tests (run from node6100 with node6101). The
1-node tests on 10.2 ran on node6101. Replace every "pending" section with the results.'
fi

# ---- 3. links -------------------------------------------------------------------------------------
python3 "$A/common/fix_md_links.py" "$A/results/rocm-10.2" > "$D/links1.log" 2>&1; say "links: $(grep -c . "$D/links1.log") lines"

# ---- 4-5. Claude ------------------------------------------------------------------------------------
STYLE='Style rules: short, simple sentences; precise technical terms, no figurative or vague wording; every
number from the files, never guessed or estimated without saying so; when a cause is a deduction and not
measured, say so; times in US Eastern time; paths relative to amd-ubuntu/. Never copy tokens or keys.
Do not run any benchmark, do not ssh, do not use git. Do not create or change files other than the ones
named in the task.'

cat > "$D/promptA.txt" <<EOF
Working directory: $A (amd-ubuntu). Task: finish the ROCm 10.2 result files.

Context. ROCm 10.2 was just tested on node6100/node6101 (8x MI355X each) with exactly the same tests and
settings as ROCm 10.1 earlier. The ROCm 10.1 files are in results/rocm-10.1/ (top-level md files plus
node6100/ and node6101/ data and md files). The 10.2 files are in results/rocm-10.2/, written by the
generators in rocm-10.2/ (copies of rocm-10.1/ with the version switched). Run logs: logs/node6100/rocm10.2/
and logs/node6101/rocm10.2/ (driver/CHAIN.txt and driver/STATE.txt give the order and return codes; the
rccl/, rvs/, rochpl/, mx/ dirs hold the raw logs). Library versions: rocm-10.2/versions.env and
results/rocm-10.2/node6100/versions.txt. The generators keep text that was written for the ROCm 10.1
results (statements about which settings give wrong results, which algorithm RCCL picks, why latency
changed, which items are far from paper, etc.). Those statements may be false for 10.2.

Do this:
1. For each md file in results/rocm-10.1/ (top level and node6100/, node6101/), the 10.2 counterpart is
   the file with the same path under results/rocm-10.2/ and "10.1" replaced by "10.2" in the name. Make
   each 10.2 file contain the same things as its 10.1 counterpart: the same sections in the same order,
   the same tables (same rows and columns), the same kinds of explanations, notes and summaries. If the
   10.1 file has a section the generator did not write for 10.2 (hand-written parts, e.g. B200 HPL, notes,
   "why" explanations, summaries), write it for 10.2 from the 10.2 data and logs.
2. All numbers, findings, pass/fail results, chosen settings and explanations must come from the 10.2
   data and logs. Check every statement in the 10.2 files against the 10.2 data; rewrite or remove the
   ones that do not hold. Comparisons with ROCm 7.14 and with B200/B300 stay as in the 10.1 files (same
   baselines), with the 10.2 numbers.
3. The 10.2 files must not mention ROCm 10.1, its library versions, its results or any comparison with it
   (no "same as 10.1", no "unlike 10.1", no "10.1" anywhere, except inside unchanged file paths of other
   files if unavoidable). The 10.2-vs-10.1 differences go in separate files written later, not here.
4. If a test failed, was skipped or did not finish, say so in its section with the reason from the logs,
   and keep the section.
5. Relative links must resolve from results/rocm-10.2/ (ROCm 7.14 files are in ../, scripts in
   ../../rocm-10.2/, B200 files in ../../../b200-nodes/ etc.). Check with:
   python3 common/fix_md_links.py results/rocm-10.2
6. Only create or change files under results/rocm-10.2/. Do not touch the 10.2-vs-10.1 difference files
   results/rocm-10.2/rocm10.2-vs-rocm10.1-*.md (rules 1-3 do not apply to them).
At the end, print a list of the files you changed and one line per file on what you fixed.
$NOTE
$STYLE
EOF

cat > "$D/promptB.txt" <<EOF
Working directory: $A (amd-ubuntu). Task: write the ROCm 10.2 vs ROCm 10.1 difference files.

Inputs: results/rocm-10.1/ and results/rocm-10.2/ (md, csv, txt files for node6100 and node6101; the same
tests and settings on both versions), library versions in results/rocm-10.1/node6100/versions.txt and
results/rocm-10.2/node6100/versions.txt, run logs in logs/node610[01]/rocm10.1/ and logs/node610[01]/rocm10.2/.

Write exactly these three files, which only say what differs between ROCm 10.2 and ROCm 10.1 on MI355X:
- results/rocm-10.2/rocm10.2-vs-rocm10.1-summary.md: versions that changed (ROCm, HIP, hipBLASLt, RCCL, rocBLAS,
  compiler), then a short list of what got faster, what got slower, what got fixed or broken (correctness,
  failures, settings needed), each with its size in % and a link to the detail file; one line listing the
  test groups with no change beyond noise.
- results/rocm-10.2/rocm10.2-vs-rocm10.1-compute.md: hipBLASLt MX GEMM check, RVS GEMM throughput per precision
  (N = 1 and N = 8; node6100 and node6101), FP4 one-process-per-GPU test, rocHPL 1-8 GPUs and 16 GPUs.
- results/rocm-10.2/rocm10.2-vs-rocm10.1-interconnect.md: RCCL bandwidth 1 node and 2 nodes, RCCL latency 1 node and
  2 nodes (each setting), 2-node all_reduce correctness and the chosen setting, and the "why" runs.
Rules:
- Tables: test | ROCm 10.1 | ROCm 10.2 | change (%). Sign rule (user): negative = 10.2 is worse, positive =
  10.2 is better, for every metric; for times/latency use (10.1 - 10.2) / 10.1. State this rule at the top.
  Only rows whose change is larger than run-to-run
  noise; state the noise threshold you used and where it comes from (e.g. node6100 vs node6101 spread,
  repeated runs). Correctness and setting changes are always listed.
- For each difference, give the cause only if the files show it (version change, debug logs with the
  chosen algorithm/protocol, failures); otherwise say the cause is not known from these runs.
- Do not repeat results that did not change, except the one-line list in the summary.
- Links relative to results/rocm-10.2/ (e.g. mi355x-rocm10.2-vs-b200.md, ../rocm-10.1/...). Check with
  python3 common/fix_md_links.py results/rocm-10.2/rocm10.2-vs-rocm10.1-summary.md (and the other two).
- Compare the same node wherever both versions have it: ROCm 10.1 has node6101 results for RVS N = 1 and 8
  and RCCL 1-node bandwidth and latency (results/rocm-10.1/node6101/), and the 10.2 1-node tests ran on
  node6101. Where 10.1 has only node6100 data (MX check, RVS N = 2-7, rocHPL 1-8 GPUs, FP4 multi-process,
  1-node "why" runs), compare node6100 (10.1) with node6101 (10.2), mark those rows "different nodes", and
  give the node6100-vs-node6101 spread from the tests that ran on both nodes as the noise level for them.
- Only create these three files; change nothing else (when they exist, update them).
$NOTE
$STYLE
EOF

run_claude() {  # $1 = A|B
  ( set -a; . "$ENVF"; set +a
    cd "$A" && env -i HOME="$HOME" PATH=/usr/bin:/bin CLAUDE_CODE_OAUTH_TOKEN="$CLAUDE_CODE_OAUTH_TOKEN" \
      CLAUDE_CONFIG_DIR="$SW/cache/claude-analysis" \
      timeout 10800 "$CLAUDE_BIN" -p --model claude-opus-5-5 --max-turns 300 \
        --allowedTools "Read,Grep,Glob,Write,Edit,Bash(ls:*),Bash(python3:*),Bash(head:*),Bash(tail:*),Bash(wc:*),Bash(grep:*),Bash(cat:*),Bash(diff:*)" \
        --permission-mode acceptEdits --add-dir "$B" --setting-sources "" \
        --strict-mcp-config --no-session-persistence <"$D/prompt$1.txt" ) >"$D/claude$1.out" 2>&1
}
mkdir -p "$SW/cache/claude-analysis"
claude_step() {  # $1 = A|B  $2 = file or dir: done when an md file there changed during the run
  local fails=0
  for i in $(seq 1 24); do
    stopped
    local m0; m0=$(date +%s)
    say "Claude step $1, try $i"
    run_claude "$1"; local rc=$?
    if grep -qiE "$RX" "$D/claude$1.out"; then say "Claude step $1: limit, retry in 60 min ($i/24)"; sleep 3600; continue; fi
    if [[ $rc -eq 0 ]] && find "$2" -name '*.md' -newermt "@$m0" 2>/dev/null | grep -q .; then say "Claude step $1 done (rc=0)"; return 0; fi
    fails=$((fails + 1)); say "Claude step $1: rc=$rc, $( (( fails >= 2 )) && echo 'failed twice, stop' || echo 'retry once')"
    (( fails >= 2 )) && return 1; sleep 60
  done
  return 1
}
claude_step A "$A/results/rocm-10.2"; say "step A result $?"
claude_step B "$A/results/rocm-10.2/rocm10.2-vs-rocm10.1-summary.md"; say "step B result $?"

# ---- 6. links again ---------------------------------------------------------------------------------
python3 "$A/common/fix_md_links.py" "$A/results/rocm-10.2" "$A"/results/rocm-10.2/rocm10.2-vs-rocm10.1-*.md > "$D/links2.log" 2>&1
say "links: $(tail -n +1 "$D/links2.log" | grep -c unresolved) unresolved (see logs/rocm10.2-pipeline/links2.log)"
grep -rln "10\.1" "$A/results/rocm-10.2" --include=*.md --exclude="rocm10.2-vs-rocm10.1-*" > "$D/mentions-10.1.txt" 2>/dev/null
say "10.2 md files that still contain '10.1': $(wc -l < "$D/mentions-10.1.txt")"
touch "$D/DONE_$MODE"
say "pipeline DONE, MODE=$MODE (not pushed)"
