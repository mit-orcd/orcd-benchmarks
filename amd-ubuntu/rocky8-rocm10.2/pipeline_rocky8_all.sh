#!/usr/bin/env bash
# Write-up and push after the 2026-12-10 Rocky 8 runs (slurm_writeup_rocky8_all.sbatch, afterany on all of them):
#   netcheck (slurm_netcheck.sbatch), 2-node (slurm_tests_2node.sbatch), 1-node on node6101-c1, node6102-c1,
#   node6103-c1 (slurm_tests_1node.sbatch).
#   1. headless Claude writes node-comparison-rocky8.md and rocky8-network-check.md and updates
#      rocky8-rocm10.2.md, rocky8-vs-ubuntu.md, mi355x-rocky8-rocm10.2-vs-b200.md (results/rocky8-rocm10.2/)
#   2. fix md links; logs/rocky8-netcheck/DONE_all
#   3. push with sync-and-push.sh (retry once on login009)
# Stop file: logs/rocky8-netcheck/STOP
set -uo pipefail
B=/orcd/data/orcd/022/benchmarks; A=$B/amd-ubuntu; SW=$B/amd-software
L=$A/logs/rocky8-netcheck/writeup; mkdir -p "$L"; ST=$L/state
RD=$A/results/rocky8-rocm10.2
ENVF=$A/private/hyperloom/.env; CLAUDE_BIN=$HOME/.local/bin/claude
RX='hit your [a-z0-9-]* ?limit|usage limit reached|limit reached.{0,20}resets|rate_limit_error|out of extra usage|weekly limit reached|Error code: 429'
say() { echo "[$(TZ=America/New_York date '+%F %T %Z')] $*" | tee -a "$ST"; }
stopped() { [[ -f $A/logs/rocky8-netcheck/STOP ]] && { say "STOP file found, exit"; echo "stopped" > "$L/DONE_all"; exit 0; }; }
rm -f "$L/DONE_all"
say "write-up pipeline start on $(hostname -s)"
for n in 6101 6102 6103; do say "node$n-c1 1-node: $(cat $A/logs/node$n/rocky8-rocm10.2/driver/DONE_tests 2>/dev/null || echo 'no DONE_tests'); last: $(tail -1 $A/logs/node$n/rocky8-rocm10.2/driver/CHAIN.txt 2>/dev/null | cut -c1-150)"; done
for d in 2node 2node-tcp; do [[ -d $A/logs/node6100/rocky8-rocm10.2/$d ]] && say "$d: $(cat $A/logs/node6100/rocky8-rocm10.2/$d/driver/DONE_tests 2>/dev/null || echo 'no DONE_tests'); last: $(tail -1 $A/logs/node6100/rocky8-rocm10.2/$d/driver/CHAIN.txt 2>/dev/null | cut -c1-150)"; done
say "netcheck: $(tail -1 $A/logs/rocky8-netcheck/latest/STATE.txt 2>/dev/null | cut -c1-200)"
stopped

cat > "$L/prompt.txt" <<EOF
Working directory: $A (amd-ubuntu). Task: write three new md files and update four md files in
results/rocky8-rocm10.2/, from new test runs on 2026-12-10. Read the existing files first and keep their style.

Context. node6100, node6101, node6102, node6103 (8x MI355X each) are Rocky Linux 8.10 containers in Slurm
(node6100-c1 .. node6103-c1; glibc 2.28), all with the same ROCm 10.2 Rocky 8 builds (amd-software/rocky8).
The containers now show the 8 AMD Pensando Pollara NICs (kernel driver ionic, RoCE v2, 400 Gb/s each) and one
mlx5 InfiniBand NDR port (ibp212s0), but the containers' own rdma-core has no ionic user-space provider
(node6100-c1: rdma-core 2604 with mlx5 only; node6101-c1..6103-c1: libibverbs 48 without ionic). I built
rdma-core 66.0 (upstream, includes the ionic provider), perftest 26.10.10 and OSU 7.5 into amd-software/rocky8
(rocky8-rocm10.2/build_net_rocky8.sh; build log logs/rocky8-netcheck/build/BUILD.txt, ibv_check.txt).
Runs:
 A. Network check node6100-c1 <-> node6101-c1 (rocky8-rocm10.2/run_netcheck_rocky8.sh; read its header):
    results/rocky8-rocm10.2/netcheck/ (netcheck.csv, inventory.txt, POLLARA_OK only if ionic RDMA worked),
    Run dirs: logs/rocky8-netcheck/latest/ (= run_20261210_154943: inventory, per-rail perftest, 8 rails host
    memory, mlx5, iperf3), run_20261210_155856 (8 rails and 1 rail from GPU memory), and the newest run_* dir
    (OSU 7.5 osu_latency/osu_bw/osu_bibw, Open MPI 5.0.8 + UCX). STATE.txt in each; raw outputs next to it.
    logs/rocky8-netcheck/aborted/ holds runs stopped by script errors: do not use them.
 B. 2-node tests node6100-c1 + node6101-c1 (rocky8-rocm10.2/run_2node_rocky8.sh, slurm_tests_2node.sbatch):
    RCCL 2-node bandwidth (16 ranks, PPN scaling), RCCL 2-node latency, rocHPL 16 GPUs.
    results/rocky8-rocm10.2/2node/ (netmode.txt says pollara or tcp; setup_2node.txt, rccl_2node.{md,csv},
    rccl_lat.md, rochpl_2node.csv), logs/node6100/rocky8-rocm10.2/2node/ (driver/CHAIN.txt, rccl/, rochpl/).
    If the Pollara RCCL stage failed, the whole set was rerun over TCP on mv0 into 2node-tcp/ (same layout).
    Take the transport from the logs (nccl_info_*.log: "NET/IB : Using [0]rocep..." vs "NET/Socket"; UCX lines).
 C. 1-node tests (rocky8-rocm10.2/run_1node_rocky8.sh), same as the existing node6100-c1 Rocky 8 run:
    node6101-c1, node6102-c1, node6103-c1: results/rocky8-rocm10.2/node610X/, logs/node610X/rocky8-rocm10.2/
    (driver/CHAIN.txt lists every stage and rc). node6101's run of 2026-12-04 is invalid (no GPU access) and
    is archived in logs/node6101/invalid-20261204/: do not use it.
Existing data: node6100-c1 Rocky 8 1-node: results/rocky8-rocm10.2/node6100/, logs/node6100/rocky8-rocm10.2/.
  Ubuntu 24.04 ROCm 10.2 2-node (RoCE over 8 ionic rails, AMD libionic): results/rocm-10.2/node6100/rccl_2node.md,
  rccl_lat.md, rocHPL 16 GPUs in results/rocm-10.2/*.md and logs/node6100/rocm10.2/rochpl/. B200 2-node: the B200
  columns already in results/rocky8-rocm10.2/mi355x-rocky8-rocm10.2-vs-b200.md and results/rocm-10.2/mi355x-rocm10.2-vs-b200*.md.
  Noise: results/rocm-10.2/recheck/recheck_data.csv (10.2 columns only), rule as stated in rocky8-vs-ubuntu.md.

Write / update:
1. NEW results/rocky8-rocm10.2/rocky8-network-check.md: can the Pollara NICs be used from the Rocky 8
   containers? Short summary first (yes/no, what was needed: the ionic provider from rdma-core 66.0, and what
   the admin should install in the container image so users do not need their own build). Then: inventory
   (devices, drivers, link state, rate, GIDs, rdma-core versions per node); tables per rail (ib_write_bw,
   ib_read_bw in Gb/s, ib_write_lat, ib_send_lat in us), all 8 rails at once (host and GPU memory), mlx5 IB port,
   TCP on mv0 (ping RTT, iperf3 1 and 8 streams), OSU latency/bw/bibw (UCX tcp vs rc_verbs on one ionic rail,
   host and GPU buffers). Give the line rate (400 Gb/s per rail, 3200 Gb/s for 8) next to the measured numbers.
   A test that failed: say so with the error line from the log.
2. results/rocky8-rocm10.2/node-comparison-rocky8.md (exists with node6100/6102/6103; add node6101-c1, or create
   it if missing): node6100-c1 (reference) vs node6101-c1, node6102-c1, node6103-c1, all Rocky 8, ROCm 10.2, 1-node tests. Same section order and rules as rocky8-vs-ubuntu.md: short
   summary; setup table (what differs: setup.txt and versions.txt of all four); sections MX, RVS, FP4 per process,
   rocHPL FP64, RCCL bandwidth, RCCL latency, why runs. Columns: test | node6100-c1 | node6101-c1 | change |
   node6102-c1 | change | node6103-c1 | change | noise level | verdict. change = node relative to node6100-c1:
   positive = better, negative = worse (time: (node6100 - node) / node6100). Same noise rule and * convention as
   rocky8-vs-ubuntu.md; verdict "same within noise" or lists the nodes outside noise with better/worse; write
   better/worse as \$\color{red}{\textbf{better}}\$ / \$\color{red}{\textbf{worse}}\$ when |change| > 10%, with the
   legend line in the noise rule. No ROCm 10.1 or 7.14 and no Ubuntu in this file. A node whose run failed or is
   incomplete: column shows "not run" / "failed" with the reason from CHAIN.txt.
2b. NEW results/rocky8-rocm10.2/admin-actions-rocky8.md: short, simple, not wordy. One table: # | item | nodes |
   our workaround | suggested fix. Items (check each against the logs, add only if the logs confirm):
   /dev/kfd and /dev/dri/renderD* were 0660 root:993 on node6101-c1 on 2026-12-04 (no GPU access; udev MODE 0666);
   no ionic user-space verbs provider in the images (we built rdma-core 66.0 with a PCI-ID match patch; install
   AMD's libionic matching ionic_rdma 26.08.17); libxpmem.so.0 missing on node6101-c1..6103-c1 (copied from
   node6100-c1, amd-software/rocky8/deps/lib64/libxpmem.README; install libxpmem); images differ (node6100-c1
   rdma-core 2604 DOCA + perftest, others libibverbs 48; use one image); no perftest/pciutils-devel; the
   /orcd/data/orcd/022 automount was missing on 2026-12-03; ssh between containers fails (MPI started via srun);
   2-node network of node6102-c1/node6103-c1 not ready. Suggest fixes only, no criticism. Link it from
   rocky8-rocm10.2.md and rocky8-network-check.md.
3. Decide "almost the same" per node: every row same within noise, or every row outside noise has |change| <= 10%.
   If all three nodes are almost the same as node6100-c1: add (or replace the existing node sentence with) one sentence to the summary at the top of
   rocky8-rocm10.2.md saying that node6100-c1, node6101-c1, node6102-c1 and node6103-c1 give the same 1-node results
   under Rocky 8 with ROCm 10.2, with a link to node-comparison-rocky8.md. If not: one sentence naming the nodes
   that are the same and the rows that differ, with the link. Print the decision with the rows outside noise.
4. results/rocky8-rocm10.2/rocky8-rocm10.2.md: add a 2-node section (setup: hosts, Slurm launch, transport from the
   logs, link to rocky8-network-check.md; tables for RCCL 2-node bandwidth incl. PPN scaling, RCCL 2-node latency,
   rocHPL 16 GPUs) and a short network section (Pollara usable or not, one line of numbers, link). Mention that
   node6101-c1..6103-c1 ran the 1-node set (link to node-comparison-rocky8.md); 6102/6103 had no 2-node tests
   (network not ready). Do not compare with Ubuntu or B200 in this file.
5. results/rocky8-rocm10.2/rocky8-vs-ubuntu.md: add a 2-node section, Rocky 8 (run B) vs Ubuntu ROCm 10.2 2-node,
   same columns and noise rule as the 1-node sections. State the transport of both (Rocky 8: from netmode.txt and
   logs; Ubuntu: RoCE over 8 ionic rails with AMD libionic) and the provider difference (rdma-core 66.0 upstream
   ionic vs AMD's libionic) if Pollara was used; if TCP was used, say that this explains the differences where
   the logs show it; mark deductions. Update the summary at the top. No ROCm 7.14 or 10.1 anywhere.
6. results/rocky8-rocm10.2/mi355x-rocky8-rocm10.2-vs-b200.md: replace every 2-node "not run" (summary table,
   rocHPL 16 GPUs row, inter-node bandwidth and latency, the "Not run. 2-node RCCL tests need ..." text) with the
   run B results vs the B200 2-node numbers already used there, same table style. State the MI355X transport
   (from the logs). Do not mention Ubuntu, ROCm 10.1 or other result files.
7. Do not change rocm-10.2-vs-10.1-vs-7.14.md or any file outside results/rocky8-rocm10.2/. Do not create
   node6100-vs-node6101-rocky8.md.
8. A test that failed or did not run: say so with the reason from the logs; keep the section.
9. Check links: python3 common/fix_md_links.py results/rocky8-rocm10.2
Style: short, simple sentences; precise technical terms, no figurative or vague wording; every number from the
files, never guessed; times in US Eastern time; paths relative to amd-ubuntu/. Never copy tokens or keys.
Do not run any benchmark, do not ssh, do not use git. At the end print the changed files, one line each, the
Pollara verdict and the "almost the same" decision.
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
  if [[ $rc -eq 0 && -s $RD/rocky8-network-check.md && -s $RD/admin-actions-rocky8.md ]]; then say "Claude write-up done"; ok=0; break; fi
  fails=$((fails + 1)); say "Claude: rc=$rc, $( (( fails >= 2 )) && echo 'failed twice, stop' || echo 'retry once')"
  (( fails >= 2 )) && break; sleep 60
done
say "Claude last lines: $(tail -8 "$L/claude.out" | tr '\n' ' ' | cut -c1-800)"

python3 "$A/common/fix_md_links.py" "$RD" > "$L/links.log" 2>&1; say "links: $(tail -1 "$L/links.log")"
say "rocky8-vs-ubuntu.md mentions of 7.14/10.1: $(grep -ciE '7\.14|10\.1\b' "$RD/rocky8-vs-ubuntu.md" 2>/dev/null)"
say "node-comparison-rocky8.md mentions of Ubuntu/7.14/10.1: $(grep -ciE 'ubuntu|7\.14|10\.1\b' "$RD/node-comparison-rocky8.md" 2>/dev/null)"
echo "$(date -Iseconds) claude=$([[ $ok == 0 ]] && echo ok || echo failed); pollara=$([[ -s $RD/netcheck/POLLARA_OK ]] && echo ok || echo no); 2node=$(cat $RD/2node/netmode.txt 2>/dev/null | cut -d' ' -f1)" > "$L/DONE_all"
say "write-up pipeline DONE ($(cat "$L/DONE_all"))"
[[ $ok == 0 ]] || { say "no push: write-up failed"; exit 1; }

MSG="Rocky 8 ROCm 10.2: Pollara network check, 2-node tests (node6100-c1 + node6101-c1), 1-node tests on node6101-c1..6103-c1
New: rocky8-network-check.md, admin-actions-rocky8.md; node6101-c1 in node-comparison-rocky8.md. $(cat "$L/DONE_all")

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
$B/sync-and-push.sh "$MSG" > "$L/push.log" 2>&1; rc=$?
if [[ $rc -ne 0 ]]; then
  say "push from $(hostname -s) failed (rc=$rc), retry once on login009"
  ssh -o BatchMode=yes login009 "$B/sync-and-push.sh $(printf %q "$MSG")" >> "$L/push.log" 2>&1; rc=$?
fi
say "push rc=$rc: $(grep -m1 'pushed:' "$L/push.log" | cut -c1-120)"
