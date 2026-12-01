#!/usr/bin/env bash
# Rocky 8 copy of ../rocm-10.2/run_rccl_why_1node.sh: ROCm 10.2 only (no 7.14 runs), logs under
# $OUT_LOGS/rccl, MPI interface $NET_IF (mv0), no analysis script (digest by grep at the end).
# Why did 1-node RCCL latency change from ROCm 7.14 to 10.2 (results/rocm-10.2/rocm10.2-vs-rocm7.14.md §5.1)?
# On node6100, under one GPU lock:
#   1. debug runs, both stacks: NCCL_DEBUG=INFO, NCCL_DEBUG_SUBSYS=INIT,TUNING,COLL,ENV into per-rank
#      files (NCCL_DEBUG_FILE, so stdout stays clean), sizes 8 B - 1 MB, 5 iters, one collective at a
#      time -> which implementation (DDA, MSCCL, ring/tree) and settings RCCL picks;
#   2. timing, default, both stacks: same as run_rccl_lat_1node.sh (1000 iters + 100 warm-up);
#   3. timing, 10.2 with RCCL_DDA_ENABLE=0: does the gap to 7.14 go away without the new DDA path?
# Then analyze_rccl_why_1node.py writes results/rocm-10.2/rccl-lat-1node-rocm10.2-why.md and §5.1.1 of
# results/rocm-10.2/rocm10.2-vs-rocm7.14.md, and DONE_why tells push_why_when_done.sh (login node) to push.
#   ./launch.sh node6100 rocm-10.2/run_rccl_why_1node.sh
set -uo pipefail
BR=/orcd/data/orcd/022/benchmarks/amd-ubuntu
TS=$(date +%Y%m%d_%H%M%S)
OUT=${OUT_LOGS:?}/rccl/why_1node_$TS; mkdir -p "$OUT"
DONE=$OUT_LOGS/driver/DONE_why; mkdir -p "$(dirname "$DONE")"; rm -f "$DONE"
STATE=$OUT/STATE.txt
say() { echo "[$(date -Iseconds)] $*" | tee -a "$STATE"; }
say "why-1node run start ($OUT)"

LOCK=/dev/shm/shaohao-gpu.lock
say "waiting for $LOCK"
exec 9>>"$LOCK"; flock 9
say "got lock"
export GPU_LOCKS_HELD=1

DBG_COLLS="sendrecv all_reduce all_gather broadcast alltoall"
TIME_COLLS="sendrecv all_reduce all_gather reduce_scatter broadcast alltoall"

# $1 stack  $2 tag  $3 EXTRA_ENV: timing run, like run_rccl_lat_1node.sh
timing() {
  ( export ROCM_STACK=$1; unset RESULTS_SUBDIR
    source $BR/common/env.sh; cd $BR/rccl-tests
    rm -f "$LOG_ROOT/rccl/CURRENT_2NODE_DIR.txt"
    HOSTS="$INBAND_HOST" PPN_LIST=8 COLLECTIVES="$TIME_COLLS" MIN_BYTES=8 MAX_BYTES=4M ALLTOALL_MAX=4M \
      ITERS=1000 WARMUP=100 CHECK=0 OUT_TAG=why1n_$2 EXTRA_ENV="$3" \
      ./run-rccl-2node.sh > "$OUT/time_$1_$2.log" 2>&1
    cat "$LOG_ROOT/rccl/CURRENT_2NODE_DIR.txt" > "$OUT/time_$1_$2.dir" )
  say "timing $1 $2 (${3:-default}) -> $(cat "$OUT/time_$1_$2.dir" 2>/dev/null)"
}

# $1 stack: debug runs, one collective per mpirun, per-rank debug files
debug() {
  ( export ROCM_STACK=$1; unset RESULTS_SUBDIR
    source $BR/common/env.sh; cd $BR/rccl-tests
    for coll in $DBG_COLLS; do
      d=$OUT/debug_$1/$coll; mkdir -p "$d"
      timeout 600 "$MPI_HOME/bin/mpirun" --prefix "$MPI_HOME" -np 8 --host "$INBAND_HOST:8" \
          --map-by ppr:8:node --bind-to none --mca plm_rsh_args "-o BatchMode=yes" \
          --mca btl tcp,self --mca btl_tcp_if_include $NET_IF --mca oob_tcp_if_include $NET_IF \
          -x PATH -x LD_LIBRARY_PATH -x NCCL_DEBUG=INFO -x NCCL_DEBUG_SUBSYS=INIT,TUNING,COLL,ENV \
          -x NCCL_DEBUG_FILE="$d/rank.%h.%p.log" \
          $BR/rccl-tests/numa-bind.sh "$RCCL_TESTS_MPI_DIR/${coll}_perf" -b 8 -e 1M -f 2 -g 1 -n 5 -w 1 -c 0 \
          > "$d.out" 2>&1
      echo "$coll rc=$?"
    done ) >> "$STATE" 2>&1
  say "debug $1 done"
}

debug 10.2
timing 10.2 default ""
timing 10.2 nodda   "RCCL_DDA_ENABLE=0"

# digest of the debug runs (selection lines, all ranks) and the timing summaries
{ for d in "$OUT"/debug_10.2/*/; do
    echo "== debug $(basename "$d")"
    cat "$d"/rank.*.log 2>/dev/null | grep -oE "[A-Za-z]+ impl selected: algo [^ ]+|taking DDA fabric [^:]+ path|[A-Za-z]+: [0-9]+ Bytes -> Algo [^ ]+ proto [^ ]+|rcclSelect[A-Za-z]+|disqualified" \
      | sort | uniq -c | sort -rn | head -30
  done
  for f in "$OUT"/time_*.dir; do echo "== timing $(basename "$f" .dir)"; cat "$(cat "$f")/rccl_summary.txt" 2>/dev/null; done
} > "$OUT/digest.txt" 2>&1
say "digest -> $OUT/digest.txt"
echo "$OUT" > "$DONE"
say "DONE"
