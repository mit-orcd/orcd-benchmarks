#!/usr/bin/env bash
# Hang watchdog for the Rocky 8 jobs (slurm_watchdog_rocky8.sbatch). Args: JOBID:LOGDIR ...
# Every 10 min: a RUNNING job that has run > 2 h and wrote no file under LOGDIR in the last 2 h counts as hung.
# Then: process list + GPU state on its nodes and the tails of its newest logs -> logs/rocky8-netcheck/HANG_<job>.txt,
# then scancel. Exits when no listed job is pending or running.
set -uo pipefail
A=/orcd/data/orcd/022/benchmarks/amd-ubuntu; R=/orcd/data/orcd/022/benchmarks/amd-software/rocm-10.2.0
W=$A/logs/rocky8-netcheck/watchdog.log
say() { echo "[$(TZ=America/New_York date '+%F %T %Z')] $*" >> "$W"; }
say "watchdog start on $(hostname -s): $*"
while :; do
  alive=0
  for jd in "$@"; do J=${jd%%:*} D=${jd#*:}
    read -r st el nl < <(squeue -h -j "$J" -o "%T %M %N" 2>/dev/null)
    [[ -z ${st:-} ]] && continue
    alive=1; [[ $st == RUNNING ]] || continue
    # elapsed [d-]hh:mm:ss or mm:ss -> seconds
    s=$(awk -v t="$el" 'BEGIN{d=0; if (t ~ /-/) {split(t,a,"-"); d=a[1]; t=a[2]} n=split(t,b,":"); x=0; for(i=1;i<=n;i++) x=x*60+b[i]; print d*86400+x}')
    (( s > 7200 )) || continue
    [[ -n $(find "$D" -maxdepth 6 -type f -mmin -120 -print -quit 2>/dev/null) ]] && continue
    H=$A/logs/rocky8-netcheck/HANG_$J.txt
    say "job $J ($st $el, nodes $nl): no file under $D written in 2 h -> diagnostics to $H, then scancel"
    { echo "# job $J hung: elapsed $el, nodes $nl, logdir $D, $(TZ=America/New_York date)"
      scontrol show job "$J" 2>&1 | head -30
      for n in $(scontrol show hostnames "$nl"); do echo "=== $n"
        timeout 180 srun --jobid="$J" --overlap -N1 -n1 -w "$n" bash -c \
          "ps -u $USER -o pid,etime,stat,pcpu,rss,cmd --sort=-etime | cut -c1-250 | head -40; echo '--- GPU'; $R/bin/rocm-smi --showuse --showmemuse 2>&1 | head -40" 2>&1
      done
      echo "=== newest logs"
      find "$D" -maxdepth 6 -type f -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -4 | while read -r t f; do
        echo "--- $f ($(date -d @${t%.*} '+%F %T'))"; tail -30 "$f"; done
    } > "$H" 2>&1
    scancel "$J"; say "scancel $J rc=$?"
  done
  (( alive )) || { say "no listed job left, watchdog exit"; exit 0; }
  sleep 600
done
