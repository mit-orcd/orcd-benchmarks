#!/usr/bin/env bash
# Raw network check node6100-c1 <-> node6101-c1 (Rocky 8.10 Slurm containers), one Slurm job on both nodes.
# Question: can the AMD Pensando Pollara (ionic, RoCE v2) NICs be used from inside the containers?
#   0. inventory on both nodes: /sys/class/infiniband, drivers, port state, GIDs, rdma link, ibv_devices with
#      the container's rdma-core and with ours (amd-software/rocky8/rdma-core-66.0, has the ionic provider)
#   1. perftest per ionic rail r (node6100 rail r -> node6101 rail r, same /27 subnet), GID index 1 (RoCE v2 IPv4):
#      ib_write_bw, ib_read_bw (1 MiB, 4 QPs, 10 s), ib_write_lat, ib_send_lat (8 B)
#   2. perftest all 8 rails at the same time (aggregate ib_write_bw), host memory and GPU memory (--use_rocm,
#      GPU i paired with rail i in PCI order) when perftest has ROCm support
#   3. perftest on the mlx5 InfiniBand port (ibp212s0) for reference
#   4. TCP on mv0: ping RTT, iperf3 1 and 8 streams
#   5. OSU 7.5 osu_latency / osu_bw / osu_bibw, 1 rank per node, UCX: rc_verbs on one ionic rail (host and GPU
#      buffers) and tcp on mv0
# Results: results/rocky8-rocm10.2/netcheck/ (netcheck.csv, inventory.txt, POLLARA_OK if ionic RDMA works);
# logs: logs/rocky8-netcheck/run_<ts>/. Each test runs once; a failed test is retried once.
set -uo pipefail
A=/orcd/data/orcd/022/benchmarks/amd-ubuntu; SW=/orcd/data/orcd/022/benchmarks/amd-software
R=$SW/rocm-10.2.0; RC=$SW/rocky8/rdma-core-66.0; OSU=$SW/rocky8/osu-7.5-rocm10.2; OMPI=$SW/rocky8/ompi-5.0.8-rocm10.2
RES=$A/results/rocky8-rocm10.2/netcheck; L=$A/logs/rocky8-netcheck/run_$(date +%Y%m%d_%H%M%S)
# NC_PARTS: sections to run (default all). A partial run (e.g. NC_PARTS="2gpu") appends to netcheck.csv and keeps POLLARA_OK.
NC_PARTS=${NC_PARTS:-"0 1 2 3 4 5"}; part() { [[ " $NC_PARTS " == *" $1 "* ]]; }
mkdir -p "$RES" "$L"; CSV=$RES/netcheck.csv
if part 1; then rm -f "$RES/POLLARA_OK"; echo "test,device,memory,transport,metric,value,unit,log" > "$CSV"; fi
ST=$L/STATE.txt; say() { echo "[$(date -Iseconds)] $*" | tee -a "$ST"; }
C=node6100-c1 S=node6101-c1
export PMIX_MCA_gds=hash
export LD_LIBRARY_PATH=$RC/lib64:$OMPI/openmpi/lib:$OMPI/ucx/lib:$R/lib:$SW/rocky8/deps/lib64:$SW/rocky8/deps/lib:${LD_LIBRARY_PATH:-}
export PATH=$RC/bin:$OMPI/openmpi/bin:$R/bin:$PATH
on() { local h=$1; shift; srun --overlap -N1 -n1 -w "$h" "$@"; }
say "netcheck start, job ${SLURM_JOB_ID:-none}, nodes ${SLURM_JOB_NODELIST:-?}, log $L"
[[ -f $RC/READY ]] || { say "rdma-core 66.0 build not READY ($(cat "$RC/FAILED" 2>/dev/null)); only TCP tests"; }

# ---- 0. inventory -------------------------------------------------------------------------------------
inv() {
  echo "== $(hostname -s)  $(. /etc/os-release; echo $PRETTY_NAME)  kernel $(uname -r)"
  echo "net: $(ip -br addr | tr '\n' ' ')"
  echo "container rdma-core: $(rpm -qa | grep -E '^(rdma-core|libibverbs)-[0-9]' | tr '\n' ' '); providers: $(ls /usr/lib64/libibverbs/ 2>/dev/null | tr '\n' ' ')"
  echo "kernel modules: $(lsmod | awk '$1~/^(ionic|ionic_rdma|mlx5_ib|ib_peer_mem|ib_uverbs)$/ {print $1}' | tr '\n' ' ')"
  echo "ionic module version: $(cat /sys/module/ionic/version 2>/dev/null) ionic_rdma: $(cat /sys/module/ionic_rdma/version 2>/dev/null)"
  for d in /sys/class/infiniband/*; do b=$(basename "$d")
    printf '%-14s drv=%-9s pci=%s numa=%s %s %s %s gid1=%s (%s)\n' "$b" "$(basename "$(readlink "$d/device/driver")")" \
      "$(basename "$(readlink -f "$d/device")")" "$(cat "$d/device/numa_node")" "$(cat "$d/ports/1/state")" "$(cat "$d/ports/1/rate")" \
      "$(cat "$d/ports/1/link_layer")" "$(cat "$d/ports/1/gids/1" 2>/dev/null)" "$(cat "$d/ports/1/gid_attrs/types/1" 2>/dev/null)"
  done
  echo "--- rdma link"; rdma link 2>&1; echo "--- rdma system"; rdma system 2>&1
  echo "--- ibv_devices, container rdma-core"; LD_LIBRARY_PATH= /usr/bin/ibv_devices 2>&1 || echo "(no ibv_devices in container)"
  echo "--- ibv_devices, rdma-core 66.0"; "$RC/bin/ibv_devices" 2>&1
  echo "--- ibv_devinfo rocep6s0, rdma-core 66.0"; timeout 30 "$RC/bin/ibv_devinfo" -v -d rocep6s0 2>&1 | head -40
  echo "--- GPUs (PCI order)"; ls -d /sys/class/drm/card*/device 2>/dev/null | xargs -n1 readlink -f | xargs -n1 basename | sort -u | tr '\n' ' '; echo
}
if part 0; then { for h in $C $S; do on "$h" bash -c "$(declare -f inv); RC=$RC; inv"; done; } > "$RES/inventory.txt" 2>&1
cp "$RES/inventory.txt" "$L/"; fi
SIP=$(on $S ip -4 -o addr show mv0 | awk '{print $4}' | cut -d/ -f1); CIP=$(on $C ip -4 -o addr show mv0 | awk '{print $4}' | cut -d/ -f1)
say "mv0: $C $CIP, $S $SIP"
# ionic rails in PCI order, same names on both nodes; keep rails whose GID-1 IPv4 subnets (/27) match
RAILS=(); for d in $(on $C bash -c 'for d in /sys/class/infiniband/*; do [[ $(basename $(readlink $d/device/driver)) == ionic ]] && echo "$(basename $(readlink -f $d/device)) $(basename $d)"; done | sort | cut -d" " -f2'); do
  g1=$(on $C cat /sys/class/infiniband/$d/ports/1/gids/1); g2=$(on $S cat /sys/class/infiniband/$d/ports/1/gids/1 2>/dev/null)
  ip4() { local h=${1: -9}; h=${h//:/}; printf '%d.%d.%d.%d' 0x${h:0:2} 0x${h:2:2} 0x${h:4:2} 0x${h:6:2}; }
  s1=$(ip4 "$g1"); s2=$(ip4 "$g2"); say "rail $d: $C $s1, $S $s2"
  [[ ${s1%.*} == "${s2%.*}" ]] && RAILS+=("$d")
done
say "ionic rails usable for pairing: ${RAILS[*]:-none}"
GPUS=$(on $C bash -c 'ls -d /sys/class/drm/card*/device | xargs -n1 readlink -f | xargs -n1 basename | sort -u | wc -l')

# ---- perftest helpers ---------------------------------------------------------------------------------
PORT=18600
# the server step can take several seconds to start: wait for its "Waiting for client" line (max 60 s, then 5 s more)
waitsrv() { local i; for i in $(seq 1 60); do grep -qi "waiting for client" "$1" 2>/dev/null && { sleep 1; return 0; }; sleep 1; done; sleep 5; }
pt() {  # $1 tag $2 tool $3 device $4 memory(host|gpuN) $5... tool args ; server on $S, client on $C
  local tag=$1 tool=$2 dev=$3 mem=$4; shift 4; local args=("$@") try out
  [[ $mem == gpu* ]] && args+=(--use_rocm="${mem#gpu}")
  for try in 1 2; do
    PORT=$((PORT + 1)); out=$L/pt_${tag}_${dev}_${mem}_try$try
    on $S --gres=gpu:mi355x:8 timeout 150 stdbuf -oL -eL "$RC/bin/$tool" -d "$dev" -p $PORT "${args[@]}" > "$out.srv" 2>&1 &
    waitsrv "$out.srv"
    on $C --gres=gpu:mi355x:8 timeout 110 "$RC/bin/$tool" -d "$dev" -p $PORT "${args[@]}" "$SIP" > "$out.cli" 2>&1; local rc=$?
    wait
    if [[ $rc -eq 0 ]] && awk '$1 ~ /^[0-9]+$/ && NF>=4' "$out.cli" | grep -q .; then echo "$out.cli"; return 0; fi
    sleep 5
  done
  echo "$out.cli"; return 1
}
bwrow() { local f=$1 test=$2 dev=$3 mem=$4 tr=$5 v
  v=$(awk '$1 ~ /^[0-9]+$/ && NF>=4 {v=$4} END {print v}' "$f")
  echo "$test,$dev,$mem,$tr,bw_avg,${v:-FAILED},Gb/s,${f#$A/}" >> "$CSV"; echo "${v:-FAILED}"; }
latrow() { local f=$1 test=$2 dev=$3 mem=$4 tr=$5 t a
  read -r t a < <(awk '$1 ~ /^[0-9]+$/ && NF>=6 {t=$5; a=$6} END {print t, a}' "$f")
  echo "$test,$dev,$mem,$tr,lat_typical,${t:-FAILED},us,${f#$A/}" >> "$CSV"
  echo "$test,$dev,$mem,$tr,lat_avg,${a:-FAILED},us,${f#$A/}" >> "$CSV"; echo "${t:-FAILED}"; }
BWA=(-x 1 -F --report_gbits -s 1048576 -q 4 -D 10)
LATA=(-x 1 -F -s 8 -n 20000)

# ---- 1. per rail ----------------------------------------------------------------------------------------
NOK=0
if ! part 1; then NOK=$(wc -l < "$RES/POLLARA_OK" 2>/dev/null || echo 0)
elif [[ -f $RC/READY && ${#RAILS[@]} -gt 0 ]]; then
  for d in "${RAILS[@]}"; do
    f=$(pt wbw ib_write_bw "$d" host "${BWA[@]}"); v=$(bwrow "$f" ib_write_bw "$d" host "RoCEv2 ionic")
    [[ $v != FAILED ]] && NOK=$((NOK + 1))
    f=$(pt rbw ib_read_bw "$d" host "${BWA[@]}");  r=$(bwrow "$f" ib_read_bw "$d" host "RoCEv2 ionic")
    f=$(pt wlat ib_write_lat "$d" host "${LATA[@]}"); wl=$(latrow "$f" ib_write_lat "$d" host "RoCEv2 ionic")
    f=$(pt slat ib_send_lat "$d" host "${LATA[@]}"); sl=$(latrow "$f" ib_send_lat "$d" host "RoCEv2 ionic")
    say "rail $d: write_bw $v Gb/s, read_bw $r Gb/s, write_lat $wl us, send_lat $sl us"
  done
fi
if ! part 1; then :
elif (( NOK > 0 )); then
  printf '%s\n' "${RAILS[@]}" > "$RES/POLLARA_OK"; say "Pollara ionic RDMA works on $NOK of ${#RAILS[@]} rails -> POLLARA_OK"
else
  say "Pollara ionic RDMA does NOT work from the containers (see $L/pt_wbw_*); 2-node tests will use TCP on mv0"
fi

# ---- 2. all rails at once, host and GPU memory -------------------------------------------------------------
agg() {  # $1 memory: host|gpu
  local mem=$1 i=0 d sp cp tot=0 v
  for d in "${RAILS[@]}"; do sp+="timeout 150 stdbuf -oL -eL $RC/bin/ib_write_bw -d $d -p $((19000+i)) ${BWA[*]} $([[ $mem == gpu ]] && echo --use_rocm=$i) > $L/agg_${mem}_$d.srv 2>&1 & "
    cp+="timeout 110 $RC/bin/ib_write_bw -d $d -p $((19000+i)) ${BWA[*]} $([[ $mem == gpu ]] && echo --use_rocm=$i) $SIP > $L/agg_${mem}_$d.cli 2>&1 & "; i=$((i+1)); done
  on $S --gres=gpu:mi355x:8 bash -c "$sp wait" &
  for d in "${RAILS[@]}"; do waitsrv "$L/agg_${mem}_$d.srv"; done
  on $C --gres=gpu:mi355x:8 bash -c "$cp wait"; wait
  for d in "${RAILS[@]}"; do v=$(bwrow "$L/agg_${mem}_$d.cli" ib_write_bw_8rails "$d" "$mem" "RoCEv2 ionic")
    [[ $v != FAILED ]] && tot=$(awk -v a=$tot -v b=$v 'BEGIN{print a+b}'); done
  echo "ib_write_bw_8rails,sum,$mem,RoCEv2 ionic,bw_sum,$tot,Gb/s,logs/rocky8-netcheck/$(basename "$L")" >> "$CSV"
  say "8 rails at once ($mem memory): sum $tot Gb/s"
}
if (( NOK > 0 )) && { part 2 || part 2gpu; }; then
  part 2 && agg host
  # not "ib_write_bw -h | grep": -h exits non-zero, and with pipefail the test is false
  if grep -q use_rocm <<<"$("$RC/bin/ib_write_bw" -h 2>&1)"; then
    agg gpu
    f=$(pt wbwg ib_write_bw "${RAILS[0]}" gpu0 "${BWA[@]}"); say "rail ${RAILS[0]} GPU0 memory: $(bwrow "$f" ib_write_bw "${RAILS[0]}" gpu0 "RoCEv2 ionic") Gb/s"
    f=$(pt wlatg ib_write_lat "${RAILS[0]}" gpu0 "${LATA[@]}"); say "rail ${RAILS[0]} GPU0 write_lat: $(latrow "$f" ib_write_lat "${RAILS[0]}" gpu0 "RoCEv2 ionic") us"
  else say "perftest has no ROCm support: GPU-memory perftest skipped"; fi
fi

# ---- 3. mlx5 InfiniBand port (reference) ---------------------------------------------------------------------
if part 3 && [[ -f $RC/READY ]] && on $C test -e /sys/class/infiniband/ibp212s0; then
  f=$(pt ibw ib_write_bw ibp212s0 host -F --report_gbits -s 1048576 -q 4 -D 10); v=$(bwrow "$f" ib_write_bw ibp212s0 host "InfiniBand mlx5")
  f=$(pt ilat ib_write_lat ibp212s0 host -F -s 8 -n 20000); l=$(latrow "$f" ib_write_lat ibp212s0 host "InfiniBand mlx5")
  say "mlx5 ibp212s0 (InfiniBand NDR): write_bw $v Gb/s, write_lat $l us"
fi

# ---- 4. TCP on mv0 --------------------------------------------------------------------------------------------
if part 4; then on $C ping -c 50 -i 0.2 "$SIP" > "$L/ping.txt" 2>&1
rtt=$(awk -F/ '/rtt|round-trip/ {print $5}' "$L/ping.txt"); echo "ping_rtt,mv0,host,TCP/IP,rtt_avg,${rtt:-FAILED},ms,${L#$A/}/ping.txt" >> "$CSV"
for P in 1 8; do
  on $S timeout 90 iperf3 -s -1 -p $((5300+P)) > "$L/iperf3_P${P}.srv" 2>&1 & sleep 20
  on $C timeout 50 iperf3 -c "$SIP" -p $((5300+P)) -t 15 -P $P -f g > "$L/iperf3_P${P}.cli" 2>&1; wait
  v=$(awk '/receiver/ {for (i=1;i<=NF;i++) if ($i=="Gbits/sec") v=$(i-1)} END {print v}' "$L/iperf3_P${P}.cli")
  echo "iperf3_P$P,mv0,host,TCP,bw,${v:-FAILED},Gb/s,${L#$A/}/iperf3_P${P}.cli" >> "$CSV"; say "iperf3 mv0 $P stream(s): ${v:-FAILED} Gb/s"
done; fi

# ---- 5. OSU point-to-point -----------------------------------------------------------------------------------------
P2P=$OSU/libexec/osu-micro-benchmarks/mpi/pt2pt
osu() {  # $1 tag  $2 test  $3 buffers ("H H" | "D D")  $4.. -x settings
  local tag=$1 t=$2 buf=$3; shift 3; local xs=() kv try out
  for kv in "$@"; do xs+=(-x "$kv"); done
  for try in 1 2; do out=$L/osu_${tag}_${t}_${buf// /}_try$try.txt
    timeout 600 mpirun --prefix "$OMPI/openmpi" -np 2 --host $C:1,$S:1 --map-by node --bind-to none \
      --mca pml ucx --mca btl '^vader,tcp,openib,uct' --mca oob_tcp_if_include mv0 \
      -x PATH -x LD_LIBRARY_PATH -x PMIX_MCA_gds -x UCX_WARN_UNUSED_ENV_VARS=n "${xs[@]}" \
      "$P2P/$t" -m 1:4194304 $buf > "$out" 2>&1 && grep -qE '^4194304' "$out" && break
  done
  local col=2; [[ $t == osu_latency ]] && col=2
  local small big; small=$(awk '$1=="8" {print $2}' "$out"); big=$(awk '$1=="4194304" {print $2}' "$out")
  local unit="MB/s"; [[ $t == osu_latency ]] && unit=us
  echo "$t,$tag,${buf// /},UCX $tag,8B,${small:-FAILED},$unit,${out#$A/}" >> "$CSV"
  echo "$t,$tag,${buf// /},UCX $tag,4MiB,${big:-FAILED},$unit,${out#$A/}" >> "$CSV"
  say "OSU $t $tag $buf: 8 B ${small:-FAILED} $unit, 4 MiB ${big:-FAILED} $unit"
}
if ! part 5; then :
elif [[ -x $P2P/osu_latency ]]; then
  for t in osu_latency osu_bw osu_bibw; do
    osu tcp "$t" "H H" UCX_TLS=self,tcp UCX_NET_DEVICES=mv0
    if (( NOK > 0 )); then
      osu "rc_${RAILS[0]}" "$t" "H H" UCX_TLS=self,rc_verbs,tcp UCX_NET_DEVICES=${RAILS[0]}:1,mv0 UCX_IB_GID_INDEX=1
      osu "rc_${RAILS[0]}" "$t" "D D" UCX_TLS=self,rc_verbs,rocm,tcp UCX_NET_DEVICES=${RAILS[0]}:1,mv0 UCX_IB_GID_INDEX=1
    fi
  done
else say "OSU not built: OSU tests skipped"; fi

date -Iseconds > "$L/DONE"; part 1 && ln -sfn "$L" "$A/logs/rocky8-netcheck/latest"
say "netcheck DONE: Pollara $( [[ -f $RES/POLLARA_OK ]] && echo OK || echo 'not usable'), csv $CSV"
