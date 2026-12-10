#!/usr/bin/env bash
# ROCm 10.2 2-node tests on node6100-c1 + node6101-c1 (Rocky 8.10 containers, one Slurm job on both nodes),
# same tests as the Ubuntu ROCm 10.2 2-node run (../rocm-10.2/run_rocm10.2_all.sh stages 6-8):
#   1. RCCL 2-node bandwidth: smoke, 6 collectives at PPN=8 (16 ranks), PPN 1/2/4 (rccl-tests/run_part_b_2node.sh)
#   2. RCCL 2-node latency (../rocm-10.2/run_rccl_lat_2node_rocm10.2.sh): PPN=1 and PPN=8 over 2 nodes, 1-node reference
#   3. rocHPL 16 GPUs (smoke at N=131072, then mem_frac 0.75, retry 0.6)
# Differences from Ubuntu, forced by the containers:
#   - mpirun starts the remote ranks through Slurm (PRRTE plm slurm, srun), not ssh: ssh into the
#     containers fails. Hosts are the Slurm names node6100-c1, node6101-c1.
#   - the containers have no RDMA devices ("NET/IB : No device found"; only lo and mv0), so RCCL uses
#     NET/Socket (TCP) on mv0 and rocHPL uses UCX tcp on mv0. Ubuntu used RoCE (8 ionic rails).
#     The NCCL_NET=IB latency setting is skipped (no IB devices).
# Results: results/rocky8-rocm10.2/2node/; logs: logs/node6100/rocky8-rocm10.2/2node/. Writes driver/DONE_tests.
#   sbatch rocky8-rocm10.2/slurm_tests_2node.sbatch
set -uo pipefail
A=/orcd/data/orcd/022/benchmarks/amd-ubuntu; H=$A/rocky8-rocm10.2
SW_R8_RC=/orcd/data/orcd/022/benchmarks/amd-software/rocky8/rdma-core-66.0
export NET_IF=mv0 PMIX_MCA_gds=hash GPU_LOCKS_HELD=1 SKIP_SSH_CHECK=1 ALLOW_SOCKET=1
export ROCM_STACK=10.2 OUT_RESULTS=$A/results/rocky8-rocm10.2/${OUT2:-2node} OUT_LOGS=$A/logs/node6100/rocky8-rocm10.2/${OUT2:-2node}
export HOSTS="node6100-c1 node6101-c1" PEER=node6101-c1
export LAT_TWO="node6100-c1 node6101-c1" LAT_ONE="node6100-c1" LAT_NO_NETIB=1
mkdir -p "$OUT_RESULTS" "$OUT_LOGS/driver"
DRV=$OUT_LOGS/driver; ST=$DRV/CHAIN.txt; rm -f "$DRV/DONE_tests"
say() { echo "[$(date -Iseconds)] $*" | tee -a "$ST"; }
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
source "$A/common/env.sh"
# Pollara (ionic RoCE v2) mode: run_netcheck_rocky8.sh writes netcheck/POLLARA_OK (rail list) when ionic RDMA
# works from the containers with rdma-core 66.0 (amd-software/rocky8/rdma-core-66.0, has the ionic provider).
# Then RCCL uses NET/IB on the 8 ionic rails (GID index 1) and rocHPL UCX rc_verbs on them, as on Ubuntu.
# Otherwise: TCP on mv0 as described above.
POK=$A/results/rocky8-rocm10.2/netcheck/POLLARA_OK
if [[ -s $POK && ${FORCE_TCP:-0} != 1 ]]; then
  export NETMODE=pollara
  export LD_LIBRARY_PATH=$SW_R8_RC/lib64:$LD_LIBRARY_PATH
  export IB_HCA=$(paste -sd, "$POK") GID=1 ALLOW_SOCKET=0 LAT_NO_NETIB=0
  HPL_UCX_DEVS=$(sed 's/$/:1/' "$POK" | paste -sd,),mv0
else
  export NETMODE=tcp
fi
say "Rocky 8 ROCm 10.2 2-node chain start on $(hostname -s), Slurm job ${SLURM_JOB_ID:-none}, nodes ${SLURM_JOB_NODELIST:-?}"
say "NETMODE=$NETMODE IB_HCA=${IB_HCA:-} ALLOW_SOCKET=$ALLOW_SOCKET LAT_NO_NETIB=$LAT_NO_NETIB"
echo "NETMODE=$NETMODE IB_HCA=${IB_HCA:-} GID=${GID:-} LD_LIBRARY_PATH=$LD_LIBRARY_PATH" > "$OUT_RESULTS/netmode.txt"
{ echo "nodes=${SLURM_JOB_NODELIST:-}"; for h in node6100-c1 node6101-c1; do
    echo "--- $h"; srun -N1 -n1 -w "$h" --overlap bash -c 'hostname -s; ip -br addr | tr "\n" " "; echo; ls /dev/infiniband 2>&1 | head -3; ls /sys/class/infiniband 2>&1 | head -3' 2>&1; done
  echo "--- mpirun hostname test"; timeout 120 "$MPI_HOME/bin/mpirun" --prefix "$MPI_HOME" -np 2 --host node6100-c1:1,node6101-c1:1 \
      --mca oob_tcp_if_include mv0 hostname 2>&1
} > "$OUT_RESULTS/setup_2node.txt" 2>&1
say "setup: $(tr '\n' ' ' < "$OUT_RESULTS/setup_2node.txt" | cut -c1-400)"

stage() { local n=$1; shift; [[ -n ${STAGES:-} && " $STAGES " != *" $n "* ]] && return 0
  say "$n start"; "$@" > "$DRV/$n.log" 2>&1; say "$n rc=$?"; sleep 30; }

# 1. RCCL bandwidth
stage 1-rccl2 bash "$A/rccl-tests/run_part_b_2node.sh"
# 2. RCCL latency
stage 2-lat2 bash "$A/rocm-10.2/run_rccl_lat_2node_rocm10.2.sh"
# 3. rocHPL 16 GPUs: UCX rc_verbs on the ionic rails (NETMODE=pollara) or TCP on mv0 (NETMODE=tcp)
hpl16() {
  local HPLOUT=$LOG_ROOT/rochpl/rochpl_2node_$(date +%Y%m%d_%H%M%S); mkdir -p "$HPLOUT"
  echo "$HPLOUT" > "$RESULTS/rochpl_run_dir.txt"
  export HPL_HOSTS="node6100-c1:8,node6101-c1:8"
  if [[ $NETMODE == pollara ]]; then export UCX_TLS=self,sm,rocm,rc_verbs,tcp UCX_NET_DEVICES=$HPL_UCX_DEVS GID=1
  else export UCX_TLS=self,sm,rocm,tcp UCX_NET_DEVICES=mv0; fi
  echo "rocHPL UCX_TLS=$UCX_TLS UCX_NET_DEVICES=$UCX_NET_DEVICES"
  OUT=$HPLOUT N=131072 IT=1 bash "$H/run_rochpl_rocky8.sh" 16 || { echo "rocHPL 16-GPU smoke failed"; return 1; }
  sed -i '$d' "$HPLOUT/summary.txt"
  OUT=$HPLOUT bash "$H/run_rochpl_rocky8.sh" 16 0.75 || OUT=$HPLOUT bash "$H/run_rochpl_rocky8.sh" 16 0.6
  { echo "run,gpus,nodes,P,Q,N,NB,time_s,hpl_tflops,hpl_per_gpu,mem_frac,passed"
    awk -v run="$(basename "$HPLOUT")" 'NF>=10 {printf "%s,%s,2,%s,%s,%s,%s,%s,%s,%.2f,%s,%s\n", run,$1,$2,$3,$4,$5,$6,$7,$7/$1,$10,$8}' "$HPLOUT/summary.txt"
  } > "$RESULTS/rochpl_2node.csv"
  cat "$HPLOUT/summary.txt"
}
stage 3-hpl16 hpl16

date -Iseconds > "$DRV/DONE_tests"
say "Rocky 8 ROCm 10.2 2-node chain DONE"
