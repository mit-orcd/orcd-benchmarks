#!/usr/bin/env bash
# Pollara-only reruns on node6100-c1 + node6101-c1 (Rocky 8.10 containers), 2026-12-11. Pollara (ionic RoCE v2,
# GID index 1) only: no TCP data path, no fallback. A failed run is retried once, then recorded as failed.
#   1. OSU 7.5 osu_latency / osu_bw / osu_bibw, 1 rank per node, one ionic rail (rocep6s0).
#      Fix vs 2026-12-11 run: --mca pml_ucx_devices any --mca pml_ucx_tls any (default filter = mlx* only).
#      UCX transports: rc_verbs and ud_verbs, host and GPU buffers. 300 s cap per run.
#   2. RCCL 2-node bandwidth (rccl-tests/run_part_b_2node.sh) over the 8 ionic rails with NCCL_NET=IB
#      (the default IB-CAST transport failed: needs AMD libionic GDA calls).
#   3. rocHPL 16 GPUs, UCX ud_verbs on the 8 ionic rails (rc_verbs failed: ibv_create_srq not supported).
#      N=131072 (smoke, 900 s cap) then N=460800 (~106 GB per GPU, 1800 s cap).
# Results: results/rocky8-rocm10.2/2node-pollara-rerun/; logs: logs/node6100/rocky8-rocm10.2/2node-pollara-rerun/.
set -uo pipefail
A=/orcd/data/orcd/022/benchmarks/amd-ubuntu; H=$A/rocky8-rocm10.2; SW=/orcd/data/orcd/022/benchmarks/amd-software
R=$SW/rocm-10.2.0; RC=$SW/rocky8/rdma-core-66.0; OSU=$SW/rocky8/osu-7.5-rocm10.2; OMPI=$SW/rocky8/ompi-5.0.8-rocm10.2
RES=$A/results/rocky8-rocm10.2/2node-pollara-rerun; LOGD=$A/logs/node6100/rocky8-rocm10.2/2node-pollara-rerun
mkdir -p "$RES" "$LOGD/osu" "$LOGD/driver"; ST=$LOGD/driver/CHAIN.txt
say() { echo "[$(TZ=America/New_York date '+%F %T %Z')] $*" | tee -a "$ST"; }
POK=$A/results/rocky8-rocm10.2/netcheck/POLLARA_OK
RAILS=($(cat "$POK")); C=node6100-c1 S=node6101-c1
export PMIX_MCA_gds=hash
say "Pollara rerun start, job ${SLURM_JOB_ID:-none}, nodes ${SLURM_JOB_NODELIST:-?}, rails ${RAILS[*]}"

# ---- 1. OSU ----------------------------------------------------------------------------------------------
stage1() {
  ( export LD_LIBRARY_PATH=$RC/lib64:$OMPI/openmpi/lib:$OMPI/ucx/lib:$R/lib:$SW/rocky8/deps/lib64:$SW/rocky8/deps/lib:${LD_LIBRARY_PATH:-}
    export PATH=$RC/bin:$OMPI/openmpi/bin:$R/bin:$PATH
    P2P=$OSU/libexec/osu-micro-benchmarks/mpi/pt2pt; CSV=$RES/osu_pollara.csv; D=${RAILS[0]}
    echo "test,transport,buffers,device,metric,value,unit,status,log" > "$CSV"
    for tl in rc_verbs ud_verbs; do for t in osu_latency osu_bw osu_bibw; do for buf in "H H" "D D"; do
      tls=self,$tl; [[ $buf == "D D" ]] && tls+=,rocm
      st=FAILED
      for try in 1 2; do out=$LOGD/osu/${t}_${tl}_${buf// /}_try$try.txt
        timeout 300 mpirun --prefix "$OMPI/openmpi" -np 2 --host $C:1,$S:1 --map-by node --bind-to none \
          --mca pml ucx --mca pml_ucx_devices any --mca pml_ucx_tls any --mca btl '^vader,tcp,openib,uct' \
          --mca oob_tcp_if_include mv0 \
          -x PATH -x LD_LIBRARY_PATH -x PMIX_MCA_gds -x UCX_WARN_UNUSED_ENV_VARS=n \
          -x UCX_TLS=$tls -x UCX_NET_DEVICES=$D:1 -x UCX_IB_GID_INDEX=1 \
          "$P2P/$t" -m 1:4194304 $buf > "$out" 2>&1; rc=$?
        echo "# rc=$rc" >> "$out"
        grep -qE '^4194304' "$out" && { st=ok; break; }
        [[ $rc == 124 ]] && st=TIMEOUT
      done
      unit="MB/s"; [[ $t == osu_latency ]] && unit=us
      small=$(awk '$1=="8" {print $2}' "$out"); big=$(awk '$1=="4194304" {print $2}' "$out")
      echo "$t,$tl,${buf// /},$D,8B,${small:--},$unit,$st,${out#$A/}" >> "$CSV"
      echo "$t,$tl,${buf// /},$D,4MiB,${big:--},$unit,$st,${out#$A/}" >> "$CSV"
      echo "OSU $t $tl $buf: $st 8 B ${small:--} $unit, 4 MiB ${big:--} $unit"
    done; done; done
    grep -q ',ok,' "$CSV" ) }

# ---- 2. RCCL 2-node bandwidth, NCCL_NET=IB ----------------------------------------------------------------
stage2() {
  ( export NET_IF=mv0 GPU_LOCKS_HELD=1 SKIP_SSH_CHECK=1 ALLOW_SOCKET=0 ROCM_STACK=10.2
    export OUT_RESULTS=$RES OUT_LOGS=$LOGD HOSTS="$C $S" PEER=$S
    unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
    source "$A/common/env.sh"
    export LD_LIBRARY_PATH=$RC/lib64:$LD_LIBRARY_PATH
    export IB_HCA=$(paste -sd, "$POK") GID=1 EXTRA_ENV="NCCL_NET=IB"
    echo "IB_HCA=$IB_HCA GID=$GID EXTRA_ENV=$EXTRA_ENV"
    bash "$A/rccl-tests/run_part_b_2node.sh" ) }

# ---- 3. rocHPL 16 GPUs, ud_verbs ------------------------------------------------------------------------------
stage3() {
  ( export NET_IF=mv0 ROCM_STACK=10.2 OUT_RESULTS=$RES OUT_LOGS=$LOGD PEER=$S
    source "$A/common/env.sh"
    export LD_LIBRARY_PATH=$RC/lib64:$SW/rocky8/deps/lib64:$LD_LIBRARY_PATH
    HPLOUT=$LOGD/rochpl/rochpl_2node_$(date +%Y%m%d_%H%M%S); mkdir -p "$HPLOUT"; echo "$HPLOUT" > "$RES/rochpl_run_dir.txt"
    export HPL_HOSTS="$C:8,$S:8" GID=1 UCX_TLS=self,sm,rocm,ud_verbs
    export UCX_NET_DEVICES=$(sed 's/$/:1/' "$POK" | paste -sd,)
    export EXTRA_MPI="--mca pml_ucx_devices any --mca pml_ucx_tls any"
    echo "rocHPL UCX_TLS=$UCX_TLS UCX_NET_DEVICES=$UCX_NET_DEVICES EXTRA_MPI=$EXTRA_MPI"
    hpl() { local cap=$1 n=$2 it=$3 try; for try in 1 2; do
        OUT=$HPLOUT N=$n IT=$it timeout $cap bash "$H/run_rochpl_rocky8.sh" 16; local rc=$?
        (( rc == 0 )) && return 0
        # killed by the cap: run_rochpl_rocky8.sh wrote no summary row
        (( rc == 124 )) && echo "16 4 4 $n 512 - 0.0 0 124 cap${cap}s $HPLOUT/rochpl_g16_N${n}_NB512.log" >> "$HPLOUT/summary.txt"
        cp "$HPLOUT/rochpl_g16_N${n}_NB512.log" "$HPLOUT/rochpl_g16_N${n}_NB512.try$try.log" 2>/dev/null
        echo "rocHPL N=$n try $try failed (rc=$rc)"; sleep 30; done; return 1; }
    hpl 900 131072 1 || { echo "rocHPL 16-GPU smoke failed twice: N=460800 not run"; exit 1; }
    hpl 1800 460800 2
    { echo "run,gpus,nodes,P,Q,N,NB,time_s,hpl_tflops,hpl_per_gpu,mem_frac,passed,rc"
      awk -v run="$(basename "$HPLOUT")" 'NF>=10 {printf "%s,%s,2,%s,%s,%s,%s,%s,%s,%.2f,%s,%s,%s\n", run,$1,$2,$3,$4,$5,$6,$7,$7/$1,$10,$8,$9}' "$HPLOUT/summary.txt"
    } > "$RES/rochpl_2node.csv"
    cat "$HPLOUT/summary.txt" ) }

stage() { local n=$1; shift; say "$n start"; "$@" > "$LOGD/driver/$n.log" 2>&1; say "$n rc=$?"; sleep 30; }
stage 1-osu stage1
stage 2-rccl2 stage2
stage 3-hpl16 stage3
date -Iseconds > "$LOGD/driver/DONE_tests"
say "Pollara rerun DONE"
