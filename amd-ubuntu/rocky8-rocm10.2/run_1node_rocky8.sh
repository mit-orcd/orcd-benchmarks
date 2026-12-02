#!/usr/bin/env bash
# ROCm 10.2 1-node tests on node6100 under Rocky Linux 8 (Slurm node node6100-c1, mit_testing), with the
# Rocky 8 builds (build_rocky8.sh). Same tests and settings as the ROCm 10.2 1-node chain:
#   0. setup record (OS, glibc, compiler, container limits, NUMA, network, driver, firmware), versions
#   1. hipBLASLt MX GEMM check (ROCm 10.2 only)
#   2. RVS gst sweep N = 1-8 x 9 precisions (smoke first)
#   3. RCCL 1-node bandwidth (rccl-tests/run_part_b.sh)
#   4. RCCL 1-node latency (../rocm-10.2/run_rccl_lat_1node_rocm10.2.sh)
#   5. rocHPL 1-8 GPUs (smoke first)
#   6. FP4 with one RVS process per GPU
#   7. 1-node "why" runs, ROCm 10.2 only
# Results: results/rocky8-rocm10.2/node6100/; logs: logs/node6100/rocky8-rocm10.2/. Writes driver/DONE_tests.
#   sbatch rocky8-rocm10.2/slurm_tests.sbatch
set -uo pipefail
A=/orcd/data/orcd/022/benchmarks/amd-ubuntu
H=$A/rocky8-rocm10.2
SW=/orcd/data/orcd/022/benchmarks/amd-software
# STAGES="4-lat 7-why": run only these stages (default: all). MPI_LOCAL_HOST=localhost: mpirun starts the
# ranks locally; ssh to node6100-c1.inband fails inside the container ("Host key verification failed").
export MPI_LOCAL_HOST=localhost NET_IF=mv0
# PMIx gds/shmem2 cannot attach its segment at the requested address in the container (rc=14 on every
# mpirun); the hash component stores the job data in process memory instead.
export PMIX_MCA_gds=hash
export ROCM_STACK=10.2 OUT_RESULTS=${OUT_RESULTS:-$A/results/rocky8-rocm10.2/node6100} OUT_LOGS=${OUT_LOGS:-$A/logs/node6100/rocky8-rocm10.2}
mkdir -p "$OUT_RESULTS" "$OUT_LOGS/driver"
DRV=$OUT_LOGS/driver; ST=$DRV/CHAIN.txt
rm -f "$DRV/DONE_tests"
say() { echo "[$(date -Iseconds)] $*" | tee -a "$ST"; }
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
source "$A/common/env.sh"
say "Rocky 8 ROCm 10.2 chain start on $(hostname -s) (Slurm job ${SLURM_JOB_ID:-none}); results $RESULTS, logs $LOG_ROOT"
[[ -f $SW/rocky8/READY ]] || { say "ABORT: Rocky 8 build not READY ($(cat $SW/rocky8/FAILED 2>/dev/null))"; echo "build not ready" > "$DRV/DONE_tests"; exit 1; }
[[ $RVS_BIN == *rocky8* ]] || { say "ABORT: env did not select the Rocky 8 builds"; echo "env" > "$DRV/DONE_tests"; exit 1; }

# ---- 0. setup and versions ----------------------------------------------------------------------------
{ echo "host=$(hostname -s)"; echo "os=$(. /etc/os-release; echo "$PRETTY_NAME")"; echo "glibc=$(ldd --version | head -1)"
  echo "kernel=$(uname -r)"; echo "driver=$(cat /sys/module/amdgpu/version 2>/dev/null)"
  echo "host_compiler=gcc $(g++ -dumpfullversion 2>/dev/null) (build: module gcc/12.2.0; libstdc++ $(cat $SW/rocky8/gcc-lib64.txt))"
  echo "nproc=$(nproc)"; echo "cpuset=$(cat /sys/fs/cgroup/cpuset.cpus.effective 2>/dev/null || cat /sys/fs/cgroup/cpuset/cpuset.cpus 2>/dev/null)"
  echo "cpu.max=$(cat /sys/fs/cgroup/cpu.max 2>/dev/null)"; echo "memory.max=$(cat /sys/fs/cgroup/memory.max 2>/dev/null)"
  echo "cgroup=$(cat /proc/self/cgroup | head -3 | tr '\n' ' ')"
  echo "slurm=job ${SLURM_JOB_ID:-} cpus_on_node=${SLURM_CPUS_ON_NODE:-} mem=${SLURM_MEM_PER_NODE:-} gres=${SLURM_JOB_GPUS:-}"
  echo "net=$(ip -br addr | tr '\n' ' ')"
  echo "--- numactl -H"; numactl -H 2>&1
  echo "--- lscpu"; lscpu 2>&1 | grep -E "Model name|Socket|Core|Thread|NUMA"
  echo "--- rocminfo gfx950 agents: $("$ROCM_PATH/bin/rocminfo" 2>/dev/null | grep -c 'Name: *gfx950')"
  echo "--- amd-smi static (first GPU)"; "$ROCM_PATH/bin/amd-smi" static -g 0 2>&1 | head -80
  echo "--- amd-smi firmware (first GPU)"; "$ROCM_PATH/bin/amd-smi" firmware -g 0 2>&1 | head -60
  echo "--- amd-smi metric power/clock (first GPU)"; "$ROCM_PATH/bin/amd-smi" metric --power --clock -g 0 2>&1 | head -60
  echo "--- amd-smi partition"; "$ROCM_PATH/bin/amd-smi" static --partition 2>&1 | head -40
  echo "--- amd-smi xgmi"; "$ROCM_PATH/bin/amd-smi" xgmi 2>&1 | head -40
} > "$RESULTS/setup.txt" 2>&1
ver() { local r=$1
  echo "hip=$("$r/bin/hipconfig" --version 2>/dev/null)"
  echo "rccl=$(awk '/define NCCL_MAJOR/{a=$3}/define NCCL_MINOR/{b=$3}/define NCCL_PATCH/{c=$3}END{print a"."b"."c}' "$r/include/rccl/rccl.h")"
  echo "hipblaslt=$(cat "$r"/include/hipblaslt/*.h | awk '/define HIPBLASLT_VERSION_MAJOR/{a=$3}/define HIPBLASLT_VERSION_MINOR/{b=$3}/define HIPBLASLT_VERSION_PATCH/{c=$3}END{print a"."b"."c}')"
  echo "rocblas=$(cat "$r"/include/rocblas/internal/rocblas-version.h 2>/dev/null | awk '/define ROCBLAS_VERSION_MAJOR/{a=$3}/define ROCBLAS_VERSION_MINOR/{b=$3}/define ROCBLAS_VERSION_PATCH/{c=$3}END{print a"."b"."c}')"
  echo "clang=$("$r/llvm/bin/clang" --version 2>/dev/null | head -1)"; }
{ echo "[rocm10.2]"; echo "rocm=10.2.0"; ver "$SW/rocm-10.2.0"
  echo "[host]"; echo "driver=$(cat /sys/module/amdgpu/version 2>/dev/null)"; echo "kernel=$(uname -r)"
  echo "os=$(. /etc/os-release; echo "$PRETTY_NAME")"
  echo "ucx=$("$SW/rocky8/ompi-5.0.8-rocm10.2/ucx/bin/ucx_info" -v 2>/dev/null | awk '/Library version/{print $NF}')"
  echo "openmpi=$("$MPI_HOME/bin/mpirun" --version 2>/dev/null | head -1)"
  echo "rochpl=$(git -C /orcd/data/orcd/022/benchmarks/rochpl/src/rocHPL log -1 --format=%h)"
  echo "rvs_commit=c82e4aeb"; echo "builds=amd-software/rocky8, rccl-tests build-rocm10.2-rocky8, rochpl/build-rocm10.2-rocky8"
} > "$RESULTS/versions.txt" 2>&1
say "setup + versions written; GPUs: $(grep 'rocminfo' "$RESULTS/setup.txt")"

stage() {  # $1 name, rest = command
  local n=$1; shift
  [[ -n ${STAGES:-} && " $STAGES " != *" $n "* ]] && return 0
  say "$n start"
  "$@" > "$DRV/$n.log" 2>&1; say "$n rc=$?"; sleep 30
}
pause() { sleep 30; }

# ---- 1. MX ----------------------------------------------------------------------------------------------
stage 1-mx bash "$H/run_mx_check_rocky8.sh"

# ---- 2. RVS sweep ---------------------------------------------------------------------------------------
rvs_sweep() {
  cd "$BENCH_ROOT/work-rocmval" || return 1
  local TS SMOKE SWEEP agg; TS=$(date +%Y%m%d_%H%M%S); SMOKE=$LOG_ROOT/rvs/smoke_$TS SWEEP=$LOG_ROOT/rvs/sweep_$TS
  GPU_COUNTS=1 PRECISIONS=fp16 DURATION_MS=10000 OUT_DIR="$SMOKE" ./run_tflops.sh
  agg=$(awk -F, 'NR==2{print $(NF-1)}' "$SMOKE/summary.csv" 2>/dev/null)
  [[ -n $agg && $agg != 0.00 ]] || { echo "RVS smoke produced no TFLOPS"; return 1; }
  echo "smoke OK ($agg TFLOPS)"
  GPU_COUNTS="1 2 3 4 5 6 7 8" DURATION_MS=30000 OUT_DIR="$SWEEP" ./run_tflops.sh
  $PY analyze_rvs.py "$SWEEP" -o "$RESULTS" && sed -i 's/ROCm 7\.2\.4/ROCm 10.2.0/g' "$RESULTS/rvs_tflops.md"
}
stage 2-rvs rvs_sweep

# ---- 3. RCCL bandwidth -------------------------------------------------------------------------------------
stage 3-rccl bash "$BENCH_ROOT/rccl-tests/run_part_b.sh"

# ---- 4. RCCL latency ---------------------------------------------------------------------------------------
stage 4-lat bash "$A/rocm-10.2/run_rccl_lat_1node_rocm10.2.sh"

# ---- 5. rocHPL 1-8 GPUs -------------------------------------------------------------------------------------
hpl_all() {
  local HPLOUT=$LOG_ROOT/rochpl/rochpl_$(date +%Y%m%d_%H%M%S) G; mkdir -p "$HPLOUT"
  echo "$HPLOUT" > "$RESULTS/rochpl_run_dir.txt"
  OUT=$HPLOUT N=46080 IT=1 bash "$H/run_rochpl_rocky8.sh" 1 || { echo "rocHPL smoke failed"; return 1; }
  sed -i '$d' "$HPLOUT/summary.txt"
  for G in 1 2 3 4 5 6 7 8; do
    OUT=$HPLOUT bash "$H/run_rochpl_rocky8.sh" "$G" 0.75 || OUT=$HPLOUT bash "$H/run_rochpl_rocky8.sh" "$G" 0.6
  done
  # rochpl.csv in the same format as the other stacks
  { echo "run,gpus,nodes,P,Q,N,NB,time_s,hpl_tflops,hpl_per_gpu,mem_frac,passed"
    awk -v run="$(basename "$HPLOUT")" 'NF>=10 {printf "%s,%s,1,%s,%s,%s,%s,%s,%s,%.2f,%s,%s\n", run,$1,$2,$3,$4,$5,$6,$7,$7/$1,$10,$8}' "$HPLOUT/summary.txt"
  } > "$RESULTS/rochpl.csv"
  cat "$HPLOUT/summary.txt"
}
stage 5-hpl hpl_all

# ---- 6. FP4 multi-process -------------------------------------------------------------------------------------
stage 6-fp4multi bash "$H/fp4_multiproc_rocky8.sh"

# ---- 7. why runs (10.2 only) ------------------------------------------------------------------------------------
stage 7-why bash "$H/run_rccl_why_1node_rocky8.sh"

date -Iseconds > "$DRV/DONE_tests"
say "Rocky 8 ROCm 10.2 chain DONE"
