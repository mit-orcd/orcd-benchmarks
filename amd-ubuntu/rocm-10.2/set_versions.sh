#!/usr/bin/env bash
# After the ROCm 10.2 install: read the bundled library versions from amd-software/rocm-10.2.0 and put
# them into the 10.2 generators. The scripts were copied from rocm-10.1/, so their text still names the
# 10.1 bundle (HIP 7.16, hipBLASLt 1.4.1, RCCL 2.30.7, rocBLAS 5.7.0). Writes rocm-10.2/versions.env.
# Called by run_all_node6100.sh before the tests. Idempotent.
set -uo pipefail
H=/orcd/data/orcd/022/benchmarks/amd-ubuntu/rocm-10.2
R=/orcd/data/orcd/022/benchmarks/amd-software/rocm-10.2.0
rccl=$(awk '/define NCCL_MAJOR/{a=$3}/define NCCL_MINOR/{b=$3}/define NCCL_PATCH/{c=$3}END{print a"."b"."c}' "$R/include/rccl/rccl.h")
hipblaslt=$(cat "$R"/include/hipblaslt/*.h | awk '/define HIPBLASLT_VERSION_MAJOR/{a=$3}/define HIPBLASLT_VERSION_MINOR/{b=$3}/define HIPBLASLT_VERSION_PATCH/{c=$3}END{print a"."b"."c}')
rocblas=$(cat "$R"/include/rocblas/internal/rocblas-version.h 2>/dev/null | awk '/define ROCBLAS_VERSION_MAJOR/{a=$3}/define ROCBLAS_VERSION_MINOR/{b=$3}/define ROCBLAS_VERSION_PATCH/{c=$3}END{print a"."b"."c}')
hip=$("$R/bin/hipconfig" --version 2>/dev/null | cut -d. -f1,2)
printf 'HIP=%s\nHIPBLASLT=%s\nRCCL=%s\nROCBLAS=%s\n' "$hip" "$hipblaslt" "$rccl" "$rocblas" | tee "$H/versions.env"
ok() { [[ $1 =~ ^[0-9]+\.[0-9]+(\.[0-9]+)?$ ]]; }
for v in "$hip" "$hipblaslt" "$rccl" "$rocblas"; do ok "$v" || { echo "WARNING: could not read all versions; text left as is"; exit 0; }; done
cd "$H"
perl -pi -e "s/hipBLASLt 1\.4\.1/hipBLASLt $hipblaslt/g; s/RCCL 2\.30\.7/RCCL $rccl/g; s/HIP 7\.16/HIP $hip/g; s/rocBLAS 5\.7\.0/rocBLAS $rocblas/g; s/(?<![\d.])2\.30\.7(?![\d])/$rccl/g; s/(?<![\d.])1\.4\.1(?![\d])/$hipblaslt/g" \
  $(ls *.py *.sh | grep -v -e '^set_versions.sh$' -e '^run_all_node6100.sh$' -e '^run_node6101_extras.sh$' -e '^pipeline_login.sh$')
echo "version strings set: HIP $hip, hipBLASLt $hipblaslt, RCCL $rccl, rocBLAS $rocblas"
