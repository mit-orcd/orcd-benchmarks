#!/usr/bin/env bash
# Build the ROCm 10.2 user-space tools for Rocky Linux 8 (node6100-c1 in Slurm, glibc 2.28). ROCm 10.2 only.
# Same sources, versions and options as the Ubuntu builds (amd-software/setup/install-rocm-10.2.sh,
# rochpl/setup/build-rochpl-rocm10.2.sh); host compiler: gcc 12.2.0 (module), device code: ROCm 10.2 clang.
# Installs only into new dirs; no Ubuntu build is touched:
#   amd-software/rocky8/deps                  numactl 2.0.18 (numactl binary + libnuma), yaml-cpp 0.8.0 (static)
#   amd-software/rocky8/ompi-5.0.8-rocm10.2   UCX 1.18.0 + Open MPI 5.0.8 (ROCm 10.2)
#   amd-software/rocky8/rvs-10.2.0            RVS c82e4aeb
#   amd-software/src/rccl-tests/build-rocm10.2-rocky8, build-mpi-rocm10.2-rocky8
#   rochpl/build-rocm10.2-rocky8              rocHPL d76d0c3
# Each part is retried once; a second failure stops the build (writes FAILED). Writes amd-software/rocky8/READY.
#   sbatch rocky8-rocm10.2/slurm_build.sbatch
set -uo pipefail
source /etc/profile.d/lmod.sh 2>/dev/null || source /usr/share/lmod/lmod/init/bash 2>/dev/null || true
module load gcc/12.2.0 cmake/3.27.9
A=/orcd/data/orcd/022/benchmarks/amd-ubuntu
SW=/orcd/data/orcd/022/benchmarks/amd-software
R=$SW/rocm-10.2.0
P8=$SW/rocky8; DEPS=$P8/deps; OMPI=$P8/ompi-5.0.8-rocm10.2; RVS=$P8/rvs-10.2.0
HPL=/orcd/data/orcd/022/benchmarks/rochpl
LOGS=$A/logs/node6100/rocky8-rocm10.2/build; mkdir -p "$LOGS" "$P8" "$DEPS"
B=$(readlink -f ~/orcd/scratch)/rocky8-rocm10.2-build; mkdir -p "$B"
J=$(nproc)
ST=$LOGS/BUILD.txt
say() { echo "[$(date -Iseconds)] $*" | tee -a "$ST"; }
rm -f "$P8/READY" "$P8/FAILED"
GXX=$(command -v g++); GCCROOT=$(dirname "$(dirname "$GXX")")
GCCLIB=$(dirname "$(g++ -print-file-name=libstdc++.so)")
echo "$GCCLIB" > "$P8/gcc-lib64.txt"
TC="--gcc-toolchain=$GCCROOT"
say "build start on $(hostname -s) ($(. /etc/os-release; echo $PRETTY_NAME), $(ldd --version | head -1)), gcc $(g++ -dumpfullversion) at $GCCROOT, cmake $(cmake --version | head -1 | awk '{print $3}'), $J cores"
[[ -x $R/bin/hipcc ]] || { say "ROCm 10.2 missing"; echo "ROCm 10.2 missing" > "$P8/FAILED"; exit 1; }

fetch() { for t in 1 2 3; do curl -fsSL --retry 3 -o "$2" "$1" && return 0; sleep 30; done; return 1; }

part() {  # $1 name  $2 function: run, retry once, stop on 2nd failure
  local n=$1 f=$2
  for t in 1 2; do
    say "$n try $t"
    if "$f" > "$LOGS/$n.try$t.log" 2>&1; then say "$n OK"; return 0; fi
    say "$n failed (log logs/node6100/rocky8-rocm10.2/build/$n.try$t.log): $(tail -3 "$LOGS/$n.try$t.log" | tr '\n' ' ' | cut -c1-300)"
  done
  echo "$n failed twice, see logs/node6100/rocky8-rocm10.2/build/$n.try2.log" > "$P8/FAILED"
  say "STOP: $n failed twice"; exit 1
}

b_numactl() {
  [[ -x $DEPS/bin/numactl ]] && return 0
  cd "$B"; fetch https://github.com/numactl/numactl/releases/download/v2.0.18/numactl-2.0.18.tar.gz numactl.tgz || return 1
  rm -rf numactl-2.0.18; tar xzf numactl.tgz; cd numactl-2.0.18
  ./configure --prefix="$DEPS" && make -j"$J" && make install && "$DEPS/bin/numactl" -H
}
b_yaml() {
  [[ -f $DEPS/lib/libyaml-cpp.a || -f $DEPS/lib64/libyaml-cpp.a ]] && return 0
  cd "$B"; fetch https://github.com/jbeder/yaml-cpp/archive/refs/tags/0.8.0.tar.gz yaml.tgz || return 1
  rm -rf yaml-cpp-0.8.0 yb; tar xzf yaml.tgz
  cmake -S yaml-cpp-0.8.0 -B yb -DYAML_CPP_BUILD_TESTS=OFF -DYAML_CPP_BUILD_TOOLS=OFF -DBUILD_SHARED_LIBS=OFF \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$DEPS" &&
  make -C yb -j"$J" install
}
b_ucx() {   # same configure as rochpl/setup/build-rochpl-rocm10.2.sh
  if [[ ! -x $OMPI/ucx/bin/ucx_info ]]; then
    cd "$B"; rm -rf ucx-1.18.0; tar xzf "$HPL/src/ucx-1.18.0.tar.gz"; cd ucx-1.18.0
    ./contrib/configure-release --prefix="$OMPI/ucx" --with-rocm="$R" --with-verbs --with-rdmacm \
        --without-cuda --without-knem --without-java --enable-mt && make -j"$J" && make install || return 1
  fi
  # the build job has no GPUs, so check the installed ROCm transport modules, not ucx_info -d
  "$OMPI/ucx/bin/ucx_info" -v && ls "$OMPI"/ucx/lib/ucx/libuct_rocm.so* && ls "$OMPI"/ucx/lib/ucx/libucm_rocm.so*
}
b_ompi() {
  if [[ ! -x $OMPI/openmpi/bin/mpirun ]]; then
    cd "$B"; rm -rf openmpi-5.0.8; tar xjf "$SW/src/openmpi-5.0.8.tar.bz2"; cd openmpi-5.0.8
    ./configure --prefix="$OMPI/openmpi" --with-ucx="$OMPI/ucx" --with-rocm="$R" --without-cuda \
        --disable-mpi-fortran --disable-man-pages --enable-mca-no-build=btl-uct && make -j"$J" && make install || return 1
  fi
  # ROCm libs on the path for ompi_info (as in rochpl/setup/build-rochpl-rocm10.2.sh)
  local OI; OI=$(LD_LIBRARY_PATH=$OMPI/openmpi/lib:$OMPI/ucx/lib:$R/lib:${LD_LIBRARY_PATH:-} "$OMPI/openmpi/bin/ompi_info" 2>&1)
  grep -q 'MCA pml: ucx' <<<"$OI" && grep -q 'MCA accelerator: rocm' <<<"$OI"
}
b_rvs() {   # same cmake as install-rocm-10.2.sh, plus gcc 12 headers/libstdc++ and deps/. The build job has no
            # GPU, so gfx950 is set (Ubuntu detected it); pci/pci.h and libpci.a from RVS's own pciutils 3.7.0, numa.h/libnuma from deps/
            # (Ubuntu had libpci-dev and libnuma-dev). RVS compiles for its fixed GPU list, as on Ubuntu.
  if [[ ! -x $RVS/bin/rvs ]]; then
    local S=$SW/src/ROCmValidationSuite BR=$B/rvs
    [[ $(git -C "$S" rev-parse HEAD) == c82e4aeb* ]] || { echo "RVS source not at c82e4aeb"; return 1; }
    rm -rf "$BR"
    cmake -S "$S" -B "$BR" \
      -DROCM_PATH="$R" -DCMAKE_PREFIX_PATH="$R;$R/lib/cmake;$DEPS" -DCMAKE_MODULE_PATH="$S/cmake_modules" \
      -DCMAKE_CXX_COMPILER="$R/llvm/bin/clang++" -DCMAKE_C_COMPILER="$R/llvm/bin/clang" \
      -DCMAKE_HIP_COMPILER="$R/llvm/bin/clang++" \
      -DCMAKE_CXX_FLAGS="$TC -I$BR/pciutils-install/include -I$DEPS/include" -DCMAKE_C_FLAGS="$TC" \
      -DCMAKE_HIP_FLAGS="$TC -I$BR/pciutils-install/include -I$DEPS/include" \
      -DGPU_TARGETS=gfx950 -DAMDGPU_TARGETS=gfx950 -DCMAKE_HIP_ARCHITECTURES=gfx950 \
      -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath,$GCCLIB -L$DEPS/lib -Wl,-rpath,$DEPS/lib -L$BR/pciutils-src/lib" \
      -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-rpath,$GCCLIB -L$DEPS/lib -Wl,-rpath,$DEPS/lib -L$BR/pciutils-src/lib" \
      -DCMAKE_INSTALL_PREFIX="$RVS" -DCPACK_PACKAGING_INSTALL_PREFIX="$RVS" &&
    make -C "$BR" -j"$J" && make -C "$BR" install || return 1
    rm -rf "$BR"
  fi
  [[ -x $RVS/bin/rvs && -d $RVS/share/rocm-validation-suite/conf ]]
}
b_rccl() {  # same make as install-rocm-10.2.sh; gcc 12 headers via hipcc
  cd "$SW/src/rccl-tests"
  export HIPCC_COMPILE_FLAGS_APPEND="$TC" HIPCC_LINK_FLAGS_APPEND="$TC -Wl,-rpath,$GCCLIB"
  ls build-rocm10.2-rocky8/*_perf >/dev/null 2>&1 ||
    make -j"$J" MPI=0 HIP_HOME="$R" ROCM_PATH="$R" NCCL_HOME="$R" GPU_TARGETS=gfx950 BUILDDIR=build-rocm10.2-rocky8 || return 1
  ls build-mpi-rocm10.2-rocky8/*_perf >/dev/null 2>&1 ||
    make -j"$J" MPI=1 MPI_HOME="$OMPI/openmpi" HIP_HOME="$R" ROCM_PATH="$R" NCCL_HOME="$R" GPU_TARGETS=gfx950 \
      BUILDDIR=build-mpi-rocm10.2-rocky8 || return 1
  [[ $(ls build-rocm10.2-rocky8/*_perf | wc -l) -ge 10 && $(ls build-mpi-rocm10.2-rocky8/*_perf | wc -l) -ge 10 ]]
}
b_hpl() {   # same as rochpl/setup/build-rochpl-rocm10.2.sh (rocHPL part), our Open MPI
  local H=$HPL/build-rocm10.2-rocky8
  if [[ ! -x $H/rocHPL/bin/rochpl ]]; then
    export PATH=$R/bin:$PATH LD_LIBRARY_PATH=$OMPI/openmpi/lib:$OMPI/ucx/lib:$R/lib:${LD_LIBRARY_PATH:-}
    rm -rf "$B/rocHPL"; cp -r "$HPL/src/rocHPL" "$B/rocHPL"; cd "$B/rocHPL"
    sed -i 's/^set(TARGETS "gfx900;gfx906")/set(TARGETS "gfx950")/; /set(TARGETS "\${TARGETS};/d' CMakeLists.txt
    rm -rf build; mkdir -p build; cd build
    cmake -DCMAKE_INSTALL_PREFIX="$H/rocHPL" -DHPL_MPI_DIR="$OMPI/openmpi" -DROCM_PATH="$R" \
          -DROCBLAS_PATH="$R" -DCMAKE_PREFIX_PATH="$R" -DCMAKE_MODULE_PATH="$R/lib/cmake/hip" \
          -DCMAKE_BUILD_TYPE=Release .. && make -j"$J" install || return 1
  fi
  ldd "$H/rocHPL/bin/rochpl" | grep -E 'rocblas|amdhip' | grep -q rocm-10.2.0
}
b_check() {  # every binary loads with the Rocky 8 env
  ( export ROCM_STACK=10.2; source "$A/common/env.sh"
    local bad=0 b
    for b in "$RVS_BIN" "$MPI_HOME/bin/mpirun" "$RCCL_TESTS/$RCCL_TESTS_BUILD/all_reduce_perf" \
             "$RCCL_TESTS/$RCCL_TESTS_MPI_BUILD/all_reduce_perf" "$HPL/build-rocm10.2-rocky8/rocHPL/bin/rochpl" \
             "$DEPS/bin/numactl" "$SW/hipblaslt-bench-10.2.0/bin/hipblaslt-bench" "$PY"; do
      n=$(ldd "$b" 2>&1 | grep -c "not found"); echo "$b: $n not found"
      [[ $b == *hipblaslt-bench* ]] && { echo "  (hipblaslt-bench: from the tarball; MX check skipped if it does not load)"; continue; }
      (( n == 0 )) || bad=1
    done
    "$RVS_BIN" -g 2>&1 | head -12
    exit $bad )
}
part numactl b_numactl
part yaml-cpp b_yaml
part ucx b_ucx
part openmpi b_ompi
part rvs b_rvs
part rccl-tests b_rccl
part rochpl b_hpl
part check b_check
rm -rf "$B"
date -Iseconds > "$P8/READY"
say "Rocky 8 build READY"
