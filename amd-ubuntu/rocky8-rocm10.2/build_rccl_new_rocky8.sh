#!/usr/bin/env bash
# Build a newer RCCL (2.32.7, ROCm/rocm-systems develop, commit b6bc16e, 2026-12-02) against the ROCm 10.2
# tarball, for Rocky 8 (glibc 2.28), gfx950 only. ROCm 10.2 ships RCCL 2.32.3. Nothing in rocm-10.2.0 changes:
# the library goes to amd-software/rocky8/rccl-2.32.7-b6bc16e/ and is used only when RCCL_LIB_OVERRIDE points
# to its lib/ (amd-software/env.sh). Host compiler gcc 12.2.0 (module), device code ROCm 10.2 amdclang++.
# TLS_BACKEND empty: no OpenSSL 3 on Rocky 8 (socket encryption off, as in the default build).
#   sbatch rocky8-rocm10.2/slurm_build_rccl_new.sbatch     (mit_normal, Rocky 8.10 CPU node)
set -uo pipefail
source /etc/profile.d/lmod.sh 2>/dev/null || source /usr/share/lmod/lmod/init/bash 2>/dev/null || true
module load gcc/12.2.0 cmake/3.27.9 miniforge/24.3.0-0
SW=/orcd/data/orcd/022/benchmarks/amd-software
R=$SW/rocm-10.2.0
S=$SW/src/rocm-systems-rccl/projects/rccl
TAG=rccl-2.32.7-b6bc16e
PREFIX=$SW/rocky8/$TAG
LOGS=/orcd/data/orcd/022/benchmarks/amd-ubuntu/logs/node6100/rocky8-rocm10.2/build; mkdir -p "$LOGS"
B=$(readlink -f ~/orcd/scratch)/rocky8-$TAG-build
J=$(nproc); ST=$LOGS/BUILD_rccl_new.txt
say() { echo "[$(date -Iseconds)] $*" | tee -a "$ST"; }
rm -f "$PREFIX/READY" "$PREFIX/FAILED"
# The library must run on the Rocky 8.10 containers (glibc 2.28): build only on Rocky 8.
if ! grep -q '^VERSION_ID="8' /etc/os-release || [[ $(ldd --version | head -1) != *2.28 ]]; then
  say "ABORT: $(hostname -s) is $(. /etc/os-release; echo $PRETTY_NAME), $(ldd --version | head -1); build needs Rocky 8 / glibc 2.28"
  echo "wrong OS on $(hostname -s)" > "$PREFIX.FAILED"; exit 1
fi
GCCROOT=$(dirname "$(dirname "$(command -v g++)")")
say "RCCL $TAG build start on $(hostname -s) ($(. /etc/os-release; echo $PRETTY_NAME), $(ldd --version | head -1)), gcc $(g++ -dumpfullversion), cmake $(cmake --version | head -1 | awk '{print $3}'), python $(python3 -V 2>&1), $J cores; source $(git -C "$S" log -1 --format='%h %cI')"
export ROCM_PATH="$R" HIP_PATH="$R"   # RCCL toolchain-linux.cmake reads $ROCM_PATH again inside try_compile (-D is not passed there)
build() {
  rm -rf "$B"; mkdir -p "$B"
  cmake -S "$S" -B "$B" -DCMAKE_BUILD_TYPE=Release -DROCM_PATH="$R" -DCMAKE_PREFIX_PATH="$R" \
    -DCMAKE_CXX_COMPILER="$R/bin/amdclang++" -DCMAKE_C_COMPILER="$R/bin/amdclang" \
    -DCMAKE_CXX_FLAGS="--gcc-toolchain=$GCCROOT" -DCMAKE_C_FLAGS="--gcc-toolchain=$GCCROOT" \
    -DGPU_TARGETS=gfx950 -DBUILD_TESTS=OFF -DTLS_BACKEND= -DPython3_EXECUTABLE="$(command -v python3)" \
    -DCMAKE_INSTALL_PREFIX="$PREFIX" > "$LOGS/rccl_new_cmake.log" 2>&1 || { say "cmake failed: $(tail -3 "$LOGS/rccl_new_cmake.log" | tr '\n' ' ')"; return 1; }
  cmake --build "$B" -j "$J" > "$LOGS/rccl_new_make.log" 2>&1 || { say "build failed: $(grep -m3 -E 'error' "$LOGS/rccl_new_make.log" | tr '\n' ' ' | cut -c1-400)"; return 1; }
  cmake --install "$B" > "$LOGS/rccl_new_install.log" 2>&1 || { say "install failed"; return 1; }
}
ok=1
for t in 1 2; do say "try $t"; build && { ok=0; break; }; done   # retry once, then stop
if [[ $ok != 0 ]]; then echo "build failed $(date -Iseconds)" > "$PREFIX.FAILED"; say "FAILED twice, stop"; exit 1; fi
LIB=$(dirname "$(find "$PREFIX" -maxdepth 3 -name 'librccl.so.1' | head -1)")
say "installed: $LIB ($(ls -l "$LIB"/librccl.so* | wc -l) files); version: $(grep -E 'define NCCL_(MAJOR|MINOR|PATCH) ' "$PREFIX/include/rccl/rccl.h" | awk '{printf "%s.", $3}')"
say "glibc symbols needed (max): $(objdump -T "$LIB/librccl.so.1" | grep -oE 'GLIBC_[0-9.]+' | sort -Vu | tail -1)"
echo "$LIB" > "$PREFIX/READY"; say "READY"
