#!/usr/bin/env bash
# Build the network test tools for the Rocky 8 Slurm containers (node610x-c1, glibc 2.28), user space only:
#   amd-software/rocky8/rdma-core-66.0   rdma-core v66.0: libibverbs + providers incl. ionic (AMD Pensando
#                                        Pollara). The containers see the 8 ionic RoCE devices, but their
#                                        rdma-core has no ionic provider (node6100-c1: rdma-core 2604 mlx5 only;
#                                        node6101-c1..6103-c1: libibverbs 48 without ionic).
#                                        Also perftest 26.10.10 (ib_write_bw, ib_read_bw, ib_send_lat, ...)
#                                        with ROCm 10.2 GPU memory support (--use_rocm) when it builds.
#   amd-software/rocky8/osu-7.5-rocm10.2 OSU Micro-Benchmarks 7.5, Open MPI 5.0.8 + UCX (rocky8), ROCm 10.2
# Sources: amd-software/src/rocky8-net/ (downloaded on the login node). Each part: retry once, then stop.
# Check at the end: ibv_devices / ibv_devinfo with the new libibverbs. Writes rdma-core-66.0/READY or FAILED.
#   sbatch rocky8-rocm10.2/slurm_build_net.sbatch
set -uo pipefail
source /etc/profile.d/lmod.sh 2>/dev/null || source /usr/share/lmod/lmod/init/bash 2>/dev/null || true
module load gcc/12.2.0 cmake/3.27.9
A=/orcd/data/orcd/022/benchmarks/amd-ubuntu
SW=/orcd/data/orcd/022/benchmarks/amd-software
R=$SW/rocm-10.2.0; SRC=$SW/src/rocky8-net
RC=$SW/rocky8/rdma-core-66.0; OSU=$SW/rocky8/osu-7.5-rocm10.2; OMPI=$SW/rocky8/ompi-5.0.8-rocm10.2
LOGS=$A/logs/rocky8-netcheck/build; mkdir -p "$LOGS"
B=$(readlink -f ~/orcd/scratch)/rocky8-net-build; mkdir -p "$B"
J=$(nproc); ST=$LOGS/BUILD.txt
say() { echo "[$(date -Iseconds)] $*" | tee -a "$ST"; }
rm -f "$RC/READY" "$RC/FAILED"
say "build start on $(hostname -s) ($(. /etc/os-release; echo $PRETTY_NAME)), gcc $(gcc -dumpfullversion), cmake $(cmake --version | head -1 | awk '{print $3}'), $J cores"
part() {
  local n=$1 f=$2
  for t in 1 2; do
    say "$n try $t"
    if "$f" > "$LOGS/$n.try$t.log" 2>&1; then say "$n OK"; return 0; fi
    say "$n failed: $(tail -3 "$LOGS/$n.try$t.log" | tr '\n' ' ' | cut -c1-300)"
  done
  return 1
}
b_rdma() {
  [[ ${REBUILD_RDMA:-0} != 1 ]] && ls "$RC"/lib64/libibverbs/libionic-rdmav*.so 2>/dev/null && return 0
  cd "$B"; rm -rf rdma-core-66.0; tar xzf "$SRC/rdma-core-66.0.tar.gz"; cd rdma-core-66.0
  # The nodes run AMD's out-of-tree ionic_rdma 26.08.17. Its kernel driver id is not the upstream
  # RDMA_DRIVER_IONIC, so the upstream provider skips the devices ("no userspace device-specific driver
  # found for rocep6s0"). Also match the Pollara PCI id 1dd8:1002 (uverbs ABI 1 = IONIC_ABI_VERSION 1).
  sed -i 's/^\(\s*\)VERBS_DRIVER_ID(RDMA_DRIVER_IONIC),/&\n\1VERBS_PCI_MATCH(0x1dd8, 0x1002, NULL),/' providers/ionic/ionic.c
  grep -n -A1 'VERBS_DRIVER_ID(RDMA_DRIVER_IONIC)' providers/ionic/ionic.c
  grep -q 'VERBS_PCI_MATCH(0x1dd8, 0x1002' providers/ionic/ionic.c || { echo "ionic PCI match patch failed"; return 1; }
  # no libnl3-devel, pandoc, cython in the container: build without neighbour resolution, man pages, pyverbs
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$RC" -DCMAKE_INSTALL_LIBDIR=lib64 \
    -DCMAKE_INSTALL_SYSCONFDIR="$RC/etc" -DCMAKE_INSTALL_RUNDIR="$RC/run" -DCMAKE_INSTALL_UDEV_RULESDIR="$RC/udev" \
    -DCMAKE_INSTALL_SYSTEMD_SERVICEDIR="$RC/systemd" -DCMAKE_INSTALL_INITDDIR="$RC/init.d" \
    -DCMAKE_INSTALL_SYSTEMD_BINDIR="$RC/systemd/bin" -DCMAKE_INSTALL_MODPROBEDIR="$RC/modprobe.d" \
    -DCMAKE_INSTALL_PERLDIR="$RC/perl5" -DSYSUSERS_DIR="$RC/sysusers.d" \
    -DIBDIAG_CONFIG_PATH="$RC/etc/infiniband-diags" -DIBDIAG_NODENAME_MAP_PATH="$RC/etc/rdma/ib-node-name-map" \
    -DENABLE_RESOLVE_NEIGH=0 -DNO_MAN_PAGES=1 -DNO_PYVERBS=1 -DENABLE_STATIC=0 -DIOCTL_MODE=both &&
  make -C build -j"$J" && make -C build install && ls "$RC"/lib64/libibverbs/ | grep -E "ionic|mlx5"
}
b_perftest() {
  [[ -x $RC/bin/ib_write_bw ]] && return 0
  cd "$B"; rm -rf perftest-26.10.10; tar xzf "$SRC/perftest-26.10.10.tar.gz"; cd perftest-26.10.10
  ./autogen.sh || return 1
  # perftest needs pci/pci.h + libpci (no pciutils-devel in the container): static libpci 3.13.0 in $RC/pci
  if [[ ! -f $RC/pci/lib/libpci.a ]]; then
    ( cd "$B"; rm -rf pciutils-3.13.0; tar xzf "$SRC/pciutils-3.13.0.tar.gz"; cd pciutils-3.13.0
      make -j"$J" SHARED=no ZLIB=no DNS=no HWDB=no LIBKMOD=no PREFIX="$RC/pci" lib/libpci.a &&
      make SHARED=no ZLIB=no DNS=no HWDB=no LIBKMOD=no PREFIX="$RC/pci" install-lib ) || return 1
  fi
  local F=(CPPFLAGS="-I$RC/include -I$RC/pci/include" LDFLAGS="-L$RC/lib64 -L$RC/pci/lib -Wl,-rpath,$RC/lib64" --prefix="$RC")
  if ./configure "${F[@]}" --enable-rocm --with-rocm="$R" && make -j"$J" && make install; then echo "perftest built WITH ROCm"; return 0; fi
  echo "perftest ROCm build failed, build without GPU memory support"; make distclean >/dev/null 2>&1
  ./configure "${F[@]}" && make -j"$J" && make install && echo "perftest built WITHOUT ROCm"
}
b_osu() {
  [[ -x $OSU/libexec/osu-micro-benchmarks/mpi/pt2pt/osu_latency ]] && return 0
  export PATH=$OMPI/openmpi/bin:$R/bin:$PATH LD_LIBRARY_PATH=$OMPI/openmpi/lib:$OMPI/ucx/lib:$R/lib:${LD_LIBRARY_PATH:-}
  cd "$B"; rm -rf osu-micro-benchmarks-7.5; tar xzf "$SRC/osu-micro-benchmarks-7.5.tar.gz"; cd osu-micro-benchmarks-7.5
  ./configure CC=mpicc CXX=mpicxx --prefix="$OSU" --enable-rocm --with-rocm="$R" \
    CPPFLAGS="-D__HIP_PLATFORM_AMD__=1 -I$R/include" LDFLAGS="-L$R/lib -Wl,-rpath,$R/lib" &&
  make -j"$J" && make install && ls "$OSU"/libexec/osu-micro-benchmarks/mpi/pt2pt/
}
ok=1
part rdma-core b_rdma || { echo "rdma-core failed twice" > "$RC/FAILED"; say "STOP: rdma-core failed twice"; exit 1; }
[[ ${RDMA_ONLY:-0} == 1 ]] || { part perftest b_perftest || ok=0; part osu b_osu || ok=0; }
{ echo "--- ibv_devices (rdma-core 66.0)"; LD_LIBRARY_PATH=$RC/lib64 "$RC/bin/ibv_devices" 2>&1
  for d in /sys/class/infiniband/*; do echo "--- ibv_devinfo -d $(basename "$d")"
    LD_LIBRARY_PATH=$RC/lib64 timeout 30 "$RC/bin/ibv_devinfo" -d "$(basename "$d")" 2>&1 | head -25; done
} > "$LOGS/ibv_check.txt" 2>&1
say "ibv_devices: $(grep -cE '^\s+(roce|ibp)' "$LOGS/ibv_check.txt") devices; ionic PORT_ACTIVE: $(grep -c PORT_ACTIVE "$LOGS/ibv_check.txt")"
echo "$(date -Iseconds) perftest+osu=$ok" > "$RC/READY"
say "build DONE (perftest+osu ok=$ok)"
