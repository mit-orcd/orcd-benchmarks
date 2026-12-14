# MPI on B200 nodes: suggested admin fix (subnet prefix)

No change to the shared modules (`UCX_NET_DEVICES` is not set there, because the modules are used on all nodes, not only B200).

**B200 nodes** (13 nodes, partition `mit_testing`): `node5500-c1`, `node5501-c1`, `node5502-c1`, `node5600-c1`, `node5601-c1`, `node5602-c1`, `node5700-c1`, `node5701-c1`, `node5702-c1`, `node5800-c1`, `node5801-c1`, `node5802-c1`, `node6000-c1`.

**HCAs on each B200 node** (HCA layout checked on `node5600-c1`):
- 8 NDR HCAs (400 Gb/s, cluster fabric, SM LID 0x719): `mlx5_4`, `mlx5_7`, `mlx5_8`, `mlx5_9`, `mlx5_10`, `mlx5_13`, `mlx5_14`, `mlx5_15`.
- 4 node-local HCAs (100 Gb/s, own SM at LID 0x1): `mlx5_0`, `mlx5_1`, `mlx5_2`, `mlx5_3`.
- Not active: `mlx5_5` and `mlx5_11` (InfiniBand, link down); `mlx5_6` and `mlx5_12` (Ethernet, link down).

**Problem:** on B200 nodes, the node-local HCAs `mlx5_0–3` and the 8 NDR HCAs share the default subnet prefix `fe80::`. UCX therefore treats `mlx5_0–3` as able to reach other nodes, and MPI aborts with a UD timeout. Affected: `openmpi/4.1.4`, Spack `openmpi/5.0.8`, and the `nvhpc/26.1` MPI.

**Steps for the admins, on every B200 node:**
1. **Find the subnet manager that runs the node-local network.** It is most likely NVLSM, the NVSwitch management subnet manager. To find it: `systemctl status nvlsm`, `ps -ef | grep -E 'nvlsm|opensm'`, `sminfo -C mlx5_0`.
2. **Set a different prefix in its config file,** for example `subnet_prefix 0xfe80000000000001`. Do not change the cluster fabric's subnet manager (LID 0x719).
3. **Restart that subnet manager,** and Fabric Manager too if NVIDIA requires it.
4. **Check the result.**
   - `/sys/class/infiniband/mlx5_0/ports/1/gids/0` starts with `fe80:0000:0000:0001`.
   - `mlx5_4` still starts with `fe80:0000:0000:0000`.
   - NVLink fabric state is still healthy (`nvidia-smi -q | grep -i fabric`).
5. **Test on two B200 nodes with default module settings,** with no `UCX_NET_DEVICES`: run `osu_latency`/`osu_bw` with `openmpi/4.1.4` and with the `nvhpc/26.1` MPI.
6. **Roll it out to all B200 nodes and make it persistent** in the node image or config management.

**Before starting:** confirm with NVIDIA that a non-default prefix on the NVLSM network is supported, so GPU NVLink is not affected.

**What NVIDIA's Fabric Manager guide says (checked 2026-11-18):**
- `mlx5_0–3` are the 4 PCIe functions of the **CX7 bridge** that connects the NVSwitches to the host on HGX B200: "To manage NVLinks, the NVSwitches are connected to a CX7 Bridge device." Fabric Manager and NVLSM use them to configure NVSwitch/NVLink routing.
- NVLSM config: `nvlsm.conf` in `/usr/share/nvidia/nvswitch/`. Documented options are only `guid`, `daemon`, the gRPC plugin and log options. **`subnet_prefix` is not documented.**
- Warnings: "You can override the contents of nvlsm.conf, but an incorrect override will result a fabric management failure." and "Using infiniband tools over CX interface is not supported."
- Nothing about MPI/UCX using these devices.

So a non-default subnet prefix on the NVLSM network is **not documented as supported**. It needs an NVIDIA support case before production use; a wrong NVLSM config breaks the NVLink fabric (GPUs unusable).

**Option that avoids touching NVLSM:** in the B200 `-c1` node containers, do not expose the CX7 bridge devices to user jobs (`/dev/infiniband/uverbs0–3`, `umad0–3`, `issm0–3`, and `/sys/class/infiniband/mlx5_0–3`). Fabric Manager/NVLSM run outside the job and keep using them; UCX then cannot see `mlx5_0–3` and only finds the NDR HCAs. Needs a test that NVLink still works inside the jobs.

Sources: [NVIDIA Fabric Manager User Guide](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html), [UCX FAQ](https://openucx.readthedocs.io/en/master/faq.html).

**Not fixed by this (separate module problems):**
- Spack `openmpi/5.0.8` also fails in `MPI_Init` with a PMIx error; `PMIX_MCA_gds=hash` works around it.
- The core `openmpi/5.0.8` cannot start because `libhcoll` is not installed on the B200 nodes.

**Why H200 nodes are not affected** (H200 `node4300` compared with B200 `node5600-c1`):

**H200 nodes have no node-local HCAs.** All of their HCAs are on the cluster fabric.

| | H200 | B200 |
|---|---|---|
| HCAs | 9 HDR 200 Gb/s (`mlx5_0–8`) | 8 NDR 400 Gb/s + 4 node-local 100 Gb/s (`mlx5_0–3`) |
| Node-local HCAs | **none** | 4 (`mlx5_0–3`) |
| Subnet manager | all on the cluster SM (LID 0x719) | NDR on 0x719, `mlx5_0–3` on a node-local SM (LID 0x1) |
| All active HCAs reach other nodes | yes | no |

Both node types use the subnet prefix `fe80::` on all HCAs. On H200 this works, because every HCA is on the cluster fabric. On B200, `mlx5_0–3` are the CX7 bridge for NVSwitch management (NVLSM), which H200 does not have.

**NCCL (PyTorch) is not affected.** NCCL does not use UCX. It chooses HCAs from its own topology search, which ranks them by PCIe distance to each GPU and by link speed, so it selects the 8 NDR HCAs and not `mlx5_0–3`. Tested: 2-node NCCL tests, and Megatron at 962 TFLOP/s/GPU.

**Error logs (job output with the failures):**
- UD timeout (`ud_ep.c ... Fatal: UD endpoint ... unhandled timeout error`):
  - `openmpi/4.1.4`, default settings: [osu-ib-node5502-c1-node5602-c1-27795484.out](out-osu-ib/osu-ib-node5502-c1-node5602-c1-27795484.out). The other sweep pairs show the same error: `out-osu-ib/osu-ib-*-27795485_*.out`.
  - `openmpi/4.1.4`, default settings, compared with `UCX_NET_DEVICES=mlx5_4:1`, which works: [osu-ucxdev-29555458.out](out-osu-ib/ucx-net-devices/osu-ucxdev-29555458.out).
  - `nvhpc/26.1` MPI with host buffers, default settings (`UCX_PROTO_INFO=y` shows the selected HCAs): [devs-29559737.out](out-osu-ib/nvhpc-26.1/devs-29559737.out).
  - Spack `openmpi/5.0.8` with `PMIX_MCA_gds=hash`: [osu-ompi508-29554453.out](out-osu-ib/ompi-5.0.8/osu-ompi508-29554453.out).
- PMIx `gds` error, Spack `openmpi/5.0.8`: [osu-ompi508-29553918.out](out-osu-ib/ompi-5.0.8/osu-ompi508-29553918.out) and [osu-ompi508-29554453.out](out-osu-ib/ompi-5.0.8/osu-ompi508-29554453.out).
- Missing `libhcoll`, core `openmpi/5.0.8`: [osu-ompi508-29554453.out](out-osu-ib/ompi-5.0.8/osu-ompi508-29554453.out).

Details and test results: [admin-subnet-prefix-fix.md](out-osu-ib/admin-subnet-prefix-fix.md), [ompi-5.0.8/report.md](out-osu-ib/ompi-5.0.8/report.md), [ucx-net-devices/report.md](out-osu-ib/ucx-net-devices/report.md), [nvhpc-26.1/report.md](out-osu-ib/nvhpc-26.1/report.md), [nvhpc-26.1/devices.md](out-osu-ib/nvhpc-26.1/devices.md).

Example job script with the workaround: [mpi-b200/job-cuda-mpi-b200.sh](mpi-b200/job-cuda-mpi-b200.sh).
