#!/usr/bin/env python3
"""ROCm 10.2, Rocky 8 (node6100, Slurm node node6100-c1) vs Ubuntu 24.04 (node6101): tables for rocky8-vs-ubuntu.md.

Reads results/rocm-10.2/node610[01]/ (10.2) and results/node610[01]/rocm7.14/ (noise reference: the
node6100-vs-node6101 difference on ROCm 7.14, same tests). Writes results/rocm-10.2/node6100-vs-node6101-rocm10.2.md.
A row is "within noise" when |10.2 node difference| <= max(NOISE_MIN, |7.14 node difference| + NOISE_MIN)
or, for latency, <= the spread of the three default runs on the two nodes.
"""
import csv, re, statistics
from pathlib import Path

A = Path("/orcd/data/orcd/022/benchmarks/amd-ubuntu")
R = A / "results"
N = {"node6100": R / "rocky8-rocm10.2/node6100", "node6101": R / "rocm-10.2/node6101"}
O = {"node6100": R / "node6100/rocm7.14", "node6101": R / "node6101/rocm7.14"}
OUT = A / "logs/node6100/rocky8-rocm10.2/compare_tables.md"
NOISE_MIN = 2.0   # %


def rows(p):
    return list(csv.DictReader(open(p))) if p.exists() else []


def pct(a, b):
    return None if not a or not b else 100.0 * (a - b) / b


def f(x, d=1):
    return "–" if x is None else f"{x:,.{d}f}"


def verdict(d, ref):
    if d is None:
        return "no data"
    lim = max(NOISE_MIN, (abs(ref) if ref is not None else 0) + NOISE_MIN)
    return "within noise" if abs(d) <= lim else f"**differs** (> {lim:.1f}%)"


L = []
w = L.append
cnt = {"within": 0, "differs": 0, "nodata": 0}


def tally(v):
    cnt["within" if v == "within noise" else "nodata" if v == "no data" else "differs"] += 1


w("# ROCm 10.2: node6100 (Rocky 8) vs node6101 (Ubuntu 24.04), 1-node tests: tables")
w("")
w("Same scripts and settings. node6100: Slurm job on `node6100-c1` (Rocky Linux 8.10 container, builds in "
  "`amd-software/rocky8`); node6101: Ubuntu 24.04 over ssh (Ubuntu builds), results from 2026-11-30. Difference = (node6100 − node6101) / node6101. Noise reference: the same difference on "
  f"ROCm 7.14 (`../node6100/rocm7.14/`, `../node6101/rocm7.14/`) plus {NOISE_MIN:.0f}%. "
  "Generator: `rocky8-rocm10.2/compare_rocky8_tables.py`.")
w("")

# ---- versions ---------------------------------------------------------------------------------------
w("## 1. Software and driver")
w("")
w("| item | node6100 | node6101 |")
w("|---|---|---|")
vv = {}
for n, d in N.items():
    p = d / "versions.txt"
    vv[n] = dict(l.split("=", 1) for l in p.read_text().splitlines() if "=" in l) if p.exists() else {}
for k in ["hip", "rccl", "hipblaslt", "rocblas", "driver", "kernel", "openmpi", "ucx"]:
    a, b = vv["node6100"].get(k, "–"), vv["node6101"].get(k, "–")
    w(f"| {k} | {a} | {b}{'' if a == b else ' **(differs)**'} |")
w("")

# ---- MX ---------------------------------------------------------------------------------------------
w("## 2. hipBLASLt MX GEMM check (ROCm 10.2 rows)")
w("")
w("| case | node6100 | node6101 |")
w("|---|---|---|")
mx = {n: {r["case"]: r["status"] for r in rows(d / "mx_check.csv") if r["version"] == "10.2"} for n, d in N.items()}
for c in sorted(set(mx["node6100"]) | set(mx["node6101"])):
    a, b = mx["node6100"].get(c, "–"), mx["node6101"].get(c, "–")
    w(f"| {c} | {a} | {b}{'' if a == b else ' **(differs)**'} |")
w("")

# ---- RVS --------------------------------------------------------------------------------------------
w("## 3. RVS gst GEMM, aggregate TFLOP/s")
w("")
w("| GPUs | precision | node6100 | node6101 | difference | 7.14 difference | result |")
w("|---:|---|---:|---:|---:|---:|---|")
rv = {n: {(r["gpus"], r["precision"]): float(r["aggregate_tflops"]) for r in rows(d / "rvs_tflops.csv")} for n, d in N.items()}
ro = {n: {(r["gpus"], r["precision"]): float(r["aggregate_tflops"]) for r in rows(d / "rvs_tflops.csv")} for n, d in O.items()}
keys = sorted(set(rv["node6100"]) & set(rv["node6101"]), key=lambda k: (int(k[0]), k[1]))
for k in keys:
    d = pct(rv["node6100"][k], rv["node6101"][k])
    ref = pct(ro["node6100"].get(k), ro["node6101"].get(k))
    v = verdict(d, ref); tally(v)
    w(f"| {k[0]} | {k[1]} | {f(rv['node6100'][k])} | {f(rv['node6101'][k])} | {f(d)}% | {f(ref)}{'%' if ref is not None else ''} | {v} |")
w("")

# ---- RCCL bandwidth ---------------------------------------------------------------------------------
w("## 4. RCCL bandwidth, 1 node, default settings, bus bandwidth at the largest size (GB/s)")
w("")
w("| collective | GPUs | node6100 | node6101 | difference | 7.14 difference | result |")
w("|---|---:|---:|---:|---:|---:|---|")


def bw(d):
    return {(r["collective"], r["gpus"]): float(r["busbw_at_max_GBps"]) for r in rows(d / "rccl.csv") if r["config"] == "default"}


bn = {n: bw(d) for n, d in N.items()}
bo = {n: bw(d) for n, d in O.items()}
for k in sorted(set(bn["node6100"]) & set(bn["node6101"]), key=lambda k: (k[0], int(k[1]))):
    d = pct(bn["node6100"][k], bn["node6101"][k])
    ref = pct(bo["node6100"].get(k), bo["node6101"].get(k))
    v = verdict(d, ref); tally(v)
    w(f"| {k[0]} | {k[1]} | {f(bn['node6100'][k], 2)} | {f(bn['node6101'][k], 2)} | {f(d)}% | {f(ref)}{'%' if ref is not None else ''} | {v} |")
w("")

# ---- RCCL latency -----------------------------------------------------------------------------------
w("## 5. RCCL latency, 1 node, default settings, mean of the 3 default runs (µs)")
w("")
w("Noise: a row is within noise when the two node means differ by less than the larger of the two nodes' "
  f"run-to-run ranges (max − min of the 3 default runs) plus {NOISE_MIN:.0f}% of the mean.")
w("")
w("| collective | bytes | node6100 | node6101 | difference | run range 6100 / 6101 | result |")
w("|---|---:|---:|---:|---:|---:|---|")


def lat(p):
    out, coll, cols = {}, None, []
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        m = re.match(r"## (\w+)", line)
        if m:
            coll, cols = m.group(1), []
            continue
        if coll and line.startswith("| bytes"):
            cols = [c.strip() for c in line.strip("|").split("|")]
            continue
        if coll and cols and line.startswith("|") and not line.startswith("|---"):
            c = [x.strip() for x in line.strip("|").split("|")]
            vals = [float(c[i]) for i, h in enumerate(cols) if "default" in h and i < len(c) and re.match(r"^[\d.]+$", c[i])]
            if vals:
                out[(coll, c[0])] = vals
    return out


ln = {n: lat(d / "rccl_lat_1node.md") for n, d in N.items()}
for k in [k for k in ln["node6100"] if k in ln["node6101"]]:
    a, b = ln["node6100"][k], ln["node6101"][k]
    ma, mb = statistics.mean(a), statistics.mean(b)
    rng = max(max(a) - min(a), max(b) - min(b)) + NOISE_MIN / 100 * mb
    v = "within noise" if abs(ma - mb) <= rng else "**differs**"
    tally(v)
    w(f"| {k[0]} | {k[1]} | {ma:.1f} | {mb:.1f} | {f(pct(ma, mb))}% | {max(a)-min(a):.1f} / {max(b)-min(b):.1f} | {v} |")
w("")

# ---- rocHPL -----------------------------------------------------------------------------------------
w("## 6. rocHPL FP64, 1-8 GPUs (TFLOP/s)")
w("")
w(f"No 7.14 rocHPL data on node6101, so the noise limit is {NOISE_MIN:.0f}%.")
w("")
w("| GPUs | node6100 | node6101 | difference | passed 6100 / 6101 | result |")
w("|---:|---:|---:|---:|---|---|")
hp = {n: {r["gpus"]: r for r in rows(d / "rochpl.csv") if int(r["gpus"]) <= 8} for n, d in N.items()}
for g in sorted(set(hp["node6100"]) & set(hp["node6101"]), key=int):
    a, b = float(hp["node6100"][g]["hpl_tflops"]), float(hp["node6101"][g]["hpl_tflops"])
    d = pct(a, b); v = verdict(d, None); tally(v)
    w(f"| {g} | {f(a)} | {f(b)} | {f(d)}% | {hp['node6100'][g]['passed']} / {hp['node6101'][g]['passed']} | {v} |")
w("")

# ---- FP4 multi-process ------------------------------------------------------------------------------
w("## 7. FP4, one RVS process per GPU (sum over 8 GPUs, TFLOP/s)")
w("")
w("| node | sum | mean per GPU | log |")
w("|---|---:|---:|---|")
fp = {}
for n in N:
    s = sorted((A / ("logs/node6100/rocky8-rocm10.2/rvs" if n == "node6100" else f"logs/{n}/rocm10.2/rvs")).glob("fp4_multiproc_*/summary.txt"))
    if s:
        m = re.search(r"multi101\s+GPUs=(\d+) sum=(\d+) mean/GPU=(\d+)", s[-1].read_text())
        if m:
            fp[n] = float(m.group(2))
            w(f"| {n} | {m.group(2)} | {m.group(3)} | `{s[-1].parent.relative_to(A)}` |")
if len(fp) == 2:
    d = pct(fp["node6100"], fp["node6101"]); v = verdict(d, None); tally(v)
    w(f"\nDifference {f(d)}%: {v}.")
w("")

# ---- summary (at the top) ---------------------------------------------------------------------------
S = [f"**Result: {cnt['within']} rows within noise, {cnt['differs']} rows differ, {cnt['nodata']} without data.**",
     "Rows marked **differs** are the ones to check; all other rows show the two nodes are the same within noise.", ""]
L[4:4] = S
OUT.write_text("\n".join(L) + "\n")
print(f"wrote {OUT}: {cnt}")
