#!/usr/bin/env python3
"""Tables for the ROCm 10.2 vs 10.1 recheck (run_recheck.sh), node6101.

  analyze_recheck.py <logs/node6101/recheck/run_TS>

Writes results/rocm-10.2/recheck/recheck_data.md (tables) and recheck_data.csv (all values).
Change sign: negative = 10.2 worse, positive = 10.2 better (time: (10.1 - 10.2) / 10.1).
Verdict for the new runs: "real" when both same-day pairs (10.1 run i vs 10.2 run i) change in the same
direction and the change of the means is larger than max(2 %, the larger within-version gap |r1 - r2| / mean);
else "noise". The old (Oct 27 / Nov 30) values are listed next to the new ones.
"""
import csv, os, re, statistics, sys
from pathlib import Path

A = Path("/orcd/data/orcd/022/benchmarks/amd-ubuntu")
R = A / "results"
RUN = Path(sys.argv[1])
OUTD = Path(os.environ.get("RECHECK_MD_DIR", R / "rocm-10.2/recheck")); OUTD.mkdir(parents=True, exist_ok=True)
OUT, OCSV = OUTD / "recheck_data.md", OUTD / "recheck_data.csv"
VERS = ["10.1", "10.2"]
MINCHG = 2.0   # %: smaller changes count as noise even with a small gap
OLD = {  # old results: (dir, label)
    "10.1": R / "rocm-10.1/node6101", "10.1_6100": R / "rocm-10.1/node6100",
    "10.2": R / "rocm-10.2/node6101", "7.14": R / "node6101/rocm7.14",
}


def run_dir(v, i):
    return RUN / f"p1_rocm{v}-run{i}"


def rows(p):
    return list(csv.DictReader(open(p))) if p and Path(p).exists() else []


def mean(x):
    x = [y for y in x if y is not None]
    return statistics.mean(x) if x else None


# ---- parsers ------------------------------------------------------------------------------------------
def lat_md(p):
    """{(coll, bytes, setting): value}; default = median of the default columns"""
    out, coll, cols = {}, None, []
    if not p or not Path(p).exists():
        return out
    for line in Path(p).read_text().splitlines():
        m = re.match(r"## (\w+)", line)
        if m:
            coll, cols = m.group(1), []
            continue
        if coll and line.startswith("| bytes"):
            cols = [c.strip() for c in line.strip("|").split("|")]
            continue
        if coll and cols and line.startswith("|") and not line.startswith("|---"):
            c = [x.strip() for x in line.strip("|").split("|")]
            dv, rest = [], {}
            for j, h in enumerate(cols[1:], 1):
                if j >= len(c) or not re.match(r"^[\d.]+$", c[j]):
                    continue
                v = float(c[j])
                if "default" in h:
                    dv.append(v)
                elif "Ring" in h:
                    rest["Ring/LL"] = v
                elif "Tree" in h:
                    rest["Tree/LL"] = v
                elif "PROTO=LL" in h:
                    rest["LL"] = v
            if dv:
                out[(coll, c[0], "default")] = statistics.median(dv)
            for k, v in rest.items():
                out[(coll, c[0], k)] = v
    return out


def bw_new(d):
    out = {}
    for s in sorted(Path(d).glob("logs/rccl/rccl_recheck_*/rccl_summary.txt")):
        for line in s.read_text().splitlines():
            f = line.split()
            if len(f) >= 4 and f[0] in ("gather", "broadcast") and f[1].isdigit():
                try:
                    out[(f[0], f[1])] = float(f[3])
                except ValueError:
                    pass
    return out


def bw_old(d):
    return {(r["collective"], r["gpus"]): float(r["busbw_at_max_GBps"]) for r in rows(Path(d) / "rccl.csv")
            if r["config"] == "default" and r["collective"] in ("gather", "broadcast")}


def rvs_new(d):
    out = {}
    for sub in ("rvs_fp32", "rvs_fp16"):
        for r in rows(Path(d) / sub / "summary.csv"):
            out[(r["gpus"], r["precision"])] = float(r["aggregate_tflops"])
    return out


def rvs_old(d):
    return {(r["gpus"], r["precision"]): float(r["aggregate_tflops"]) for r in rows(Path(d) / "rvs_tflops.csv")}


def mx(p):
    return {(r["version"], r["case"]): (float(r["gflops"]) if r["gflops"] else None, r["status"]) for r in rows(p)}


def hpl_new(d):
    out = {}
    s = Path(d) / "hpl/summary.txt"
    if s.exists():
        for line in s.read_text().splitlines():
            f = line.split()
            if len(f) >= 9 and f[0].isdigit():
                try:
                    tf = float(f[6])
                except ValueError:
                    continue
                if f[7] == "1" or f[7].lower() in ("pass", "passed", "true"):
                    out[f[0]] = max(out.get(f[0], 0), tf)
    return out


def hpl_old(d):
    return {r["gpus"]: float(r["hpl_tflops"]) for r in rows(Path(d) / "rochpl.csv")}


# ---- collect ------------------------------------------------------------------------------------------
# metric -> dict(key, better, new={v: [r1, r2]}, old={label: value}, n714=value)
M = []


def add(group, key, better, new, old, n714=None):
    M.append(dict(group=group, key=key, better=better, new=new, old=old, n714=n714))


lat = {(v, i): lat_md(run_dir(v, i) / "lat/results/rccl_lat_1node.md") for v in VERS for i in (1, 2)}
lat714 = lat_md(run_dir("7.14", 1) / "lat/results/rccl_lat_1node.md")
lat_old = {k: lat_md(OLD[k] / "rccl_lat_1node.md") for k in ("10.1", "10.2", "7.14")}
keys = sorted(set().union(*[set(x) for x in lat.values()]), key=lambda k: (k[2] != "default", k[2], k[0], k[1]))
for k in keys:
    add("RCCL latency, 1 node (µs)", f"{k[0]} {k[1]}, {k[2]}", "lower",
        {v: [lat[(v, i)].get(k) for i in (1, 2)] for v in VERS},
        {"10.1 Oct 27": lat_old["10.1"].get(k), "10.2 Nov 30": lat_old["10.2"].get(k), "7.14 old": lat_old["7.14"].get(k)},
        lat714.get(k))

bw = {(v, i): bw_new(run_dir(v, i) / "bw") for v in VERS for i in (1, 2)}
bw714 = bw_new(run_dir("7.14", 1) / "bw")
bwo = {k: bw_old(OLD[k]) for k in ("10.1", "10.2", "7.14")}
for c in ("gather", "broadcast"):
    for n in ("5", "7", "8"):
        k = (c, n)
        add("RCCL bandwidth, 1 node (busbw GB/s, 8 GB)", f"{c} N={n}", "higher",
            {v: [bw[(v, i)].get(k) for i in (1, 2)] for v in VERS},
            {"10.1 Oct 27": bwo["10.1"].get(k), "10.2 Nov 30": bwo["10.2"].get(k), "7.14 old": bwo["7.14"].get(k)}, bw714.get(k))

rv = {(v, i): rvs_new(run_dir(v, i) / "rvs") for v in VERS for i in (1, 2)}
rv714 = rvs_new(run_dir("7.14", 1) / "rvs")
rvo = {k: rvs_old(OLD[k]) for k in ("10.1", "10.1_6100", "10.2", "7.14")}
for g, p in [(str(g), "fp32") for g in range(1, 9)] + [("8", "fp16")]:
    k = (g, p)
    o101 = rvo["10.1"].get(k) if k in rvo["10.1"] else rvo["10.1_6100"].get(k)
    add("RVS GEMM (aggregate TFLOPS)", f"{p} N={g}" + ("" if k in rvo["10.1"] else " (old 10.1: node6100)"), "higher",
        {v: [rv[(v, i)].get(k) for i in (1, 2)] for v in VERS},
        {"10.1 Oct 27": o101, "10.2 Nov 30": rvo["10.2"].get(k), "7.14 old": rvo["7.14"].get(k)}, rv714.get(k))

mxn = {(v, i): mx(run_dir(v, i) / "mx/results/mx_check.csv") for v in VERS for i in (1, 2)}
mxo = {"10.1": mx(OLD["10.1_6100"] / "mx_check.csv"), "10.2": mx(OLD["10.2"] / "mx_check.csv")}
cases = sorted({c for d in mxn.values() for (_, c) in d})
for c in cases:
    add("hipBLASLt MX GEMM 8192³ (GFLOPS)", c, "higher",
        {v: [mxn[(v, i)].get((v, c), (None,))[0] for i in (1, 2)] for v in VERS},
        {"10.1 Oct 27 (node6100)": mxo["10.1"].get(("10.1", c), (None,))[0], "10.2 Nov 30": mxo["10.2"].get(("10.2", c), (None,))[0],
         "7.14 control, new runs": mean([mxn[(v, i)].get(("7.14", c), (None,))[0] for v in VERS for i in (1, 2)])})
mx_status = {(v, i, c): mxn[(v, i)].get((v, c), (None, "–"))[1] for v in VERS for i in (1, 2) for c in cases}

hp = {(v, i): hpl_new(run_dir(v, i) / "hpl") for v in VERS for i in (1, 2)}
hpo = {"10.1": hpl_old(OLD["10.1_6100"]), "10.2": hpl_old(OLD["10.2"])}
for g in ("4", "6", "8"):
    add("rocHPL FP64 (TFLOPS)", f"{g} GPUs", "higher",
        {v: [hp[(v, i)].get(g) for i in (1, 2)] for v in VERS},
        {"10.1 Oct 27 (node6100)": hpo["10.1"].get(g), "10.2 Nov 30": hpo["10.2"].get(g)})


# ---- verdicts -----------------------------------------------------------------------------------------
def chg(old, new, better):   # + = better on the new one
    if old is None or new is None or old == 0:
        return None
    return 100.0 * ((new - old) if better == "higher" else (old - new)) / old


def verdict(m):
    a, b = m["new"]["10.1"], m["new"]["10.2"]
    if None in a or None in b:
        return None, None, None, "no data"
    pairs = [chg(a[i], b[i], m["better"]) for i in (0, 1)]
    c = chg(mean(a), mean(b), m["better"])
    gap = max(abs(a[0] - a[1]) / mean(a), abs(b[0] - b[1]) / mean(b)) * 100
    real = (pairs[0] > 0) == (pairs[1] > 0) and abs(c) > max(gap, MINCHG)
    return c, gap, pairs, ("real" if real else "noise")


def f(x, d=1):
    return "–" if x is None else f"{x:,.{d}f}"


L = []
w = L.append
w("# ROCm 10.2 vs 10.1 recheck on node6101: data")
w("")
w(f"Run dir: `{str(RUN).replace(str(A) + '/', '')}`. Generator: [`../../../rocm-10.2/recheck/analyze_recheck.py`](../../../rocm-10.2/recheck/analyze_recheck.py). "
  "Same-day order: 10.1 run 1, 10.2 run 1, 10.1 run 2, 10.2 run 2, then ROCm 7.14 once. "
  "Change: negative = 10.2 worse, positive = 10.2 better (time: (10.1 − 10.2) / 10.1). "
  "Gap = the larger within-version difference |run 1 − run 2| / mean. Verdict \"real\": both same-day pairs change in the "
  "same direction and |change| > max(gap, 2%); else \"noise\". \"old Δ\" = the change in the earlier files (10.2 Nov 30 vs 10.1 Oct 27). "
  "\"10.1 now vs Oct 27\" and \"7.14 now vs old\" check the node (+ = better now).")
w("")
steps = (RUN / "steps.txt").read_text().split("\n") if (RUN / "steps.txt").exists() else []
bad = [s for s in steps if s and not s.endswith(" 0")]
w(f"Steps: {len([s for s in steps if s])} run, failed after retry: {', '.join(bad) if bad else 'none'}.")
w("")
cw = csv.writer(open(OCSV, "w", newline=""))
cw.writerow(["group", "test", "better", "10.1 r1", "10.1 r2", "10.2 r1", "10.2 r2", "change %", "gap %", "verdict",
             "10.1 old", "10.2 old", "old change %", "10.1 now vs old %", "7.14 old", "7.14 now", "7.14 now vs old %"])
cnt = {}
for grp in dict.fromkeys(m["group"] for m in M):
    w(f"## {grp}")
    w("")
    w("| test | 10.1 r1 | 10.1 r2 | 10.2 r1 | 10.2 r2 | change | gap | verdict | old 10.1 | old 10.2 | old Δ | 10.1 now vs Oct 27 | 7.14 now vs old |")
    w("|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|")
    for m in [m for m in M if m["group"] == grp]:
        c, gap, pairs, v = verdict(m)
        ol = list(m["old"].values())
        o1, o2 = ol[0], ol[1]
        od = chg(o1, o2, m["better"])
        n1 = chg(o1, mean(m["new"]["10.1"]), m["better"])
        o714 = m["old"].get("7.14 old")
        n714 = chg(o714, m["n714"], m["better"]) if m["n714"] is not None else None
        cnt[v] = cnt.get(v, 0) + 1
        a, b = m["new"]["10.1"], m["new"]["10.2"]
        w(f"| {m['key']} | {f(a[0])} | {f(a[1])} | {f(b[0])} | {f(b[1])} | {f(c)}% | {f(gap)}% | {v} | {f(o1)} | {f(o2)} | {f(od)}% | {f(n1)}% | {f(n714)}{'%' if n714 is not None else ''} |")
        cw.writerow([grp, m["key"], m["better"], *a, *b, c, gap, v, o1, o2, od, n1, o714, m["n714"], n714])
    w("")
    if grp.startswith("hipBLASLt"):
        w("MX correctness (status per run): " + "; ".join(
            f"{c}: " + ", ".join(f"{v} r{i} {mx_status[(v, i, c)]}" for v in VERS for i in (1, 2)) for c in cases))
        w("")
        w("\"old 10.1\" is from node6100; the 7.14 control (mean of the 4 new runs' 7.14 rows) is in the CSV.")
        w("")
L.insert(5, f"Verdicts: {', '.join(f'{k} {v}' for k, v in cnt.items())}.")
L.insert(6, "")
OUT.write_text("\n".join(L) + "\n")
print(f"wrote {OUT} and {OCSV}: {cnt}")
