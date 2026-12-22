#!/usr/bin/env python3
"""node5901-c1 vs node5900-c1: same single-node B300 tests, one section per benchmark.

Writes ./node-comparison.md. Safe to run at any time: benchmarks without a result
on the new node show as "pending". Each node5901-c1 job runs node-post.sh at its
end, which calls this script, so the file fills in as the runs finish.

    python3 compare-nodes.py                    # rebuild node-comparison.md
    python3 compare-nodes.py --check KIND JOBID [TASK]
        exit 0 if job JOBID produced a usable KIND result on the new node, 1 if not
        (node-post.sh uses this to decide on its one retry).
        KIND: probe gpu-fryer nccl ibwrite cublaslt megatron sweep

Old node results are the saved Oct 2026 runs (newest run per node).
Difference = (new - old) / old; negative = node5901-c1 is worse.
"Same" = every compared value within +-3 %.
Env overrides: NEW_NODE (node5901-c1), OLD_NODE (node5900-c1).
"""
import glob
import importlib.util
import os
import re
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LT_DIR = os.path.join(os.path.dirname(HERE), "cuBLASLt")
NEW = os.environ.get("NEW_NODE", "node5901-c1")
OLD = os.environ.get("OLD_NODE", "node5900-c1")
OUT_MD = os.environ.get("NODE_CMP_OUT", os.path.join(HERE, "node-comparison.md"))
SAME = 3.0          # percent: within this = "same"
RETRY_LOG = os.path.join(HERE, "slurm-logs", "node5901-retries.log")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fryer = load("fryer", os.path.join(HERE, "analyze-gpu-fryer.py"))
nccl = load("nccl", os.path.join(HERE, "analyze-nccl-1node.py"))
meg = load("meg", os.path.join(HERE, "analyze-megatron.py"))
cmpb = load("cmpb", os.path.join(HERE, "compare-b200-b300.py"))
lt = load("lt", os.path.join(LT_DIR, "analyze.py"))

PRECS_LT = ["fp4", "fp8", "bf16", "fp16", "tf32", "fp64", "int8"]
SWEEP_GRID = ([("5b", mb, rc) for mb in (4, 8, 16) for rc in ("none", "selective", "full")] +
              [("13b", mb, rc) for mb in (2, 4, 8) for rc in ("none", "full")])


# ---------------------------------------------------------------- helpers
def f(x, nd=1):
    if x is None:
        return "—"
    if abs(x) < 10 and nd < 2:
        nd = 2
    return "{:,.{}f}".format(x, nd)


def pct(new, old):
    if new is None or not old:
        return None
    return (new - old) / old * 100.0


def fp(d):
    """formatted difference; bold when outside the +-SAME band"""
    if d is None:
        return "—"
    s = "{}{:.1f}%".format("+" if d >= 0 else "−", abs(d))
    return "**{}**".format(s) if abs(d) > SAME else s


def table(header, rows, align=None):
    align = align or ["---"] + ["---:"] * (len(header) - 1)
    L = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    L += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return L


def mtime_sorted(pattern):
    return sorted(glob.glob(pattern), key=os.path.getmtime)


def verdict_vs(diffs):
    """diffs: list of (label, pct). -> (short verdict, sentence)"""
    diffs = [(l, d) for l, d in diffs if d is not None]
    if not diffs:
        return "—", "No values to compare yet."
    out = [(l, d) for l, d in diffs if abs(d) > SAME]
    lo, hi = min(d for _, d in diffs), max(d for _, d in diffs)
    rng = "{} to {}".format(fp(lo).strip("*"), fp(hi).strip("*"))
    if not out:
        return ("**Same**", "**Same as {}**: all {} compared values are within ±{:.0f}% "
                "(range {}).".format(OLD, len(diffs), SAME, rng))
    worse = [x for x in out if x[1] < 0]
    better = [x for x in out if x[1] > 0]
    parts = []
    if worse:
        parts.append("worse: " + ", ".join("{} {}".format(l, fp(d).strip("*")) for l, d in worse))
    if better:
        parts.append("better: " + ", ".join("{} {}".format(l, fp(d).strip("*")) for l, d in better))
    short = "**Different** ({} of {} values outside ±{:.0f}%)".format(len(out), len(diffs), SAME)
    return short, "**Different from {}**: {} of {} compared values are outside ±{:.0f}% ({}); " \
        "range {}.".format(OLD, len(out), len(diffs), SAME, "; ".join(parts), rng)


def sec(title, state, normal, vs, body):
    """state: pending | done | failed; normal / vs: one-line verdicts"""
    L = ["## " + title, ""]
    if state == "pending":
        L += ["**Status: pending** — no {} result yet.".format(NEW), ""]
    else:
        L += ["- **Does {} work normally?** {}".format(NEW, normal),
              "- **Same as {}?** {}".format(OLD, vs[1] if isinstance(vs, tuple) else vs), ""]
    L += body
    return {"title": title, "state": state, "normal": normal,
            "vs": vs[0] if isinstance(vs, tuple) else vs, "lines": L}


# ---------------------------------------------------------------- repeat runs
NREP = 3
NCCL_NEW, IB_NEW = [], []


def repeat_block(first, reps, old, metrics, unit):
    """metrics: list of (label, getter(run)). -> (summary text, markdown lines)
    confirmed = all repeats outside +-SAME% with the same sign; not reproduced = all inside."""
    if not reps:
        return "", []
    hdr = ["Metric (" + unit + ")", OLD, "first run"] + ["repeat {}".format(i + 1) for i in range(len(reps))]
    rows, conf, n_var = [], [], 0
    for lab, get in metrics:
        a = get(old) if old else None
        v = [get(r) for r in reps]
        d = [pct(x, a) for x in v]
        if a is None or any(x is None for x in d):
            continue
        mean = statistics.mean(v)
        if all(x > SAME for x in d) or all(x < -SAME for x in d):
            verdict = "**repeatable difference**"
            conf.append("{} {}".format(lab, fp(pct(mean, a)).strip("*")))
        elif all(abs(x) <= SAME for x in d):
            verdict = "same"
        else:
            verdict = "varies between runs"
            n_var += 1
        rows.append([lab, f(a), f(get(first))] + [f(x) for x in v] +
                    [f(mean), fp(pct(mean, a)), "{:.1f}%".format((max(v) - min(v)) / mean * 100), verdict])
    done = len(reps) >= NREP
    head = "{} of {} repeats done".format(len(reps), NREP)
    if done:
        txt = "{} repeats: {}{}".format(len(reps), "difference confirmed for " + ", ".join(conf) if conf
                                        else "no difference confirmed", "; {} value(s) vary between runs".format(n_var) if n_var else "")
        short = "; {} repeats: {} of {} values confirmed different".format(len(reps), len(conf), len(rows))
    else:
        txt, short = head + " (verdicts are provisional)", "; " + head
    L = ["### Repeat runs on {}".format(NEW), "", "**Result:** {}.".format(txt), "",
         "Difference = mean of the repeats vs {}. Spread = (max − min) / mean of the repeats. "
         "\"Repeatable difference\" = every repeat is outside ±{:.0f}% with the same sign. "
         "{} has only one run, so its own run-to-run variation is not known.".format(OLD, SAME, OLD), ""]
    L += table(hdr + ["Mean of repeats", "Difference", "Spread", "Verdict"], rows)
    L += ["", "Repeat files: " + ", ".join("`{}`".format(os.path.relpath(r["path"], HERE)) for r in reps) + "."]
    return short, L


# ---------------------------------------------------------------- 1. probe
PROBE_GPU = re.compile(r"^\d+, (NVIDIA [^,]+), (\d+) MiB, ([\d.]+) W, (\d+) MHz, ([\d.]+)")
PROBE_NIC = re.compile(r"^(mlx5_\d+)\s+\d+: (\S+)\s+(.+?)\s+(InfiniBand|Ethernet)\s*$")


def parse_probe(path):
    r = {"path": path, "gpus": [], "nics": {}, "mods": {}}
    with open(path, errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            m = re.match(r"===== (\S+)\s+(\S+ \S+) =====", line)
            if m:
                r["node"], r["date"] = m.group(1), m.group(2)
            m = re.match(r'PRETTY_NAME="(.*)"', line)
            if m:
                r["os"] = m.group(1)
            for k in ("kernel", "cpu", "driver", "peermem"):
                m = re.match(r"^{}\s*:\s*(.*)".format(k), line)
                if m:
                    r[k] = m.group(1).strip()
            m = PROBE_GPU.match(line)
            if m:
                r["gpus"].append({"name": m.group(1), "mem": int(m.group(2)), "pl": float(m.group(3)),
                                  "clk": int(m.group(4)), "cc": m.group(5)})
            m = PROBE_NIC.match(line)
            if m:
                r["nics"][m.group(1)] = (m.group(2), m.group(3), m.group(4))
            m = re.match(r"^(apptainer/\S+|nvhpc/\S+) (OK|FAILED)", line)
            if m:
                r["mods"][m.group(1)] = m.group(2)
            m = re.match(r"^torch (\S+) cuda (\S+) gpus (\d+)", line)
            if m:
                r["torch"] = "torch {} / CUDA {}, {} GPUs".format(*m.groups())
            if line.startswith("matmul ok"):
                r["matmul"] = True
    if "driver" in r:
        m = re.search(r"x86_64\s+(\S+)", r["driver"])
        r["driver_v"] = m.group(1) if m else r["driver"]
    return r if r.get("node") else None


def probes():
    out = {}
    for p in mtime_sorted(os.path.join(HERE, "slurm-logs", "probe-b300-*.out")):
        try:
            r = parse_probe(p)
        except OSError:
            continue
        if r and r["gpus"]:
            out[r["node"]] = r
    return out


def nic_summary(r):
    act = sorted((n, v) for n, v in r["nics"].items() if v[0] == "ACTIVE")
    by = {}
    for n, (st, rate, ll) in act:
        key = "{} {}".format(rate.split(" (")[0], ll)
        by[key] = by.get(key, 0) + 1
    return ", ".join("{} x {}".format(v, k) for k, v in sorted(by.items(), key=lambda kv: -kv[1])) or "none"


def section_probe():
    P = probes()
    o, n = P.get(OLD), P.get(NEW)
    title = "1. System probe — OS, driver, GPUs, NICs, software"
    if not n:
        return sec(title, "pending", "", "", [])

    def gpu_s(r):
        if not r or not r["gpus"]:
            return "—"
        g = r["gpus"][0]
        same = all(x == g for x in r["gpus"])
        return "{} x {}, {:,} MiB, {:.0f} W limit, {} MHz max, cc {}{}".format(
            len(r["gpus"]), g["name"], g["mem"], g["pl"], g["clk"], g["cc"], "" if same else " (GPUs differ!)")

    rows, diffs = [], []
    items = [("Probe date", "date"), ("OS (os-release)", "os"), ("Kernel", "kernel"), ("CPU", "cpu"),
             ("NVIDIA driver", "driver_v"), ("nvidia_peermem", "peermem")]
    for lab, k in items:
        a, b = (o or {}).get(k, "—"), n.get(k, "—")
        rows.append([lab, a, b, "—" if lab == "Probe date" else ("same" if a == b else "**different**")])
        if lab != "Probe date" and a != b:
            diffs.append(lab)
    a, b = gpu_s(o), gpu_s(n)
    rows.append(["GPUs", a, b, "same" if a == b else "**different**"])
    if a != b:
        diffs.append("GPUs")
    a, b = nic_summary(o) if o else "—", nic_summary(n)
    rows.append(["Active NIC ports", a, b, "same" if a == b else "**different**"])
    if a != b:
        diffs.append("active NIC ports")
    for mod in sorted(set((o or {}).get("mods", {})) | set(n["mods"])):
        a, b = (o or {}).get("mods", {}).get(mod, "—"), n["mods"].get(mod, "—")
        rows.append(["module " + mod, a, b, "same" if a == b else "**different**"])
        if a != b:
            diffs.append("module " + mod)
    a, b = (o or {}).get("torch", "—"), n.get("torch", "—")
    rows.append(["PyTorch container", a, b, "same" if a == b else "**different**"])
    rows.append(["Container bf16 matmul", "ok" if (o or {}).get("matmul") else "—",
                 "ok" if n.get("matmul") else "**FAILED**", "same" if n.get("matmul") == (o or {}).get("matmul") else "**different**"])

    problems = []
    if len(n["gpus"]) != 8:
        problems.append("{} GPUs visible (expected 8)".format(len(n["gpus"])))
    if not n.get("matmul"):
        problems.append("container matmul test failed")
    if n["mods"].get("nvhpc/26.1") != "OK":
        problems.append("nvhpc/26.1 module not OK")
    if o:
        cnt = lambda r: sum(1 for v in r["nics"].values() if v[0] == "ACTIVE" and v[1].startswith("400"))
        if cnt(n) < cnt(o):
            problems.append("fewer active 400 Gb/s ports than {} ({} vs {})".format(OLD, cnt(n), cnt(o)))
    normal = ("**Yes**: 8 GPUs visible, container GPU matmul works, modules load, at least as many "
              "active 400 Gb/s NIC ports as {}.".format(OLD)
              if not problems else "**No / check**: " + "; ".join(problems) + ".")
    vs = ("**Same**", "**Same setup as {}**.".format(OLD)) if not diffs else \
        ("**Different** ({})".format(", ".join(diffs)),
         "**Different from {}** in: {} (see table).".format(OLD, ", ".join(diffs)))
    body = table(["Item", OLD, NEW, "Same?"], rows, ["---", "---", "---", "---"])
    body += ["", "Sources: `{}` and `{}` (`job-probe.sh`).".format(
        os.path.relpath(o["path"], HERE) if o else "—", os.path.relpath(n["path"], HERE)), ""]
    return sec(title, "done", normal, vs, body)


# ---------------------------------------------------------------- 2. gpu-fryer
def fryer_runs():
    out = {}
    for p in mtime_sorted(os.path.join(HERE, "out-gpu-fryer", "*.out")):
        try:
            r = fryer.parse_file(p)
        except Exception:
            continue
        if r:
            out[r["node"]] = r
    return out


def fryer_ok(r):
    return r and all(len(r["data"].get(p, {})) == 8 for p in ("FP32", "BF16", "FP8"))


def section_fryer():
    R = fryer_runs()
    o, n = R.get(OLD), R.get(NEW)
    title = "2. gpu-fryer — sustained matmul per GPU (TFLOP/s, 300 s per precision)"
    if not n:
        return sec(title, "pending", "", "", [])
    rows, diffs = [], []
    for p in ("FP32", "BF16", "FP8"):
        vo = list((o or {"data": {}})["data"].get(p, {}).values())
        vn = list(n["data"].get(p, {}).values())
        mo = statistics.mean(vo) if vo else None
        mn = statistics.mean(vn) if vn else None
        d = pct(mn, mo)
        diffs.append((p, d))
        rows.append([p, f(mo, 0), "{}–{}".format(f(min(vo), 0), f(max(vo), 0)) if vo else "—",
                     f(mn, 0), "{}–{}".format(f(min(vn), 0), f(max(vn), 0)) if vn else "—", fp(d)])
    body = table(["Precision", OLD + " mean", "GPU range", NEW + " mean", "GPU range", "Difference"], rows)
    body += ["", "Throttling reported: {} {}, {} {}.".format(
        OLD, "yes" if o and o["throttled"] else "none", NEW, "**yes**" if n["throttled"] else "none"), ""]
    body += ["### Per GPU", ""]
    prow = []
    for g in range(8):
        r = ["GPU{}".format(g)]
        for p in ("FP32", "BF16", "FP8"):
            a = (o or {"data": {}})["data"].get(p, {}).get(g)
            b = n["data"].get(p, {}).get(g)
            r += [f(a, 0), f(b, 0), fp(pct(b, a))]
        prow.append(r)
    body += table(["GPU", "FP32 old", "FP32 new", "diff", "BF16 old", "BF16 new", "diff",
                   "FP8 old", "FP8 new", "diff"], prow)
    body += ["", "Files: `{}`, `{}`.".format(os.path.relpath(o["path"], HERE) if o else "—",
                                          os.path.relpath(n["path"], HERE)), ""]
    problems = []
    if not fryer_ok(n):
        problems.append("not all 3 precisions x 8 GPUs have a result")
    if n["throttled"]:
        problems.append("gpu-fryer reports throttling")
    for p in ("FP32", "BF16", "FP8"):
        v = n["data"].get(p, {})
        if v:
            m = statistics.mean(v.values())
            low = [g for g, x in v.items() if x < 0.95 * m]
            if low:
                problems.append("{}: GPU {} more than 5% below the node mean".format(p, ",".join(map(str, low))))
    normal = ("**Yes**: all 8 GPUs ran all 3 precisions, no throttling, no GPU more than 5% below the node mean."
              if not problems else "**No / check**: " + "; ".join(problems) + ".")
    return sec(title, "done" if fryer_ok(n) else "failed", normal, verdict_vs(diffs), body)


# ---------------------------------------------------------------- 3. NCCL
def nccl_runs():
    out = {}
    del NCCL_NEW[:]
    for p in mtime_sorted(os.path.join(HERE, "out-nccl-1node", "*.out")):
        try:
            r = nccl.parse_file(p)
        except Exception:
            continue
        if r and r["node"] == NEW:
            NCCL_NEW.append(r)
            out.setdefault(NEW, r)   # first run = main result; later runs = repeats
            if not nccl_good(out[NEW], out.get(OLD))[0]:
                out[NEW] = r
        elif r:
            out[r["node"]] = r
    return out


def by_coll(r):
    return {c["coll"]: c for c in r["collectives"]} if r else {}


def nccl_good(r_new, r_old):
    """every collective with data on the old node has data and passes on the new one"""
    if not r_new:
        return False, ["no result"]
    co, cn = by_coll(r_old), by_coll(r_new)
    bad = [c for c, v in co.items() if v["converged"] is not None and
           (c not in cn or cn[c]["converged"] is None or not cn[c]["ok"])]
    return not bad, bad


def section_nccl():
    R = nccl_runs()
    o, n = R.get(OLD), R.get(NEW)
    title = "3. NCCL 1-node — NVLink bus bandwidth, 8 GPUs (GB/s)"
    if not n:
        return sec(title, "pending", "", "", [])
    co, cn = by_coll(o), by_coll(n)
    rows, diffs = [], []
    for c in sorted(set(co) | set(cn), key=nccl.coll_sort_key):
        a, b = co.get(c, {}).get("converged"), cn.get(c, {}).get("converged")
        if a is None and b is None:
            continue
        d = pct(b, a)
        diffs.append((c, d))
        rows.append([c, f(a), f(b), fp(d), "ok" if co.get(c, {}).get("ok") else "—",
                     "ok" if cn.get(c, {}).get("ok") else ("**FAILED**" if c in cn else "missing")])
    body = ["Converged busbw = busbw at the largest message (16 GiB), best of out-of-place / in-place "
            "(same rule as `COMPARISON-b200-vs-b300.md`).", ""]
    body += table(["Collective", OLD, NEW, "Difference", "Correct (old)", "Correct (new)"], rows)
    # all_reduce by size
    ar_o, ar_n = co.get("all_reduce"), cn.get("all_reduce")
    if ar_n:
        so = {r["size"]: r["oop_busbw"] for r in (ar_o or {}).get("rows", [])}
        sn = {r["size"]: r["oop_busbw"] for r in ar_n["rows"]}
        srow = [[nccl.fmt_size(s), f(so.get(s)), f(sn.get(s)), fp(pct(sn.get(s), so.get(s)))]
                for s in sorted(sn) if s >= 1 << 20]
        body += ["", "### all_reduce busbw vs message size (out-of-place)", ""]
        body += table(["Size", OLD, NEW, "Difference"], srow)
        body += ["", "Small messages (≤ 64 MiB) are latency-bound and vary more between runs; the "
                 "verdict uses the converged (16 GiB) values only."]
    body += ["", "Files: `{}`, `{}`.".format(os.path.relpath(o["path"], HERE) if o else "—",
                                          os.path.relpath(n["path"], HERE)), ""]
    colls = [c for c in sorted(co, key=nccl.coll_sort_key) if co[c]["converged"] is not None]
    mets = [(c + " (converged)", lambda r, c=c: by_coll(r).get(c, {}).get("converged")) for c in colls]
    mets += [("all_reduce " + nccl.fmt_size(z) + " out-of-place",
              lambda r, z=z: {x["size"]: x["oop_busbw"] for x in by_coll(r).get("all_reduce", {}).get("rows", [])}.get(z))
             for z in (1 << 28, 1 << 30, 1 << 32, 1 << 34)]
    reps = [r for r in NCCL_NEW if r is not n and nccl_good(r, o)[0]]
    short, RL = repeat_block(n, reps, o, mets, "GB/s")
    body += RL + ([""] if RL else [])
    vs = verdict_vs(diffs)
    vs = (vs[0] + short, vs[1])
    good, bad = nccl_good(n, o)
    normal = ("**Yes**: every collective that ran on {} ran on {} with correct results.".format(OLD, NEW)
              if good else "**No / check**: failed or missing: {}.".format(", ".join(bad)))
    return sec(title, "done" if good else "failed", normal, vs, body)


# ---------------------------------------------------------------- 4. ib_write_bw
def ib_runs():
    out = {}
    del IB_NEW[:]
    for p in mtime_sorted(os.path.join(HERE, "out-ibwrite", "ibwrite-1node-*.out")):
        node = cmpb.ib_node(p)
        r = cmpb.parse_ib(p)
        if r and node:
            r["path"] = p
            with open(p, errors="replace") as fh:
                for line in fh:
                    m = re.match(r"link rate\s*:\s*(.*)", line)
                    if m:
                        r["rate"] = m.group(1).strip()
            if node == NEW:
                IB_NEW.append(r)
                if not ib_ok(out.get(NEW)):   # first good run = main result; later runs = repeats
                    out[NEW] = r
            else:
                out[node] = r
    return out


IB_TESTS = ["host mem -> host mem", "NIC reads from GPU", "NIC writes into GPU", "GPU -> GPU"]


def ib_ok(r):
    return r and all(r["tests"].get(t) for t in IB_TESTS)


def section_ib():
    R = ib_runs()
    o, n = R.get(OLD), R.get(NEW)
    title = "4. ib_write_bw — GPUDirect RDMA between two rails of the node (Gb/s)"
    if not n:
        return sec(title, "pending", "", "", [])
    rows, diffs = [], []
    for t in IB_TESTS:
        a, b = (o or {"tests": {}})["tests"].get(t), n["tests"].get(t)
        d = pct(b, a)
        diffs.append((t, d))
        rows.append([t, f(a, 2), f(b, 2), fp(d)])
    body = ["64 MiB RDMA write, 200 iterations. NICs picked from `nvidia-smi topo -m` "
            "(first PIX/PXB NIC of GPU0 and GPU1).", ""]
    body += table(["", OLD, NEW], [
        ["Client NIC + GPU0", (o or {"dev": {}})["dev"].get("client", "—"), n["dev"].get("client", "—")],
        ["Server NIC + GPU1", (o or {"dev": {}})["dev"].get("server", "—"), n["dev"].get("server", "—")],
        ["Link rate", (o or {}).get("rate", "—"), n.get("rate", "—")]], ["---", "---", "---"])
    body += [""] + table(["Test", OLD, NEW, "Difference"], rows)
    so, sn = (o or {"sweep": {}})["sweep"], n["sweep"]
    srow = [[nccl.fmt_size(s), f(so.get(s), 2), f(sn.get(s), 2), fp(pct(sn.get(s), so.get(s)))]
            for s in sorted(sn) if s >= 4096]
    if srow:
        body += ["", "### Size sweep, NIC reads from GPU", ""] + table(["Size", OLD, NEW, "Difference"], srow)
        body += ["", "The verdict uses the four 64 MiB tests only."]
    body += ["", "Files: `{}`, `{}`.".format(os.path.relpath(o["path"], HERE) if o else "—",
                                          os.path.relpath(n["path"], HERE)), ""]
    mets = [(t + ", 64 MiB", lambda r, t=t: r["tests"].get(t)) for t in IB_TESTS]
    mets += [("NIC reads from GPU, " + nccl.fmt_size(z), lambda r, z=z: r["sweep"].get(z)) for z in sorted(sn) if z >= 4096]
    reps = [r for r in IB_NEW if r is not n and ib_ok(r)]
    short, RL = repeat_block(n, reps, o, mets, "Gb/s")
    body += RL + ([""] if RL else [])
    vs = verdict_vs(diffs)
    vs = (vs[0] + short, vs[1])
    low = [t for t in IB_TESTS if (n["tests"].get(t) or 0) < 340]
    if not ib_ok(n):
        normal = "**No / check**: not all four tests produced a bandwidth (see the raw output)."
    elif low:
        normal = "**No / check**: below 340 Gb/s (85% of the 400 Gb/s NDR link): {}.".format(", ".join(low))
    else:
        normal = "**Yes**: all four GPUDirect RDMA paths run at ≥ 85% of the 400 Gb/s NDR link rate."
    return sec(title, "done" if ib_ok(n) else "failed", normal, vs, body)


# ---------------------------------------------------------------- 5. cuBLASLt
def lt_run(node, prec):
    runs = [r for r in glob.glob(os.path.join(LT_DIR, "results", "b300", "{}-{}-*".format(prec, node)))
            if glob.glob(os.path.join(r, "gpu*.csv"))]
    if not runs:
        return None
    return max(runs, key=lambda r: int(re.sub(r"\D", "", r.rsplit("-", 1)[1]) or 0))


def lt_stats(run):
    if not run:
        return None
    gpus = lt.read_run(run)
    sus = []
    for g, d in sorted(gpus.items()):
        vals = [t for _, t in d["sus"]]
        if len(vals) > lt.SKIP_S:
            vals = vals[lt.SKIP_S:]
        if vals:
            sus.append(statistics.mean(vals))
    if not sus:
        return {"run": run, "ngpu": len(gpus), "sus": None}
    n_sus = len(gpus[min(gpus)]["sus"])
    return {"run": run, "ngpu": len(sus), "sus": statistics.mean(sus), "min": min(sus), "max": max(sus),
            "smi": lt.read_smi(run, max(n_sus - lt.SKIP_S, 5))}


def lt_ok(s):
    return bool(s and s["sus"] and s["ngpu"] == 8)


def section_lt():
    title = "5. cuBLASLt GEMM — sustained throughput per GPU, 7 precisions (TFLOP/s)"
    S = {(node, p): lt_stats(lt_run(node, p)) for node in (OLD, NEW) for p in PRECS_LT}
    if not any(S[(NEW, p)] for p in PRECS_LT):
        return sec(title, "pending", "", "", [])
    rows, crow, diffs = [], [], []
    for p in PRECS_LT:
        a, b = S[(OLD, p)], S[(NEW, p)]
        va, vb = a["sus"] if a else None, b["sus"] if b else None
        d = pct(vb, va)
        diffs.append((lt.LABEL[p], d))
        rows.append([lt.LABEL[p], f(va, 0), f(vb, 0),
                     "{}–{}".format(f(b["min"], 0), f(b["max"], 0)) if lt_ok(b) else ("pending" if not b else "**failed**"),
                     fp(d)])
        sa, sb = (a or {}).get("smi") or {}, (b or {}).get("smi") or {}
        crow.append([lt.LABEL[p], f(sa.get("clk"), 0), f(sb.get("clk"), 0), f(sa.get("pw"), 0),
                     f(sb.get("pw"), 0), f(sa.get("tmax"), 0), f(sb.get("tmax"), 0)])
    body = ["Same program and settings as `../cuBLASLt/summary.md` (`lt-bench`, all 8 GPUs at once, "
            "shape + algorithm sweep, then the fastest shape for 60 s; first 10 s dropped). "
            "Value = mean over the 8 GPUs (INT8 in TOPS).", ""]
    body += table(["Precision", OLD, NEW, NEW + " GPU range", "Difference"], rows)
    body += ["", "### Clocks, power and temperature during the sustained run", "",
             "Mean over the GPUs, nvidia-smi 1 s samples with GPU utilization ≥ 90%."]
    body += [""] + table(["Precision", "SM MHz old", "SM MHz new", "W old", "W new", "max °C old", "max °C new"], crow)
    body += ["", "Runs: " + ", ".join("`{}`".format(os.path.relpath(S[(NEW, p)]["run"], os.path.dirname(HERE)))
                                   for p in PRECS_LT if S[(NEW, p)]), ""]
    done = [p for p in PRECS_LT if lt_ok(S[(NEW, p)])]
    bad = [p for p in PRECS_LT if S[(NEW, p)] and not lt_ok(S[(NEW, p)])]
    pending = [p for p in PRECS_LT if not S[(NEW, p)]]
    if bad:
        normal = "**No / check**: no sustained result on all 8 GPUs for {}.".format(", ".join(bad))
    else:
        normal = "**Yes** so far: {} of 7 precisions ran on all 8 GPUs{}.".format(
            len(done), "" if not pending else " (pending: {})".format(", ".join(pending)))
        if not pending:
            normal = "**Yes**: all 7 precisions ran on all 8 GPUs."
    state = "failed" if bad else ("done" if not pending else "partial")
    return sec(title, state, normal, verdict_vs(diffs), body)


# ---------------------------------------------------------------- 6. Megatron reference
def meg_runs(node):
    out = {}
    for p in mtime_sorted(os.path.join(HERE, "output-megatron", "megatron-1node-{}-g*".format(node))):
        if not meg.FNAME_RE.search(os.path.basename(p)):
            continue
        r = meg.parse_output(p)
        if r["gpus"] is None:
            continue
        prev = out.get(r["gpus"])
        if prev and prev["ok"] and not r["ok"] and os.path.basename(p) < os.path.basename(prev["path"]):
            continue
        out[r["gpus"]] = r   # newest file wins (a retry replaces a failed run)
    return out


def section_megatron():
    title = "6. Megatron-LM 1-node — reference ~7B GPT, 1 to 8 GPUs (TFLOP/s per GPU)"
    o, n = meg_runs(OLD), meg_runs(NEW)
    if not n:
        return sec(title, "pending", "", "", [])
    rows, diffs = [], []
    for g in range(1, 9):
        a, b = o.get(g), n.get(g)
        ta = a["tflops"] if a and a["ok"] else None
        tb = b["tflops"] if b and b["ok"] else None
        d = pct(tb, ta)
        if tb is not None:
            diffs.append(("{} GPU{}".format(g, "s" if g > 1 else ""), d))
        st = "pending" if not b else ("ok" if b["ok"] else "**failed** (iter {}/{})".format(
            b["last_iter"], b["total_iters"] or "?"))
        rows.append([g, 128 * g, f(ta), f(tb), fp(d), f(a["iter_ms"] if a and a["ok"] else None, 0),
                     f(b["iter_ms"] if b and b["ok"] else None, 0), st])
    body = ["Same config as on {}: 36 layers, hidden 4096, FFN 14336, seq 2048, bf16, micro-batch 4, "
            "global batch = 128 x GPUs, 100 iterations, no recompute, TP=PP=1, `pytorch_26.02` container. "
            "Value = last-iteration TFLOP/s per GPU.".format(OLD), "",
            "On {} each GPU count was its own job with N GPUs allocated; on {} the 8 runs are one "
            "Slurm array with all 8 GPUs allocated and `torchrun` using GPUs 0..N-1. The work "
            "per GPU is the same.".format(OLD, NEW), ""]
    body += table(["#GPUs", "GBS", OLD, NEW, "Difference", "iter ms old", "iter ms new", "Status"], rows)
    body.append("")
    okn = [g for g in n if n[g]["ok"]]
    bad = [g for g in n if not n[g]["ok"] and not running(n[g]["path"])]
    pend = [g for g in range(1, 9) if g not in okn and g not in bad]
    if bad:
        normal = "**No / check**: did not finish: {} GPU run(s).".format(", ".join(map(str, sorted(bad))))
    elif pend:
        normal = "**Yes** so far: {} of 8 GPU counts finished all 100 iterations (pending: {}).".format(
            len(okn), ", ".join(map(str, pend)))
    else:
        normal = "**Yes**: all 8 GPU counts (1..8) finished all 100 iterations."
    state = "failed" if bad else ("done" if not pend else "partial")
    return sec(title, state, normal, verdict_vs(diffs), body)


# ---------------------------------------------------------------- 7. Megatron max sweep
def sweep_runs(node):
    out = {}
    for p in mtime_sorted(os.path.join(HERE, "output-max-sweep", "max-b300-{}-*".format(node))):
        r = cmpb.parse_sweep(p)
        if r and r["node"] == node:
            r["path"] = p
            out[(r["prec"], r["model"], r["mb"], r["rc"])] = r
    return out


def section_sweep():
    title = "7. Megatron-LM max-throughput sweep — 30 configs, 8 GPUs (TFLOP/s per GPU)"
    o, n = sweep_runs(OLD), sweep_runs(NEW)
    if not n:
        return sec(title, "pending", "", "", [])
    rows, diffs, bad, pend, oom_diff = [], [], [], [], []
    for prec in ("bf16", "fp8"):
        for model, mb, rc in SWEEP_GRID:
            k = (prec, model, mb, rc)
            a, b = o.get(k), n.get(k)
            sa = a["status"] if a else "—"
            sb = b["status"] if b else "pending"
            if b and sb == "failed/running" and running(b["path"]):
                sb = "running"
            ta = a["tflops"] if a and sa == "ok" else None
            tb = b["tflops"] if b and sb == "ok" else None
            d = pct(tb, ta)
            lab = "{} {} mb{} {}".format(prec, model, mb, rc)
            if tb is not None and ta is not None:
                diffs.append((lab, d))
            if sb in ("pending", "running"):
                pend.append(lab)
            elif sb != sa:
                (oom_diff if "OOM" in (sa, sb) else bad).append("{} ({} → {})".format(lab, sa, sb))

            def cell(r, s, t):
                if s == "ok":
                    return "{} ({:.0f} GiB)".format(f(t), r["mem"]) if r and r["mem"] else f(t)
                return s
            rows.append([prec, model, mb, rc, cell(a, sa, ta), cell(b, sb, tb), fp(d)])

    def best(R, prec):
        c = [r for k, r in R.items() if k[0] == prec and r["status"] == "ok"]
        return max(c, key=lambda r: r["tflops"]) if c else None
    brow = []
    for prec in ("bf16", "fp8"):
        a, b = best(o, prec), best(n, prec)
        cfg = lambda r: "{} mb{} {}".format(r["model"], r["mb"], r["rc"]) if r else "—"
        brow.append([prec, f(a["tflops"] if a else None), cfg(a), f(b["tflops"] if b else None), cfg(b),
                     fp(pct(b["tflops"] if b else None, a["tflops"] if a else None))])
    body = ["Same grid and settings as on {} (seq 4096, distributed optimizer, overlapped "
            "grad-reduce / param-gather, TP=PP=1, grad-acc 4, 20 iterations): 5B micro 4/8/16 x "
            "recompute none/selective/full and 13B micro 2/4/8 x recompute none/full, bf16 and fp8. "
            "OOM at the top of the grid is expected. Value = Megatron model TFLOP/s per GPU "
            "(peak memory allocated on rank 0).".format(OLD), ""]
    body += ["### Best config per precision", ""]
    body += table(["Precision", OLD + " best", "config", NEW + " best", "config", "Difference"], brow,
                  ["---", "---:", "---", "---:", "---", "---:"])
    body += ["", "### Full grid", ""]
    body += table(["Prec", "Model", "Micro", "Recompute", OLD, NEW, "Difference"], rows,
                  ["---", "---", "---:", "---", "---:", "---:", "---:"])
    body.append("")
    if bad or oom_diff:
        normal = "**No / check**: status differs from {}: {}.".format(OLD, "; ".join(bad + oom_diff))
    elif pend:
        normal = "**Yes** so far: every finished config has the same outcome (ok / OOM) as on {} " \
                 "({} of 30 pending).".format(OLD, len(pend))
    else:
        normal = "**Yes**: all 30 configs have the same outcome (ok / OOM) as on {}.".format(OLD)
    state = "failed" if (bad or oom_diff) else ("done" if not pend else "partial")
    return sec(title, state, normal, verdict_vs(diffs), body)


# ---------------------------------------------------------------- running jobs
_SQ = None


def running(path):
    """True if the job id at the end of the file name is still queued or running"""
    global _SQ
    if _SQ is None:
        try:
            out = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%A"],
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                 universal_newlines=True, timeout=30).stdout
            _SQ = set(out.split())
        except Exception:
            _SQ = set()
    m = re.search(r"\.(\d+)$", path)
    return bool(m and m.group(1) in _SQ)


# ---------------------------------------------------------------- report
def build():
    secs = [section_probe(), section_fryer(), section_nccl(), section_ib(), section_lt(),
            section_megatron(), section_sweep()]
    ndone = sum(1 for s in secs if s["state"] == "done")
    nfail = sum(1 for s in secs if s["state"] == "failed")
    L = ["# B300 node comparison — {} vs {}".format(NEW, OLD), "",
         "- Updated: {} (ET)".format(time.strftime("%Y-%m-%d %H:%M")),
         "- New node: **{}** (mit_testing, 8 x B300), runs from 2026-12-21. "
         "Old node: **{}**, saved runs from Oct 2026 (newest run per test).".format(NEW, OLD),
         "- Same scripts, containers and settings as the {} runs; one run per test on each node "
         "(NCCL and ib_write_bw were repeated on the new node, see sections 3 and 4).".format(OLD),
         "- Difference = ({} − {}) / {}; **negative = {} is worse**. "
         "**Same** = within ±{:.0f}%; values outside are in bold.".format(NEW, OLD, OLD, NEW, SAME),
         "- This file is regenerated after every {} job (`compare-nodes.py`); sections "
         "marked pending have no result yet.".format(NEW), ""]
    L += ["## Summary", ""]
    st = {"done": "done", "failed": "**failed**", "pending": "pending", "partial": "running (partial)"}
    rows = [[s["title"].split(" — ")[0], st[s["state"]],
             s["normal"].split(":")[0] if s["normal"] else "—", s["vs"] or "—"] for s in secs]
    L += table(["Benchmark", "Status", "Works normally?", "Same as " + OLD + "?"], rows,
               ["---", "---", "---", "---"])
    L.append("")
    all_normal = all(s["normal"].startswith("**Yes") for s in secs if s["state"] != "pending")
    all_same = all(s["vs"].startswith("**Same") for s in secs if s["state"] != "pending")
    if ndone == len(secs):
        L.append("**Overall: {} {}, and it {}.**".format(
            NEW, "works normally" if all_normal else "has problems (see the sections marked No / check)",
            "performs the same as {} (all values within ±{:.0f}%)".format(OLD, SAME) if all_same
            else "differs from {} in the sections marked Different".format(OLD)))
    else:
        L.append("**So far ({} of {} benchmarks complete{}):** {}; {}.".format(
            ndone, len(secs), ", {} failed".format(nfail) if nfail else "",
            "no problems found" if all_normal else "problems found (see No / check)",
            "same as {} so far".format(OLD) if all_same else "differences from {} found (see Different)".format(OLD)))
    if os.path.exists(RETRY_LOG):
        L += ["", "Retries (each failed run is retried once): see `slurm-logs/node5901-retries.log`."]
    L.append("")
    for s in secs:
        L += s["lines"]
    with open(OUT_MD + ".tmp", "w") as fh:
        fh.write("\n".join(L).rstrip() + "\n")
    os.replace(OUT_MD + ".tmp", OUT_MD)
    print("wrote {} ({} of {} sections done)".format(OUT_MD, ndone, len(secs)))


# ---------------------------------------------------------------- --check
def check(kind, jid, task=None):
    if kind == "probe":
        p = os.path.join(HERE, "slurm-logs", "probe-b300-{}.out".format(jid))
        r = parse_probe(p) if os.path.exists(p) else None
        return bool(r and len(r["gpus"]) == 8 and r.get("matmul"))
    if kind == "gpu-fryer":
        return fryer_ok(fryer_runs().get(NEW))
    if kind == "nccl":
        R = nccl_runs()
        return bool(NCCL_NEW) and nccl_good(NCCL_NEW[-1], R.get(OLD))[0]   # newest run
    if kind == "ibwrite":
        p = os.path.join(HERE, "out-ibwrite", "ibwrite-1node-{}.out".format(jid))
        return bool(os.path.exists(p) and ib_ok(cmpb.parse_ib(p)))
    if kind == "cublaslt":
        runs = glob.glob(os.path.join(LT_DIR, "results", "b300", "*-{}-{}".format(NEW, jid)))
        return bool(runs and lt_ok(lt_stats(runs[0])))
    if kind == "megatron":
        fs = glob.glob(os.path.join(HERE, "output-megatron", "megatron-1node-{}-g*.{}".format(NEW, jid)))
        return bool(fs and meg.parse_output(fs[0])["ok"])
    if kind == "sweep":   # OOM is a valid outcome (it is a result, not a failure)
        fs = glob.glob(os.path.join(HERE, "output-max-sweep", "max-b300-{}-*.{}".format(NEW, jid)))
        r = cmpb.parse_sweep(fs[0]) if fs else None
        return bool(r and r["status"] in ("ok", "OOM"))
    raise SystemExit("unknown kind " + kind)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--check":
        ok = check(sys.argv[2], sys.argv[3])
        print("check {} job {}: {}".format(sys.argv[2], sys.argv[3], "ok" if ok else "FAILED"))
        sys.exit(0 if ok else 1)
    build()
