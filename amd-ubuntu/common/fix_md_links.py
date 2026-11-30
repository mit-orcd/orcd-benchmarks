#!/usr/bin/env python3
"""Fix paths in md files after the ROCm 10.x files moved into per-version subdirectories.

Layout (old -> new), for any 10.x version V:
  results/node610N/rocmV/...                 -> results/rocm-V/node610N/...
  results/<the six ROCm V comparison md>     -> results/rocm-V/<same name>
  amd-ubuntu/rocmV/  (scripts)               -> amd-ubuntu/rocm-V/
  amd-ubuntu/plan-new-version.txt            -> amd-ubuntu/rocm-10.1/plan-new-version.txt
logs/ paths do not move.

  fix_md_links.py <md file or dir> ...

1. Text rules rewrite old path strings (in prose, backticks and link targets).
2. Every relative link target that does not resolve from the file's directory is resolved
   against the file's directory, amd-ubuntu/results and amd-ubuntu (after mapping), and rewritten
   as a path relative to the file when one of those exists. Unresolved links are printed.
"""
import os
import re
import sys

A = "/orcd/data/orcd/022/benchmarks/amd-ubuntu"
RES = f"{A}/results"
NAMES = r"(?:mi355x-rocm(10\.\d)-vs-b200-interconnect\.md|mi355x-rocm(10\.\d)-vs-b200\.md|" \
        r"latency-1node-mi355x-rocm(10\.\d)-vs-b200\.md|rccl-lat-1node-rocm(10\.\d)-why\.md|" \
        r"rccl-lat-2node-rocm(10\.\d)-why\.md|rocm(10\.\d)-vs-rocm7\.14\.md)"


def ver_of(m):
    return next(g for g in m.groups()[1:] if g)


def text_rules(s, in_vdir):
    # results/node610N/rocmV -> results/rocm-V/node610N
    s = re.sub(r"results/node610([01])/rocm(10\.\d)", r"results/rocm-\2/node610\1", s)
    # bare node610N/rocmV (relative to results/), not under logs/
    rep = (r"node610\1" if in_vdir else r"rocm-\2/node610\1")
    s = re.sub(r"(?<!logs/)(?<![\w-])node610([01])/rocm(10\.\d)(?=[/`)\s])", rep, s)
    # results/<name> -> results/rocm-V/<name>
    s = re.sub(r"(?<![\w-])results/(" + NAMES + ")",
               lambda m: f"results/rocm-{ver_of(m)}/{m.group(1)}", s)
    # scripts dir
    s = re.sub(r"(amd-ubuntu/|\.\./|\$BENCH_ROOT/|(?<=[\s`(\[]))rocm(10\.\d)/", r"\1rocm-\2/", s)
    return s


def map_path(p):
    p = os.path.normpath(p)
    m = re.match(re.escape(RES) + r"/node610([01])/rocm(10\.\d)(/.*)?$", p)
    if m:
        return f"{RES}/rocm-{m.group(2)}/node610{m.group(1)}{m.group(3) or ''}"
    m = re.match(re.escape(RES) + r"/rocm-(10\.\d)/node610([01])/rocm(10\.\d)(/.*)?$", p)
    if m:
        return f"{RES}/rocm-{m.group(3)}/node610{m.group(2)}{m.group(4) or ''}"
    m = re.match(re.escape(RES) + r"/(" + NAMES + r")(#.*)?$", p)
    if m:
        return f"{RES}/rocm-{ver_of(m)}/{m.group(1)}"
    m = re.match(re.escape(A) + r"/rocm(10\.\d)(/.*)?$", p)
    if m:
        return f"{A}/rocm-{m.group(1)}{m.group(2) or ''}"
    if p == f"{A}/plan-new-version.txt":
        return f"{A}/rocm-10.1/plan-new-version.txt"
    return p


LINK = re.compile(r"(\]\()([^)\s]+)(\))")


def fix_links(s, path, bad):
    d = os.path.dirname(path)

    def one(m):
        t = m.group(2)
        if re.match(r"^[a-z]+://|^#|^mailto:", t):
            return m.group(0)
        tp, frag = (t.split("#", 1) + [""])[:2]
        if not tp:
            return m.group(0)
        if os.path.exists(os.path.join(d, tp)):
            return m.group(0)
        for base in (d, RES, A, os.path.dirname(d)):
            for cand in (map_path(os.path.join(base, tp)), os.path.normpath(os.path.join(base, tp))):
                if os.path.exists(cand):
                    rel = os.path.relpath(cand, d) + ("/" if tp.endswith("/") else "")
                    return m.group(1) + rel + (("#" + frag) if frag else "") + m.group(3)
        bad.append(f"{path}: {t}")
        return m.group(0)

    return LINK.sub(one, s)


def files(args):
    for a in args:
        if os.path.isdir(a):
            for root, dirs, fs in os.walk(a):
                dirs[:] = [x for x in dirs if x not in ("logs", "private", ".git", "__pycache__")]
                for f in fs:
                    if f.endswith(".md"):
                        yield os.path.join(root, f)
        elif a.endswith(".md"):
            yield a


def main():
    bad, changed = [], 0
    for p in files(sys.argv[1:]):
        p = os.path.abspath(p)
        s0 = open(p, encoding="utf-8", errors="surrogateescape").read()
        in_vdir = bool(re.search(r"/results/rocm-10\.\d(/|$)", p))
        s = fix_links(text_rules(s0, in_vdir), p, bad)
        if s != s0:
            open(p, "w", encoding="utf-8", errors="surrogateescape").write(s)
            changed += 1
            print("fixed", os.path.relpath(p, A))
    print(f"{changed} files changed; {len(bad)} unresolved links")
    for b in bad[:200]:
        print("  unresolved:", os.path.relpath(b, A) if b.startswith(A) else b)


if __name__ == "__main__":
    main()
