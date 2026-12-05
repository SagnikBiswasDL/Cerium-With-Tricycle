"""GPU time per Cerium function from an `nsys stats -r cuda_gpu_kern_sum -f csv` file.

    python function_breakdown.py KERN_SUM.csv RUNS [--json OUT]

Cerium generates its kernels inside a namespace named after the function
(e.g. Cerium::bootstrap_32K_33lvl_t1::_kernel_ntt_0, mangled as
_ZN6Cerium22bootstrap_32K_33lvl_t1...). Times are summed per function and
divided by RUNS (samples in the profiled process). Calls per run: each
generated kernel is launched once per call, so the most common instance count
among a function's kernels, divided by RUNS, is its call count.
Kernel times only (profile with --cuda-graph-trace=node); host work and
transfers are not included.
"""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict

DEMANGLED = re.compile(r"Cerium::(\w+?)::")
MANGLED = re.compile(r"_ZN6Cerium(\d+)(\w+)")


def function_of(kernel):
    m = DEMANGLED.search(kernel)
    if m:
        return m.group(1)
    m = MANGLED.search(kernel)
    if m:
        return m.group(2)[: int(m.group(1))]
    return "(other)"


def breakdown(path, runs):
    time_ns = defaultdict(float)
    instances = defaultdict(Counter)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            fn = function_of(row["Name"])
            time_ns[fn] += float(row["Total Time (ns)"])
            instances[fn][int(row["Instances"])] += 1
    total = sum(time_ns.values())
    rows = []
    for fn, ns in sorted(time_ns.items(), key=lambda kv: -kv[1]):
        calls = instances[fn].most_common(1)[0][0] / runs
        ms = ns / runs / 1e6
        rows.append({"function": fn, "ms_per_run": ms, "share": ns / total,
                     "calls_per_run": calls, "ms_per_call": ms / calls if calls else None})
    return {"runs": runs, "total_kernel_ms_per_run": total / runs / 1e6, "functions": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("runs", type=int)
    ap.add_argument("--json")
    args = ap.parse_args()
    res = breakdown(args.csv, args.runs)
    print(f"Total GPU kernel time per run: {res['total_kernel_ms_per_run']:.1f} ms")
    print(f"{'function':42s} {'ms/run':>9s} {'share':>6s} {'calls':>6s} {'ms/call':>8s}")
    for r in res["functions"]:
        per_call = f"{r['ms_per_call']:.2f}" if r["ms_per_call"] else "-"
        print(f"{r['function']:42s} {r['ms_per_run']:9.1f} {r['share']:6.1%} {r['calls_per_run']:6.1f} {per_call:>8s}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
