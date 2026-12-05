"""Simulator check of every saved case, and whether they share one compiled graph.

Usage: .venv/Scripts/python cerium_softmax/check_all.py [inputs/*.npz]
"""
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from case import build_sim, compare, load  # noqa: E402

paths = sys.argv[1:] or sorted(glob.glob(str(Path(__file__).resolve().parent / "inputs" / "*.npz")))
base = None
for p in paths:
    z, params = load(p)
    prog, sm = build_sim(z, params)
    r = compare(z, prog.sim_outputs)
    names = sorted(prog.consts)
    base = base or names
    same = "same graph" if names == base else f"DIFFERENT graph ({len(set(names) ^ set(base))} constants differ)"
    peak = max(x for _, x in prog.bootstrap_peaks)
    print(f"{Path(p).stem:14s} n={params['n_tokens']:3d} {same}; err vs design {r['max_err_vs_design']:.1e}, "
          f"vs exact {r['max_err_vs_exact']:.4f}, argmax agree {r['argmax_agree']:.3f}, "
          f"bootstrap peak/bound {peak:.2f}, {prog.bootstrap_calls}")
