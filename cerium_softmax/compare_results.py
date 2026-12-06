"""Compare two sets of GPU softmax results (runner.py JSONs) case by case.

Usage: python cerium_softmax/compare_results.py results results_h64
"""

import json
import sys
from pathlib import Path

KEYS = ("max_err_vs_design", "max_err_vs_exact", "row_sum_err_max", "argmax_agree")


def main():
    a_dir, b_dir = Path(sys.argv[1]), Path(sys.argv[2])
    print("case".ljust(24), " | ".join(f"{k} (a -> b)" for k in KEYS), "| min run s (b)")
    for fb in sorted(b_dir.glob("*.json")):
        fa = a_dir / fb.name
        if not fa.exists():
            continue
        a, b = json.loads(fa.read_text()), json.loads(fb.read_text())
        if "run_seconds" not in b:
            continue
        cols = " | ".join(f"{a[k]:.4f} -> {b[k]:.4f}" for k in KEYS)
        print(fb.stem.ljust(24), cols, f"| {min(b['run_seconds']):.3f}")


if __name__ == "__main__":
    main()
