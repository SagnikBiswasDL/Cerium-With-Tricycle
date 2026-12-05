"""How large do out-of-range softmax rows get at the bootstrap inputs?

Under encryption one large slot entering a bootstrap can spoil every slot of
that bootstrap (all heads and query blocks of the layer), so a sentence fails
if any of its rows pushes a bootstrap input over its bound (critic review,
2026-11-26). The plaintext calibration only counted rows outside the
polynomial bounds.

For every SST-2 validation sentence and every layer except 3 (two-step
normalization, 2x-margin bounds, degree 59, PAD masked, as
tricyclic/softmax_cerium.py), this records per stage:
- t: the row sum mapped to [-1, 1] (input of the den bootstrap, bound 2),
- p: the polynomial output times s_out (input of the poly bootstrap, bound 2),
over real query rows (PAD query rows are zeroed in the encrypted version).
Other layers run exact, as in the calibration.

Usage: .venv/Scripts/python calibration/outlier_check.py [--n 872]
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "calibration"))
import bert_ref as R  # noqa: E402
import lawrence_softmax as LS  # noqa: E402
from level_table import CaptureScores  # noqa: E402

OUT = ROOT / "calibration" / "results"
BOUND = 2.0          # den and poly bootstrap bounds in softmax_cerium.py


def stages(scores, valid, heads, stage1, roots):
    """t and p per stage on real rows, following softmax_cerium's two-step path."""
    est = R.lawrence_estimate(scores, heads, valid)
    u = R.CA.exp_approx((scores - est) / 4, iterations=6) * valid
    rows = valid
    res = []
    for lo, hi in (stage1, roots):
        s = (u ** 2).sum(-1, keepdim=True)
        t = (2 * s - (lo + hi)) / (hi - lo)
        p = LS.poly_eval("isqrt", lo, hi, s) * math.sqrt(lo)
        res.append((t[:, rows, 0], p[:, rows, 0]))
        u = (u * p / math.sqrt(lo)) ** 2
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=872)
    args = ap.parse_args()
    from datasets import load_dataset
    from transformers.utils import logging
    logging.set_verbosity_error()
    LS.DEGREE = 59
    ds = load_dataset("nyu-mll/glue", "sst2", split="validation")
    tok, model = R.load_model()
    raw = json.loads((OUT / "lawrence_bounds_test_m2.json").read_text())["bounds_new_ns"]
    bounds = {int(L): (tuple(v[0]), tuple(v[1])) for L, v in raw.items() if int(L) != 3}   # layer 3: other mode, not ported
    heads = {L: R.load_lawrence_softmax(L)[2] for L in bounds}
    per_sentence = []
    worst = []
    for i in range(args.n):
        ids, valid = R.encode(tok, ds[i]["sentence"], "masked132")
        ref = CaptureScores(model)
        ref.captured = {}
        with torch.no_grad():
            ref.forward(ids, valid)
        rec = {"i": i, "half": "even" if i % 2 == 0 else "odd", "max_t": 0.0, "max_p": 0.0, "where": None}
        for L in sorted(bounds):
            for k, (t, p) in enumerate(stages(ref.captured[L], valid, heads[L], *bounds[L]), start=1):
                mt, mp = float(t.abs().max()), float(p.abs().max())
                if mt > rec["max_t"]:
                    rec["max_t"] = mt
                if not np.isfinite(mp) or mp > rec["max_p"]:
                    rec["max_p"], rec["where"] = mp, f"L{L} stage {k}"
        per_sentence.append(rec)
        if rec["max_t"] > 1:
            worst.append(rec)
            print(f"sentence {i} ({rec['half']}): max |t| {rec['max_t']:.3f}, max |p| {rec['max_p']:.3g} at {rec['where']}",
                  flush=True)
        if (i + 1) % 100 == 0:
            print(f"{i + 1} sentences", flush=True)
    mt = np.array([r["max_t"] for r in per_sentence])
    mp = np.array([r["max_p"] for r in per_sentence])
    summary = {
        "n": len(per_sentence),
        "sentences_any_row_out_of_range (|t| > 1)": int((mt > 1).sum()),
        "sentences_den_bootstrap_over_bound (|t| > 2)": int((mt > BOUND).sum()),
        "sentences_poly_bootstrap_over_bound (|p| > 2)": int((~np.isfinite(mp) | (mp > BOUND)).sum()),
        "max_p_in_range_sentences": float(mp[mt <= 1].max(initial=0)),
        "max_t_quantiles": {q: float(np.quantile(mt, q)) for q in (0.5, 0.99, 1.0)},
        "out_of_range": worst,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "out_of_range"}, indent=1))
    (OUT / "outlier_check.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
