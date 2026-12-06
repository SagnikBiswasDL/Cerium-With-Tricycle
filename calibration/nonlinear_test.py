"""GELU, LayerNorm and tanh polynomials on SST-2, end to end, plaintext.

Intervals are fitted on the even-numbered validation sentences
(results/nonlinear_ranges_even.npz, from nonlinear_ranges.py) and tested on
the 436 odd-numbered ones. Each variant replaces one function (others exact),
then all together with our softmax (Lawrence's two-step design, degree 59,
2x bounds as degree_test.py), then with Gaussian noise on every non-linear
output. PAD rows are zeroed (as the encrypted design will); only real rows
must fall inside an interval, and those outside are counted.

Fitted intervals (ours):
- GELU, per layer: outlier features are those whose even-half range leaves
  [0.2% quantile of feature minima, 99.8% quantile of feature maxima]; the
  common features share one interval and the outliers another, each the
  observed range with its half-width times GELU_MARGIN. Two groups means
  slot-wise coefficients in the encrypted version.
- LayerNorm: [min / LN_MARGIN, max * LN_MARGIN] of the raw row variance.
- tanh: CLS row only (the last LayerNorm's row mask zeroes the other rows of
  block 0 for free), symmetric, max |x| times TANH_MARGIN.

Usage: .venv/Scripts/python calibration/nonlinear_test.py [variant ...]
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bert_ref as R  # noqa: E402
import lawrence_nonlinear as LN  # noqa: E402
import lawrence_softmax as LS  # noqa: E402
from nonlinear_ranges import half  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
GELU_MARGIN = float(os.environ.get("GELU_MARGIN", "1.2"))
LN_MARGIN = float(os.environ.get("LN_MARGIN", "1.5"))
TANH_MARGIN = float(os.environ.get("TANH_MARGIN", "1.25"))
NEWTON_ABOVE = 1e-3          # add a Newton step where the 1/sqrt polynomial's max relative error exceeds this
TWO_STEP = {L: "normalize_square" for L in (1, 2, 10, 12)}


def widen(lo, hi, m):
    c, h = (lo + hi) / 2, (hi - lo) / 2 * m
    return float(c - h), float(c + h)


def fitted_gelu(E):
    cfg = {}
    for L in range(1, 13):
        mn, mx = E[f"L{L}.gelu_min"], E[f"L{L}.gelu_max"]
        out = (mn < np.quantile(mn, 0.002)) | (mx > np.quantile(mx, 0.998))
        groups = [(~out, *widen(mn[~out].min(), mx[~out].max(), GELU_MARGIN))]
        if out.any():
            groups.append((out, *widen(mn[out].min(), mx[out].max(), GELU_MARGIN)))
        cfg[L] = groups
    return cfg


def fitted_ln(E, degree, fix=0):
    """fix: number of Newton steps added where the polynomial is coarse (0 = none)."""
    cfg, coarse = {}, []
    for L in range(1, 13):
        for kind in ("att", "out"):
            v = E[f"L{L}.ln_{kind}_var"]
            lo, hi = float(v.min() / LN_MARGIN), float(v.max() * LN_MARGIN)
            bad = LN.max_error("isqrt", lo, hi, degree, relative=True) > NEWTON_ABOVE
            if bad:
                coarse.append(f"L{L}.{kind}")
            cfg[(L, kind)] = (lo, hi, fix if bad else 0)
    return cfg, coarse


def fitted_tanh(E):
    b = float(np.abs(E["L13.tanh_in"]).max() * TANH_MARGIN)
    return (-b, b)


def softmax_bounds():
    raw = json.loads((OUT / "lawrence_bounds_test_m2.json").read_text())["bounds_new_ns"]
    return {int(L): (tuple(v[0]), tuple(v[1]) if v[1] else None) for L, v in raw.items()}


def variants(E):
    lw_gelu, lw_ln, fg, ft = LN.lawrence_gelu_cfg(), LN.lawrence_ln_cfg(), fitted_gelu(E), fitted_tanh(E)
    fl, coarse = fitted_ln(E, 59)
    fl_newton, _ = fitted_ln(E, 59, 1)
    fl_newton2, _ = fitted_ln(E, 59, 2)
    sm = dict(softmax="lawrence_poly", lawrence_bounds=softmax_bounds(), lawrence_modes=TWO_STEP)
    all_ours = dict(sm, gelu="poly", gelu_cfg=fg, layernorm="poly", ln_cfg=fl_newton, tanh="poly", tanh_cfg=ft)
    v = {
        "gelu_lawrence_119": dict(gelu="poly", gelu_cfg=lw_gelu, degree=119),
        "gelu_lawrence_59": dict(gelu="poly", gelu_cfg=lw_gelu),
        "gelu_fitted_59": dict(gelu="poly", gelu_cfg=fg),
        "ln_lawrence_59": dict(layernorm="poly", ln_cfg=lw_ln),
        "ln_fitted_59": dict(layernorm="poly", ln_cfg=fl),
        "ln_fitted_59_newton": dict(layernorm="poly", ln_cfg=fl_newton),
        "ln_fitted_59_newton2": dict(layernorm="poly", ln_cfg=fl_newton2),
        "ln_fitted_119": dict(layernorm="poly", ln_cfg=fl, degree=119),
        "tanh_lawrence_59": dict(tanh="poly", tanh_cfg=LN.LAWRENCE_TANH),
        "tanh_fitted_59": dict(tanh="poly", tanh_cfg=ft),
        "all_59": all_ours,
        "all_59_noise1e-3": dict(all_ours, noise=1e-3),
        "all_59_noise1e-2": dict(all_ours, noise=1e-2),
    }
    meta = {"gelu_fitted": {L: [(int(m.sum()), lo, hi) for m, lo, hi in g] for L, g in fg.items()},
            "ln_fitted": {f"L{L}.{k}": [lo, hi, nt] for (L, k), (lo, hi, nt) in fl_newton.items()},
            "ln_coarse_at_59": coarse, "tanh_fitted": ft,
            "margins": {"gelu": GELU_MARGIN, "ln": LN_MARGIN, "tanh": TANH_MARGIN}}
    return v, meta


def run(tok, model, data, approx):
    probe = R.Probe()
    ref = R.BertRef(model, approx, probe)
    logits = []
    with torch.no_grad():
        for text in data["sentence"]:
            ids, valid = R.encode(tok, text, "masked132")
            logits.append(ref.forward(ids, valid).numpy())
    lg = np.array(logits)
    oor, sent = {}, np.zeros(len(lg), bool)
    for (L, name), vals in probe.rows.items():
        if name.endswith("oor") or name.startswith("poly_out_of_range"):
            v = torch.cat([t.reshape(-1) for t in vals]).numpy()
            if v.sum() > 0:
                oor[f"L{L}.{name}"] = float(v.sum()) if name.endswith("oor") else float(v.mean())
            sent |= v > 0
    return lg, oor, sent


def main():
    from transformers.utils import logging
    logging.set_verbosity_error()
    E = np.load(OUT / "nonlinear_ranges_even.npz")
    all_v, meta = variants(E)
    names = sys.argv[1:] or list(all_v)
    data = half("odd")
    labels = np.array(data["label"])
    tok, model = R.load_model()
    path = OUT / "nonlinear_test.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    res["meta"] = meta
    exact_lg, _, _ = run(tok, model, data, R.Approx(zero_pad=True))
    exact_p = exact_lg.argmax(1)
    res["exact"] = {"n": len(labels), "accuracy": float(np.mean(exact_p == labels))}
    print(f"exact: accuracy {res['exact']['accuracy']:.4f}", flush=True)
    LS.DEGREE = 59
    for name in names:
        t = time.time()
        lg, oor, sent = run(tok, model, data, R.Approx(zero_pad=True, **all_v[name]))
        p = lg.argmax(1)
        finite = np.isfinite(lg).all(axis=1)
        err = np.abs(lg - exact_lg).max(axis=1)
        row = {
            "accuracy": float(np.mean(p == labels)),
            "agree_with_exact": float(np.mean(p == exact_p)),
            "flipped": [int(i) for i in np.nonzero(p != exact_p)[0]],
            "nonfinite": int((~finite).sum()),
            "median_logit_err": float(np.median(err[finite])),
            "p99_logit_err": float(np.quantile(err[finite], 0.99)),
            "max_logit_err": float(err[finite].max()),
            "sentences_out_of_range": int(sent.sum()),
            "out_of_range": oor,
        }
        res[name] = row
        print(f"{name}: agrees {row['agree_with_exact']:.4f} ({len(row['flipped'])} flipped), logit err "
              f"median/p99/max {row['median_logit_err']:.4f}/{row['p99_logit_err']:.4f}/{row['max_logit_err']:.3f}, "
              f"sentences out of range {row['sentences_out_of_range']} ({time.time() - t:.0f}s)", flush=True)
        path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
