"""Write the non-linear configuration the encrypted pipeline uses (tricycle/sst2_config.json).

Everything is in raw model units (no Tricycle 0.1 prescale; tricycle/sst2.py
applies it). Per layer:
- layernorm: {"att"|"out": [lo, hi, newton]}: interval of the row variance (+ eps)
  and Newton steps after the degree-59 1/sqrt (nonlinear_test.fitted_ln).
- gelu: {"common": [lo, hi], "outliers": [feature indices], "wide": [lo, hi]}
  (nonlinear_test.fitted_gelu: two feature groups).
- softmax: {"heads": 12 x [intercept, slope], "stage1": [lo, hi], "roots": [lo, hi],
  "mode"}: Lawrence's max-estimate heads and mode (normalize_square on layers
  1, 2, 10, 12 instead of his reciprocal, as calibrated; reciprocal_two_roots
  on layer 3), our lowered bounds (results/lawrence_bounds_test_m2.json, 2x margin).
And "tanh": [lo, hi] for the pooler (CLS row).

Usage: .venv/Scripts/python calibration/export_sst2_config.py
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bert_ref as R  # noqa: E402
import nonlinear_test as T  # noqa: E402

OUT = HERE.parent / "tricycle" / "sst2_config.json"


def main():
    E = np.load(HERE / "results" / "nonlinear_ranges_even.npz")
    gelu = T.fitted_gelu(E)
    ln, _ = T.fitted_ln(E, 59, 1)
    sm = T.softmax_bounds()
    layers = {}
    for L in range(1, 13):
        groups = gelu[L]
        common_mask, clo, chi = groups[0]
        g = {"common": [clo, chi], "outliers": [], "wide": None}
        if len(groups) > 1:
            m, lo, hi = groups[1]
            g["outliers"] = [int(i) for i in np.nonzero(m)[0]]
            g["wide"] = [lo, hi]
        _, _, heads, mode = R.load_lawrence_softmax(L)
        stage1, roots = sm[L]
        layers[str(L)] = {
            "layernorm": {k: list(ln[(L, k)]) for k in ("att", "out")},
            "gelu": g,
            "softmax": {"heads": [list(h) for h in heads], "stage1": list(stage1), "roots": list(roots),
                        "mode": T.TWO_STEP.get(L, mode)},
        }
    cfg = {"degree": 59, "eps": 1e-12, "tanh": list(T.fitted_tanh(E)), "layers": layers,
           "source": "calibration/export_sst2_config.py (even SST-2 half, margins "
                     f"GELU {T.GELU_MARGIN}, LayerNorm {T.LN_MARGIN}, tanh {T.TANH_MARGIN})"}
    OUT.write_text(json.dumps(cfg, indent=1), encoding="utf-8", newline="\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
