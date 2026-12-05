"""Softmax bootstrap counts on Cerium: native vs Lawrence's design.

Lawrence's design runs through the simulator on real SST-2 attention scores
(one sentence, one layer), is checked against the plaintext version, and its
bootstraps are counted per layer for degree 119 and 59.

Cerium's native softmax (bert_cerium.py:404-449) is counted per call
(2 ciphertexts; 3 calls per layer):
- array_max_vec: 7 b35_2 unconditionally (:249-254), from source;
- exp: 1 b35 per ciphertext (:278), from source;
- row sum: 1 b35_2 (:435), from source;
- inverse_sqrt2 (:350-401): level-dependent, so run through the simulator.

Usage: .venv/Scripts/python calibration/level_table.py [--sentence 1] [--layer 5]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "calibration"))
import bert_ref as R  # noqa: E402
import lawrence_softmax as LS  # noqa: E402
from tricyclic import layout as L  # noqa: E402
from tricyclic import sim as S  # noqa: E402
from tricyclic.softmax_lawrence import LawrenceSoftmax  # noqa: E402

SCALE = 28
OUT = ROOT / "calibration" / "results"


class CaptureScores(R.BertRef):
    def softmax(self, scores, key_valid, layer):
        self.captured[layer] = scores.clone()
        return super().softmax(scores, key_valid, layer)


def cerium_inverse_sqrt2(sim, x, outDepth):
    """bert_cerium.py:350-401, verbatim apart from PlaintextInput."""
    def P(value, scale, level):
        return sim.plaintext(value, scale, level)
    y = P(0.2, 2 * SCALE, 10)
    for i in range(6):
        if i == 0:
            y2 = P(0.04, 2 * SCALE, y.level() - 2)
        else:
            y2 = (y * y).relinearize()
            y2 = y2.doubleRescale()
        x_ = x
        y_ = y
        while x_.level() > y_.level() + 2:
            x_ = x_.modswitch()
        xrescale = P(0.5, 2 * SCALE, x_.level())
        x_ = (x_ * xrescale).doubleRescale()
        xy = (x_ * y_)
        if i != 0:
            xy = xy.relinearize()
        xy = xy.doubleRescale()
        xy3 = (xy * y2)
        if i != 0:
            xy3 = xy3.relinearize()
        if i == 0:
            y_ = P(0.3, 4 * SCALE, y.level())
        else:
            y_ = y * P(1.5, 2 * SCALE, y.level())
        y_ = y_.modswitch().modswitch()
        y = y_ - xy3
        y = y + y.conjugate()
        y = y.doubleRescale()
        if y.level() == 2:
            y = S.bootstrap(y, "b35", 8 if i != 5 else outDepth)
    return y


def cerium_native_counts():
    sim = S.Sim()
    x = sim.encrypt(np.full(S.SLOTS, 4.0), level=14)   # row sum after its b35_2 (:435)
    y = cerium_inverse_sqrt2(sim, x, 9)
    isqrt_b35 = sim.stats.bootstraps["b35"]
    per_call = {"b35_2": 7 + 1, "b35": 2 + 2 * isqrt_b35}
    return {"inverse_sqrt2_b35_per_ct": isqrt_b35, "inverse_sqrt2_out_level": y.level(),
            "per_call": per_call,
            "per_layer": {k: 3 * v for k, v in per_call.items()},
            "ciphertexts_refreshed_per_layer": 3 * (2 * (7 + 1) + 2 + 2 * isqrt_b35)}


def lawrence_counts(scores, key_valid, layer, bounds, degree, mode="normalize_square"):
    lo, hi, heads, _ = R.load_lawrence_softmax(layer)
    stage1, roots = bounds if bounds else (None, None)
    n = int(key_valid.sum())
    sim = S.Sim()
    s = scores.numpy()
    grid = [[sim.encrypt(c, level=16) for c in row] for row in L.pack_scores(s[:, :132, :132])]
    if mode == "reciprocal":
        stage1 = (lo, hi)            # Lawrence's own one-stage bounds for this layer
    sm =LawrenceSoftmax(heads, n, stage1, roots, degree=degree, mode=mode)
    out = sm(grid)
    got = L.unpack_scores([[c.decrypt().real for c in row] for row in out], 132)

    est = R.lawrence_estimate(scores, heads, key_valid)
    u = R.CA.exp_approx((scores - est) / 4, iterations=6)
    ref = LS.normalize(u, key_valid, mode, stage1, roots).numpy()
    exact = torch.softmax(scores.masked_fill(~key_valid, -1e9), -1).numpy()
    rows = key_valid.numpy()
    sel = np.ix_(range(12), rows, rows)
    st = sim.stats
    return {
        "degree": degree,
        "bootstraps": dict(st.bootstraps),
        "events": sm.events,
        "output_level": out[0][0].level(),
        "max_abs_err_vs_plaintext_design": float(np.abs(got[sel] - ref[sel]).max()),
        "max_abs_err_vs_exact_softmax": float(np.abs(got[sel] - exact[sel]).max()),
        "bootstrap_input_max": st.bootstrap_input_max,
        "rotation_keys": len(st.rotation_keys()),
        "full_plaintexts": len(st.full_plaintexts),
        "ct_mults": st.ct_mults,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentence", type=int, default=1)
    ap.add_argument("--layer", type=int, default=5)
    args = ap.parse_args()
    from datasets import load_dataset
    from transformers.utils import logging
    logging.set_verbosity_error()
    text = load_dataset("nyu-mll/glue", "sst2", split="validation")[args.sentence]["sentence"]
    tok, model = R.load_model()
    ids, valid = R.encode(tok, text, "masked132")
    ref = CaptureScores(model)
    ref.captured = {}
    with torch.no_grad():
        ref.forward(ids, valid)
    scores = ref.captured[args.layer]
    b = json.loads((OUT / "lawrence_bounds_test_m2.json").read_text())["bounds_new_ns"][str(args.layer)]
    res = {"sentence": args.sentence, "layer": args.layer, "n_tokens": int(valid.sum()),
           "cerium_native": cerium_native_counts()}
    for deg in (119, 59):
        res[f"lawrence_deg{deg}"] = lawrence_counts(scores, valid, args.layer, b, deg)
    # one-stage (reciprocal) for comparison, layer 12's own mode and bounds
    res["lawrence_reciprocal_deg119_L12"] = lawrence_counts(
        ref.captured[12], valid, 12, None, 119, mode="reciprocal")
    print(json.dumps(res, indent=1))
    (OUT / "level_table.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
