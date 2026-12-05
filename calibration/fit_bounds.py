"""Widen Lawrence's softmax normalization bounds and test them on held-out sentences.

1. Bounds come from the even-numbered SST-2 validation sentences
   (results/dev_even_masked132.json): each stage's observed [min, max] with
   Lawrence's own ~1.5x margin, joined with his original bounds.
2. Old and new bounds are tested on the odd-numbered sentences with his full
   normalization and degree-119 polynomials (lawrence_softmax.py), PAD masked.

A row whose polynomial input falls outside its bounds counts as a failure:
encrypted Paterson-Stockmeyer evaluation builds T_16..T_64 explicitly, and
those overflow CKKS for inputs outside [-1, 1]. Plaintext accuracy is the
best case and is reported separately.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bert_ref as R  # noqa: E402
import lawrence_softmax as LS  # noqa: E402
from run_calibration import run  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
import os
MARGIN = float(os.environ.get("MARGIN", "1.5"))
VARIANTS = os.environ.get("VARIANTS", "old,new,new_ns").split(",")


def new_bounds(ranges):
    bounds = {}
    for L in range(1, 13):
        lo, hi, _, _ = R.load_lawrence_softmax(L)
        s = ranges[f"L{L}.lw_stage1"]
        stage1 = (min(lo, s["min"] / MARGIN), max(hi, s["max"] * MARGIN))
        roots = R.lawrence_roots(L)
        if roots:
            later = [ranges[k] for k in (f"L{L}.lw_stage2", f"L{L}.lw_stage3") if k in ranges]
            roots = (min(roots[0], min(x["min"] for x in later) / MARGIN),
                     max(roots[1], max(x["max"] for x in later) * MARGIN))
        bounds[L] = (stage1, roots)
    return bounds


RECIPROCAL_LAYERS = (1, 2, 10, 12)


def new_bounds_ns(ranges, base):
    """Variant: reciprocal layers switched to normalize_square, bounds from its stage quantities."""
    out = dict(base)
    for L in RECIPROCAL_LAYERS:
        a, b = ranges[f"L{L}.ns_stage1"], ranges[f"L{L}.ns_stage2"]
        out[L] = ((a["min"] / MARGIN, a["max"] * MARGIN),
                  (min(0.0053, b["min"] / MARGIN), max(1.3, b["max"] * MARGIN)))
    return out


def main():
    from datasets import load_dataset
    from transformers.utils import logging
    logging.set_verbosity_error()
    even = json.loads((OUT / "dev_even_masked132.json").read_text())["ranges_masked132"]
    nb = new_bounds(even)
    old = {L: ((R.load_lawrence_softmax(L)[0], R.load_lawrence_softmax(L)[1]), R.lawrence_roots(L)) for L in range(1, 13)}

    print("Layer | mode | stage-1 old -> new | roots old -> new | poly max rel err (new)")
    for L in range(1, 13):
        mode = R.load_lawrence_softmax(L)[3]
        kind = "inv" if mode in ("reciprocal", "reciprocal_two_roots") else "isqrt"
        errs = [LS.max_rel_error(kind, *nb[L][0])]
        if nb[L][1]:
            errs.append(LS.max_rel_error("isqrt", *nb[L][1]))
        print(L, mode, [round(x, 4) for x in old[L][0]], "->", [round(x, 4) for x in nb[L][0]],
              "|", old[L][1] and [round(x, 4) for x in old[L][1]], "->", nb[L][1] and [round(x, 4) for x in nb[L][1]],
              "|", " ".join(f"{e:.1e}" for e in errs))

    ds = load_dataset("nyu-mll/glue", "sst2", split="validation")
    data = ds.select([i for i in range(len(ds)) if i % 2 == 1])[:]
    labels = np.array(data["label"])
    tok, model = R.load_model()
    exact_p, exact_lg = run(tok, model, data, "masked132", R.Approx())
    res = {"bounds_new": {L: nb[L] for L in nb}, "n_test": len(labels), "exact_acc": float(np.mean(exact_p == labels))}
    print(f"\nTest half ({len(labels)} sentences), exact accuracy {res['exact_acc']:.4f}")
    nb_ns = new_bounds_ns(even, nb)
    modes_ns = {L: "normalize_square" for L in RECIPROCAL_LAYERS}
    print("Variant new_ns (layers 1, 2, 10, 12 two-stage):")
    for L in RECIPROCAL_LAYERS:
        print(L, [round(x, 4) for x in nb_ns[L][0]], [round(x, 4) for x in nb_ns[L][1]],
              f"{LS.max_rel_error('isqrt', *nb_ns[L][0]):.1e} {LS.max_rel_error('isqrt', *nb_ns[L][1]):.1e}")
    res["bounds_new_ns"] = {L: nb_ns[L] for L in nb_ns}
    for name, bounds, modes in (("old", None, None), ("new", nb, None), ("new_ns", nb_ns, modes_ns)):
        if name not in VARIANTS:
            continue
        probe = R.Probe()
        p, lg = run(tok, model, data, "masked132",
                    R.Approx(softmax="lawrence_poly", lawrence_bounds=bounds, lawrence_modes=modes), probe)
        finite = np.isfinite(lg).all(axis=1)
        err = np.abs(lg - exact_lg).max(axis=1)
        # per sentence: any row out of range in any layer/stage?
        n = len(labels)
        sent_fail = np.zeros(n, dtype=bool)
        per_layer = {}
        for (L, key), vals in probe.rows.items():
            if not key.startswith("poly_out_of_range"):
                continue
            v = torch.cat(vals).numpy()
            per_layer[f"L{L}.{key}"] = float(v.mean())
            sent_fail |= v > 0
        res[name] = {
            "accuracy": float(np.mean(p == labels)),
            "agree_with_exact": float(np.mean(p == exact_p)),
            "median_logit_err": float(np.median(err[finite])),
            "max_logit_err": float(err[finite].max()),
            "sentences_with_out_of_range_row": int(sent_fail.sum()),
            "out_of_range_row_fraction": per_layer,
        }
        print(f"{name} bounds: plaintext acc {res[name]['accuracy']:.4f}, agrees {res[name]['agree_with_exact']:.4f}, "
              f"median/max logit err {res[name]['median_logit_err']:.4f}/{res[name]['max_logit_err']:.3f}, "
              f"sentences with an out-of-range row: {res[name]['sentences_with_out_of_range_row']}/{n}")
    (OUT / f"lawrence_bounds_test_m{MARGIN:g}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
