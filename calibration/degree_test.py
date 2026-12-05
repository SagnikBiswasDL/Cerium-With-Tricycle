"""Does a lower polynomial degree keep SST-2 labels? End to end, plaintext.

Lawrence's softmax with PAD masked, two-step normalization in every layer
except layer 3 (his three-stage mode), bounds from the even half with a 2x
margin (results/lawrence_bounds_test_m2.json). Tested on the 436
odd-numbered validation sentences at degree 119, 59 and 27. All other
layers exact, so differences come from the softmax polynomials alone.

Usage: .venv/Scripts/python calibration/degree_test.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bert_ref as R  # noqa: E402
import lawrence_softmax as LS  # noqa: E402
from run_calibration import run  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
TWO_STEP = {L: "normalize_square" for L in (1, 2, 10, 12)}


def main():
    from datasets import load_dataset
    from transformers.utils import logging
    logging.set_verbosity_error()
    raw = json.loads((OUT / "lawrence_bounds_test_m2.json").read_text())["bounds_new_ns"]
    bounds = {int(L): (tuple(v[0]), tuple(v[1]) if v[1] else None) for L, v in raw.items()}
    ds = load_dataset("nyu-mll/glue", "sst2", split="validation")
    data = ds.select([i for i in range(len(ds)) if i % 2 == 1])[:]
    labels = np.array(data["label"])
    tok, model = R.load_model()
    exact_p, exact_lg = run(tok, model, data, "masked132", R.Approx())
    res = {"n": len(labels), "exact_accuracy": float(np.mean(exact_p == labels))}
    print(f"exact: accuracy {res['exact_accuracy']:.4f}", flush=True)
    outs = {}
    for degree in (119, 59, 27):
        LS.DEGREE = degree
        t = time.time()
        p, lg = run(tok, model, data, "masked132",
                    R.Approx(softmax="lawrence_poly", lawrence_bounds=bounds, lawrence_modes=TWO_STEP))
        outs[degree] = lg
        finite = np.isfinite(lg).all(axis=1)
        err = np.abs(lg - exact_lg).max(axis=1)
        row = {
            "accuracy": float(np.mean(p == labels)),
            "agree_with_exact": float(np.mean(p == exact_p)),
            "flipped_sentences": [int(i) for i in np.nonzero(p != exact_p)[0]],
            "nonfinite": int((~finite).sum()),
            "median_logit_err": float(np.median(err[finite])),
            "p99_logit_err": float(np.quantile(err[finite], 0.99)),
            "max_logit_err": float(err[finite].max()),
        }
        if degree != 119:
            d = np.abs(lg - outs[119]).max(axis=1)
            row["max_logit_diff_vs_deg119"] = float(d.max())
        res[f"degree_{degree}"] = row
        print(f"degree {degree}: accuracy {row['accuracy']:.4f}, agrees {row['agree_with_exact']:.4f}, "
              f"logit err median/p99/max {row['median_logit_err']:.4f}/{row['p99_logit_err']:.4f}/"
              f"{row['max_logit_err']:.3f} ({time.time() - t:.0f}s)", flush=True)
    LS.DEGREE = 119
    (OUT / "degree_test.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
