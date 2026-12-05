"""Save SST-2 attention scores and softmax references for the Cerium softmax test.

Runs BERT (plaintext, PAD masked, 132 positions) on validation sentences,
captures one layer's attention scores, and saves per case:
- scores (12, 132, 132), key_valid (132,), n_tokens
- Lawrence's parameters for that layer: per-head (a, b), bounds (2x margin from
  the even half, results/lawrence_bounds_test_m2.json), mode, degree
- ref_design: the plaintext version of the same design (estimated max, k=8 exp,
  degree-d polynomials); ref_exact: exact softmax.

Needs torch + transformers (local venv). The AWS side only needs numpy.
Usage: .venv/Scripts/python cerium_softmax/make_inputs.py --sentences 1 3 5 --layers 5 10 --degree 59
       --concat 120: instead, join consecutive validation sentences (from each
       --sentences index) into one input of about 120 tokens, so all 4 query
       and key blocks hold real tokens (SST-2 sentences have at most 55).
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
from level_table import CaptureScores  # noqa: E402

OUT = Path(__file__).resolve().parent / "inputs"
BOUNDS = ROOT / "calibration" / "results" / "lawrence_bounds_test_m2.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentences", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--layers", type=int, nargs="+", default=[5, 10])
    ap.add_argument("--degree", type=int, default=59)
    ap.add_argument("--concat", type=int, default=0, help="target token count for joined sentences")
    args = ap.parse_args()
    from datasets import load_dataset
    from transformers.utils import logging
    logging.set_verbosity_error()
    ds = load_dataset("nyu-mll/glue", "sst2", split="validation")
    tok, model = R.load_model()
    bounds = json.loads(BOUNDS.read_text())["bounds_new_ns"]
    OUT.mkdir(exist_ok=True)
    LS.DEGREE = args.degree
    for sent in args.sentences:
        text, prefix = ds[sent]["sentence"], f"s{sent}"
        if args.concat:
            j = sent
            while len(tok(text)["input_ids"]) < args.concat and j + 1 < len(ds):
                j += 1
                nxt = text + " " + ds[j]["sentence"]
                if len(tok(nxt)["input_ids"]) > min(args.concat + 10, 132):
                    break
                text = nxt
            prefix = f"cat{sent}-{j}"
        ids, valid = R.encode(tok, text, "masked132")
        ref = CaptureScores(model)
        ref.captured = {}
        with torch.no_grad():
            ref.forward(ids, valid)
        for layer in args.layers:
            if layer == 3:
                print("layer 3 (reciprocal_two_roots) is not ported yet; skipped")
                continue
            scores = ref.captured[layer]
            b = bounds[str(layer)]
            stage1, roots = tuple(b[0]), (tuple(b[1]) if b[1] else None)
            _, _, heads, _ = R.load_lawrence_softmax(layer)
            est = R.lawrence_estimate(scores, heads, valid)
            u = R.CA.exp_approx((scores - est) / 4, iterations=6)
            design = LS.normalize(u, valid, "normalize_square", stage1, roots).numpy()
            exact = torch.softmax(scores.masked_fill(~valid, -1e9), -1).numpy()
            name = f"{prefix}_L{layer}_d{args.degree}"
            np.savez(OUT / f"{name}.npz", scores=scores.numpy()[:, :132, :132], key_valid=valid.numpy(),
                     n_tokens=int(valid.sum()), heads=np.array(heads), stage1=np.array(stage1),
                     roots=np.array(roots), degree=args.degree, mode="normalize_square",
                     ref_design=design, ref_exact=exact, sentence=sent, layer=layer)
            print(f"{name}: {int(valid.sum())} tokens, stage1 {stage1}, roots {roots}")


if __name__ == "__main__":
    main()
