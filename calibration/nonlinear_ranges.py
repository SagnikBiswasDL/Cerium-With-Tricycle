"""Input ranges of GELU, LayerNorm and tanh on SST-2, as the encrypted design sees them.

Exact model, PAD masked, PAD rows zeroed at the embeddings and every
LayerNorm output (the encrypted design does this for free by folding a row
mask into gamma and beta; logits are unchanged to 1e-15). Records real rows
and PAD rows separately:
- GELU: per layer, per-feature min and max of the FF1 output (3072 features).
- LayerNorm: per layer and kind, row variances (biased, raw: no input scaling).
- tanh: pooler output of the CLS row, and of all 33 rows of block 0 (the
  encrypted pooler runs on the whole block).

Usage: .venv/Scripts/python calibration/nonlinear_ranges.py even|odd
Writes results/nonlinear_ranges_{even,odd}.npz.
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bert_ref as R  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"


def half(name):
    from datasets import load_dataset
    ds = load_dataset("nyu-mll/glue", "sst2", split="validation")
    r = 0 if name == "even" else 1
    return ds.select([i for i in range(len(ds)) if i % 2 == r])[:]


def collect(tok, model, data):
    probe = R.Probe()
    ref = R.BertRef(model, R.Approx(zero_pad=True), probe, probe_pad=True)
    t = time.time()
    with torch.no_grad():
        for i, text in enumerate(data["sentence"]):
            ids, valid = R.encode(tok, text, "masked132")
            ref.forward(ids, valid)
            if i % 100 == 0:
                print(f"{i} sentences, {time.time() - t:.0f}s", flush=True)
    out = {}
    for (L, name), vals in probe.rows.items():
        if name.startswith("gelu_min"):
            out[f"L{L}.{name}"] = torch.stack(vals).amin(0).numpy()
        elif name.startswith("gelu_max"):
            out[f"L{L}.{name}"] = torch.stack(vals).amax(0).numpy()
        elif name.startswith("ln_") or name.startswith("tanh_in"):
            out[f"L{L}.{name}"] = torch.cat([v.reshape(-1) for v in vals]).numpy()
    return out


def main():
    from transformers.utils import logging
    logging.set_verbosity_error()
    which = sys.argv[1]
    tok, model = R.load_model()
    out = collect(tok, model, half(which))
    np.savez_compressed(OUT / f"nonlinear_ranges_{which}.npz", **out)
    print("wrote", OUT / f"nonlinear_ranges_{which}.npz")


if __name__ == "__main__":
    main()
