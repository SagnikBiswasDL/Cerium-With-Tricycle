"""Export SST-2 inputs for the encrypted pipeline: every layer's weights with its
real input and PyTorch output, and the pooler/classifier head.

Model: textattack/bert-base-uncased-SST-2 @ 95f0f6f (the checkpoint's pinned
export, as calibration/bert_ref.py). Two kinds of input:
- ``--sentence I``: validation sentence I, padded to 132 positions with PAD
  masked in attention (as the encrypted design runs: PAD rows zeroed).
- ``--concat I``: validation sentences I, I+1, ... joined and cut to exactly 132
  tokens, no PAD (for pipelines without a PAD mask).

Writes ``OUT_DIR/layer{L}.npz`` (keys as tricycle.export_bert_layer plus
``layer``, ``n_tokens``) for L = 1..12 and ``OUT_DIR/head.npz`` (pooler and
classifier weights, CLS input, logits, label). PAD rows of ``x`` and ``y``
are zero; compare real rows only.

Usage: python -m tricycle.export_sst2 (--sentence I | --concat I) OUT_DIR
"""

import argparse
from pathlib import Path

import numpy as np
import torch

MODEL_ID = "textattack/bert-base-uncased-SST-2"
REVISION = "95f0f6f859b35c8ff0863ae3cd4e2dbc702c0ae2"
TOKENS = 132


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sentence", type=int)
    g.add_argument("--concat", type=int)
    ap.add_argument("out")
    args = ap.parse_args()
    from datasets import load_dataset
    from transformers import BertForSequenceClassification, BertTokenizer

    tok = BertTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model = BertForSequenceClassification.from_pretrained(MODEL_ID, revision=REVISION).eval().double()
    ds = load_dataset("nyu-mll/glue", "sst2", split="validation")
    if args.sentence is not None:
        text, label = ds[args.sentence]["sentence"], ds[args.sentence]["label"]
        batch = tok(text, return_tensors="pt", padding="max_length", max_length=TOKENS)
        if batch["input_ids"].shape[1] != TOKENS:
            raise ValueError("sentence longer than 132 tokens")
    else:
        text, i = "", args.concat
        while len(tok(text)["input_ids"]) < TOKENS:
            text += " " + ds[i]["sentence"]
            i += 1
        batch = tok(text, return_tensors="pt", truncation=True, max_length=TOKENS)
        label = -1
    mask = batch["attention_mask"]
    n = int(mask.sum())
    with torch.no_grad():
        out = model(**batch, output_hidden_states=True)
    hidden = [h[0].numpy().copy() for h in out.hidden_states]
    for h in hidden:
        h[n:] = 0.0
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    bert = model.bert
    for L in range(1, 13):
        block = bert.encoder.layer[L - 1]
        attn, inter, outp = block.attention, block.intermediate, block.output
        weights = {
            "wq": attn.self.query.weight.T, "bq": attn.self.query.bias,
            "wk": attn.self.key.weight.T, "bk": attn.self.key.bias,
            "wv": attn.self.value.weight.T, "bv": attn.self.value.bias,
            "wo": attn.output.dense.weight.T, "bo": attn.output.dense.bias,
            "ln1_gamma": attn.output.LayerNorm.weight, "ln1_beta": attn.output.LayerNorm.bias,
            "w1": inter.dense.weight.T, "b1": inter.dense.bias,
            "w2": outp.dense.weight.T, "b2": outp.dense.bias,
            "ln2_gamma": outp.LayerNorm.weight, "ln2_beta": outp.LayerNorm.bias,
        }
        arrays = {k: v.detach().numpy().astype(np.float64) for k, v in weights.items()}
        arrays.update(x=hidden[L - 1], y=hidden[L], input_ids=batch["input_ids"][0].numpy(),
                      eps=np.array(model.config.layer_norm_eps), layer=np.array(L), n_tokens=np.array(n))
        np.savez(out_dir / f"layer{L}.npz", **arrays)
    pool, cls = bert.pooler.dense, model.classifier
    np.savez(out_dir / "head.npz", wp=pool.weight.T.detach().numpy(), bp=pool.bias.detach().numpy(),
             wc=cls.weight.T.detach().numpy(), bc=cls.bias.detach().numpy(), cls=hidden[12][0],
             logits=out.logits[0].numpy(), label=np.array(label), n_tokens=np.array(n))
    print(f"{n} real tokens of {TOKENS}; label {label}; logits {out.logits[0].numpy()}; wrote {out_dir}")


if __name__ == "__main__":
    main()
