"""Export one encoder layer of the SST-2 BERT-Base checkpoint with its real input.

Writes an ``.npz`` with the layer's weights (PyTorch ``Linear`` weights
transposed to ``x @ W``), the embedding output for Tricycle's 128-token
benchmark text padded to 132 positions with no attention mask (as Tricycle
runs it), and PyTorch's own output of the layer for that input.

Usage: python -m tricycle.export_bert_layer CHECKPOINT_DIR TEXT_FILE OUT.npz [LAYER]
(``LAYER`` counts from 1; the input is then the previous layer's output.)
"""

import sys

import numpy as np
import torch
from transformers import BertModel, BertTokenizer

TOKENS = 132


def main(checkpoint, text_file, out, layer=1):
    tokenizer = BertTokenizer.from_pretrained(checkpoint)
    model = BertModel.from_pretrained(checkpoint, add_pooling_layer=False).eval().double()
    text = open(text_file).read()
    batch = tokenizer(text, return_tensors="pt", padding="max_length", max_length=TOKENS,
                      truncation=False)
    if batch["input_ids"].shape[1] != TOKENS:
        raise ValueError(f"text is {batch['input_ids'].shape[1]} tokens, not at most {TOKENS}")
    mask = torch.ones_like(batch["attention_mask"])
    with torch.no_grad():
        hidden = model(input_ids=batch["input_ids"], token_type_ids=batch["token_type_ids"],
                       attention_mask=mask, output_hidden_states=True).hidden_states
    block = model.encoder.layer[layer - 1]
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
    arrays["x"] = hidden[layer - 1][0].numpy()
    arrays["y"] = hidden[layer][0].numpy()
    arrays["input_ids"] = batch["input_ids"][0].numpy()
    arrays["eps"] = np.array(model.config.layer_norm_eps)
    np.savez(out, **arrays)
    real = int((batch["input_ids"][0] != tokenizer.pad_token_id).sum())
    print(f"layer {layer}: {real} real tokens of {TOKENS}; x {arrays['x'].shape}, "
          f"|x| max {np.abs(arrays['x']).max():.2f}, |y| max {np.abs(arrays['y']).max():.2f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 1)
