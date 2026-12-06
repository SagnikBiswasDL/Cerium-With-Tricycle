"""Plaintext BERT-base reference for SST-2 calibration.

One forward pass over Hugging Face weights, written out layer by layer so
each non-linear step can be swapped for an approximation and its inputs
recorded. Two padding styles:

- "cerium":   pad to 128, PAD keys masked after exp (bert_cerium.py:421-422,
              model.py softmax_approx).
- "lawrence": pad to 132 with [PAD] tokens, attention mask all ones
              (tricycle-sst2-checkpoint pytorch/bert_tiny.py:119-124).

Approximations come from Cerium's own approximations.py (imported from the
local Cerium clone, not copied) and Lawrence's max estimate
(nonlinear_heaan.cpp:2028-2040 in the SST-2 checkpoint).
"""

import importlib.util
import math
from dataclasses import dataclass, field
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "cerium_approx", ROOT / "Cerium" / "benchmarks" / "bert_base" / "approximations.py")
CA = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CA)

MODEL_ID = "textattack/bert-base-uncased-SST-2"
REVISION = "95f0f6f859b35c8ff0863ae3cd4e2dbc702c0ae2"   # pinned in the checkpoint README
LAWRENCE_CFG = ROOT.parent / "tricycle-sst2-checkpoint" / "configs" / "bert_base_softmax_128"


def load_lawrence_softmax(layer):
    """(reciprocal lower, upper, [(intercept, slope)] * 12, mode) for 1-based layer."""
    lines = [l.split() for l in (LAWRENCE_CFG / f"layer{layer}.txt").read_text().splitlines()
             if l.strip() and not l.startswith("#")]
    lo, hi = map(float, lines[0])
    heads = [tuple(map(float, l)) for l in lines[1:13]]
    mode_file = LAWRENCE_CFG / f"layer{layer}.normalization"
    mode = mode_file.read_text().strip() if mode_file.exists() else "reciprocal"
    return lo, hi, heads, mode


def lawrence_roots(layer):
    f = LAWRENCE_CFG / f"layer{layer}.root_bounds"
    return tuple(map(float, f.read_text().split())) if f.exists() else None


def lawrence_norm_stages(z, key_valid, layer):
    """Inputs to each inverse polynomial of Lawrence's normalization, per row.

    z = score - estimated max. u = (1 + z/256)^64, i.e. exp(z/4) with the two
    staged squarings still to come (nonlinear_heaan.cpp:2517, 2569-2582).
    Returns {probe name: per-row values}; bounds come from layerN.txt line 1
    (stage 1) and layerN.root_bounds (later stages).
    - reciprocal (L1, 2, 10, 12):  S = sum u^4                      in [lo, hi]
    - normalize_square:            S1 = sum u^2                     in [lo, hi]
                                   S2 = sum u^4 / S1^2              in roots
    - reciprocal_two_roots (L3):   D = sum u                        in [lo, hi]
                                   C = sum u^2 / D^2                in roots
                                   S = sum (u^2 / (D^2 C))^2        in roots
    """
    _, _, _, mode = load_lawrence_softmax(layer)
    u = CA.exp_approx(z / 4, iterations=6) * key_valid
    s1 = (u ** 2).sum(-1)
    generic = {"ns_stage1": s1, "ns_stage2": (u ** 4).sum(-1) / s1 ** 2}   # if this layer used normalize_square
    if mode == "reciprocal":
        return {"lw_stage1": (u ** 4).sum(-1), **generic}
    if mode == "normalize_square":
        return {"lw_stage1": s1, "lw_stage2": generic["ns_stage2"]}
    d = u.sum(-1)
    c = (u ** 2).sum(-1) / d ** 2
    p = u ** 2 / (d ** 2 * c)[..., None]
    return {"lw_stage1": d, "lw_stage2": c, "lw_stage3": (p ** 2).sum(-1)}


@dataclass
class Approx:
    softmax: str = "exact"     # exact | cerium | lawrence_max (Lawrence's max + k=8 exp, exact divide)
                               # | lawrence_poly (his full normalization with degree-119 polynomials)
    layernorm: str = "exact"   # exact | cerium | poly (Chebyshev 1/sqrt, ln_cfg)
    gelu: str = "exact"        # exact | cerium | poly (Chebyshev, gelu_cfg)
    tanh: str = "exact"        # exact | cerium | poly (Chebyshev, tanh_cfg)
    lawrence_bounds: dict = None   # layer -> ((lo, hi) stage 1, (lo, hi) roots); None = his config files
    lawrence_modes: dict = None    # layer -> normalization mode override
    degree: int = 59               # degree of the GELU / 1/sqrt / tanh polynomials
    gelu_cfg: dict = None          # layer -> [(feature mask, lo, hi)] (lawrence_nonlinear)
    ln_cfg: dict = None            # (layer, 'att' | 'out') -> (lo, hi, newton), raw variance
    tanh_cfg: tuple = None         # (lo, hi)
    noise: float = 0.0             # std of Gaussian noise added to every non-linear output
    noise_seed: int = 0
    zero_pad: bool = False         # zero PAD rows of the embeddings and of every LayerNorm output


@dataclass
class Probe:
    """Per-sentence summaries of every non-linear input, keyed by (layer, name)."""
    rows: dict = field(default_factory=dict)

    def add(self, layer, name, values):
        self.rows.setdefault((layer, name), []).append(values)


def lawrence_estimate(x, heads, key_valid=None, k=8):
    """Per (head, query) max estimate over all keys: mean + sqrt(2 ln n) (a + b var).

    x: (heads, q, keys) softmax inputs. n counts every key slot of the
    tricyclic layout: 35 per 33-token block, so 140 for 132 tokens (the 8
    structural pad keys hold 0 and enter mean and variance).
    With `key_valid` (PAD masked, our design), masked keys are zeroed before
    the sums and n is the number of real keys.
    """
    h, q, n_real = x.shape
    n = 35 * (n_real // 33)
    if key_valid is not None and not bool(key_valid.all()):
        x = x * key_valid
        n = int(key_valid.sum())
    s1 = x.sum(-1, keepdim=True)
    s2 = (x * x).sum(-1, keepdim=True)
    mean = s1 / n
    var = s2 / n - mean ** 2
    a = torch.tensor([c[0] for c in heads], dtype=x.dtype).view(-1, 1, 1)
    b = torch.tensor([c[1] for c in heads], dtype=x.dtype).view(-1, 1, 1)
    return mean + math.sqrt(2 * math.log(n)) * (a + b * var)


class BertRef:
    def __init__(self, model, approx=None, probe=None, probe_pad=False):
        self.m = model
        self.approx = approx or Approx()
        self.probe = probe
        self.probe_pad = probe_pad       # also record PAD rows (names end in _pad)
        self.gen = torch.Generator().manual_seed(self.approx.noise_seed)

    def _rec(self, layer, name, value):
        if self.probe is not None:
            self.probe.add(layer, name, value)

    def _noise(self, y):
        if self.approx.noise:
            y = y + self.approx.noise * torch.randn(y.shape, generator=self.gen, dtype=y.dtype)
        return y

    def layernorm(self, x, ln, layer, name):
        var = x.var(-1, unbiased=False, keepdim=True)
        self._rec(layer, name, var.squeeze(-1)[self.rows])
        if self.probe_pad:
            self._rec(layer, name + "_pad", var.squeeze(-1)[~self.rows])
        if self.approx.layernorm == "cerium":           # model.py LayerNorm.forward
            mean = x.mean(-1, keepdim=True)
            v = x.var(-1, keepdim=True)                  # model.py uses torch.var (unbiased)
            y = (x - mean) * CA.inv_sqrt(v / 100 + 1e-8) / 10
            return self._noise(y * ln.weight + ln.bias)
        if self.approx.layernorm == "poly":
            import lawrence_nonlinear as LN
            lo, hi, newton = self.approx.ln_cfg[(layer, name.split("_")[1])]
            v = var + ln.eps
            isq, _ = LN.inv_sqrt(v[self.rows], lo, hi, newton, self.approx.degree)
            self._rec(layer, name.replace("var", "oor"), torch.tensor([float(((v[self.rows] < lo) | (v[self.rows] > hi)).sum())]))
            y = torch.zeros_like(x)                      # PAD rows: zeroed in the encrypted design
            y[self.rows] = (x[self.rows] - x[self.rows].mean(-1, keepdim=True)) * isq * ln.weight + ln.bias
            return self._noise(y)
        y = torch.nn.functional.layer_norm(x, (x.shape[-1],), ln.weight, ln.bias, ln.eps)
        if self.approx.zero_pad:
            y = y * self.rows[:, None]
        return self._noise(y)

    def softmax(self, scores, key_valid, layer):
        return self._noise(self._softmax(scores, key_valid, layer))

    def _softmax(self, scores, key_valid, layer):
        """scores: (heads, q, keys); key_valid: (keys,) bool, False for masked PAD keys."""
        r = self.rows                                    # record real query rows only
        valid = scores[:, :, key_valid][:, r]
        self._rec(layer, "score_max", valid.amax(-1))
        self._rec(layer, "score_spread", valid.amax(-1) - valid.amin(-1))
        allk = scores[:, r]
        self._rec(layer, "score_spread_all", allk.amax(-1) - allk.amin(-1))   # Cerium exp sees PAD keys too
        self._rec(layer, "max_at_pad", (~key_valid[allk.argmax(-1)]).double())
        lawrence_layout = scores.shape[-1] == 132
        mode = self.approx.softmax
        if mode == "cerium":
            mask = torch.where(key_valid, 0.0, -1000.0).to(scores.dtype)
            e = CA.exp_approx(scores - CA.max_values(scores / 40) * 40) * (mask != -1000)
            rs = e.sum(-1, keepdim=True)
            self._rec(layer, "row_sum", rs.squeeze(-1)[:, r])
            return e * CA.reciprocal_approx_no_exp(rs + 1e-8)
        if mode == "lawrence_poly":
            import lawrence_softmax as LS
            lo, hi, heads, lmode = load_lawrence_softmax(layer)
            stage1, roots = (lo, hi), lawrence_roots(layer)
            if self.approx.lawrence_bounds:
                stage1, roots = self.approx.lawrence_bounds[layer]
            if self.approx.lawrence_modes and layer in self.approx.lawrence_modes:
                lmode = self.approx.lawrence_modes[layer]
            est = lawrence_estimate(scores, heads, key_valid)
            u = CA.exp_approx((scores - est) / 4, iterations=6)
            oor = []
            out = LS.normalize(u[:, r], key_valid, lmode, stage1, roots, oor)
            for i, f in enumerate(oor, start=1):
                self._rec(layer, f"poly_out_of_range_{i}", torch.tensor([f]))
            full = torch.zeros_like(scores)
            full[:, r] = out
            return full
        if mode == "lawrence_max":
            lo, hi, heads, _ = load_lawrence_softmax(layer)
            est = lawrence_estimate(scores, heads, key_valid)
            true_max = scores.masked_fill(~key_valid, -1e9).amax(-1, keepdim=True)
            self._rec(layer, "est_minus_max", (est - true_max).squeeze(-1)[:, r])
            e = CA.exp_approx(scores - est, iterations=8) * key_valid
            rs = e.sum(-1, keepdim=True)
            self._rec(layer, "row_sum", rs.squeeze(-1)[:, r])
            return e / rs
        z = scores - scores.amax(-1, keepdim=True)
        e = torch.exp(z) * key_valid
        rs = e.sum(-1, keepdim=True)
        self._rec(layer, "exact_row_sum", rs.squeeze(-1)[:, r])   # max over all keys, as Cerium
        if self.probe is not None and lawrence_layout:   # what Lawrence's estimate would do
            lo, hi, heads, _ = load_lawrence_softmax(layer)
            est = lawrence_estimate(scores, heads, key_valid)
            true_max = scores.masked_fill(~key_valid, -1e9).amax(-1, keepdim=True)
            self._rec(layer, "est_minus_max", (est - true_max).squeeze(-1)[:, r])
            le = CA.exp_approx(scores - est, iterations=8) * key_valid
            self._rec(layer, "lawrence_row_sum", le.sum(-1)[:, r])
            for name, val in lawrence_norm_stages(scores - est, key_valid, layer).items():
                self._rec(layer, name, val[:, r])
        return e / rs

    def gelu(self, x, layer):
        self._rec(layer, "gelu_min", x[self.rows].amin(0))
        self._rec(layer, "gelu_max", x[self.rows].amax(0))
        if self.probe_pad and not bool(self.rows.all()):
            self._rec(layer, "gelu_min_pad", x[~self.rows].amin(0))
            self._rec(layer, "gelu_max_pad", x[~self.rows].amax(0))
        if self.approx.gelu == "cerium":
            return self._noise(CA.approx_gelu(x))
        if self.approx.gelu == "poly":
            import lawrence_nonlinear as LN
            y, _ = LN.gelu(x, self.approx.gelu_cfg[layer], self.approx.degree)
            _, oor = LN.gelu(x[self.rows], self.approx.gelu_cfg[layer], self.approx.degree)
            self._rec(layer, "gelu_oor", torch.tensor([float(oor)]))
            return self._noise(y)
        return self._noise(torch.nn.functional.gelu(x))

    def forward(self, input_ids, key_valid):
        """input_ids: (seq,) one sentence; key_valid: (seq,) bool. Returns logits (2,)."""
        bert = self.m.bert
        self.rows = key_valid                                         # real tokens (all, if unmasked)
        x = bert.embeddings(input_ids=input_ids[None])[0]          # (seq, 768), exact (client side)
        if self.approx.zero_pad:                                    # encrypted design: PAD rows are 0
            x = x * key_valid[:, None]
        for i, lyr in enumerate(bert.encoder.layer, start=1):
            att = lyr.attention
            q = att.self.query(x).view(-1, 12, 64).transpose(0, 1)
            k = att.self.key(x).view(-1, 12, 64).transpose(0, 1)
            v = att.self.value(x).view(-1, 12, 64).transpose(0, 1)
            s = q @ k.transpose(-1, -2) / 8.0
            p = self.softmax(s, key_valid, i)
            ctx = (p @ v).transpose(0, 1).reshape(-1, 768)
            x = self.layernorm(att.output.dense(ctx) + x, att.output.LayerNorm, i, "ln_att_var")
            h = self.gelu(lyr.intermediate.dense(x), i)
            x = self.layernorm(lyr.output.dense(h) + x, lyr.output.LayerNorm, i, "ln_out_var")
        pre = bert.pooler.dense(x[0])
        self._rec(13, "tanh_in", pre)
        if self.probe_pad:                       # the encrypted pooler runs on all 33 rows of block 0
            self._rec(13, "tanh_in_block0", bert.pooler.dense(x[:33]))
        if self.approx.tanh == "cerium":
            pooled = CA.approx_tanh(pre)
        elif self.approx.tanh == "poly":
            import lawrence_nonlinear as LN
            pooled, oor = LN.poly("tanh", *self.approx.tanh_cfg, self.approx.degree, pre)
            pooled = pooled.to(pre.dtype)
            self._rec(13, "tanh_oor", torch.tensor([float(oor)]))
        else:
            pooled = torch.tanh(pre)
        return self.m.classifier(self._noise(pooled))


def load_model():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, revision=REVISION)
    model = model.double().eval()
    return tok, model


def encode(tok, text, style):
    """Token ids and key-valid mask for one sentence under a padding style."""
    if style == "cerium":
        enc = tok(text, padding="max_length", max_length=128, truncation=True, return_tensors="pt")
        return enc["input_ids"][0], enc["attention_mask"][0].bool()
    if style == "masked132":                        # our design: 4 blocks, PAD masked
        enc = tok(text, padding="max_length", max_length=132, truncation=True, return_tensors="pt")
        return enc["input_ids"][0], enc["attention_mask"][0].bool()
    if style == "lawrence":
        enc = tok(text, padding="max_length", max_length=132, truncation=True, return_tensors="pt")
        return enc["input_ids"][0], torch.ones(132, dtype=torch.bool)
    raise ValueError(style)
