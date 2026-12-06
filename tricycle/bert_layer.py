"""One BERT-Base encoder layer under CKKS, as a chain of programs.

The layer is Tricycle's (``transformer.cpp``) on real (not complex-packed)
blocks: 132 token positions in 4 row blocks of 33; the hidden state of a row
block is the tricyclic tensor ``(1, 33, 769)``; Q, K and V of a row block are
two ``(13, 33, 34)`` blocks (12 heads, dims 0..31 and 32..63 of each head);
attention scores are ``(13, 33, 35)``; FF1's 3072 outputs are 4 blocks of
``(1, 33, 769)``.

The plaintext weights of all products together do not fit in one H100
program, so the layer is 8 stages (``STAGES``), each its own program; a
stage's outputs are the next stages' ciphertext inputs at exact numeric
scales. Every stage is written once against ``tricycle.poly.Evaluator``, so
the NumPy run and the Cerium programs perform the same operations.

Scalings (Tricycle's): the layer input is ``0.1 x`` (QKV weights times 10),
the attention output and residual are ``0.1 h``, LayerNorm's gamma and beta
are times 0.1, FF1 maps each feature onto [-1, 1] over its GELU interval
(weights times 10 / half-width, ``tricycle.sst2.Gelu.feature_map``), and the
layer output is ``0.1 y``.

Non-linear layers: ours (``tricycle/sst2.py``, configured per layer by
``tricycle/sst2_config.json``): LayerNorm and GELU per-layer, degree 59, PAD
rows zeroed. The layer index and the number of real tokens come from the
weights file (``layer``, ``n_tokens``; defaults 1 and 132).

Usage: python -m tricycle.bert_layer WEIGHTS.npz [META.json]
"""

import json
import sys
from dataclasses import dataclass
from functools import cache

import numpy as np

from tricycle.encoding import decode
from tricycle.kernels import (
    NumpyBackend,
    ct_pt_plaintexts,
    emit_ct_ct,
    emit_ct_pt,
    emit_pt_ct,
    mask_plaintexts,
)
from tricycle.matmul import ct_ct_plan, ct_pt_plan, pt_ct_plan, put_encoded
from tricycle.nonlinear import chebyshev_fit, gelu, layer_norm, softmax
from tricycle import sst2
from tricycle.nonlinear_kernels import (
    SCORE_SLOTS,
    Softmax,
    score_mask,
    sum_keys,
)
from tricycle.poly import BOOT_BITS, Evaluator, Value

SLOTS = 1 << 15
ROWS, TOKENS, D, HEADS, DK, KEYS = 4, 33, 769, 13, 34, 35
HALVES, FF_BLOCKS, HIDDEN, HEAD_DIM, HALF = 2, 4, 768, 64, 32
LIMBS, TOP = 2, 19
# Headroom (bits below the bootstrap's first modulus) per bootstrap site; one
# more bit per doubling of the largest |value| going in.
HEADROOM = {"e": 9, "d": 9, "r": 9, "pv": 15, "ln": 5, "y1": 12, "ff2": 12, "y2": 9}


@cache
def plans():
    return {
        "qkv": ct_pt_plan((1, TOKENS, D), (HEADS, D, DK), SLOTS, baby_weight=1, giant_weight=2),
        "reshape": pt_ct_plan((1, KEYS, TOKENS), (HEADS, TOKENS, DK), SLOTS),
        "qk": ct_ct_plan((HEADS, TOKENS, DK), (HEADS, DK, KEYS), SLOTS, "right", 1.0 / 8,
                         baby_weight=1, giant_weight=2),
        "pv": ct_ct_plan((HEADS, TOKENS, KEYS), (HEADS, KEYS, DK), SLOTS, "left", 1.0,
                         baby_weight=2, giant_weight=1),
        "attn_out": ct_pt_plan((HEADS, TOKENS, DK), (HEADS, DK, D), SLOTS, concatenated=True,
                               baby_weight=2, giant_weight=1),
        "ff1": ct_pt_plan((1, TOKENS, D), (1, D, D), SLOTS, baby_weight=1, giant_weight=2),
        "ff2": ct_pt_plan((1, TOKENS, D), (1, D, D), SLOTS, baby_weight=4, giant_weight=1),
    }


# -- tricyclic blocks -----------------------------------------------------------


def hidden_block(m, i):
    """Rows ``33 i .. 33 i + 32`` of a (132, 768) matrix as a ``(1, 33, 769)`` block."""
    b = np.zeros((1, TOKENS, D))
    b[0, :, :HIDDEN] = m[TOKENS * i:TOKENS * (i + 1)]
    return b


def head_block(m, i, h):
    """Half ``h`` of every head of rows block ``i`` of a (132, 768) matrix: ``(13, 33, 34)``."""
    b = np.zeros((HEADS, TOKENS, DK))
    rows = m[TOKENS * i:TOKENS * (i + 1)]
    for hd in range(HEADS - 1):
        start = hd * HEAD_DIM + h * HALF
        b[hd, :, :HALF] = rows[:, start:start + HALF]
    return b


def _head_weight(w, h, factor):
    """``(13, 769, 34)``: ``[hd, d, k] = factor * w[d, 64 hd + 32 h + k]``."""
    b = np.zeros((HEADS, D, DK))
    for hd in range(HEADS - 1):
        start = hd * HEAD_DIM + h * HALF
        b[hd, :HIDDEN, :HALF] = factor * w[:, start:start + HALF]
    return b


def _head_bias(bias, h):
    return put_encoded(head_block(np.tile(bias, (ROWS * TOKENS, 1)), 0, h), SLOTS)


def _hidden_bias(bias):
    return put_encoded(hidden_block(np.tile(bias, (ROWS * TOKENS, 1)), 0), SLOTS)


class LayerWeights:
    """The plaintext operands of every product, in Tricycle's scaled blocks."""

    def __init__(self, path):
        z = np.load(path)
        self.raw = {k: z[k] for k in z.files}
        r = self.raw
        self.layer = int(r["layer"]) if "layer" in r else 1
        self.n_tokens = int(r["n_tokens"]) if "n_tokens" in r else ROWS * TOKENS
        self.gelu = sst2.Gelu(self.layer)
        self.wq = [_head_weight(r["wq"], h, 10.0) for h in range(HALVES)]
        self.wk = [_head_weight(r["wk"], h, 10.0) for h in range(HALVES)]
        self.wv = [_head_weight(r["wv"], h, 10.0) for h in range(HALVES)]
        self.bq = [_head_bias(r["bq"], h) for h in range(HALVES)]
        self.bk = [_head_bias(r["bk"], h) for h in range(HALVES)]
        self.bv = [_head_bias(r["bv"], h) for h in range(HALVES)]
        self.pad = np.zeros((1, KEYS, TOKENS))
        self.pad[0, np.arange(TOKENS), np.arange(TOKENS)] = 1.0
        self.wo = []
        for h in range(HALVES):
            b = np.zeros((HEADS, DK, D))
            for hd in range(HEADS - 1):
                start = hd * HEAD_DIM + h * HALF
                b[hd, :HALF, :HIDDEN] = 0.1 * r["wo"][start:start + HALF]
            self.wo.append(b)
        self.bo = _hidden_bias(0.1 * r["bo"])
        center, span = self.gelu.feature_map()
        self.w1, self.b1, self.w2 = [], [], []
        for c in range(FF_BLOCKS):
            cols = slice(c * HIDDEN, (c + 1) * HIDDEN)
            b = np.zeros((1, D, D))
            b[0, :HIDDEN, :HIDDEN] = 10.0 * r["w1"][:, cols] / span[cols]
            self.w1.append(b)
            self.b1.append(_hidden_bias((r["b1"][cols] - center[cols]) / span[cols]))
            b = np.zeros((1, D, D))
            b[0, :HIDDEN, :HIDDEN] = 0.1 * r["w2"][cols]
            self.w2.append(b)
        self.b2 = _hidden_bias(0.1 * r["b2"])

    def layer_norm(self, which):
        return sst2.LayerNorm(self.layer, "att" if which == 1 else "out",
                              0.1 * self.raw[f"ln{which}_gamma"], 0.1 * self.raw[f"ln{which}_beta"],
                              self.n_tokens, headroom=HEADROOM["ln"], name=f"ln{which}")

    def inputs(self):
        """The encoded layer input ``0.1 x``, one slot vector per row block."""
        return {f"x{i}": put_encoded(0.1 * hidden_block(self.raw["x"], i), SLOTS)
                for i in range(ROWS)}


# -- matrix products on Evaluator values ------------------------------------------


class _ProductBackend:
    """``tricycle.kernels`` emitter backend over ``Evaluator`` values.

    The sums of products are rescaled by ``primes`` primes. Each plaintext is
    encoded at the scale that lands the rescaled product on ``target`` (the
    ciphertext's own scale when None); a ciphertext-ciphertext mask also
    divides out ``partner``, the scale of the baby-step operand. Plaintexts are
    declared at the DSL bit count that keeps the output at ``_bits(target)``,
    or at ``out_bits`` (a bootstrap input).
    """

    def __init__(self, ev, values, primes, target=None, partner=None, out_bits=None):
        self.ev, self.values, self.primes = ev, values, primes
        self.target, self.partner, self.out_bits = target, partner, out_bits
        self.cache = {}

    def plain(self, name, like):
        cached = self.cache.get(name)
        if cached is not None:
            if cached.level != like.level or cached.like != like.scale:
                raise ValueError(f"plaintext {name} used at two scales")
            return cached.value
        ev = self.ev
        target = like.scale if self.target is None else self.target
        partner = 1.0 if self.partner is None else self.partner
        scale = target * ev.dropped(like.level, self.primes) / (like.scale * partner)
        out_bits = ev._bits(target) if self.out_bits is None else self.out_bits
        bits = out_bits + 28 * self.primes - ev._bits(like.scale)
        if self.partner is not None:
            bits -= ev._bits(self.partner)
        if bits < 0:
            raise ValueError(f"plaintext {name} needs {bits} DSL bits")
        values = self.values[name]
        ev.scalars[name] = (values, float(scale))
        ev.levels[name] = like.level
        value = Value(ev.b.vector_plain(name, values, like.level, bits), scale, like.level)
        self.cache[name] = _Cached(value, like.level, like.scale)
        ev.counts["plaintexts"] = ev.counts.get("plaintexts", 0) + 1
        return value

    def rotate(self, x, k):
        return self.ev.rotate(x, k)

    def hoisted(self, x, ks):
        handles = self.ev.b.hoisted(x.handle, ks)
        self.ev.counts["rotations"] = (self.ev.counts.get("rotations", 0)
                                       + sum(1 for k in ks if k % SLOTS))
        return [Value(h, x.scale, x.level) for h in handles]

    def add(self, a, b):
        return self.ev.add(a, b)

    def mul(self, a, b):
        if a.level != b.level:
            raise ValueError(f"product at levels {a.level} and {b.level}")
        return Value(self.ev.b.mul(a.handle, b.handle), a.scale * b.scale, a.level)

    def relinearize(self, x):
        return Value(self.ev.b.relinearize(x.handle), x.scale, x.level)

    def rescale(self, x):
        return self.ev.rescale(x, self.primes)

    double_rescale = rescale

    def rotate_accumulate(self, xs, ks):
        for x in xs[1:]:
            self.ev.add(xs[0], x)
        self.ev.counts["rotations"] = (self.ev.counts.get("rotations", 0)
                                       + sum(1 for k in ks if k % SLOTS))
        handle = self.ev.b.rotate_accumulate([x.handle for x in xs], ks)
        return Value(handle, xs[0].scale, xs[0].level)


@dataclass(frozen=True)
class _Cached:
    value: Value
    level: int
    like: float


def ct_pt(ev, tag, plan, grid, weight_blocks, primes, target=None, out_bits=None):
    """``out[i][k] = sum_j grid[i][j] @ W[j][k]`` with ciphertext rows."""
    name = lambda a, c, g, y: f"{ev.prefix}_{tag}_{a}_{c}_g{g}_y{y}"
    b = _ProductBackend(ev, ct_pt_plaintexts(plan, weight_blocks, name), primes, target,
                        out_bits=out_bits)
    return emit_ct_pt(b, plan, grid, name, len(weight_blocks[0]))


def pt_ct(ev, tag, plan, weight_blocks, grid, primes, target=None):
    """``out[i][k] = sum_j P[i][j] @ grid[j][k]`` with ciphertext columns."""
    name = lambda a, c, g, y: f"{ev.prefix}_{tag}_{a}_{c}_g{g}_y{y}"
    b = _ProductBackend(ev, ct_pt_plaintexts(plan, weight_blocks, name), primes, target)
    return emit_pt_ct(b, plan, grid, name, len(weight_blocks))


def ct_ct(ev, tag, plan, left, right, primes, target, out_bits=None):
    name = lambda g: f"{ev.prefix}_{tag}_mask_g{g}"
    baby = right if plan.baby_side == "right" else left
    scales = {x.scale for row in baby for x in row}
    if len(scales) != 1:
        raise ValueError(f"{tag}: baby-step operands at several scales")
    b = _ProductBackend(ev, mask_plaintexts(plan, name), primes, target, scales.pop(), out_bits)
    return emit_ct_ct(b, plan, left, right, name)


# -- stages -------------------------------------------------------------------------


def hi_scale(ev, level):
    return ev.dropped(level, ev.high)


def stage_q(ev, w, v):
    xs = [[v[f"x{i}"]] for i in range(ROWS)]
    q = ct_pt(ev, "wq", plans()["qkv"], xs, [w.wq], 1)
    return {f"q{i}{h}": ev.add_vector(q[i][h], w.bq[h], "bq")
            for i in range(ROWS) for h in range(HALVES)}


def _reshaped(ev, w, v, weights, biases, tag):
    xs = [[v[f"x{i}"]] for i in range(ROWS)]
    out = ct_pt(ev, f"w{tag}", plans()["qkv"], xs, [weights], 1)
    blocks = [ev.add_vector(out[i][h], biases[h], f"b{tag}")
              for i in range(ROWS) for h in range(HALVES)]
    padded = pt_ct(ev, "pad", plans()["reshape"], [[w.pad]], [blocks], 1)[0]
    return {(i, h): padded[i * HALVES + h] for i in range(ROWS) for h in range(HALVES)}


def stage_k(ev, w, v):
    kt = _reshaped(ev, w, v, w.wk, w.bk, "k")
    return {f"kt{h}{j}": kt[j, h] for j in range(ROWS) for h in range(HALVES)}


def stage_v(ev, w, v):
    vt = _reshaped(ev, w, v, w.wv, w.bv, "v")
    return {f"vt{j}{h}": vt[j, h] for j in range(ROWS) for h in range(HALVES)}


def _reciprocal_map(sm):
    """``Softmax._prescale`` over every score slot, padding keys included.

    The key sums are replicated over all 35 key slots, so the reciprocal is
    valid wherever ``softmax @ V``'s output reads it.
    """
    lower, upper = sm.config["inverse"]
    mult = 2.0 / (upper - lower)
    add = -(upper + lower) / (upper - lower)
    m = np.zeros(SLOTS)
    m[:SCORE_SLOTS] = mult
    a = np.full(SLOTS, 1.1 * mult + add)
    a[:SCORE_SLOTS] = add
    return m, a


def pv_scales(ev):
    """Scales of the bootstrapped ``softmax @ V`` and reciprocal: their product is ``x``'s."""
    s = np.sqrt(hi_scale(ev, TOP) * ev.dropped(TOP, 1))
    return s, s


def stage_softmax(ev, w, v):
    hi, lo = ev.high, ev.low
    left = [[v[f"q{i}{h}"] for h in range(HALVES)] for i in range(ROWS)]
    right = [[v[f"kt{h}{j}"] for j in range(ROWS)] for h in range(HALVES)]
    level = left[0][0].level - 4
    scores = ct_ct(ev, "qk", plans()["qk"], left, right, 4, hi_scale(ev, level))

    sm = Softmax(before=2)
    inv, sum_coeff, sos, sts, shift = sm._coefficients()
    heads = np.ones(HEADS)
    m, a = _reciprocal_map(sm)
    recip = sm._reciprocal_coeffs()
    _, s_r = pv_scales(ev)
    out = {}
    for i in range(ROWS):
        s = scores[i]
        total = sum_keys(ev, s, sm.rotations)
        target = ev.dropped(total.level - hi)
        total_sq = sum_keys(ev, [ev.square(x, hi) for x in s], sm.rotations)
        shift_v = ev.add(ev.mul_vector(total, score_mask(heads * sum_coeff), target, "scoef", hi),
                         ev.mul_vector(total_sq, score_mask(sos), target, "sscoef", hi))
        sts_term = ev.mul_vector(ev.square(total, hi), score_mask(sts), target, "stscoef", hi)
        shift_v = ev.add_vector(ev.add(shift_v, sts_term), score_mask(shift), "shift")
        exps = []
        for j, x in enumerate(s):
            u = ev.sub(ev.mul_vector(x, score_mask(heads * inv), target, "inv2k", hi), shift_v)
            e = ev.add_vector(u, score_mask(heads), "one")
            for _ in range(sm.before):
                e = ev.square(e)
            e = ev.bootstrap(e, TOP, HEADROOM["e"])
            for _ in range(sm.iterations - sm.before - 1):
                e = ev.square(e)
            e = ev.square(e, lo)
            exps.append(e)
            out[f"e{i}{j}"] = e
        total = sum_keys(ev, exps, sm.rotations)
        d = ev.add_vector(ev.mul_vector(total, m, ev.dropped(total.level - hi), "pmul", hi),
                          a, "padd")
        d = ev.bootstrap(d, TOP, HEADROOM["d"])
        r = ev.chebyshev(d, recip, -1.0, 1.0, high=True)
        out[f"r{i}"] = ev.bootstrap(r, TOP, HEADROOM["r"], s_r)
    return out


def stage_pv(ev, w, v):
    left = [[v[f"e{i}{j}"] for j in range(ROWS)] for i in range(ROWS)]
    right = [[v[f"vt{j}{h}"] for h in range(HALVES)] for j in range(ROWS)]
    inner = ev.dropped(TOP) / 2 ** HEADROOM["pv"]
    pv = ct_ct(ev, "pv", plans()["pv"], left, right, left[0][0].level - 2, inner, BOOT_BITS)
    s_pv, _ = pv_scales(ev)
    attn = [[ev.mul(ev.bootstrap(pv[i][h], TOP, HEADROOM["pv"], s_pv), v[f"r{i}"], 1)
             for h in range(HALVES)] for i in range(ROWS)]
    level = attn[0][0].level - 1
    target = hi_scale(ev, level)
    ao = ct_pt(ev, "wo", plans()["attn_out"], attn, [[wo] for wo in w.wo], 1, target)
    hs = []
    for i in range(ROWS):
        x = ev.down(ev.mul_const(v[f"x{i}"], 1.0, target, 1), level)
        hs.append(ev.add(ev.add_vector(ao[i][0], w.bo, "bo"), x))
    ys = w.layer_norm(1).emit_values(ev, hs)
    return {f"y1_{i}": ev.bootstrap(ys[f"ln1_y{i}"], TOP, HEADROOM["y1"], hi_scale(ev, TOP))
            for i in range(ROWS)}


def _ff1(cols):
    def stage(ev, w, v):
        ys = [[v[f"y1_{i}"]] for i in range(ROWS)]
        level = ys[0][0].level - 2
        u = ct_pt(ev, f"w1", plans()["ff1"], ys, [[w.w1[c] for c in cols]], 2,
                  ev.dropped(level))
        # one ciphertext at a time: the group masks differ per column block
        return {f"g{i}{c}": w.gelu.emit(ev, ev.add_vector(u[i][k], w.b1[c], "b1"), c)
                for i in range(ROWS) for k, c in enumerate(cols)}
    return stage


def stage_ff2(ev, w, v):
    gs = [[v[f"g{i}{c}"] for c in range(FF_BLOCKS)] for i in range(ROWS)]
    inner = ev.dropped(TOP) / 2 ** HEADROOM["ff2"]
    f = ct_pt(ev, "w2", plans()["ff2"], gs, [[w2] for w2 in w.w2], gs[0][0].level - 2, inner,
              BOOT_BITS)
    s_y = hi_scale(ev, TOP)
    hs = [ev.add(ev.add_vector(ev.bootstrap(f[i][0], TOP, HEADROOM["ff2"], s_y), w.b2, "b2"),
                 v[f"y1_{i}"]) for i in range(ROWS)]
    ys = w.layer_norm(2).emit_values(ev, hs)
    return {f"out{i}": ev.bootstrap(ys[f"ln2_y{i}"], TOP, HEADROOM["y2"], hi_scale(ev, TOP))
            for i in range(ROWS)}


@dataclass(frozen=True)
class Stage:
    """``levels`` declares inputs below the level they are produced at: the
    runtime copies only their lowest limbs, which is the mod switch."""

    name: str
    inputs: tuple
    emit: object
    levels: tuple = ()


def _names(fmt, *ranges):
    import itertools
    return tuple(fmt.format(*k) for k in itertools.product(*ranges))


X = _names("x{}", range(ROWS))
Y1 = _names("y1_{}", range(ROWS))
STAGES = [
    Stage("q", X, stage_q, ((TOP - 1, X),)),
    Stage("k", X, stage_k),
    Stage("v", X, stage_v, ((10, X),)),
    Stage("softmax", _names("q{}{}", range(ROWS), range(HALVES))
          + _names("kt{}{}", range(HALVES), range(ROWS)), stage_softmax),
    Stage("pv", _names("e{}{}", range(ROWS), range(ROWS))
          + _names("vt{}{}", range(ROWS), range(HALVES)) + _names("r{}", range(ROWS)) + X,
          stage_pv),
    Stage("ff1a", Y1, _ff1((0, 1))),
    Stage("ff1b", Y1, _ff1((2, 3))),
    Stage("ff2", _names("g{}{}", range(ROWS), range(FF_BLOCKS)) + Y1, stage_ff2),
]
OUTPUTS = _names("out{}", range(ROWS))


class BootstrapLog(Evaluator):
    """Records the largest |message| entering each bootstrap (NumPy backend only)."""

    def __init__(self, *args):
        super().__init__(*args)
        self.boot_inputs = []

    def bootstrap(self, x, level, headroom=5, target=None):
        if isinstance(x.handle, np.ndarray):
            self.boot_inputs.append((headroom, float(np.max(np.abs(x.handle)))))
        return super().bootstrap(x, level, headroom, target)


def input_meta(primes):
    """(level, scale) of the encrypted layer input."""
    ev = Evaluator(NumpyBackend({}), primes, LIMBS, 28 * LIMBS, "meta")
    return TOP, hi_scale(ev, TOP)


def input_levels(stage, meta):
    levels = {n: meta[n][0] for n in stage.inputs}
    for level, names in stage.levels:
        levels.update({n: level for n in names})
    return levels


def emit_stage(stage, ev, weights, meta):
    """Emit ``stage`` on ``ev``; ``meta[name] = (level, scale)`` of every input."""
    levels = input_levels(stage, meta)
    ins = {n: ev.input_value(n, levels[n], meta[n][1]) for n in stage.inputs}
    return stage.emit(ev, weights, ins)


def run_numpy(weights, primes, stages=STAGES):
    """Run the chain on slot vectors. Yields ``(stage, evaluator, outputs)``;
    ``values[name] = (vector, level, scale)`` accumulates every boundary value."""
    level, scale = input_meta(primes)
    values = {n: (v, level, scale) for n, v in weights.inputs().items()}
    for stage in stages:
        backend = NumpyBackend({n: values[n][0] for n in stage.inputs}, SLOTS)
        ev = BootstrapLog(backend, primes, LIMBS, 28 * LIMBS, stage.name)
        outs = emit_stage(stage, ev, weights, {n: values[n][1:] for n in stage.inputs})
        for n, val in outs.items():
            values[n] = (np.asarray(val.handle), val.level, val.scale)
        yield stage, ev, outs, values


# -- plaintext reference ----------------------------------------------------------------


def reference(raw):
    """The layer in float64, every intermediate (132-token rows)."""
    x = raw["x"]
    q, k, vv = (x @ raw[f"w{n}"] + raw[f"b{n}"] for n in "qkv")
    split = lambda m: m.reshape(len(m), 12, HEAD_DIM).transpose(1, 0, 2)
    scores = split(q) @ split(k).transpose(0, 2, 1) / 8.0
    probs = softmax(scores, axis=-1)
    attn = (probs @ split(vv)).transpose(1, 0, 2).reshape(len(x), HIDDEN)
    eps = float(raw["eps"])
    h1 = attn @ raw["wo"] + raw["bo"] + x
    y1 = layer_norm(h1, raw["ln1_gamma"], raw["ln1_beta"], eps=eps)
    u = y1 @ raw["w1"] + raw["b1"]
    h2 = gelu(u) @ raw["w2"] + raw["b2"] + y1
    y2 = layer_norm(h2, raw["ln2_gamma"], raw["ln2_beta"], eps=eps)
    return {"q": q, "k": k, "v": vv, "probs": probs, "y1": y1, "u": u, "y2": y2}


def expected_blocks(ref):
    """Decoded expectations for the boundary values worth checking."""
    out = {}
    for i in range(ROWS):
        for h in range(HALVES):
            out[f"q{i}{h}"] = ((HEADS, TOKENS, DK), head_block(ref["q"], i, h))
            for name, m in (("kt", ref["k"]), ("vt", ref["v"])):
                b = np.zeros((HEADS, KEYS, DK))
                b[:, :TOKENS] = head_block(m, i, h)
                key = f"kt{h}{i}" if name == "kt" else f"vt{i}{h}"
                out[key] = ((HEADS, KEYS, DK), b)
        out[f"y1_{i}"] = ((1, TOKENS, D), 0.1 * hidden_block(ref["y1"], i))
        out[f"out{i}"] = ((1, TOKENS, D), 0.1 * hidden_block(ref["y2"], i))
        for c in range(FF_BLOCKS):
            g = gelu(ref["u"][:, c * HIDDEN:(c + 1) * HIDDEN])
            out[f"g{i}{c}"] = ((1, TOKENS, D), hidden_block(g, i))
    return out


def probability_blocks(values, ref):
    """Max |e * r - softmax| over the real keys of every score block."""
    worst = 0.0
    for i in range(ROWS):
        r = decode(values[f"r{i}"][0], (HEADS, TOKENS, KEYS))
        for j in range(ROWS):
            p = decode(values[f"e{i}{j}"][0], (HEADS, TOKENS, KEYS)) * r
            want = ref["probs"][:, TOKENS * i:TOKENS * (i + 1), TOKENS * j:TOKENS * (j + 1)]
            worst = max(worst, float(np.max(np.abs(p[:HEADS - 1, :, :TOKENS] - want))))
    return worst


def key_padding_spread(values):
    """Max relative spread of each (head, query) reciprocal over its 35 key slots."""
    worst = 0.0
    for i in range(ROWS):
        r = decode(values[f"r{i}"][0], (HEADS, TOKENS, KEYS))
        spread = (r.max(axis=2) - r.min(axis=2)) / np.abs(r).max(axis=2)
        worst = max(worst, float(spread.max()))
    return worst


def compare(name, vector, expected):
    dims, want = expected[name]
    got = decode(vector, dims)
    err = float(np.max(np.abs(got - want)))
    return err, float(np.max(np.abs(want)))


def main(path, meta_path=None):
    from examples.primes import Primes

    weights = LayerWeights(path)
    ref = reference(weights.raw)
    print(f"reference vs PyTorch layer output: {np.max(np.abs(ref['y2'] - weights.raw['y'])):.3e}")
    expected = expected_blocks(ref)
    meta = {}
    total_boots = 0
    for stage, ev, outs, values in run_numpy(weights, Primes):
        levels = sorted({(o.level, round(np.log2(o.scale), 2)) for o in outs.values()})
        boots = ev.counts.get("bootstraps", 0)
        total_boots += boots
        print(f"[{stage.name}] {len(outs)} outputs at (level, log2 scale) {levels}; "
              f"{ev.counts.get('rotations', 0)} rotations, {ev.counts['ct_ct']} ct-ct, "
              f"{len(ev.scalars)} plaintexts, {boots} bootstraps", flush=True)
        if ev.boot_inputs:
            ratio = max(peak * 2.0 ** -h for h, peak in ev.boot_inputs)
            print(f"    bootstrap inputs: max |m| {max(p for _, p in ev.boot_inputs):.3f}, "
                  f"max |m| / 2^headroom {ratio:.2e}")
        for n, o in outs.items():
            meta[n] = [o.level, o.scale]
        checked = [n for n in outs if n in expected]
        if checked:
            errs = [compare(n, values[n][0], expected) for n in checked]
            print(f"    max error vs float64 layer {max(e for e, _ in errs):.3e} "
                  f"(largest |value| {max(m for _, m in errs):.3f})")
        if stage.name == "softmax":
            print(f"    e * r vs softmax: {probability_blocks(values, ref):.3e}; "
                  f"reciprocal spread over key slots {key_padding_spread(values):.2e}")
    out = np.concatenate([decode(values[n][0], (1, TOKENS, D))[0, :, :HIDDEN] for n in OUTPUTS])
    err = np.abs(10 * out - weights.raw["y"])
    print(f"layer output (x10) vs PyTorch: max {err.max():.3e}, mean {err.mean():.3e}; "
          f"{total_boots} bootstraps")
    if meta_path:
        level, scale = input_meta(Primes)
        meta.update({n: [level, scale] for n in X})
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
