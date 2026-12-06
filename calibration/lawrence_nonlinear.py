"""Chebyshev GELU, LayerNorm 1/sqrt and tanh, as the encrypted layers will evaluate them.

Polynomials use Lawrence's construction (``lawrence_softmax.cheb_coeffs``:
interpolation at degree+1 Chebyshev nodes, chebyshev_heaan.cpp:646). Inputs
outside an interval are evaluated anyway, as encrypted evaluation would, and
counted.

Configurations (all in raw units: the affine map onto [-1, 1] is folded into
the preceding weights in the encrypted version, so only the interval matters):
- GELU: per layer, a list of feature groups (bool mask over the 3072 FF1
  outputs, lo, hi). Lawrence: one interval per layer, plus [-30, 30] for the
  common features in layers 10 and 11 (transformer.cpp:321-339).
- LayerNorm: per (layer, kind) the interval [lo, hi] of the raw row variance,
  and how many Newton steps y <- y (3 - v y^2) / 2 follow the polynomial. Lawrence's
  bounds apply to s^2 var with s his input scale (transformer.cpp:363-366,
  configs/bert_base_layernorm_scaling.txt), so raw bounds are bounds / s^2.
- tanh: one interval (Lawrence: [-30, 30], output_layer.cpp:26-27).
"""

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from numpy.polynomial import chebyshev as C

from lawrence_softmax import cheb_coeffs

CK = Path(__file__).resolve().parents[2] / "tricycle-sst2-checkpoint" / "configs"
D_FF = 3072


def _gelu(x):
    return 0.5 * x * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


_FUNCS = {"gelu": _gelu, "tanh": np.tanh, "isqrt": lambda t: t ** -0.5}


@lru_cache(maxsize=None)
def coeffs(kind, lo, hi, degree):
    return cheb_coeffs(_FUNCS[kind], lo, hi, degree)


def poly(kind, lo, hi, degree, x):
    """Chebyshev approximation of `kind` on [lo, hi], evaluated at x (tensor), and
    the number of entries of x outside [lo, hi]."""
    c = coeffs(kind, float(lo), float(hi), degree)
    xd = x.double()
    t = (2 * xd - (lo + hi)) / (hi - lo)
    with np.errstate(all="ignore"):
        y = torch.from_numpy(C.chebval(t.numpy(), c))
    return y, int(((xd < lo) | (xd > hi)).sum())


def max_error(kind, lo, hi, degree, relative=False, n=20001):
    x = np.geomspace(lo, hi, n) if kind == "isqrt" else np.linspace(lo, hi, n)
    y, _ = poly(kind, lo, hi, degree, torch.from_numpy(x))
    e = np.abs(y.numpy() - _FUNCS[kind](x))
    return float((e / np.abs(_FUNCS[kind](x))).max() if relative else e.max())


# --- Lawrence's configurations -----------------------------------------------------

def _rows(name):
    return [list(map(float, l.split())) for l in (CK / name).read_text().splitlines()
            if l.strip() and not l.startswith("#")]


def wide_features(layer):
    """Lawrence's wide GELU feature mask for layers 10 and 11, else None."""
    f = CK / "bert_base_gelu_feature_groups" / f"layer{layer}.txt"
    if not f.exists():
        return None
    return np.array(f.read_text().split(), dtype=int).astype(bool)


def lawrence_gelu_cfg():
    cfg = {}
    for L, (lo, hi) in enumerate(_rows("bert_base_gelu_ranges.txt"), start=1):
        w = wide_features(L)
        if w is None:
            cfg[L] = [(np.ones(D_FF, bool), lo, hi)]
        else:
            cfg[L] = [(~w, -30.0, 30.0), (w, lo, hi)]
    return cfg


def lawrence_ln_cfg():
    """(layer, 'att' | 'out') -> (lo, hi, newton) in raw variance."""
    cfg = {}
    for L, r in enumerate(_rows("bert_base_layernorm_scaling.txt"), start=1):
        for kind, (s, lo, hi) in (("att", r[0:3]), ("out", r[3:6])):
            cfg[(L, kind)] = (lo / s ** 2, hi / s ** 2, False)
    return cfg


LAWRENCE_TANH = (-30.0, 30.0)


# --- evaluation --------------------------------------------------------------------

def gelu(x, groups, degree):
    """x: (rows, 3072). Returns (y, entries outside their group's interval)."""
    y = torch.empty_like(x, dtype=torch.float64)
    out = 0
    for mask, lo, hi in groups:
        m = torch.from_numpy(mask)
        y[:, m], n = poly("gelu", lo, hi, degree, x[:, m])
        out += n
    return y.to(x.dtype), out


def inv_sqrt(v, lo, hi, newton, degree):
    """1/sqrt(v) for row variances v, then `newton` Newton steps; returns (y, rows outside [lo, hi])."""
    y, out = poly("isqrt", lo, hi, degree, v)
    for _ in range(int(newton)):
        y = y * (1.5 - 0.5 * v.double() * y * y)
    return y.to(v.dtype), out
