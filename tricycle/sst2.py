"""Our SST-2 non-linear layers on ``tricycle.poly.Evaluator`` (they replace the
layer-1-only kernels the layer pipeline started with).

Configuration: ``tricycle/sst2_config.json``, written by
``calibration/export_sst2_config.py`` from the plaintext calibration (fitted on
the even SST-2 validation half; 99.8% of held-out labels with every non-linear
function approximated at degree 59). Values there are in model units; the
pipeline runs on Tricycle's 0.1-prescaled hidden state, so LayerNorm
variances are multiplied by ``PRESCALE ** 2`` here.

PAD tokens (positions >= ``n_tokens``) are handled as in the calibration:
LayerNorm zeroes PAD rows (row masks folded into gamma and beta, no level)
and gives them a safe variance (t = 0, the middle of the interval), so only
real rows need to stay inside an interval.
"""

import json
from functools import cache
from pathlib import Path

import numpy as np

from tricycle.nonlinear_kernels import (
    BLOCK_SLOTS,
    D_TRICYCLIC,
    SLOTS,
    TOKENS_PER_BLOCK,
    sum_part1,
    sum_part2,
    sum_rotations,
)

CONFIG = Path(__file__).resolve().with_name("sst2_config.json")
PRESCALE = 0.1
FEATURES = 768
FF = 3072


@cache
def config():
    return json.loads(CONFIG.read_text())


def layer_config(layer):
    return config()["layers"][str(layer)]


def cheb_coeffs(f, lo, hi, degree):
    """Lawrence's construction (interpolation at degree + 1 Chebyshev nodes),
    NumPy's convention (c0 not halved at evaluation)."""
    n = degree + 1
    k = np.arange(n)
    x = np.cos(np.pi / n * (k + 0.5)) * 0.5 * (hi - lo) + 0.5 * (hi + lo)
    fx = f(x)
    c = np.array([2.0 / n * np.sum(fx * np.cos(np.pi / n * i * (k + 0.5))) for i in range(n)])
    c[0] *= 0.5
    return c


def real_rows(n_tokens, block):
    """1 for real tokens of row block ``block`` (33 rows), 0 for PAD."""
    return (np.arange(TOKENS_PER_BLOCK) + block * TOKENS_PER_BLOCK < n_tokens).astype(float)


def token_vector(values):
    v = np.zeros(SLOTS)
    v[:TOKENS_PER_BLOCK] = values
    return v


def hidden_vector(per_feature, rows=None):
    """``per_feature[f] * rows[t]`` on a (1, 33, 769) block; 0 on feature 768."""
    k = np.arange(BLOCK_SLOTS)
    f, t = k % D_TRICYCLIC, k % TOKENS_PER_BLOCK
    padded = np.zeros(D_TRICYCLIC)
    padded[:FEATURES] = per_feature
    vals = padded[f] * (1.0 if rows is None else np.asarray(rows)[t])
    v = np.zeros(SLOTS)
    v[:BLOCK_SLOTS] = vals
    return v


# -- LayerNorm ------------------------------------------------------------------------


class LayerNorm:
    """LayerNorm of 4 hidden blocks at the high scale, Lawrence's coalesced form:
    the 4 blocks' 33 variances share one ciphertext, one bootstrap and one
    1/sqrt series. Per-layer interval (``kind`` 'att' or 'out'), degree 59, PAD
    rows zeroed; with ``newton`` (layers 10 and 11 output) the series is
    bootstrapped again and refined by one Newton step before de-coalescing."""

    def __init__(self, layer, kind, gamma, beta, n_tokens, headroom=5, newton_headroom=9,
                 boot_level=19, rows=4, name="ln"):
        lo, hi, newton = layer_config(layer)["layernorm"][kind]
        self.lower, self.upper = lo * PRESCALE ** 2, hi * PRESCALE ** 2
        self.newton = int(newton)
        self.eps = config()["eps"] * PRESCALE ** 2
        self.degree = config()["degree"]
        self.gamma, self.beta = np.asarray(gamma, float), np.asarray(beta, float)
        self.n_tokens, self.rows, self.name = n_tokens, rows, name
        self.headroom, self.newton_headroom, self.boot_level = headroom, newton_headroom, boot_level
        self.rotations = sum_rotations(D_TRICYCLIC, TOKENS_PER_BLOCK)
        self.mult = 2.0 / (self.upper - self.lower)
        self.add = -1.0 - self.lower * self.mult

    def _coeffs(self):
        return cheb_coeffs(lambda v: v ** -0.5, self.lower, self.upper, self.degree)

    def emit_values(self, ev, xs):
        n, mult, add = FEATURES, self.mult, self.add
        ones = token_vector(1.0)
        hi, lo = ev.high, ev.low
        diffs, variances = [], []
        for b, x in enumerate(xs):
            real = real_rows(self.n_tokens, b)
            s1 = sum_part1(ev, x, self.rotations, ones)
            rm_level = s1.level - hi
            remapped_mean = ev.mul_vector(s1, token_vector(real * np.sqrt(mult) / n),
                                          ev.dropped(rm_level), "rmean", hi)
            mean_square = ev.square(remapped_mean, lo)
            division = np.zeros(SLOTS)
            division[:BLOCK_SLOTS] = 1.0 / n
            mean = ev.mul_vector(sum_part2(ev, s1, self.rotations), division, x.scale, "mdiv")
            squares = ev.square(x, hi)
            diff = ev.sub(x, mean)
            diffs.append(ev.mul_vector(diff, hidden_vector(self.gamma, real),
                                       ev.dropped(diff.level - hi), "gamma", hi))
            ss = sum_part1(ev, squares, self.rotations, ones)
            p = ev.mul_vector(ss, token_vector(real * mult / n), mean_square.scale, "coefP")
            var = ev.sub(p, mean_square)
            # PAD rows: variance 0 here, t = 0 (the interval's middle) after the constant
            variances.append(ev.add_vector(var, token_vector(real * (add + mult * self.eps)), "rconst"))
        coalesced = variances[0]
        for v in variances[1:]:
            coalesced = ev.add(ev.rotate(coalesced, -TOKENS_PER_BLOCK), v)
        boot = ev.bootstrap(coalesced, self.boot_level, self.headroom)
        masks = [np.roll(ones, j * TOKENS_PER_BLOCK) for j in range(self.rows)]
        if self.newton:
            pieces = self._newton_pieces(ev, boot, masks)
        else:
            pieces = ev.chebyshev(boot, self._coeffs(), -1.0, 1.0, masks=masks, high=True)
        out = {}
        for j, piece in enumerate(pieces):
            row = self.rows - 1 - j
            piece = ev.rotate(piece, j * TOKENS_PER_BLOCK)
            inv_row = sum_part2(ev, piece, self.rotations)
            y = ev.mul(diffs[row], inv_row, hi)
            out[f"{self.name}_y{row}"] = ev.add_vector(
                y, hidden_vector(self.beta, real_rows(self.n_tokens, row)), "beta")
        return out

    def _newton_pieces(self, ev, t, masks):
        """y = series(t); bootstrap; y <- 1.5 y - (0.5 v y) y^2 with v = (t - add) / mult;
        then the de-coalescing masks, at the high scale for the rotations."""
        y = ev.chebyshev(t, self._coeffs(), -1.0, 1.0)
        y = ev.bootstrap(y, self.boot_level, self.newton_headroom)
        half_v = ev.add_const(ev.mul_const(t, 0.5 / self.mult, t.scale), -0.5 * self.add / self.mult)
        prod = ev.mul(ev.square(y), ev.mul(half_v, y))
        y = ev.sub(ev.mul_const(y, 1.5, prod.scale), prod)
        level = y.level - ev.low
        return [ev.mul_vector(y, m, ev.dropped(level, ev.high), "nmask", ev.low) for m in masks]


# -- GELU -------------------------------------------------------------------------------


def gelu_exact(x):
    from math import erf, sqrt
    return 0.5 * x * (1.0 + np.vectorize(erf)(np.asarray(x) / sqrt(2.0)))


class Gelu:
    """Two feature groups per layer (common features and the outliers), each on
    its own fitted interval. FF1's weights and bias absorb each feature's map
    onto [-1, 1] (``feature_map``); the series share one Chebyshev basis and
    each is multiplied by its group's mask (no level), then summed."""

    def __init__(self, layer):
        g = layer_config(layer)["gelu"]
        self.degree = config()["degree"]
        self.outlier = np.zeros(FF, bool)
        self.outlier[g["outliers"]] = True
        self.groups = [(~self.outlier, *g["common"])]
        if g["wide"] is not None:
            self.groups.append((self.outlier, *g["wide"]))

    def feature_map(self):
        """(center, half-width) per FF1 feature: x = center + half * t."""
        lo, hi = np.zeros(FF), np.ones(FF)
        for mask, a, b in self.groups:
            lo[mask], hi[mask] = a, b
        return (lo + hi) / 2.0, (hi - lo) / 2.0

    def masks(self, col_block):
        """Per group: 1 on this column block's features of the group, 0 elsewhere."""
        feats = slice(col_block * FEATURES, (col_block + 1) * FEATURES)
        return [hidden_vector(mask[feats].astype(float)) for mask, _, _ in self.groups]

    def emit(self, ev, t, col_block):
        """GELU of one FF1 output block ``t`` (already mapped), at the high scale."""
        coeffs = [cheb_coeffs(gelu_exact, a, b, self.degree) for _, a, b in self.groups]
        masks = self.masks(col_block)
        T = ev.chebyshev_basis(t, 8)
        giants = 0
        while (8 << giants) <= self.degree:
            giants += 1
        h = T[4]
        G = ev.giant_steps(ev.add_const(ev.mul(ev.double(h), h), -1.0), giants)
        primes = ev.low
        level = ev._plan_level(coeffs[0], T, G, primes)
        target = t.scale * ev.dropped(level + ev.low) / ev.dropped(level + ev.low, ev.low)
        out = None
        for c, m in zip(coeffs, masks):
            y = ev._series(c, T, G, target, level, m, primes)
            out = y if out is None else ev.add(out, y)
        return out
