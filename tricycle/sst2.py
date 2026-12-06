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
    HEADS,
    KEY_DIM,
    SCORE_SLOTS,
    SLOTS,
    TOKENS_PER_BLOCK,
    score_rotations,
    sum_keys,
    sum_part1,
    sum_part2,
    sum_rotations,
)

CONFIG = Path(__file__).resolve().with_name("sst2_config.json")
PRESCALE = 0.1
FEATURES = 768
FF = 3072
ROWS_TOTAL = 132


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


# -- softmax ----------------------------------------------------------------------------


class Softmax:
    """Lawrence's softmax on the 4 x 4 score blocks ``(13, 33, 35)``, our PAD masking.

    Per query block: the max estimate ``mean + K (a + b var)`` (``K =
    sqrt(2 ln n)``, ``n`` real keys, or 140 key slots without PAD, as
    calibrated), ``u = (1 + (x - est) / 256)^64 = exp((x - est) / 4)`` by six
    squarings, then the layer's normalization (``mode``):
    - normalize_square: ``p = (u / sqrt(sum u^2))^2``, out ``= (p / sqrt(sum p^2))^2``;
    - reciprocal_two_roots (layer 3): ``r = 1 / sum u``, ``c = sum u^2 r^2``,
      ``p = (u r / sqrt c)^2``, then as normalize_square's second stage.
    Every row sum is mapped onto [-1, 1] (masked to real rows), bootstrapped
    and fed to a degree-59 inverse (square root). Every mask zeroes the pad
    head, the 2 structural pad keys, PAD keys and PAD query rows, so PAD
    entries stay 0 and only calibrated rows reach a polynomial. The score
    masks are folded into the max estimate's constants (no level).

    Output: probabilities at the high scale (PV's rotations), ``out[qb][kb]``.
    """

    def __init__(self, layer, n_tokens, boot_level=19, exp_headroom=9, den_headroom=8, p_headroom=8,
                 inv_headroom=8, factor_headroom=11, out_level=8):
        s = layer_config(layer)["softmax"]
        self.a = np.array([h[0] for h in s["heads"]] + [0.0])
        self.b = np.array([h[1] for h in s["heads"]] + [0.0])
        self.stage1, self.roots, self.mode = tuple(s["stage1"]), tuple(s["roots"]), s["mode"]
        if self.mode not in ("normalize_square", "reciprocal_two_roots"):
            raise NotImplementedError(self.mode)
        self.degree = config()["degree"]
        self.n_tokens = n_tokens
        full = ROWS_TOTAL
        self.n = n_tokens if n_tokens < full else KEY_DIM * (full // TOKENS_PER_BLOCK)
        self.K = np.sqrt(2.0 * np.log(self.n))
        self.boot_level, self.exp_headroom, self.den_headroom = boot_level, exp_headroom, den_headroom
        self.p_headroom, self.inv_headroom, self.out_level = p_headroom, inv_headroom, out_level
        self.factor_headroom = factor_headroom
        self.rotations = score_rotations()

    # slot index k of a score block: head k % 13, query k % 33, key k % 35
    def _slots(self, qb, per_head=None, keys=True, kb=0):
        k = np.arange(SCORE_SLOTS)
        h, q, key = k % HEADS, k % TOKENS_PER_BLOCK, k % KEY_DIM
        keep = (h < HEADS - 1) & (qb * TOKENS_PER_BLOCK + q < self.n_tokens)
        if keys:
            keep &= (key < TOKENS_PER_BLOCK) & (kb * TOKENS_PER_BLOCK + key < self.n_tokens)
        vals = keep * (1.0 if per_head is None else np.asarray(per_head)[h])
        v = np.zeros(SLOTS)
        v[:SCORE_SLOTS] = vals
        return v

    def mask(self, qb, kb, per_head=None):
        """Real (head, query, key) entries of block (qb, kb), times ``per_head``."""
        return self._slots(qb, per_head, True, kb)

    def rows(self, qb):
        """Real (head, query) rows of query block qb, every key slot (row sums are replicated)."""
        return self._slots(qb, keys=False)

    def _coeffs(self, kind, lo, hi):
        f = (lambda v: 1.0 / v) if kind == "inv" else (lambda v: v ** -0.5)
        return cheb_coeffs(f, lo, hi, self.degree)

    def _inverse(self, ev, t, kind, lo, hi):
        """The inverse polynomial of a mapped row sum ``t`` (normal scale)."""
        t = ev.bootstrap(t, self.boot_level, self.den_headroom)
        return ev.chebyshev(t, self._coeffs(kind, lo, hi), -1.0, 1.0)

    def _mapped(self, ev, total, qb, lo, hi, factor=None):
        """``alpha * total + beta`` on real rows (0 elsewhere); ``total`` at the high scale.
        With ``factor`` (normal scale), ``alpha * total * factor + beta``."""
        hi_p = ev.high
        alpha, beta = 2.0 / (hi - lo), -(hi + lo) / (hi - lo)
        r = self.rows(qb)
        t = ev.mul_vector(total, r * alpha, ev.dropped(total.level - hi_p), "smap", hi_p)
        if factor is not None:
            t = ev.mul(t, factor)
        return ev.add_vector(t, r * beta, "sadd")

    def _mapped_high(self, ev, total, qb, lo, hi):
        """``alpha * total + beta`` on real rows at the high scale (for packing)."""
        alpha, beta = 2.0 / (hi - lo), -(hi + lo) / (hi - lo)
        r = self.rows(qb)
        t = ev.mul_vector(total, r * alpha, ev.dropped(total.level - ev.limbs, ev.high), "smap")
        return ev.add_vector(t, r * beta, "sadd")

    def _packed_inverse(self, ev, ts, kind, lo, hi, boot_out=False):
        """Inverse polynomials of the 4 query blocks' mapped row sums ``ts`` (high
        scale), two blocks per bootstrap (the odd block in the upper half).
        Returns per block a high-scale factor whose lower half is that block's
        (the other half meets zeros). ``boot_out`` bootstraps the result again
        (to the top level) for the last products."""
        half = SLOTS // 2
        out = []
        for a, b in zip(ts[0::2], ts[1::2]):
            t = ev.bootstrap(ev.add(a, ev.rotate(b, half)), self.boot_level, self.den_headroom)
            f = ev.chebyshev(t, self._coeffs(kind, lo, hi), -1.0, 1.0, high=True)
            if boot_out:
                f = ev.bootstrap(f, self.boot_level, self.inv_headroom, ev.dropped(self.boot_level, ev.high))
            out += [f, ev.rotate(f, half)]
        return out

    def _refresh_packed(self, ev, row):
        """Bootstrap 4 high-scale score blocks two per call: block b rides in
        the upper half (score blocks fill 15015 of 16384 slots), then each is
        masked back to the lower half at the high scale."""
        half = SLOTS // 2
        lower = np.zeros(SLOTS)
        lower[:SCORE_SLOTS] = 1.0
        out = []
        for a, b in zip(row[0::2], row[1::2]):
            packed = ev.add(a, ev.rotate(b, half))
            boot = ev.bootstrap(packed, self.boot_level, self.p_headroom, ev.dropped(self.boot_level, ev.high))
            for x in (boot, ev.rotate(boot, half)):
                out.append(ev.mul_vector(x, lower, x.scale, "unpack"))
        return out

    def _row_sum(self, ev, row, square=True):
        """Key sums of ``row`` (or of its squares), at the high scale."""
        terms = [ev.square(c, ev.low) if square else
                 ev.mul_const(c, 1.0, ev.dropped(c.level - ev.low, ev.high), ev.low) for c in row]
        return sum_keys(ev, terms, self.rotations)

    def _exp(self, ev, qb, row):
        """u = (1 + (x - est) / 256)^64 on the 4 score blocks of query block qb."""
        hi, n, K = ev.high, self.n, self.K
        xs = row          # PAD rows and keys score 0 (bert_layer masks bq, bk); no mask level
        s1 = sum_keys(ev, xs, self.rotations)
        s2 = sum_keys(ev, [ev.square(x, hi) for x in xs], self.rotations)
        s11 = ev.square(s1, hi)
        target = ev.dropped(s1.level - hi)
        u = []
        for kb, x in enumerate(xs):
            terms = [ev.mul_vector(x, self.mask(qb, kb, np.full(HEADS, 1 / 256)), target, "sx", hi),
                     ev.mul_vector(s1, self.mask(qb, kb, np.full(HEADS, -1 / (256 * n))), target, "s1c", hi),
                     ev.mul_vector(s2, self.mask(qb, kb, -K * self.b / (256 * n)), target, "s2c", hi),
                     ev.mul_vector(s11, self.mask(qb, kb, K * self.b / (256 * n * n)), target, "s11c", hi)]
            t = terms[0]
            for term in terms[1:]:
                t = ev.add(t, term)
            u.append(ev.add_vector(t, self.mask(qb, kb, 1.0 - K * self.a / 256), "sone"))
        # as many squarings as the scores' levels allow, one bootstrap, the rest
        before = min(6, (min(c.level for c in u) - 3) // 2)
        for i in range(6):
            if i == before:
                u = [ev.bootstrap(c, self.boot_level, self.exp_headroom) for c in u]
            u = [ev.square(c) for c in u]
        if min(c.level for c in u) < 11:
            raise ValueError(f"softmax: exp chain ends at level {u[0].level}; stage 1 needs 11")
        return u

    def emit(self, ev, scores):
        hi = ev.high
        nb = len(scores)
        u = [self._exp(ev, qb, row) for qb, row in enumerate(scores)]
        # stage 1: p = (u r q)^2 <= 1, normalized by S1 (or by D and C), at the high scale
        if self.mode == "reciprocal_two_roots":       # layer 3: unpacked row factors
            p = []
            for qb in range(nb):
                r = self._inverse(ev, self._mapped(ev, self._row_sum(ev, u[qb], square=False), qb,
                                                   *self.stage1), "inv", *self.stage1)
                c = self._mapped(ev, self._row_sum(ev, u[qb]), qb, *self.roots, factor=ev.square(r))
                q = self._inverse(ev, c, "isqrt", *self.roots)
                f = ev.bootstrap(ev.mul(r, q), self.boot_level, self.factor_headroom)   # r q <= ~75
                p.append([ev.square(ev.mul(x, f), ev.low) for x in u[qb]])
        else:
            ts = [self._mapped_high(ev, self._row_sum(ev, u[qb]), qb, *self.stage1) for qb in range(nb)]
            inv = self._packed_inverse(ev, ts, "isqrt", *self.stage1)
            p = [[ev.square(ev.mul(x, inv[qb], hi), ev.low) for x in u[qb]] for qb in range(nb)]
        # refreshed two blocks per bootstrap
        p = [self._refresh_packed(ev, row) for row in p]
        # stage 2: out = (p / sqrt(sum p^2))^2, the inverse bootstrapped for the last products
        ts = [self._mapped_high(ev, sum_keys(ev, [ev.square(x, hi) for x in p[qb]], self.rotations),
                                qb, *self.roots) for qb in range(nb)]
        inv = self._packed_inverse(ev, ts, "isqrt", *self.roots, boot_out=True)
        out = []
        for qb in range(nb):
            row = []
            for x in p[qb]:
                y = ev.square(ev.mul(x, inv[qb], hi), hi)          # high scale
                row.append(ev.down(y, min(y.level, self.out_level)))
            out.append(row)
        return out
