"""LayerNorm, GELU and tanh on the tricyclic hidden layout, as one program that
runs on the simulator or compiles to Cerium (see ``fhe.py``).

Intervals and degrees come from the plaintext calibration
(``calibration/nonlinear_test.py``: fitted on the even SST-2 half, 99.8% of
held-out labels with everything at degree 59).

Levels (one prime each; a multiply and doubleRescale costs 2):

LayerNorm, 4 hidden ciphertexts in at level L (16 after ``b35_2``):
  mean       x/768, reduce (rotations at nominal 112), row mask, broadcast   L-4
  d = x - mean                                                                L-4
  variance   d^2, reduce, row mask x (alpha/768), pack 4 blocks into         L-8
             slots 33b.. of one ciphertext, + beta (PAD rows -> safe value)
  b33        one call for all 4 blocks                                        21
  1/sqrt     Chebyshev degree 59 on the packed ciphertext                     7
  [Newton]   L10/L11 output only: second b33 on y, then one Newton step       15
  unpack     per block: row mask, rotate back, broadcast                     5
  out        (d * gamma) * y + beta, gamma and beta carrying the row mask    3
  Bootstraps: 1 b33 (2 with Newton). PAD rows come out 0, pad feature 0.

GELU, 16 FF1-output ciphertexts in at level 19 (``b33`` on the 4 LayerNorm
outputs, then FF1 at 2 primes; the per-feature affine map onto [-1, 1] is
folded into FF1's weights and bias, so the input is t):
  Chebyshev degree 59 with slot-wise coefficients (one set per feature
  group; 0 on the pad feature)                                                5
  No bootstrap inside GELU.

tanh (pooler), 1 ciphertext in at level 21 (one ``b33``): degree 59 on the
fitted symmetric interval                                                     7

Rotations always happen at nominal 112, before a rescale (Cerium's rotation
noise is fixed, about 2^54: fine at 2^112, ruinous at 2^56).
"""

import math

import numpy as np

from . import fhe as F
from . import helpers as H
from . import layout as L

T = L.TOKENS_PER_BLOCK
NB = L.N_TOKEN_BLOCKS
D = L.D_MODEL
IDX = L.index_arrays(L.HIDDEN)            # (head, token, feature) of each layout slot
NSLOT = IDX[0].size
# Bootstrap inputs are scaled for values up to 64x their real bound (divisor 2^8 for
# |t| <= 1, not Cerium's 2^14): b33's error is absolute in the scaled input, so it
# shrinks with the divisor. L40S, LayerNorm GPU vs simulator: 2^14 0.016, 2^13
# 0.008, 2^10 9e-4, 2^8 2.3e-4, 2^4 1.5e-5 (2026-12-06).
BOOT_HEADROOM = 64.0


def cheb_coeffs(f, lo, hi, degree):
    """Lawrence's construction: interpolation at degree + 1 Chebyshev nodes."""
    n = degree + 1
    k = np.arange(n)
    x = np.cos(np.pi / n * (k + 0.5)) * 0.5 * (hi - lo) + 0.5 * (hi + lo)
    fx = f(x)
    c = np.array([2.0 / n * np.sum(fx * np.cos(np.pi / n * i * (k + 0.5))) for i in range(n)])
    c[0] *= 0.5
    return c


_erf = np.vectorize(math.erf)


def gelu_exact(x):
    return 0.5 * x * (1 + _erf(np.asarray(x) / math.sqrt(2)))


def hidden_vector(per_feature=None, per_token=None):
    """A slot vector on the hidden layout: per_feature[f] * per_token[t] on real
    features, 0 on the pad feature and outside the layout."""
    out = np.zeros(F.SLOTS)
    _, t, f = IDX
    real = f < D
    v = np.ones(NSLOT)
    if per_feature is not None:
        v = v * np.where(real, np.asarray(per_feature, dtype=float)[np.minimum(f, D - 1)], 0)
    if per_token is not None:
        v = v * np.asarray(per_token, dtype=float)[t]
    out[:NSLOT] = np.where(real, v, 0)
    return out


def first_slots(values, start=0):
    """values (length 33) in slots start .. start + 32, 0 elsewhere."""
    out = np.zeros(F.SLOTS)
    out[start:start + T] = values
    return out


class LayerNorm:
    """lo, hi: interval of the raw row variance (+ eps); newton: Newton steps after
    the polynomial (0 or 1); n_tokens: real tokens (PAD rows are zeroed)."""

    def __init__(self, gamma, beta, lo, hi, n_tokens, degree=59, newton=0, eps=1e-12):
        if newton not in (0, 1):
            raise NotImplementedError("one Newton step at most")
        self.gamma, self.beta = np.asarray(gamma, float), np.asarray(beta, float)
        self.lo, self.hi, self.n, self.degree, self.newton, self.eps = lo, hi, n_tokens, degree, newton, eps
        self.plan = H.reduce_plan(L.D_MODEL_TRICYC, T)
        self.real = [(np.arange(T) + b * T < n_tokens).astype(float) for b in range(NB)]
        self.alpha = 2 / (hi - lo)
        self.beta_map = -(hi + lo) / (hi - lo) + self.alpha * eps
        self.y_bound = 1.05 / math.sqrt(lo)

    def _reduce_raw(self, raw):
        """Reduce's rotations on a nominal-112 value (no mask, no rescale)."""
        U = [raw]
        u = raw
        for r in self.plan.forward:
            u = u + H.rotate(u, r)
            U.append(u)
        s = U[-1]
        for i, r in self.plan.fixup:
            s = s + H.rotate(U[i], r)
        return s

    def __call__(self, xs):
        prog = xs[0].prog
        # mean, broadcast back to every feature slot of its row, at x's numeric scale
        d = []
        for b, x in enumerate(xs):
            s = self._reduce_raw(x.mul_const_raw(1 / D, "ln_inv_d")).dr()
            m = s.mul_const_raw(first_slots(1.0), "ln_first", out_scale=x.s)
            mean = H.broadcast(m, self.plan).dr()
            d.append(x.to_level(mean.level()) - mean)
        prog.probe("ln_d", d[0])
        # variance -> t = alpha (var + eps) + beta_map, packed: block b in slots 33b..
        D_t = F.bootstrap_divisor(BOOT_HEADROOM)
        s_t = prog.canon(F.B33_OUT_LEVEL) / D_t
        packed = None
        for b, db in enumerate(d):
            ss = self._reduce_raw((db * db).relin()).dr()
            v = ss.mul_const_raw(first_slots(self.real[b] * self.alpha / D), "ln_var_map", out_scale=s_t)
            v = v >> (T * b) if b else v
            packed = v if packed is None else packed + v
        packed = packed.add_const(np.concatenate([first_slots(self.real[b] * self.beta_map, T * b)[None]
                                                  for b in range(NB)]).sum(0), "ln_var_beta").dr()
        prog.probe("ln_t", packed)
        t = prog.bootstrap33(packed, D_t, BOOT_HEADROOM, "ln variance")
        # y = 1/sqrt(var + eps) in the packed slots
        basis = F.ChebBasis(t, self.degree, "ln_cheb")
        out_level = F.B33_OUT_LEVEL - 2 * F.cheb_depth(self.degree)
        coeffs = cheb_coeffs(lambda v: v ** -0.5, self.lo, self.hi, self.degree)
        if self.newton:
            D_y = F.bootstrap_divisor(self.y_bound * BOOT_HEADROOM)
            y = F.cheb_eval(basis, coeffs, out_level, prog.canon(F.B33_OUT_LEVEL) / D_y, "ln_isqrt")
            y = prog.bootstrap33(y, D_y, self.y_bound * BOOT_HEADROOM, "ln 1/sqrt")
            # y <- 1.5 y - (0.5 v y) y^2, v = (t - beta_map) / alpha (PAD rows: the interval's middle)
            hv = t.mul_const(0.5 / self.alpha, "ln_half_v").add_const(-0.5 * self.beta_map / self.alpha, "ln_half_v0")
            y2 = F.mul(y, y)
            prod = F.mul(y2, F.mul(hv, y))
            y = y.mul_const(1.5, "ln_newton_c", out_scale=prod.s, level=prod.level() + 2) - prod
        else:
            y = F.cheb_eval(basis, coeffs, out_level, prog.canon(out_level), "ln_isqrt")
        prog.probe("ln_y", y)
        # unpack each block, broadcast, (d gamma) y + beta
        lp = min(y.level() - 2, d[0].level() - 2)
        out = []
        for b, db in enumerate(d):
            yb = y.mul_const_raw(first_slots(self.real[b], T * b), "ln_unpack", out_scale=prog.canon(lp))
            yb = yb << (T * b) if b else yb
            yb = H.broadcast(yb, self.plan).dr().to_level(lp)
            dg = db.mul_const(hidden_vector(self.gamma, self.real[b]), "ln_gamma", out_scale=prog.canon(lp)).to_level(lp)
            o = F.mul(dg, yb)
            out.append(o.add_const(hidden_vector(self.beta, self.real[b]), "ln_beta"))
        return out


def gelu_coeff_vectors(groups, degree, col_block):
    """Slot-wise Chebyshev coefficients (degree + 1, SLOTS) for FF1 column block
    `col_block` (features 768 c .. 768 c + 767): groups = [(mask over 3072, lo, hi)]."""
    _, _, f = IDX
    feat = col_block * D + np.minimum(f, D - 1)
    out = np.zeros((degree + 1, F.SLOTS))
    for mask, lo, hi in groups:
        sel = np.zeros(F.SLOTS, bool)
        sel[:NSLOT] = (f < D) & np.asarray(mask)[feat]
        out[:, sel] = cheb_coeffs(gelu_exact, lo, hi, degree)[:, None]
    return out


def gelu_input(x, col_block, groups):
    """What the folded FF1 delivers for FF1 output x (hidden layout slots of one
    column block): t = (2x - lo - hi) / (hi - lo) per feature, 0 on the pad feature."""
    _, _, f = IDX
    feat = col_block * D + np.minimum(f, D - 1)
    lo = np.zeros(NSLOT)
    hi = np.ones(NSLOT)
    for mask, a, b in groups:
        sel = np.asarray(mask)[feat]
        lo[sel], hi[sel] = a, b
    t = np.zeros(F.SLOTS)
    t[:NSLOT] = np.where(f < D, (2 * x[:NSLOT] - lo - hi) / (hi - lo), 0)
    return t


class Gelu:
    """groups: [(mask over the 3072 FF1 features, lo, hi)]. Input: per token block,
    4 column-block ciphertexts of t at level 19."""

    def __init__(self, groups, degree=59, out_level=None):
        self.degree = degree
        self.coeffs = [gelu_coeff_vectors(groups, degree, c) for c in range(4)]
        self.in_level = F.B33_OUT_LEVEL - 2
        self.out_level = out_level or self.in_level - 2 * F.cheb_depth(degree)

    def __call__(self, ts):
        """ts[b][c]: token block b, column block c."""
        prog = ts[0][0].prog
        out = []
        for b, row in enumerate(ts):
            out.append([F.cheb_eval(F.ChebBasis(t, self.degree, "gelu_cheb"), self.coeffs[c], self.out_level,
                                    prog.canon(self.out_level), f"gelu_c{c}") for c, t in enumerate(row)])
        return out


class Tanh:
    """tanh on [-bound, bound]; input t = x / bound at level 21."""

    def __init__(self, bound, degree=59):
        self.bound, self.degree = bound, degree
        self.coeffs = cheb_coeffs(np.tanh, -bound, bound, degree)
        self.out_level = F.B33_OUT_LEVEL - 2 * F.cheb_depth(degree)

    def __call__(self, t):
        prog = t.prog
        return F.cheb_eval(F.ChebBasis(t, self.degree, "tanh_cheb"), self.coeffs, self.out_level,
                           prog.canon(self.out_level), "tanh")
