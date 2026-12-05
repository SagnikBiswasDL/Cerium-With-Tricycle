"""Lawrence's SST-2 softmax (normalize_square mode), written for Cerium's
levels and bootstraps, run on the CPU simulator.

Follows tricycle-sst2-checkpoint 577411f (nonlinear_heaan.cpp:2005-2590):
1. Mask PAD and structural pad keys (our decision; Lawrence does not mask).
2. Estimated max per (head, query): mean + K (a_h + b_h var), K = sqrt(2 ln n),
   from one-pass row sums of x and x^2 (n = real keys).
3. u0 = 1 + (x - est)/256, squared 6 times -> u = exp(z/4), with one 4-way
   bootstrap of the 16 score ciphertexts where levels run out.
4. Two normalization stages. Each: den = row sum of squares, mapped to
   [-1, 1], packed 4 per ciphertext pair, bootstrapped, degree-d Chebyshev
   1/sqrt evaluated on the packed pair, bootstrapped again, unpacked; then
   numerators * inverse, squared.
Whenever the 16 numerators lack the levels for the next step they are
refreshed with a 4-way b35_2 bootstrap; the counts fall out of the level
rules, not hand placement.

Cerium specifics: a multiply costs 2 primes; b35_2 returns level 16, b33
returns level 21; the polynomial must leave >= 2 for the next bootstrap.
"""

import math

import numpy as np
from numpy.polynomial import chebyshev as C

from . import helpers as H
from . import layout as L
from .sim import SLOTS, BreakVector, MakeVector, apply_polynomial, bootstrap

SCALE = 56
CHEB_DEPTH = {27: 6, 59: 7, 119: 8}        # chebyshev_heaan.cpp:710-722
PS_MULTS = {27: 10, 59: 15, 119: 22}       # Paterson-Stockmeyer ct*ct estimate


def _pt(sim, values, ct, scale=SCALE, name=None):
    return sim.plaintext(values, scale, ct.level(), name=name)


def _align(a, b):
    while a.level() > b.level():
        a = a.modswitch()
    while b.level() > a.level():
        b = b.modswitch()
    return a, b


def _mul(a, b):
    a, b = _align(a, b)
    return (a * b).relinearize().doubleRescale()


def head_vector(values):
    """values[h] on every layout slot of head h (< 12); 0 elsewhere."""
    t = np.zeros(L.SCORES)
    t[: L.N_HEAD] = np.asarray(values)[:, None, None]
    return L.encode(t)


def active_mask():
    return L.layout_mask(L.SCORES, lambda h, q, k: h < L.N_HEAD)


class LawrenceSoftmax:
    def __init__(self, heads, n_tokens, stage1, roots, degree=119, mode="normalize_square"):
        self.a = np.array([h[0] for h in heads])
        self.b = np.array([h[1] for h in heads])
        self.n = n_tokens
        self.stage1, self.roots = stage1, roots
        self.degree = degree
        self.depth = CHEB_DEPTH[degree]
        self.plan = H.one_pass_plan(35, 429)
        self.key_masks = [H.score_key_mask(kb, n_tokens) for kb in range(L.N_TOKEN_BLOCKS)]
        self.mode = mode        # normalize_square | reciprocal (one stage, 1/x of sum u^4)
        self.events = []        # (step, bootstrap config, calls)

    # --- numerators: 16 score ciphertexts, grid[qb][kb] ---------------------------
    def _refresh_if_needed(self, grid, need, step):
        """4-way b35_2 refresh of all numerators unless they can spend `need`
        primes and still keep 4 (2 for the refresh's input mask, 2 for the
        bootstrap's minimum input level)."""
        if min(c.level() for row in grid for c in row) - need >= 4:
            return grid
        flat = [c for row in grid for c in row]
        masks = [self.key_masks[kb] for _ in grid for kb in range(len(grid[0]))]
        before = flat[0].sim.stats.bootstraps["b35_2"]
        fresh = H.bootstrap_packed(flat, "b35_2", 14, in_mask=masks)
        self.events.append((step, "b35_2", flat[0].sim.stats.bootstraps["b35_2"] - before))
        k = len(grid[0])
        return [fresh[i * k:(i + 1) * k] for i in range(len(grid))]

    # --- one normalization stage on the 4 row sums ------------------------------------
    def _inverse_sqrt(self, dens, lo, hi, step, kind="isqrt"):
        sim = dens[0].sim
        act = active_mask()
        alpha = _pt(sim, act * 2 / (hi - lo), dens[0])
        mapped = [(d * alpha).doubleRescale() for d in dens]
        beta = _pt(sim, act * -(hi + lo) / (hi - lo), mapped[0])
        mapped = [m + beta for m in mapped]
        # pack 4 -> 2 (halves), as BootstrapFourToTwoPacked
        half = _pt(sim, H.half_mask(), mapped[0], name="half")
        mapped = [(m * half).doubleRescale() for m in mapped]
        packed = [mapped[0] + (mapped[1] >> H.HALF), mapped[2] + (mapped[3] >> H.HALF)]
        need = 2 * self.depth + 2
        if need <= 16:
            cfg = "b35_2"
            packed = BreakVector(bootstrap(MakeVector(packed), "b35_2", 14))
            self.events.append((step + " before poly", "b35_2", 1))
        else:
            cfg = "b33"
            packed = [bootstrap(p, "b33", 19) for p in packed]
            self.events.append((step + " before poly", "b33", 2))
        assert packed[0].level() >= need, (cfg, packed[0].level(), need)
        s_out = math.sqrt(lo) if kind == "isqrt" else lo    # keep |inverse| <= 1 for the bootstrap
        coeffs = _cheb(lo, hi, self.degree, kind) * s_out
        packed = [apply_polynomial(p, lambda v: C.chebval(v, coeffs), self.depth, PS_MULTS[self.degree])
                  for p in packed]
        packed = BreakVector(bootstrap(MakeVector(packed), "b35_2", 14))   # as BootstrapTwoPackedToFour
        self.events.append((step + " after poly", "b35_2", 1))
        out_mask = act / s_out
        inv = []
        for p in packed:
            inv.append((p * _pt(sim, out_mask, p)).doubleRescale())
            inv.append(((p << H.HALF) * _pt(sim, out_mask, p)).doubleRescale())
        return inv

    def __call__(self, grid):
        sim = grid[0][0].sim
        # 1. mask
        xm = [[(x * _pt(sim, self.key_masks[kb], x, name="key_mask")).doubleRescale()
               for kb, x in enumerate(row)] for row in grid]
        # 2. estimated max and 3. u0
        K = math.sqrt(2 * math.log(self.n))
        u = []
        for row in xm:
            s1 = H.softmax_row_sum(row, self.plan)
            s2 = H.softmax_row_sum([_mul(x, x) for x in row], self.plan)
            s1s = _mul(s1, s1)
            t1 = (s1 * _pt(sim, 1 / (256 * self.n), s1)).doubleRescale()
            t2 = (s2 * _pt(sim, head_vector(K * self.b / (256 * self.n)), s2, name="est_c2")).doubleRescale()
            t3 = (s1s * _pt(sim, head_vector(-K * self.b / (256 * self.n ** 2)), s1s, name="est_c3")).doubleRescale()
            t1, t2 = _align(t1, t2)
            est = t1 + t2 + t3
            est = est + _pt(sim, head_vector(K * self.a / 256), est, name="est_c4")
            urow = []
            for x in row:
                xs = (x * _pt(sim, 1 / 256, x)).doubleRescale()
                xs, e = _align(xs, est)
                urow.append(xs - e + _pt(sim, 1.0, xs))
            u.append(urow)
        # exp: 6 squarings, refreshing when needed (input mask zeroes pad keys)
        for i in range(6):
            u = self._refresh_if_needed(u, 2, f"exp square {i + 1}")
            u = [[_mul(c, c) for c in row] for row in u]
        if self.mode == "reciprocal":                 # out = u^4 / sum u^4
            for i in range(2):
                u = self._refresh_if_needed(u, 2 if i == 0 else 4, f"square {7 + i}")
                u = [[_mul(c, c) for c in row] for row in u]
            dens = [H.softmax_row_sum(row, self.plan) for row in u]
            inv = self._inverse_sqrt(dens, *self.stage1, "stage 1", kind="inv")
            u = self._refresh_if_needed(u, 2, "stage 1 times inverse")
            return [[_mul(c, inv[qb]) for c in row] for qb, row in enumerate(u)]
        # 4. two normalize-square stages
        for stage, (lo, hi) in enumerate((self.stage1, self.roots), start=1):
            # den path: square (2), map (2), half mask (2), bootstrap input >= 2
            u = self._refresh_if_needed(u, 4, f"stage {stage} square for sum")
            sq = [[_mul(c, c) for c in row] for row in u]
            dens = [H.softmax_row_sum(row, self.plan) for row in sq]
            inv = self._inverse_sqrt(dens, lo, hi, f"stage {stage}")
            u = self._refresh_if_needed(u, 4, f"stage {stage} times inverse")
            u = [[_mul(c, inv[qb]) for c in row] for qb, row in enumerate(u)]
            u = [[_mul(c, c) for c in row] for row in u]
        return u


def _cheb(lo, hi, degree, kind="isqrt"):
    n = degree + 1
    k = np.arange(n)
    x = np.cos(np.pi / n * (k + 0.5)) * 0.5 * (hi - lo) + 0.5 * (hi + lo)
    fx = x ** -0.5 if kind == "isqrt" else 1.0 / x
    c = np.array([2.0 / n * np.sum(fx * np.cos(np.pi / n * i * (k + 0.5))) for i in range(n)])
    c[0] *= 0.5
    return c
