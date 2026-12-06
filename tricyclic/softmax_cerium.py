"""Lawrence's SST-2 softmax on the tricyclic score layout, as one program that
runs on the simulator or compiles to Cerium (see ``fhe.py``).

Same algorithm as ``softmax_lawrence.py`` (the simulator design behind the
level table), with the stand-ins replaced by real operations:
- the Chebyshev polynomial is evaluated with ct*ct multiplies (``fhe.cheb_eval``),
- every constant carries the exact numeric scale Cerium's runner needs,
- b35_2 packing follows ``bootstrap.py``: the second input is multiplied by i
  (folded into masks and polynomial coefficients, no extra level).
One change from the simulator design: the [-1, 1] mapping and the half-slot
packing mask are one multiply (mapped = den * (alpha * mask) + beta * mask),
saving 2 primes on the denominator path.

PAD handling (our decision, Lawrence does not mask): every mask zeroes the pad
head, the 2 structural pad keys, PAD keys and PAD query rows. PAD query rows
then stay 0 (their softmax output is 0), so nothing out of range reaches a
bootstrap from rows the calibration never checked.

Input: grid[qb][kb], 16 ciphertexts (4 query blocks x 4 key blocks of 33
tokens) at level 16, as ``layout.pack_scores``. Output: same shape, softmax.
"""

import math

import numpy as np

from . import fhe as F
from . import helpers as H
from . import layout as L
from .softmax_lawrence import _cheb, head_vector

IN_LEVEL = F.B35_OUT_LEVEL


def score_mask(qb, kb, n_tokens):
    """1 on (head < 12, real query, real key) score entries of block (qb, kb)."""
    t = L.TOKENS_PER_BLOCK

    def keep(h, q, k):
        return (h < L.N_HEAD) & (k < t) & (qb * t + q < n_tokens) & (kb * t + k < n_tokens)

    return L.layout_mask(L.SCORES, keep)


LOWER = np.zeros(F.SLOTS)
LOWER[: F.HALF] = 1.0
UPPER = np.roll(LOWER, F.HALF)


def unpack_upper(ct, mask_upper, name):
    """(ct << HALF) * mask, computed as (ct * mask_upper) << HALF so the
    rotation happens before the rescale. mask_upper = np.roll(mask, HALF)."""
    return (ct.mul_const_raw(mask_upper, name) << F.HALF).dr()


def row_sum_of_squares(row, plan):
    """Softmax row sum of c^2 over a query block's ciphertexts, rotating at
    the doubled scale (ct*ct relinearized, rescaled after the sum)."""
    sq = []
    for c in row:
        sq.append((c * c).relin())
    return H.softmax_row_sum(sq, plan).dr()


class CeriumSoftmax:
    """heads: 12 (intercept, slope) pairs of the max estimate; stage1, roots:
    (lo, hi) polynomial bounds; mode: normalize_square (two-step) or
    reciprocal (one-step 1/x of the row sum of u^4)."""

    def __init__(self, heads, n_tokens, stage1, roots=None, degree=59, mode="normalize_square",
                 num_bound=16.0, den_bound=2.0, poly_bound=2.0, headroom=8.0):
        if mode not in ("normalize_square", "reciprocal"):
            raise NotImplementedError(f"mode {mode} (layer 3's reciprocal_two_roots is not ported yet)")
        self.a = np.array([h[0] for h in heads])
        self.b = np.array([h[1] for h in heads])
        self.n = n_tokens
        self.stage1, self.roots = stage1, roots
        self.degree, self.mode = degree, mode
        self.depth = F.cheb_depth(degree)
        self.plan = H.one_pass_plan(L.SCORES[2], L.SCORES[0] * L.SCORES[1])
        nb = L.N_TOKEN_BLOCKS
        self.mask = [[score_mask(qb, kb, n_tokens) for kb in range(nb)] for qb in range(nb)]
        self.rows = [sum(self.mask[qb]).clip(0, 1) for qb in range(nb)]     # real (head, query) rows
        self.bounds = {"num": num_bound, "den": den_bound, "poly": poly_bound}
        self.headroom = headroom    # divisor for bound * headroom: 8 cuts b35_2 error 3-8x on the L40S; 64 breaks long inputs (2026-12-06)
        self.events = []        # (step, bootstrap calls)

    # --- 4-way refresh of the 16 numerators --------------------------------------
    def _refresh_if_needed(self, grid, need, step):
        """Refresh unless the numerators can spend `need` primes and keep 4
        (2 for the refresh's mask, 2 for the bootstrap's minimum input level)."""
        if min(c.level() for row in grid for c in row) - need >= 4:
            return grid
        prog = grid[0][0].prog
        D = F.bootstrap_divisor(self.bounds["num"] * self.headroom)
        s_in = prog.canon(IN_LEVEL) / D
        out = []
        for qb, row in enumerate(grid):
            m = [c.mul_const_raw(self.mask[qb][kb] * (1j if kb >= 2 else 1), f"refresh_mask_q{qb}k{kb}",
                                 out_scale=s_in) for kb, c in enumerate(row)]
            a = (m[0] + (m[1] >> F.HALF)).dr()          # rotate before the rescale
            b = (m[2] + (m[3] >> F.HALF)).dr()
            fa, fb = prog.bootstrap2(a, b, D, self.bounds["num"], f"{step} q{qb}")
            out.append([fa.mul_const(LOWER, "unpack_lower"), unpack_upper(fa, UPPER, "unpack_upper"),
                        fb.mul_const(LOWER, "unpack_lower"), unpack_upper(fb, UPPER, "unpack_upper")])
        self.events.append((step, len(grid)))
        return out

    # --- 1/sqrt(den) or 1/den on the 4 row-sum ciphertexts ---------------------------
    def _inverse(self, dens, lo, hi, step, kind="isqrt"):
        prog = dens[0].prog
        D_den = F.bootstrap_divisor(self.bounds["den"] * self.headroom)
        s_in = prog.canon(IN_LEVEL) / D_den
        alpha, beta = 2 / (hi - lo), -(hi + lo) / (hi - lo)
        mapped = []
        for qb, d in enumerate(dens):
            m = self.rows[qb] * (1j if qb >= 2 else 1)
            x = d.mul_const_raw(m * alpha, f"map_alpha_{step}_q{qb}", out_scale=s_in)
            mapped.append(x.add_const(m * beta, f"map_beta_{step}_q{qb}"))      # nominal 112
        prog.probe(f"{step}_9_mapped", mapped[0].dr())
        pa, pb = prog.bootstrap2((mapped[0] + (mapped[1] >> F.HALF)).dr(), (mapped[2] + (mapped[3] >> F.HALF)).dr(),
                                 D_den, self.bounds["den"], f"{step} den")
        prog.probe(f"{step}_a_pa", pa)
        s_out = math.sqrt(lo) if kind == "isqrt" else lo        # keeps |inverse| <= 1 at the bootstrap
        coeffs = _cheb(lo, hi, self.degree, kind) * s_out
        out_level = IN_LEVEL - 2 * self.depth
        if out_level < 2:
            raise ValueError(f"degree {self.degree} needs {2 * self.depth} levels; b35_2 gives {IN_LEVEL - 2}")
        D_poly = F.bootstrap_divisor(self.bounds["poly"] * self.headroom)
        s_poly = prog.canon(IN_LEVEL) / D_poly
        polys = []
        for p, factor, tag in ((pa, 1, "a"), (pb, 1j, "b")):
            basis = F.ChebBasis(p, self.degree, f"cheb_{step}_{tag}")
            polys.append(F.cheb_eval(basis, coeffs * factor, out_level, s_poly, f"poly_{step}_{tag}"))
        prog.probe(f"{step}_b_poly", polys[0])
        ia, ib = prog.bootstrap2(polys[0], polys[1], D_poly, self.bounds["poly"], f"{step} poly")
        self.events.append((step, 2))
        inv = []
        for qb, src in enumerate((ia, ia, ib, ib)):
            m = self.rows[qb] / s_out
            if qb % 2 == 0:
                inv.append(src.mul_const(m, f"inv_out_{step}_q{qb}"))
            else:
                inv.append(unpack_upper(src, np.roll(m, F.HALF), f"inv_out_{step}_q{qb}"))
        return inv

    def __call__(self, grid):
        nb = len(grid)
        # 1. mask pad head, pad keys, PAD keys and PAD queries
        xr = [[x.mul_const_raw(self.mask[qb][kb], f"in_mask_q{qb}k{kb}") for kb, x in enumerate(row)]
              for qb, row in enumerate(grid)]            # nominal 112: row sums rotate here
        xm = [[c.dr() for c in row] for row in xr]
        P = grid[0][0].prog
        P.probe("1_xm", xm[0][0])
        # 2. estimated max: mean + K (a + b var), K = sqrt(2 ln n); 3. u0 = 1 + (x - est)/256
        K = math.sqrt(2 * math.log(self.n))
        n = self.n
        u = []
        for qb, row in enumerate(xm):
            prog = row[0].prog
            s1 = H.softmax_row_sum(xr[qb], self.plan).dr()
            s2 = row_sum_of_squares(row, self.plan)
            s1s = F.mul(s1, s1)
            lev = s1s.level()
            S_est = prog.canon(lev - 2)
            t1 = s1.mul_const(1 / (256 * n), "est_c1", out_scale=S_est, level=lev)
            t2 = s2.mul_const(head_vector(K * self.b / (256 * n)), "est_c2", out_scale=S_est, level=lev)
            t3 = s1s.mul_const(head_vector(-K * self.b / (256 * n * n)), "est_c3", out_scale=S_est)
            est = (t1 + t2 + t3).add_const(head_vector(K * self.a / 256), "est_c4")
            if qb == 0:
                P.probe("2_s1", s1)
                P.probe("3_s2", s2)
                P.probe("4_est", est)
            u.append([(x.mul_const(1 / 256, "inv256", out_scale=S_est, level=lev) - est).add_const(1.0, "one")
                      for x in row])
        # exp: (1 + z/256)^64 = exp(z/4) after 6 squarings
        P.probe("5_u0", u[0][0])
        for i in range(6):
            if i == 3:
                P.probe("6_u_sq3", u[0][0])
            u = self._refresh_if_needed(u, 2, f"exp square {i + 1}")
            if i == 3:
                P.probe("7_u_refreshed", u[0][0])
            u = [[F.mul(c, c) for c in row] for row in u]
        if self.mode == "reciprocal":                       # out = u^4 / sum u^4
            u = self._refresh_if_needed(u, 2, "square 7")
            u = [[F.mul(c, c) for c in row] for row in u]
            u = self._refresh_if_needed(u, 2, "square 8")
            raw = [[(c * c).relin() for c in row] for row in u]          # u^4, not yet rescaled
            dens = [H.softmax_row_sum(row, self.plan).dr() for row in raw]
            u = [[c.dr() for c in row] for row in raw]
            inv = self._inverse(dens, *self.stage1, "stage1", kind="inv")
            u = self._refresh_if_needed(u, 2, "times inverse")
            return [[F.mul(c, inv[qb]) for c in row] for qb, row in enumerate(u)]
        for stage, (lo, hi) in enumerate((self.stage1, self.roots), start=1):
            u = self._refresh_if_needed(u, 2, f"stage {stage} square for sum")
            dens = [row_sum_of_squares(row, self.plan) for row in u]
            if stage == 1:
                P.probe("8_den1", dens[0])
            inv = self._inverse(dens, lo, hi, f"stage{stage}")
            if stage == 1:
                P.probe("c_inv1", inv[0])
            u = self._refresh_if_needed(u, 4, f"stage {stage} times inverse")
            u = [[F.mul(c, inv[qb]) for c in row] for qb, row in enumerate(u)]
            u = [[F.mul(c, c) for c in row] for row in u]
        return u


def build(prog, scores_grid_values, params):
    """Inputs -> softmax -> outputs on `prog`. scores_grid_values[qb][kb] are
    slot vectors (sim) or None (Cerium). Returns the CeriumSoftmax object."""
    nb = L.N_TOKEN_BLOCKS
    grid = [[prog.input(f"x_q{qb}k{kb}", IN_LEVEL, None if scores_grid_values is None else scores_grid_values[qb][kb])
             for kb in range(nb)] for qb in range(nb)]
    sm = CeriumSoftmax(**params)
    out = sm(grid)
    for qb in range(nb):
        for kb in range(nb):
            prog.output(f"s_q{qb}k{kb}", out[qb][kb])
    return sm
