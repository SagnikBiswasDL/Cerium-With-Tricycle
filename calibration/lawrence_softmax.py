"""Lawrence's SST-2 softmax normalization with his actual polynomials.

Ports from tricycle-sst2-checkpoint (577411f):
- Chebyshev coefficients: EvalChebyshevCoefficientsCustom (chebyshev_heaan.cpp:646),
  degree 119, interpolating f over [lo, hi] (the input is first mapped to
  [-1, 1] by 2/(hi-lo) and -(hi+lo)/(hi-lo), nonlinear_heaan.cpp:2390-2400).
  Evaluated with the C++ convention c0 * 0.5.
- 1/x: inverse_precomp (nonlinear_heaan.cpp:1609); 1/sqrt(x): inverse_sqrt_preprocess (:1001).
- Normalization flow per layer mode (nonlinear_heaan.cpp:2517-2590):
  u = (1 + z/256)^64 = exp(z/4) before the last two squarings.
    reciprocal:            out = u^4 * P_inv[lo,hi](sum u^4)
    normalize_square:      p = (u * P_isqrt[lo,hi](sum u^2))^2
                           out = (p * P_isqrt[roots](sum p^2))^2
    reciprocal_two_roots:  r = P_inv[lo,hi](sum u);  C = sum(u^2) * r^2
                           p = (u * r * P_isqrt[roots](C))^2
                           out = (p * P_isqrt[roots](sum p^2))^2
Out-of-range inputs are evaluated anyway, as encrypted evaluation would.
"""

from functools import lru_cache

import numpy as np
import torch
from numpy.polynomial import chebyshev as C

DEGREE = 119


def cheb_coeffs(f, a, b, degree=DEGREE):
    n = degree + 1
    k = np.arange(n)
    x = np.cos(np.pi / n * (k + 0.5)) * 0.5 * (b - a) + 0.5 * (b + a)
    fx = f(x)
    c = np.array([2.0 / n * np.sum(fx * np.cos(np.pi / n * i * (k + 0.5))) for i in range(n)])
    c[0] *= 0.5                                   # C++ adds coefficients[0] * 0.5
    return c


@lru_cache(maxsize=None)
def _poly(kind, a, b, degree):
    f = (lambda t: 1.0 / t) if kind == "inv" else (lambda t: t ** -0.5)
    return cheb_coeffs(f, a, b, degree)


def poly_eval(kind, a, b, t):
    """Lawrence's approximation of 1/t or 1/sqrt(t) on [a, b], at t (tensor).

    Degree is the module-level DEGREE (119, as Lawrence), read at call time.
    """
    c = _poly(kind, float(a), float(b), DEGREE)
    u = (2 * t.double() - (a + b)) / (b - a)
    with np.errstate(all="ignore"):
        return torch.from_numpy(C.chebval(u.numpy(), c))


def normalize(u, key_valid, mode, stage1, roots, out_of_range=None):
    """Softmax from u = exp(z/4) (masked), with Lawrence's polynomials.

    stage1, roots: (lo, hi). If `out_of_range` is a list, appends, per stage,
    the fraction of rows whose polynomial input fell outside its bounds.
    """
    def check(x, lo, hi):
        if out_of_range is not None:
            out_of_range.append(float(((x < lo) | (x > hi)).double().mean()))

    u = u * key_valid
    lo, hi = stage1
    if mode == "reciprocal":
        e = u ** 4
        s = e.sum(-1, keepdim=True)
        check(s, lo, hi)
        return e * poly_eval("inv", lo, hi, s)
    if mode == "normalize_square":
        s1 = (u ** 2).sum(-1, keepdim=True)
        check(s1, lo, hi)
        p = (u * poly_eval("isqrt", lo, hi, s1)) ** 2
        s2 = (p ** 2).sum(-1, keepdim=True)
        check(s2, *roots)
        return (p * poly_eval("isqrt", *roots, s2)) ** 2
    if mode == "reciprocal_two_roots":
        d = u.sum(-1, keepdim=True)
        check(d, lo, hi)
        r = poly_eval("inv", lo, hi, d)
        c = (u ** 2).sum(-1, keepdim=True) * r ** 2
        check(c, *roots)
        p = (u * r * poly_eval("isqrt", *roots, c)) ** 2
        s = (p ** 2).sum(-1, keepdim=True)
        check(s, *roots)
        return (p * poly_eval("isqrt", *roots, s)) ** 2
    raise ValueError(mode)


def max_rel_error(kind, a, b, n=20001):
    t = torch.from_numpy(np.geomspace(a, b, n))
    exact = 1 / t if kind == "inv" else t ** -0.5
    return float(((poly_eval(kind, a, b, t) - exact).abs() / exact).max())
