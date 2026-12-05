import math

import numpy as np
import pytest
from numpy.polynomial import chebyshev as C

from tricyclic import fhe as F
from tricyclic.softmax_lawrence import _cheb


def test_primes_load():
    p = F.load_primes()
    assert len(p) == 64 and all(27 < math.log2(q) < 28 for q in p)


def test_numeric_scale_follows_rescales():
    prog = F.Prog("sim")
    x = prog.input("x", 16, np.ones(F.SLOTS))
    y = F.mul(x, x)
    assert y.level() == 14
    assert F._same(y.s, x.s ** 2 / (prog.primes[15] * prog.primes[14]))


def test_add_with_different_numeric_scales_is_refused():
    prog = F.Prog("sim")
    x = prog.input("x", 16, np.ones(F.SLOTS))
    a = x.mul_const(2.0, "a")                         # keeps scale
    b = x.mul_const(3.0, "b", out_scale=x.s * 1.001)  # same nominal, other numeric
    with pytest.raises(F.ScaleMismatch):
        a + b


@pytest.mark.parametrize("degree", [27, 59, 119])
def test_chebyshev_exact_and_depth(degree):
    prog = F.Prog("sim")
    t = np.random.default_rng(1).uniform(-1, 1, F.SLOTS)
    x = prog.input("t", 18, t)
    c = _cheb(0.1, 20.0, degree) * (1 + 0.5j)
    basis = F.ChebBasis(x, degree, "p")
    level = x.level() - 2 * F.cheb_depth(degree)
    y = F.cheb_eval(basis, c, level, prog.canon(16) / 2 ** 13, "p")
    assert y.level() == level
    assert np.abs(y.h.decrypt() - C.chebval(t, c)).max() < 1e-12


def test_b35_2_packs_real_and_imaginary():
    prog = F.Prog("sim")
    rng = np.random.default_rng(2)
    va, vb = rng.normal(size=F.SLOTS), rng.normal(size=F.SLOTS)
    a = prog.input("a", 6, va).mul_const(1.0, "one")
    b = prog.input("b", 6, vb).mul_const(1j, "i")     # caller multiplies by i
    D = 2.0 ** 12
    a = a.mul_const(1.0, "s", out_scale=prog.canon(16) / D)
    b = b.mul_const(1.0, "s", out_scale=prog.canon(16) / D)
    fa, fb = prog.bootstrap2(a, b, D, bound=8)
    assert fa.level() == fb.level() == 16 and F._same(fa.s, prog.canon(16))
    assert np.allclose(fa.h.decrypt(), va) and np.allclose(fb.h.decrypt(), vb)
    assert prog.bootstrap_calls == {"b35_2": 1}


def test_constants_shared_and_runner_format():
    prog = F.Prog("sim")
    x = prog.input("x", 16, np.ones(F.SLOTS))
    x.mul_const(0.5, "half")
    x.mul_const(0.5, "half")
    x.mul_const(0.5j, "half_i")
    assert len(prog.consts) == 2
    v, s = prog.consts["half_i_L16_n56_0"]
    assert isinstance(v, np.ndarray) and v.shape == (1,) and v[0] == 0.5j


def test_bootstrap_over_bound_is_refused():
    prog = F.Prog("sim")
    v = np.zeros(F.SLOTS)
    v[7] = 3.0
    a = prog.input("a", 6, v).mul_const(1.0, "s", out_scale=prog.canon(16) / 2 ** 13)
    with pytest.raises(F.BootstrapRangeError):
        prog.bootstrap2(a, a, 2 ** 13, bound=2)
