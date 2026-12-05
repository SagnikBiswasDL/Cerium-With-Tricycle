"""Simulator rules, plus Cerium's own exp and softmax-sum code run through it.

The two ports below copy bert_cerium.py line by line (PlaintextInput ->
sim.plaintext). If the simulator's level/scale rules were wrong, Cerium's
real code would trip them here.
"""

import numpy as np
import pytest

from tricyclic import sim as S
from tricyclic.sim import BreakVector, MakeVector, bootstrap

SCALE = 28


def rand(seed=0, lo=-1, hi=1):
    return np.random.default_rng(seed).uniform(lo, hi, S.SLOTS)


def test_left_rotation_direction():
    s = S.Sim()
    x = s.encrypt(np.arange(S.SLOTS))
    assert (x << 1).decrypt()[0] == 1          # out[i] = x[i + 1]
    assert (x >> 1).decrypt()[0] == S.SLOTS - 1
    assert s.stats.rotation_keys() == {(1, 16), (S.SLOTS - 1, 16)}


def test_rotation_limit():
    x = S.Sim().encrypt(rand())
    with pytest.raises(ValueError):
        x << S.SLOTS


def test_level_and_scale_rules():
    s = S.Sim()
    a = s.encrypt(rand(), level=10)
    b = s.encrypt(rand(1), level=9)
    with pytest.raises(S.LevelError):
        a + b
    with pytest.raises(S.LevelError):
        a * b
    c = (a * a).relinearize().doubleRescale()
    assert (c.level(), c.scale()) == (8, 56)
    with pytest.raises(S.ScaleError):
        (a * a).relinearize() + a                # scale 112 vs 56
    with pytest.raises(ValueError):
        (a * a) << 1                             # not relinearized
    with pytest.raises(S.LevelError):
        x = a
        for _ in range(6):
            x = (x * x).relinearize().doubleRescale()


def test_bootstrap_rules():
    s = S.Sim()
    x = s.encrypt(rand(), level=5)
    y = bootstrap(x, "b35", 14)
    assert (y.level(), y.scale()) == (16, 56)
    with pytest.raises(ValueError):
        bootstrap(x, "b35", 15)
    with pytest.raises(ValueError):
        bootstrap(x, "b35_2", 14)
    v = bootstrap(MakeVector([x, x]), "b35_2", 12)
    assert v.level() == 14
    assert s.stats.bootstraps == {"b35": 1, "b35_2": 1}
    z = bootstrap(s.encrypt(rand() + 1j * rand(1), level=4), "b33", 19)
    assert z.level() == 21 and not z.decrypt().imag.any()


def test_periodic_needs_power_of_two():
    s = S.Sim()
    with pytest.raises(ValueError):
        s.periodic(np.ones(35), 56, 10, 35)
    assert s.periodic(np.ones(128), 56, 10, 128).value.shape == (S.SLOTS,)


# --- Cerium's code through the simulator ---------------------------------------

def cerium_exp(sim, A, outputDepth):
    """bert_cerium.py:265-285, verbatim apart from PlaintextInput."""
    oneBy2N = sim.plaintext(1 / 2**6, 2 * SCALE, A.level())
    x = A * oneBy2N
    x = x.doubleRescale()
    one = sim.plaintext(1.0, x.scale(), x.level())
    x = one + x
    for i in range(5):
        x = x * x
        x = x.relinearize()
        x = x.doubleRescale()
    x = bootstrap(x, "b35", outputDepth)
    bootstrap_sf = sim.plaintext(1.0, 0, x.level())
    x = x * bootstrap_sf
    for _ in range(1):
        x = x * x
        x = x.relinearize()
        x = x.doubleRescale()
    return x


def test_cerium_exp_runs_and_matches_approximation():
    s = S.Sim()
    a = rand(0, -8, 0)
    A = s.encrypt(a, level=14)                 # softmax input 16, after the *forty doubleRescale
    e = cerium_exp(s, A, 11)
    assert (e.level(), e.scale()) == (11, 56)
    expected = (1 + a / 2**6) ** (2**6)        # approximations.exp_approx(x, 6)
    assert np.allclose(e.decrypt().real, expected)
    assert s.stats.bootstraps == {"b35": 1}


def test_cerium_softmax_row_sum_on_cerium_layout():
    """bert_cerium.py:421-438 on Cerium's layout: 128 keys in adjacent slots."""
    s = S.Sim()
    vals = [rand(i, 0, 1) for i in range(2)]
    e = MakeVector([s.encrypt(v, level=11) for v in vals])
    att_mask = MakeVector([s.encrypt(np.ones(S.SLOTS), level=11) for _ in range(2)])
    e = (e * att_mask).relinearize()
    sum_ = e
    for i in range(7):
        sum_ = sum_ + (sum_ << 2**i)
    sum_ = sum_.rescale()
    onepat = np.zeros(128)
    onepat[0] = 1
    one = MakeVector([s.periodic(onepat, 2 * SCALE, sum_.level(), 128) for _ in range(2)])
    sum_ = sum_ * one
    for i in range(7):
        sum_ = sum_ + (sum_ >> 2**i)
    sum_ = sum_.doubleRescale().rescale()
    assert (sum_.level(), sum_.scale()) == (7, 56)
    sum_ = bootstrap(sum_, "b35_2", 12)
    for v, out in zip(vals, BreakVector(sum_)):
        expected = np.repeat(v.reshape(-1, 128).sum(axis=1), 128)
        assert np.allclose(out.decrypt().real, expected)
    # 14 rotation amounts (7 left, 7 right) at two levels
    assert len(s.stats.rotation_keys()) == 14
