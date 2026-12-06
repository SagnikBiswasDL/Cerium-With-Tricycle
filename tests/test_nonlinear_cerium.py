"""Encrypted LayerNorm, GELU and tanh on the simulator: values, levels, bootstraps."""

import numpy as np
import pytest

from tricyclic import fhe as F
from tricyclic import layout as L
from tricyclic import nonlinear_cerium as N


def layernorm_ref(x, gamma, beta, eps=1e-12):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * gamma + beta


def run_ln(newton, n_tokens=60, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0.3, 1.0, (n_tokens, 768)) * rng.uniform(0.5, 2.0, (n_tokens, 1))
    gamma, beta = rng.normal(1, 0.1, 768), rng.normal(0, 0.1, 768)
    var = x.var(-1)
    lo, hi = var.min() / 1.5, var.max() * 1.5
    prog = F.Prog("sim")
    xs = [prog.input(f"x{b}", F.B35_OUT_LEVEL, v) for b, v in enumerate(L.pack_hidden(x))]
    out = N.LayerNorm(gamma, beta, lo, hi, n_tokens, newton=newton)(xs)
    got = np.concatenate([L.decode(o.h.decrypt().real, L.HIDDEN)[0] for o in out])
    return prog, out, got, layernorm_ref(x, gamma, beta), n_tokens


@pytest.mark.parametrize("newton,level,calls", [(0, 3, 1), (1, 8, 2)])
def test_layernorm(newton, level, calls):
    prog, out, got, ref, n = run_ln(newton)
    assert [o.level() for o in out] == [level] * 4
    assert prog.bootstrap_calls == {"b33": calls}
    assert np.abs(got[:n, :768] - ref).max() < 1e-3
    assert np.abs(got[n:]).max() < 1e-9            # PAD rows zero
    assert np.abs(got[:, 768]).max() < 1e-9         # pad feature zero


def test_gelu_slotwise_groups():
    rng = np.random.default_rng(1)
    wide = np.zeros(3072, bool)
    wide[[5, 800, 2000]] = True
    groups = [(~wide, -12.0, 10.0), (wide, -60.0, 100.0)]
    x = rng.uniform(-11.5, 9.5, (40, 3072))
    x[:, wide] = rng.uniform(-55, 95, (40, 3))
    gelu = N.Gelu(groups)
    prog = F.Prog("sim")
    ts, refs = [], []
    for c in range(4):
        slots = L.pack_hidden(x[:, c * 768:(c + 1) * 768])[0]
        ts.append(prog.input(f"t{c}", gelu.in_level, N.gelu_input(slots, c, groups)))
        refs.append(L.decode(N.gelu_exact(slots), L.HIDDEN)[0][:40, :768])
    out = gelu([ts])[0]
    assert [o.level() for o in out] == [5] * 4
    assert not prog.bootstrap_calls
    for c in range(4):
        got = L.decode(out[c].h.decrypt().real, L.HIDDEN)[0]
        err = np.abs(got[:40, :768] - refs[c])
        cols = wide[c * 768:(c + 1) * 768]
        assert err[:, ~cols].max() < 1e-4 and err[:, cols].max(initial=0) < 0.5
        assert np.abs(got[:, 768]).max() < 1e-12     # pad feature: coefficients 0


def test_tanh():
    b = 21.75
    x = np.linspace(-20, 20, F.SLOTS)
    prog = F.Prog("sim")
    t = prog.input("t", F.B33_OUT_LEVEL, x / b)
    out = N.Tanh(b)(t)
    assert out.level() == 7
    assert np.abs(out.h.decrypt().real - np.tanh(x)).max() < 0.02
