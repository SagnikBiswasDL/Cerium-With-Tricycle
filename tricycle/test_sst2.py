"""Our SST-2 LayerNorm and GELU on the NumPy backend of tricycle.poly.Evaluator."""

import numpy as np
import pytest

from examples.primes import Primes
from tricycle.encoding import decode
from tricycle.kernels import NumpyBackend
from tricycle.matmul import put_encoded
from tricycle.nonlinear import layer_norm
from tricycle.poly import Evaluator
from tricycle import sst2

LIMBS, TOP, ROWS, TOKENS, D = 2, 19, 4, 33, 769


def hidden_blocks(m):
    out = []
    for i in range(ROWS):
        b = np.zeros((1, TOKENS, D))
        b[0, :, :768] = m[TOKENS * i:TOKENS * (i + 1)]
        out.append(put_encoded(b, 1 << 15))
    return out


@pytest.mark.parametrize("layer,kind", [(1, "att"), (10, "out")])
def test_layernorm_matches_reference_and_zeroes_pad(layer, kind):
    lo, hi, newton = sst2.layer_config(layer)["layernorm"][kind]
    rng = np.random.default_rng(0)
    n = 70
    var = np.exp(rng.uniform(np.log(lo * 1.6), np.log(hi / 1.6), n))
    h = rng.normal(0, 1, (n, 768))
    h = (h - h.mean(1, keepdims=True)) / h.std(1, keepdims=True) * np.sqrt(var)[:, None] + rng.normal(0, 1, (n, 1))
    full = np.zeros((132, 768))
    full[:n] = h
    full[n:] = rng.normal(0, 30, (132 - n, 768))       # PAD rows: anything
    gamma, beta = rng.normal(1, 0.2, 768), rng.normal(0, 0.2, 768)
    blocks = hidden_blocks(sst2.PRESCALE * full)
    ev = Evaluator(NumpyBackend({f"x{i}": v for i, v in enumerate(blocks)}), Primes, LIMBS, 28 * LIMBS, "t")
    xs = [ev.input(f"x{i}", TOP, ev.high) for i in range(ROWS)]
    ln = sst2.LayerNorm(layer, kind, sst2.PRESCALE * gamma, sst2.PRESCALE * beta, n)
    out = ln.emit_values(ev, xs)
    got = np.concatenate([decode(np.asarray(out[f"ln_y{i}"].handle), (1, TOKENS, D))[0, :, :768]
                          for i in range(ROWS)])
    want = sst2.PRESCALE * layer_norm(h, gamma, beta)
    assert ev.counts["bootstraps"] == 1 + newton
    assert np.abs(got[n:]).max() < 1e-9
    tol = 1.5e-2 if newton else 2e-3                 # 0.1-prescaled; Newton leaves ~5% at the extreme rows (as calibrated)
    assert np.abs(got[:n] - want).max() < tol


def test_gelu_two_groups():
    layer = 10
    g = sst2.Gelu(layer)
    center, half = g.feature_map()
    rng = np.random.default_rng(1)
    c = 3                                             # column block with outlier features
    feats = np.arange(c * 768, (c + 1) * 768)
    x = center[feats] + half[feats] * rng.uniform(-0.95, 0.95, (TOKENS, 768))
    t = np.zeros((1, TOKENS, D))
    t[0, :, :768] = (x - center[feats]) / half[feats]
    ev = Evaluator(NumpyBackend({"t": put_encoded(t, 1 << 15)}), Primes, LIMBS, 28 * LIMBS, "g")
    y = g.emit(ev, ev.input("t", TOP - 2), c)
    got = decode(np.asarray(y.handle), (1, TOKENS, D))[0]
    err = np.abs(got[:, :768] - sst2.gelu_exact(x))
    out = g.outlier[feats]
    assert out.any()
    assert err[:, ~out].max() < 1e-4 and err[:, out].max() < 0.5
    assert np.abs(got[:, 768]).max() < 1e-9


def lawrence_softmax(S, sm, n):
    """Plaintext Lawrence softmax (normalize_square) with our PAD masking: S is
    (12, 132, 132) with PAD rows and keys 0."""
    from numpy.polynomial import chebyshev as C

    s1 = S.sum(-1, keepdims=True)
    s2 = (S * S).sum(-1, keepdims=True)
    var = s2 / sm.n - (s1 / sm.n) ** 2
    est = s1 / sm.n + sm.K * (sm.a[:12, None, None] + sm.b[:12, None, None] * var)
    real = np.arange(132) < n
    u = (1 + (S - est) / 256) ** 64 * real[None, None, :] * real[None, :, None]

    def poly(lo, hi, t):
        t = np.where(real[None, :, None], t, (lo + hi) / 2)
        return C.chebval((2 * t - lo - hi) / (hi - lo), sm._coeffs("isqrt", lo, hi))

    p = (u * poly(*sm.stage1, (u ** 2).sum(-1, keepdims=True))) ** 2
    return (p * poly(*sm.roots, (p ** 2).sum(-1, keepdims=True))) ** 2


def test_softmax_matches_plaintext_lawrence_and_zeroes_pad():
    layer, n = 1, 40
    rng = np.random.default_rng(2)
    S = rng.normal(0, 1.2, (12, 132, 132)) + rng.normal(0, 0.5, (12, 132, 1))
    real = np.arange(132) < n
    S = S * real[None, None, :] * real[None, :, None]
    sm = sst2.Softmax(layer, n)
    blocks = {}
    for i in range(ROWS):
        for j in range(ROWS):
            b = np.zeros((13, TOKENS, 35))
            b[:12, :, :TOKENS] = S[:, TOKENS * i:TOKENS * (i + 1), TOKENS * j:TOKENS * (j + 1)]
            blocks[f"s{i}{j}"] = put_encoded(b, 1 << 15)
    ev = Evaluator(NumpyBackend(blocks), Primes, LIMBS, 28 * LIMBS, "sm")
    level = 13
    scores = [[ev.input_value(f"s{i}{j}", level, ev.dropped(level, ev.high)) for j in range(ROWS)]
              for i in range(ROWS)]
    out = sm.emit(ev, scores)
    want = lawrence_softmax(S, sm, n)
    worst = 0.0
    for i in range(ROWS):
        for j in range(ROWS):
            got = decode(np.asarray(out[i][j].handle), (13, TOKENS, 35))
            worst = max(worst, np.abs(got[:12, :, :TOKENS] - want[:, TOKENS * i:TOKENS * (i + 1),
                                                                 TOKENS * j:TOKENS * (j + 1)]).max())
            assert np.abs(got[12]).max() < 1e-12 and np.abs(got[:, :, TOKENS:]).max() < 1e-12
            assert out[i][j].level == 8
    assert worst < 1e-9
    assert ev.counts["bootstraps"] == 16 + 2 + 8 + 2 + 2
    exact = np.exp(S - S.max(-1, keepdims=True)) * real[None, None, :]
    exact = exact / exact.sum(-1, keepdims=True) * real[None, :, None]
    assert np.abs(want - exact).max() < 2e-2          # Lawrence's (1 + x/256)^256 and degree 59
