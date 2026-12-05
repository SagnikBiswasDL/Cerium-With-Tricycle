"""Lawrence's softmax on the simulator must equal the plaintext design, and
its bootstrap counts must not drift silently."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "calibration"))
import bert_ref as R  # noqa: E402
import lawrence_softmax as LS  # noqa: E402

from tricyclic import layout as L
from tricyclic import sim as S
from tricyclic.softmax_lawrence import LawrenceSoftmax

N = 40
HEADS = R.load_lawrence_softmax(5)[2]
BOUNDS = ((0.2, 20.0), (0.0053, 1.6))


def run(degree, mode="normalize_square"):
    rng = np.random.default_rng(0)
    scores = torch.tensor(rng.normal(0, 2, (12, 132, 132)))
    valid = torch.zeros(132, dtype=torch.bool)
    valid[:N] = True
    stage1 = BOUNDS[0] if mode == "normalize_square" else (0.05, 40.0)
    sim = S.Sim()
    grid = [[sim.encrypt(c, level=16) for c in row] for row in L.pack_scores(scores.numpy())]
    out = LawrenceSoftmax(HEADS, N, stage1, BOUNDS[1], degree=degree, mode=mode)(grid)
    got = L.unpack_scores([[c.decrypt().real for c in row] for row in out], 132)
    est = R.lawrence_estimate(scores, HEADS, valid)
    u = R.CA.exp_approx((scores - est) / 4, iterations=6)
    ref = LS.normalize(u, valid, mode, stage1, BOUNDS[1]).numpy()
    sel = np.ix_(range(12), range(N), range(N))
    return got[sel], ref[sel], sim.stats, out[0][0].level()


@pytest.mark.parametrize("degree,expected", [(119, {"b35_2": 10, "b33": 4}), (59, {"b35_2": 12})])
def test_two_stage_matches_plaintext_and_counts(degree, expected):
    got, ref, stats, level = run(degree)
    assert np.allclose(got, ref, atol=1e-10 if degree == 119 else 1e-3)
    assert dict(stats.bootstraps) == expected
    assert level == 10


def test_one_stage_counts():
    got, ref, stats, level = run(119, mode="reciprocal")
    assert np.allclose(got, ref, atol=1e-10)
    assert dict(stats.bootstraps) == {"b35_2": 9, "b33": 2}
