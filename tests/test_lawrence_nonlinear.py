"""Chebyshev GELU / 1/sqrt / tanh used by the plaintext calibration, and the
readers of Lawrence's GELU and LayerNorm configs."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "calibration"))
import lawrence_nonlinear as LN  # noqa: E402


def test_gelu_degree_59_on_a_narrow_interval_is_accurate():
    assert LN.max_error("gelu", -12, 20, 59) < 1e-4
    assert LN.max_error("gelu", -30, 30, 119) < 1e-4


def test_poly_counts_inputs_outside_the_interval():
    x = torch.tensor([-31.0, -30.0, 0.0, 30.0, 30.5])
    y, out = LN.poly("tanh", -30, 30, 59, x)
    assert out == 2
    assert abs(float(y[2])) < 1e-6


def test_gelu_groups_use_their_own_interval():
    mask = np.zeros(LN.D_FF, bool)
    mask[:3] = True
    groups = [(~mask, -10.0, 10.0), (mask, -100.0, 100.0)]
    x = torch.zeros(2, LN.D_FF, dtype=torch.float64)
    x[:, :3] = 50.0                                  # inside the wide group only
    y, out = LN.gelu(x, groups, 59)
    assert out == 0
    assert torch.allclose(y[:, :3], torch.full((2, 3), 50.0, dtype=torch.float64), atol=0.5)


def test_newton_step_squares_the_relative_error():
    lo, hi = 0.47, 2715.0                            # L10 output LayerNorm, fitted
    v = torch.from_numpy(np.geomspace(lo, hi, 2001))
    exact = v ** -0.5
    errs = []
    for steps in (0, 1, 2):
        y, _ = LN.inv_sqrt(v, lo, hi, steps, 59)
        errs.append(float(((y - exact).abs() / exact).max()))
    assert errs[0] > 0.05
    assert errs[1] < 1.6 * errs[0] ** 2              # e -> 1.5 e^2: 0.198 -> 0.055 -> 0.0045
    assert errs[2] < 1.6 * errs[1] ** 2 and errs[2] < 1e-2


def test_lawrence_configs():
    g = LN.lawrence_gelu_cfg()
    assert g[1] == [(g[1][0][0], -30.0, 30.0)] and g[1][0][0].all()
    assert int(g[10][1][0].sum()) == 4 and int(g[11][1][0].sum()) == 2
    assert (g[10][1][1], g[10][1][2]) == (-50.0, 100.0)
    ln = LN.lawrence_ln_cfg()
    assert ln[(1, "att")] == (0.1, 10.0, False)
    lo, hi, _ = ln[(10, "out")]                      # bounds / s^2 with s = 1/6
    assert lo == pytest.approx(0.015 * 36) and hi == pytest.approx(55.42562584220407 * 36)
