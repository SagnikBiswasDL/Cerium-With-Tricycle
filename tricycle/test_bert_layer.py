from pathlib import Path

import numpy as np
import pytest

from examples.primes import Primes
from tricycle.bert_layer import HIDDEN, OUTPUTS, TOKENS, D, LayerWeights, reference, run_numpy
from tricycle.encoding import decode

# 132 tokens of SST-2 validation sentences, no PAD: python -m tricycle.export_sst2 --concat 0 data/sst2_cat0
WEIGHTS = Path(__file__).resolve().parents[1] / "data" / "sst2_cat0" / "layer1.npz"


@pytest.mark.skipif(not WEIGHTS.is_file(), reason="run tricycle.export_sst2 --concat 0 data/sst2_cat0 first")
def test_layer_chain_matches_pytorch():
    weights = LayerWeights(WEIGHTS)
    assert np.max(np.abs(reference(weights.raw)["y2"] - weights.raw["y"])) < 1e-10
    boots = 0
    for _, ev, _, values in run_numpy(weights, Primes):
        boots += ev.counts.get("bootstraps", 0)
    out = np.concatenate([decode(values[n][0], (1, TOKENS, D))[0, :, :HIDDEN] for n in OUTPUTS])
    assert boots == 48
    assert np.max(np.abs(10 * out - weights.raw["y"])) < 2e-2
