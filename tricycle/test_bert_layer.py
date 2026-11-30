from pathlib import Path

import numpy as np
import pytest

from examples.primes import Primes
from tricycle.bert_layer import HIDDEN, OUTPUTS, TOKENS, D, LayerWeights, reference, run_numpy
from tricycle.encoding import decode

WEIGHTS = Path(__file__).resolve().parents[1] / "data" / "bert_base_sst2_layer1.npz"


@pytest.mark.skipif(not WEIGHTS.is_file(), reason="run tricycle.export_bert_layer first")
def test_layer_chain_matches_pytorch():
    weights = LayerWeights(WEIGHTS)
    assert np.max(np.abs(reference(weights.raw)["y2"] - weights.raw["y"])) < 1e-10
    boots = 0
    for _, ev, _, values in run_numpy(weights, Primes):
        boots += ev.counts.get("bootstraps", 0)
    out = np.concatenate([decode(values[n][0], (1, TOKENS, D))[0, :, :HIDDEN] for n in OUTPUTS])
    assert boots == 46
    assert np.max(np.abs(10 * out - weights.raw["y"])) < 2e-2
