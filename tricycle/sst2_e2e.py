"""SST-2 end to end on the NumPy backend of the encrypted pipeline.

The 12 encoder layers of ``tricycle.bert_layer`` run as one chain (layer L's
outputs ``out{i}`` are layer L+1's inputs ``x{i}``, never re-read from
PyTorch), then the classifier head: the pooler on the CLS row, tanh (degree
59 on the calibrated interval, ``sst2_config.json``) and the classifier. The
NumPy backend runs the exact operations of the Cerium programs, without
encryption noise: this checks levels, scales and the approximations.

Input: a directory from ``tricycle.export_sst2`` (``layer1..12.npz``,
``head.npz``). Prints each layer's error against PyTorch's hidden state (real
rows), bootstrap counts, the logits and the label.

Usage: python -m tricycle.sst2_e2e DIR [DIR ...]
"""

import sys
import time
from pathlib import Path

import numpy as np

from tricycle import bert_layer as B
from tricycle import sst2
from tricycle.encoding import decode
from tricycle.kernels import NumpyBackend


class Head:
    """Pooler (CLS row) -> tanh -> classifier on the last layer's ``out0`` block (``0.1 y``)."""

    def __init__(self, path):
        z = np.load(path)
        self.raw = {k: z[k] for k in z.files}
        r = self.raw
        lo, hi = sst2.config()["tanh"]
        self.center, self.half = (lo + hi) / 2.0, (hi - lo) / 2.0
        self.coeffs = sst2.cheb_coeffs(np.tanh, lo, hi, sst2.config()["degree"])
        wp = np.zeros((1, B.D, B.D))
        wp[0, :B.HIDDEN, :B.HIDDEN] = 10.0 * r["wp"] / self.half        # input is 0.1 y
        self.wp = wp
        self.bp = B._hidden_bias((r["bp"] - self.center) / self.half)
        wc = np.zeros((1, B.D, B.D))
        wc[0, :B.HIDDEN, :2] = r["wc"]
        self.wc = wc
        bc = np.zeros(B.HIDDEN)
        bc[:2] = r["bc"]
        self.bc = B._hidden_bias(bc)

    def emit(self, ev, x):
        level = x.level - 2
        u = B.ct_pt(ev, "wp", B.plans()["ff1"], [[x]], [[self.wp]], 2, ev.dropped(level))[0][0]
        t = ev.add_vector(u, self.bp, "bp")
        y = ev.chebyshev(t, self.coeffs, -1.0, 1.0, high=True)
        level = y.level - ev.high
        z = B.ct_pt(ev, "wc", B.plans()["ff1"], [[y]], [[self.wc]], ev.high, ev.dropped(level))[0][0]
        return ev.add_vector(z, self.bc, "bc")

    def reference(self, cls):
        r = self.raw
        return np.tanh(cls @ r["wp"] + r["bp"]) @ r["wc"] + r["bc"]


def run(directory, primes):
    d = Path(directory)
    inputs, boots, t0 = None, 0, time.perf_counter()
    for L in range(1, 13):
        w = B.LayerWeights(d / f"layer{L}.npz")
        n = w.n_tokens
        for stage, ev, outs, values in B.run_numpy(w, primes, inputs=inputs):
            boots += ev.counts.get("bootstraps", 0)
        y = np.concatenate([decode(values[o][0], (1, B.TOKENS, B.D))[0, :, :B.HIDDEN] for o in B.OUTPUTS])
        err = np.abs(10 * y[:n] - w.raw["y"][:n])
        print(f"  layer {L:2d}: vs PyTorch real rows max {err.max():.3e}, mean {err.mean():.3e} "
              f"(|y| max {np.abs(w.raw['y'][:n]).max():.1f}); {boots} bootstraps so far; "
              f"{time.perf_counter() - t0:.0f} s", flush=True)
        inputs = {f"x{i}": values[o][0] for i, o in enumerate(B.OUTPUTS)}
    head = Head(d / "head.npz")
    level, scale = B.input_meta(primes)
    ev = B.BootstrapLog(NumpyBackend({"out0": inputs["x0"]}, B.SLOTS), primes, B.LIMBS, 28 * B.LIMBS, "head")
    z = head.emit(ev, ev.input_value("out0", level, scale))
    logits = decode(np.asarray(z.handle), (1, B.TOKENS, B.D))[0, 0, :2]
    cls = 10 * decode(inputs["x0"], (1, B.TOKENS, B.D))[0, 0, :B.HIDDEN]
    plain = head.reference(cls)
    want, label = head.raw["logits"], int(head.raw["label"])
    print(f"  logits {logits} (head on our CLS in float64 {plain}); PyTorch {want}; label {label}; "
          f"predicted {int(np.argmax(logits))}, PyTorch {int(np.argmax(want))}; {boots} bootstraps")
    return logits, want, label


def main(dirs):
    from examples.primes import Primes

    agree = 0
    for d in dirs:
        print(d, flush=True)
        logits, want, _ = run(d, Primes)
        agree += int(np.argmax(logits) == np.argmax(want))
    print(f"agreement with PyTorch: {agree}/{len(dirs)}")


if __name__ == "__main__":
    main(sys.argv[1:])
