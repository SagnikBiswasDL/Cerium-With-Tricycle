"""Test cases for the encrypted LayerNorm, GELU, tanh modules and the micro-tests.

numpy only, so the same code runs locally and on the GPU machine. Inputs are
synthetic and seeded (accuracy on SST-2 is settled in plaintext by
calibration/nonlinear_test.py); the GPU result is checked against the
simulator build of the same program, which uses the exact polynomials.
Intervals are the fitted ones for layer 10 (the widest), from
calibration/results/nonlinear_test.json.

Modules:
  ln         LayerNorm, 4 hidden ciphertexts at level 16, 1 b33
  ln_newton  same with one Newton step (L10/L11 output LayerNorm), 2 b33
  gelu       16 FF1-output ciphertexts at level 19, two feature groups
  tanh       1 ciphertext at level 21
  micro      rotation, conjugation and x i noise at nominal 56 vs 112
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tricyclic import fhe as F  # noqa: E402
from tricyclic import layout as L  # noqa: E402
from tricyclic import nonlinear_cerium as N  # noqa: E402

MODULES = ("ln", "ln_newton", "gelu", "tanh", "micro")
N_TOKENS = 121                    # all 4 token blocks carry data
LN_L10_OUT = (0.47039526195939313, 2715.449286929814)
LN_L10_ATT = None                 # filled from the variance of the case
GELU_L10 = ((-10.9, 9.7), (-60.1, 104.3))
GELU_WIDE = [828, 2184, 2189, 2958]      # some of layer 10's outlier features
TANH_BOUND = 21.74919540327709


def _hidden(rng, var_lo, var_hi):
    """Hidden states whose row variances span [var_lo, var_hi] (log-uniform)."""
    x = rng.normal(0, 1, (N_TOKENS, 768))
    x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
    std = np.exp(rng.uniform(np.log(var_lo), np.log(var_hi), (N_TOKENS, 1))) ** 0.5
    return x * std + rng.normal(0, 0.5, (N_TOKENS, 1))


def make(module, seed=0):
    """Returns (inputs: name -> (level, slots), build(prog, handles) -> outputs dict, reference dict)."""
    rng = np.random.default_rng(seed)
    if module in ("ln", "ln_newton"):
        lo, hi = LN_L10_OUT if module == "ln_newton" else (0.2, 40.0)
        x = _hidden(rng, lo * 1.5, hi / 1.5)
        gamma, beta = rng.normal(1, 0.2, 768), rng.normal(0, 0.2, 768)
        ln = N.LayerNorm(gamma, beta, lo, hi, N_TOKENS, newton=int(module == "ln_newton"))
        inputs = {f"x{b}": (F.B35_OUT_LEVEL, v) for b, v in enumerate(L.pack_hidden(x))}
        mu, var = x.mean(1, keepdims=True), x.var(1, keepdims=True)
        ref = (x - mu) / np.sqrt(var + 1e-12) * gamma + beta

        def build(prog, h):
            return {f"y{b}": o for b, o in enumerate(ln([h[f"x{b}"] for b in range(4)]))}

        def check(out):
            got = np.concatenate([L.decode(np.real(out[f"y{b}"]), L.HIDDEN)[0] for b in range(4)])
            return {"max_err_vs_exact": float(np.abs(got[:N_TOKENS, :768] - ref).max()),
                    "pad_rows_max": float(np.abs(got[N_TOKENS:]).max())}
        return inputs, build, check
    if module == "gelu":
        wide = np.zeros(3072, bool)
        wide[GELU_WIDE] = True
        groups = [(~wide, *GELU_L10[0]), (wide, *GELU_L10[1])]
        g = N.Gelu(groups)
        x = rng.uniform(GELU_L10[0][0] * 0.95, GELU_L10[0][1] * 0.95, (N_TOKENS, 3072))
        x[:, wide] = rng.uniform(GELU_L10[1][0] * 0.9, GELU_L10[1][1] * 0.9, (N_TOKENS, wide.sum()))
        inputs, refs = {}, {}
        for c in range(4):
            blocks = L.pack_hidden(x[:, c * 768:(c + 1) * 768])
            for b in range(4):
                inputs[f"t{b}_{c}"] = (g.in_level, N.gelu_input(blocks[b], c, groups))
                refs[(b, c)] = N.gelu_exact(blocks[b])

        def build(prog, h):
            out = g([[h[f"t{b}_{c}"] for c in range(4)] for b in range(4)])
            return {f"g{b}_{c}": out[b][c] for b in range(4) for c in range(4)}

        def check(out):
            lay = np.zeros(F.SLOTS, bool)
            lay[:N.NSLOT] = N.IDX[2] < 768
            errs = []
            for (b, c), r in refs.items():
                cols = np.zeros(F.SLOTS, bool)
                cols[:N.NSLOT] = wide[c * 768 + np.minimum(N.IDX[2], 767)] & lay[:N.NSLOT]
                e = np.abs(np.real(out[f"g{b}_{c}"]) - r)
                errs.append((e[lay & ~cols].max(), e[cols].max(initial=0)))
            return {"max_err_common": float(max(a for a, _ in errs)), "max_err_wide": float(max(b for _, b in errs))}
        return inputs, build, check
    if module == "tanh":
        tanh = N.Tanh(TANH_BOUND)
        x = rng.uniform(-TANH_BOUND * 0.95, TANH_BOUND * 0.95, F.SLOTS)
        inputs = {"t": (F.B33_OUT_LEVEL, x / TANH_BOUND)}

        def build(prog, h):
            return {"y": tanh(h["t"])}

        def check(out):
            return {"max_err_vs_exact": float(np.abs(np.real(out["y"]) - np.tanh(x)).max())}
        return inputs, build, check
    if module == "micro":
        x = rng.uniform(-1, 1, F.SLOTS) + 1j * rng.uniform(-1, 1, F.SLOTS)
        inputs = {"x": (F.B35_OUT_LEVEL, x)}
        expect = {"rot56": np.roll(x, -1), "rot112": np.roll(x, -1), "conj56": np.conj(x),
                  "conj112": np.conj(x), "times_i": 1j * x, "copy": x}

        def build(prog, h):
            a = h["x"]
            one = a.mul_const_raw(1.0, "one")                     # nominal 112, rescaled after
            return {"copy": one.dr(), "rot56": (a << 1).mul_const(1.0, "one"), "rot112": (one << 1).dr(),
                    "conj56": a.conj().mul_const(1.0, "one"), "conj112": one.conj().dr(),
                    "times_i": a.mul_const(1j, "i")}

        def check(out):
            return {f"err_{k}": float(np.abs(out[k] - v).max()) for k, v in expect.items()}
        return inputs, build, check
    raise ValueError(module)


def build_prog(module, backend, primes=None, seed=0):
    inputs, build, check = make(module, seed)
    prog = F.Prog(backend, primes=primes)
    h = {n: prog.input(n, lvl, v if backend == "sim" else None) for n, (lvl, v) in inputs.items()}
    outs = build(prog, h)
    for n, e in outs.items():
        prog.output(n, e)
    return prog, inputs, check


if __name__ == "__main__":
    import json
    for m in sys.argv[1:] or MODULES:
        prog, inputs, check = build_prog(m, "sim")
        st = prog.sim.stats.summary()
        res = check(prog.sim_outputs)
        res.update(bootstraps=prog.bootstrap_calls, ct_mults=st["ct_mults"], rotations=st["rotations"],
                   rotation_keys=st["rotation_keys"], constants=len(prog.consts),
                   vector_constants=sum(1 for v, _ in prog.consts.values() if np.ndim(v) and np.size(v) > 1))
        print(m, json.dumps(res))
