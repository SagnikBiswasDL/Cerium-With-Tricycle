"""One test case: load the saved scores, build the softmax program on a
backend, and compare decrypted outputs with the references. numpy only, so
the same code runs locally and on the GPU machine."""

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tricyclic import fhe as F  # noqa: E402
from tricyclic import layout as L  # noqa: E402
from tricyclic.softmax_cerium import build  # noqa: E402

N_BLOCKS = L.N_TOKEN_BLOCKS


def load(path):
    z = np.load(path)
    roots = tuple(z["roots"]) if z["roots"].shape else None
    params = dict(heads=[tuple(h) for h in z["heads"]], n_tokens=int(z["n_tokens"]),
                  stage1=tuple(z["stage1"]), roots=roots, degree=int(z["degree"]), mode=str(z["mode"]))
    params["headroom"] = float(os.environ.get("TSM_HEADROOM", "8"))     # bootstrap divisor headroom
    return z, params


def input_values(z):
    """Packed score slots per input name: x_q{qb}k{kb}."""
    grid = L.pack_scores(z["scores"])
    return {f"x_q{qb}k{kb}": grid[qb][kb] for qb in range(N_BLOCKS) for kb in range(N_BLOCKS)}


def build_sim(z, params, primes=None, probes=False):
    """Sim build: gives the constants (runner raw inputs), output scales and expected slots."""
    prog = F.Prog("sim", primes=primes, probes=probes)
    vals = input_values(z)
    grid = [[vals[f"x_q{qb}k{kb}"] for kb in range(N_BLOCKS)] for qb in range(N_BLOCKS)]
    sm = build(prog, grid, params)
    return prog, sm


def compare(z, outputs):
    """outputs: name -> decrypted slots. Errors on real (head, query, key) entries."""
    got = L.unpack_scores([[np.real(outputs[f"s_q{qb}k{kb}"]) for kb in range(N_BLOCKS)]
                           for qb in range(N_BLOCKS)], 132)
    rows = z["key_valid"].astype(bool)
    sel = np.ix_(range(12), rows, rows)
    return {
        "max_err_vs_design": float(np.abs(got[sel] - z["ref_design"][sel]).max()),
        "max_err_vs_exact": float(np.abs(got[sel] - z["ref_exact"][sel]).max()),
        "row_sum_err_max": float(np.abs(got[sel].sum(-1) - 1).max()),
        "pad_max": float(max(np.abs(got[:, ~rows, :]).max(initial=0), np.abs(got[:, :, ~rows]).max(initial=0))),
        "argmax_agree": float(np.mean(got[sel].argmax(-1) == z["ref_exact"][sel].argmax(-1))),
    }


if __name__ == "__main__":
    import json
    for p in sys.argv[1:]:
        z, params = load(p)
        prog, sm = build_sim(z, params)
        res = compare(z, prog.sim_outputs)
        st = prog.sim.stats
        res.update(bootstraps=prog.bootstrap_calls, events=sm.events,
                   peak_over_bound=max(r for _, r in prog.bootstrap_peaks),
                   out_level=prog.sim_outputs and None, ct_mults=st.ct_mults,
                   rotation_keys=len(st.rotation_keys()), constants=len(prog.consts),
                   vector_constants=sum(1 for v, _ in prog.consts.values() if np.ndim(v) and np.size(v) > 1))
        print(Path(p).name, json.dumps(res))
