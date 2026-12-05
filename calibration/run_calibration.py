"""SST-2 plaintext calibration: value ranges of every non-linear input, and
accuracy of BERT with Cerium's approximations swapped in.

Usage:
  .venv/Scripts/python calibration/run_calibration.py --n 872
Writes calibration/results/<name>.json and prints a summary.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bert_ref as R  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
LAWRENCE_GELU = R.ROOT.parent / "tricycle-sst2-checkpoint" / "configs" / "bert_base_gelu_ranges.txt"


def domain(fn, exact, lo, hi, tol=0.01, n=200001, log=False):
    """Interval around the middle of [lo, hi] where |fn/exact - 1| < tol."""
    xs = np.logspace(np.log10(lo), np.log10(hi), n) if log else np.linspace(lo, hi, n)
    t = torch.tensor(xs, dtype=torch.float64)
    with np.errstate(all="ignore"):
        rel = np.abs(fn(t).numpy() / exact(t).numpy() - 1)
    ok = rel < tol
    mid = len(xs) // 2
    if not ok[mid]:
        return None
    a = mid
    while a > 0 and ok[a - 1]:
        a -= 1
    b = mid
    while b < len(xs) - 1 and ok[b + 1]:
        b += 1
    return float(xs[a]), float(xs[b])


def cerium_domains():
    """Where Cerium's approximations stay within 1% (computed, not assumed)."""
    recip = domain(R.CA.reciprocal_approx_no_exp, lambda x: 1 / x, 1e-3, 1e4, log=True)
    ln = domain(lambda v: R.CA.inv_sqrt(v / 100 + 1e-8) / 10, lambda v: 1 / torch.sqrt(v), 1e-4, 1e6, log=True)
    sign_t = 1.0
    while abs(float(R.CA.sign_approx(torch.tensor(sign_t + 1e-4, dtype=torch.float64))) - 1) < 0.01:
        sign_t += 1e-4
    return {"softmax_reciprocal_rowsum": recip, "layernorm_variance": ln,
            "sign_input_max": sign_t,
            "max_tournament_spread_max": 40 * sign_t,          # max_values on scores/40
            "gelu_input": [3 - 100 * sign_t, 100 * sign_t - 5],  # sign((x+5)/100), sign((x-3)/100)
            "exp6_input_min": -64.0, "exp8_input_min": -256.0}  # (1 + x/2^k) turns negative


def run(tok, model, data, style, approx, probe=None):
    ref = R.BertRef(model, approx, probe)
    preds, logits = [], []
    with torch.no_grad():
        for text in data["sentence"]:
            ids, valid = R.encode(tok, text, style)
            lg = ref.forward(ids, valid)
            logits.append(lg.numpy())
            preds.append(int(lg.argmax()))
    return np.array(preds), np.array(logits)


def valid_range(name, layer, dom):
    """(lo, hi) an approximation accepts for this probe, or None."""
    if name == "exact_row_sum":
        return tuple(dom["softmax_reciprocal_rowsum"])
    if name == "score_spread":
        return (0.0, dom["max_tournament_spread_max"])
    if name == "score_spread_all":
        return (0.0, -dom["exp6_input_min"])
    if name in ("ln_att_var", "ln_out_var"):
        return tuple(dom["layernorm_variance"])
    if name in ("gelu_min", "gelu_max"):
        return tuple(dom["gelu_input"])
    if name == "tanh_in":
        return (-100 * dom["sign_input_max"] + 2.855, 100 * dom["sign_input_max"] - 2.855)
    if name in ("lawrence_row_sum", "lw_stage1"):
        lo, hi, _, _ = R.load_lawrence_softmax(layer)
        return (lo, hi)
    if name in ("lw_stage2", "lw_stage3"):
        lo, hi = map(float, (R.LAWRENCE_CFG / f"layer{layer}.root_bounds").read_text().split())
        return (lo, hi)
    return None


def summarize(probe, dom):
    out = {}
    for (layer, name), vals in sorted(probe.rows.items()):
        v = torch.cat([t.reshape(-1) for t in vals]).numpy()
        row = {"min": float(v.min()), "p001": float(np.quantile(v, 0.001)), "median": float(np.median(v)),
               "p999": float(np.quantile(v, 0.999)), "max": float(v.max())}
        if name == "max_at_pad":
            row["mean"] = float(v.mean())
        rng = valid_range(name, layer, dom)
        if rng is not None:
            row["valid"] = rng
            row["frac_below"] = float(np.mean(v < rng[0]))
            row["frac_above"] = float(np.mean(v > rng[1]))
        out[f"L{layer}.{name}"] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=872)
    ap.add_argument("--name", default="sst2_dev")
    ap.add_argument("--styles", default="cerium,lawrence,masked132")
    ap.add_argument("--skip-cerium", action="store_true")
    ap.add_argument("--lawrence-max-styles", default="lawrence,masked132")
    ap.add_argument("--half", choices=["even", "odd"], help="use only even- or odd-numbered sentences")
    args = ap.parse_args()
    torch.manual_seed(0)
    from datasets import load_dataset
    ds = load_dataset("nyu-mll/glue", "sst2", split="validation")
    idx = list(range(min(args.n, len(ds))))
    if args.half:
        idx = [i for i in idx if i % 2 == (0 if args.half == "even" else 1)]
    data = ds.select(idx)[:]
    labels = np.array(data["label"])
    tok, model = R.load_model()
    res = {"n": len(labels), "model": R.MODEL_ID, "revision": R.REVISION, "domains": cerium_domains()}

    # HF check: our exact forward must match the library's logits.
    hf_err = 0.0
    with torch.no_grad():
        for text in data["sentence"][:20]:
            for style in ("cerium", "lawrence"):
                ids, valid = R.encode(tok, text, style)
                ours = R.BertRef(model).forward(ids, valid)
                hf = model(input_ids=ids[None], attention_mask=valid[None].long()).logits[0]
                hf_err = max(hf_err, float((ours - hf).abs().max()))
    res["hf_max_logit_diff"] = hf_err
    print("HF check, max logit diff:", hf_err, flush=True)

    runs, run_style = {}, {}
    for style in args.styles.split(","):
        t = time.time()
        probe = R.Probe()
        p, lg = run(tok, model, data, style, R.Approx(), probe)
        runs[f"exact_{style}"], run_style[f"exact_{style}"] = (p, lg), style
        res[f"ranges_{style}"] = summarize(probe, res["domains"])
        print(f"exact {style}: acc {np.mean(p == labels):.4f} ({time.time() - t:.0f}s)", flush=True)

    configs = {}
    if not args.skip_cerium:
        configs.update({
            "cerium_all": ("cerium", R.Approx("cerium", "cerium", "cerium", "cerium")),
            "cerium_softmax": ("cerium", R.Approx(softmax="cerium")),
            "cerium_layernorm": ("cerium", R.Approx(layernorm="cerium")),
            "cerium_gelu": ("cerium", R.Approx(gelu="cerium")),
            "cerium_tanh": ("cerium", R.Approx(tanh="cerium")),
        })
    for st in args.lawrence_max_styles.split(","):
        if st:
            configs[f"lawrence_max_softmax_{st}"] = (st, R.Approx(softmax="lawrence_max"))
    for name, (style, ax) in configs.items():
        t = time.time()
        p, lg = run(tok, model, data, style, ax)
        runs[name], run_style[name] = (p, lg), style
        ref_p = runs[f"exact_{style}"][0]
        print(f"{name}: acc {np.mean(p == labels):.4f}, agrees with exact {np.mean(p == ref_p):.4f} "
              f"({time.time() - t:.0f}s)", flush=True)

    res["runs"] = {}
    for name, (p, lg) in runs.items():
        ref_p, ref_lg = runs[f"exact_{run_style[name]}"]
        finite = np.isfinite(lg).all(axis=1)
        err = np.abs(lg - ref_lg).max(axis=1)
        res["runs"][name] = {
            "style": run_style[name],
            "accuracy": float(np.mean(p == labels)),
            "agree_with_exact": float(np.mean(p == ref_p)),
            "nonfinite_sentences": int((~finite).sum()),
            "max_logit_err": float(err[finite].max()) if finite.any() else None,
            "median_logit_err": float(np.median(err[finite])) if finite.any() else None,
        }
    gelu = [list(map(float, l.split())) for l in LAWRENCE_GELU.read_text().splitlines()
            if l.strip() and not l.startswith("#")]
    res["lawrence_gelu_ranges"] = gelu
    res["lawrence_softmax_bounds"] = {i: R.load_lawrence_softmax(i)[:2] + (R.load_lawrence_softmax(i)[3],)
                                      for i in range(1, 13)}
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{args.name}.json"
    path.write_text(json.dumps(res, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
