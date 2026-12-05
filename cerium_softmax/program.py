"""Compile Lawrence's softmax (tricyclic layout) with Cerium.

Run from Cerium/benchmarks/bert_base (for bootstrap.py, primes.py and the
Makefile), with this repo and cerium_softmax/ on PYTHONPATH:
    python <repo>/cerium_softmax/program.py --case <repo>/cerium_softmax/inputs/s1_L5_d59.npz
Writes tsm_outputs/<function>/ for main_tsm and the b35 bootstrap; build the
CUDA libraries afterwards with run_aws.sh (make, as make_bert.sh does).

The graph depends only on the degree, the mode and which constants coincide;
values (scores, masks, coefficients) are supplied by the runner, so one
compile serves every case with the same structure. names.json lists the
constants the compiled graph expects; the runner checks each case against it.
"""

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from bootstrap import bootstrap_32K_35lvl_t1_vec_function, configureBootstrapLVL  # noqa: E402
from cerium.compiler import cerium_compile_function  # noqa: E402
from cerium.dsl import CeriumFunction, CeriumProgram  # noqa: E402
from primes import Primes  # noqa: E402

from case import load  # noqa: E402
from tricyclic import fhe as F  # noqa: E402
from tricyclic.softmax_cerium import build  # noqa: E402

LVL = 52              # as bert_cerium.py main
MAIN = "main_tsm"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--prefix", default="tsm_outputs/")
    ap.add_argument("--vregs", type=int, default=2048)
    ap.add_argument("--probes", action="store_true", help="also output intermediate values")
    args = ap.parse_args()
    configureBootstrapLVL(LVL)
    z, params = load(args.case)
    program = CeriumProgram("tsm", rns_bit_size=28, num_gpus=1)
    with program:
        bootstrap_32K_35lvl_t1_vec_function()
        with CeriumFunction(MAIN, 1, 0):
            prog = F.Prog("cerium", primes=Primes, probes=args.probes)
            sm = build(prog, None, params)
    print(f"bootstraps: {prog.bootstrap_calls}, constants: {len(prog.consts)}, events: {sm.events}")
    out = Path(args.prefix)
    out.mkdir(parents=True, exist_ok=True)
    (out / "names.json").write_text(json.dumps({
        "case": Path(args.case).name, "probes": args.probes, "params": {k: v for k, v in params.items() if k in ("degree", "mode")},
        "constants": sorted(prog.consts), "inputs": sorted(prog.inputs), "outputs": sorted(prog.outputs)}, indent=1))
    settings = {"bootstrap": (2048, 4096, 1), MAIN: (1024, args.vregs, 0)}
    for name, f in program.get_functions().items():
        block, vregs, fusion = settings["bootstrap"] if "bootstrap" in name else settings[MAIN]
        print(f"Compiling: {name}", flush=True)
        os.environ["CERIUM_BLOCK_SIZE"] = str(block)
        os.environ["CERIUM_HORIZONTAL_FUSION"] = str(fusion)
        cerium_compile_function(f, 1, vregs, 128, args.prefix)


if __name__ == "__main__":
    main()
