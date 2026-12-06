"""Compile one encrypted non-linear module (case.py) with Cerium.

Run from Cerium/benchmarks/bert_base (bootstrap.py, primes.py, Makefile),
with this repo and cerium_nonlinear/ on PYTHONPATH:
    python <repo>/cerium_nonlinear/program.py --module ln
Writes tnl_<module>/<function>/ for main_<module> and, when the module
bootstraps, Cerium's b33 (bootstrap_32K_33lvl_t1); build with run_aws.sh.
names.json lists the constants, inputs and outputs the graph expects.
"""

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from bootstrap import bootstrap_32K_33lvl_t1_function, configureBootstrapLVL  # noqa: E402
from cerium.compiler import cerium_compile_function  # noqa: E402
from cerium.dsl import CeriumFunction, CeriumProgram  # noqa: E402
from primes import Primes  # noqa: E402

from case import MODULES, build_prog  # noqa: E402

LVL = 52              # as bert_cerium.py main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True, choices=MODULES)
    ap.add_argument("--prefix", default=None)
    ap.add_argument("--vregs", type=int, default=2048)
    args = ap.parse_args()
    prefix = args.prefix or f"tnl_{args.module}/"
    main_name = f"main_{args.module}"
    configureBootstrapLVL(LVL)
    program = CeriumProgram(f"tnl_{args.module}", rns_bit_size=28, num_gpus=1)
    with program:
        if args.module != "micro":
            bootstrap_32K_33lvl_t1_function()
        with CeriumFunction(main_name, 1, 0):
            prog, _, _ = build_prog(args.module, "cerium", primes=Primes)
    print(f"bootstraps: {prog.bootstrap_calls}, constants: {len(prog.consts)}")
    out = Path(prefix)
    out.mkdir(parents=True, exist_ok=True)
    (out / "names.json").write_text(json.dumps({
        "module": args.module, "main": main_name, "bootstraps": prog.bootstrap_calls,
        "constants": sorted(prog.consts), "inputs": sorted(prog.inputs), "outputs": sorted(prog.outputs)}, indent=1))
    for name, f in program.get_functions().items():
        boot = "bootstrap" in name
        print(f"Compiling: {name}", flush=True)
        os.environ["CERIUM_BLOCK_SIZE"] = str(2048 if boot else 1024)
        os.environ["CERIUM_HORIZONTAL_FUSION"] = str(1 if boot else 0)
        cerium_compile_function(f, 1, 4096 if boot else args.vregs, 128, prefix)


if __name__ == "__main__":
    main()
