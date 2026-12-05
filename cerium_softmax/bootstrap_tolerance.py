"""How far does one oversized slot spread through a Cerium b35_2 bootstrap?

One b35_2 call, set up as the softmax's polynomial bootstrap (divisor
D = 2^13, stated bound 2): input a = uniform values in [-1, 1] on every slot
except one slot set to v; input b (the x i half) = uniform in [-1, 1]. For
each v, decrypt both outputs and report the error at the outlier slot and the
largest error on all other slots. Tells whether an out-of-range softmax row
spoils only itself or the whole bootstrap.

Run from Cerium/benchmarks/bert_base, like program.py / runner.py:
    python bootstrap_tolerance.py compile
    python bootstrap_tolerance.py run [--values 1 2 4 ...]
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from tricyclic import fhe as F  # noqa: E402

PREFIX = "tol_outputs/"
MAIN = "main_tol"
LVL = 52
D = 2.0 ** 13
IN_LEVEL = 4
OUTLIER_SLOT = 1234


def build(prog, a=None, b=None):
    xa = prog.input("a", IN_LEVEL, a)
    xb = prog.input("b", IN_LEVEL, b)
    s_in = prog.canon(F.B35_OUT_LEVEL) / D
    ya = xa.mul_const(1.0, "one", out_scale=s_in)
    yb = xb.mul_const(1j, "i", out_scale=s_in)
    fa, fb = prog.bootstrap2(ya, yb, D, bound=2.0, site="tolerance")
    prog.output("za", fa)
    prog.output("zb", fb)


def do_compile():
    from bootstrap import bootstrap_32K_35lvl_t1_vec_function, configureBootstrapLVL
    from cerium.compiler import cerium_compile_function
    from cerium.dsl import CeriumFunction, CeriumProgram
    from primes import Primes
    configureBootstrapLVL(LVL)
    program = CeriumProgram("tol", rns_bit_size=28, num_gpus=1)
    with program:
        bootstrap_32K_35lvl_t1_vec_function()
        with CeriumFunction(MAIN, 1, 0):
            build(F.Prog("cerium", primes=Primes))
    for name, f in program.get_functions().items():
        if "bootstrap" in name:
            continue                      # reuse BERT's compiled bootstrap
        os.environ["CERIUM_BLOCK_SIZE"] = "1024"
        os.environ["CERIUM_HORIZONTAL_FUSION"] = "0"
        cerium_compile_function(f, 1, 256, 128, PREFIX)


def do_run(values):
    import cerium.runtime as runtime
    from bootstrap import configureBootstrapLVL, get_bootstrap_runner_inputs
    from primes import Primes
    from runner import secret_key
    rng = np.random.default_rng(0)
    a0 = rng.uniform(-1, 1, F.SLOTS)
    b0 = rng.uniform(-1, 1, F.SLOTS)
    configureBootstrapLVL(LVL)
    boot = get_bootstrap_runner_inputs("b35", 14)
    r = random.Random(10)
    sk, ek = secret_key(r, F.SLOTS, 32768), secret_key(r, F.SLOTS, 32)
    seed = [0, 1, 2, 3, 4, 5, 6, 7]
    context = runtime.Context(F.SLOTS, Primes)
    enc_ctx = runtime.CKKSEncryptorContext(context, sk, ek, seed)
    encryptor = runtime.CKKSEncryptor(enc_ctx, seed)
    gen = runtime.IOGenerator(context)
    compiled = Path(PREFIX) / "compiled"
    results = []
    program = functions = None
    for k, v in enumerate(values):
        a = a0.copy()
        a[OUTLIER_SLOT] = v
        sprog = F.Prog("sim", primes=Primes, strict=False)
        build(sprog, a, b0)
        raw = dict(boot)
        raw.update(sprog.consts)
        raw.update({"a": (a, sprog.inputs["a"]), "b": (b0, sprog.inputs["b"])})
        inputs = runtime.RawInputsWrapper(raw)
        if program is None:
            for fdir in sorted(compiled.iterdir()):
                pin = fdir / "program_inputs"
                if pin.is_file():
                    if not (fdir / "evalkeys").exists():
                        gen.generate_and_serialize_evalkeys(str(fdir / "evalkeys"), str(pin), enc_ctx)
                    if fdir.name == MAIN or not (fdir / "plaintexts").exists():
                        gen.generate_and_serialize_plaintexts(str(fdir / "plaintexts"), str(pin), inputs)
            program = runtime.FusedKernelProgram(context, str(compiled), MAIN)
            functions = program.make_program(1, {MAIN: {"use_cudagraph": "True"}}, inputs)
        enc = gen.generate_ciphertext_inputs(str(compiled / MAIN / "program_inputs"), inputs, enc_ctx)
        functions[MAIN].copy_ciphertext_inputs_to_gpu(str(compiled / MAIN / "inputs"), 1, enc)
        program.run()
        outs = functions[MAIN].get_program_outputs()
        za = np.real(np.asarray(encryptor.decrypt_and_decode(outs["za"], sprog.outputs["za"])))
        zb = np.real(np.asarray(encryptor.decrypt_and_decode(outs["zb"], sprog.outputs["zb"])))
        others = np.ones(F.SLOTS, bool)
        others[OUTLIER_SLOT] = False
        row = {"v": v,
               "outlier_err": float(abs(za[OUTLIER_SLOT] - v)),
               "others_max_err_a": float(np.abs(za - a)[others].max()),
               "others_max_err_b": float(np.abs(zb - b0).max()),
               "others_median_err_a": float(np.median(np.abs(za - a)[others]))}
        results.append(row)
        print(json.dumps(row), flush=True)
    Path("tsm_results").mkdir(exist_ok=True)
    Path("tsm_results/bootstrap_tolerance.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["compile", "run"])
    ap.add_argument("--values", type=float, nargs="+",
                    default=[1, 2, 4, 8, 16, 64, 256, 1024, 4096, 16384, 65536])
    args = ap.parse_args()
    t = time.time()
    do_compile() if args.cmd == "compile" else do_run(args.values)
    print(f"done in {time.time() - t:.1f} s")
