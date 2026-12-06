"""Run one compiled module (program.py) on the GPU, check it against the
simulator, and time it.

Run from Cerium/benchmarks/bert_base after program.py and the make step:
    python <repo>/cerium_nonlinear/runner.py --module ln
Constants and exact numeric scales come from the simulator build of the same
program (case.py); bootstrap constants from Cerium's
get_bootstrap_runner_inputs("b33", 16), as bert_runner.py. Prints the error
of every output vs the simulator and vs the exact function, and the wall
time of program.run() + get_program_outputs() (inputs already on the GPU);
writes a JSON.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import cerium.runtime as runtime  # noqa: E402
from bootstrap import configureBootstrapLVL, get_bootstrap_runner_inputs  # noqa: E402
from primes import Primes  # noqa: E402

from case import MODULES, build_prog  # noqa: E402

SLOTS = 32768
LVL = 52


def secret_key(rng, slots, weight):
    """bert_runner.generate_secret_key with its own seeded generator (as cerium_softmax/runner.py)."""
    key = [0] * (2 * slots)
    count = 0
    while count < weight:
        pos = rng.randint(0, 2 * slots - 1)
        val = rng.randint(0, 1)
        if key[pos] != 0:
            continue
        key[pos] = -1 if val == 0 else 1
        count += 1
    return key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True, choices=MODULES)
    ap.add_argument("--prefix", default=None)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--reuse-keys", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    prefix = Path(args.prefix or f"tnl_{args.module}/")
    names = json.loads((prefix / "names.json").read_text())
    main_name = names["main"]
    compiled = prefix / "compiled"

    sprog, inputs, check = build_prog(args.module, "sim", primes=Primes)
    if sorted(sprog.consts) != names["constants"]:
        raise SystemExit("constants differ from the compiled graph: recompile")
    raw = {}
    configureBootstrapLVL(LVL)
    if names["bootstraps"]:
        raw.update(get_bootstrap_runner_inputs("b33", 16))
    raw.update(sprog.consts)
    raw.update({n: (inputs[n][1], sprog.inputs[n]) for n in sprog.inputs})

    rng = random.Random(10)
    sk, ek = secret_key(rng, SLOTS, 32768), secret_key(rng, SLOTS, 32)
    seed = [0, 1, 2, 3, 4, 5, 6, 7]
    context = runtime.Context(SLOTS, Primes)
    enc_ctx = runtime.CKKSEncryptorContext(context, sk, ek, seed)
    encryptor = runtime.CKKSEncryptor(enc_ctx, seed)
    rin = runtime.RawInputsWrapper(raw)
    gen = runtime.IOGenerator(context)

    t0 = time.time()
    for fdir in sorted(compiled.iterdir()):
        pin = fdir / "program_inputs"
        if not pin.is_file():
            continue
        if not (args.reuse_keys and (fdir / "evalkeys").exists()):
            gen.generate_and_serialize_evalkeys(str(fdir / "evalkeys"), str(pin), enc_ctx)
        if fdir.name == main_name or not (args.reuse_keys and (fdir / "plaintexts").exists()):
            gen.generate_and_serialize_plaintexts(str(fdir / "plaintexts"), str(pin), rin)
    setup = time.time() - t0
    print(f"keys + plaintexts: {setup:.1f} s", flush=True)

    program = runtime.FusedKernelProgram(context, str(compiled), main_name)
    functions = program.make_program(1, {main_name: {"use_cudagraph": "True"}}, rin)
    enc = gen.generate_ciphertext_inputs(str(compiled / main_name / "program_inputs"), rin, enc_ctx)
    times = []
    for _ in range(args.repeats):
        functions[main_name].copy_ciphertext_inputs_to_gpu(str(compiled / main_name / "inputs"), 1, enc)
        t0 = time.time()
        program.run()
        outs = functions[main_name].get_program_outputs()
        times.append(time.time() - t0)
    dec = {n: np.asarray(encryptor.decrypt_and_decode(outs[n], sprog.outputs[n])) for n in sprog.outputs}
    res = {"module": args.module, "bootstraps": names["bootstraps"], "run_seconds": times,
           "median_seconds": float(np.median(times)),
           "max_err_vs_sim": float(max(np.abs(dec[n] - sprog.sim_outputs[n]).max() for n in dec)),
           "gpu": check(dec), "sim": check(sprog.sim_outputs)}
    print(json.dumps(res, indent=1))
    out = Path(args.out or f"tnl_results/{args.module}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
