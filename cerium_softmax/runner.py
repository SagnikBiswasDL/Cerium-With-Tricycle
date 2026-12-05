"""Run the compiled softmax on the GPU for one case and check it.

Run from Cerium/benchmarks/bert_base after program.py and the make step:
    python <repo>/cerium_softmax/runner.py --case <repo>/cerium_softmax/inputs/s1_L5_d59.npz

Constants and the exact numeric scale of every input and output come from
building the same program on the simulator with this case's values (case.py),
so the runner has no hand-derived scales. Bootstrap constants come from
Cerium's own get_bootstrap_runner_inputs, as bert_runner.py.
Prints decrypted errors vs the plaintext design and exact softmax, and the
wall time of program.run() (inputs already on the GPU), and writes a JSON.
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

from case import build_sim, compare, input_values, load  # noqa: E402

SLOTS = 32768
LVL = 52
MAIN = "main_tsm"


def secret_key(rng, slots, weight):
    """bert_runner.generate_secret_key with its own seeded generator."""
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
    ap.add_argument("--case", required=True)
    ap.add_argument("--prefix", default="tsm_outputs/")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--reuse-keys", action="store_true", help="skip eval-key generation if present")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    compiled = Path(args.prefix) / "compiled"
    names = json.loads((Path(args.prefix) / "names.json").read_text())

    z, params = load(args.case)
    t0 = time.time()
    sprog, sm = build_sim(z, params, primes=Primes, probes=names.get("probes", False))
    if sorted(sprog.consts) != names["constants"]:
        missing = set(names["constants"]) ^ set(sprog.consts)
        raise SystemExit(f"constants differ from the compiled graph ({len(missing)}): recompile with this case")
    raw = {}
    configureBootstrapLVL(LVL)
    raw.update(get_bootstrap_runner_inputs("b35", 14))
    raw.update(sprog.consts)
    vals = input_values(z)
    raw.update({n: (vals[n], sprog.inputs[n]) for n in sprog.inputs})
    print(f"sim build + constants: {time.time() - t0:.1f} s; {len(sprog.consts)} constants", flush=True)

    rng = random.Random(10)
    sk, ek = secret_key(rng, SLOTS, 32768), secret_key(rng, SLOTS, 32)
    seed = [0, 1, 2, 3, 4, 5, 6, 7]
    context = runtime.Context(SLOTS, Primes)
    enc_ctx = runtime.CKKSEncryptorContext(context, sk, ek, seed)
    encryptor = runtime.CKKSEncryptor(enc_ctx, seed)
    inputs = runtime.RawInputsWrapper(raw)
    gen = runtime.IOGenerator(context)

    t0 = time.time()
    for fdir in sorted(compiled.iterdir()):
        pin = fdir / "program_inputs"
        if not pin.is_file():
            continue
        if not (args.reuse_keys and (fdir / "evalkeys").exists()):
            gen.generate_and_serialize_evalkeys(str(fdir / "evalkeys"), str(pin), enc_ctx)
        # bootstrap constants are the same for every case: build them once
        if fdir.name == MAIN or not (args.reuse_keys and (fdir / "plaintexts").exists()):
            gen.generate_and_serialize_plaintexts(str(fdir / "plaintexts"), str(pin), inputs)
    print(f"keys + plaintexts: {time.time() - t0:.1f} s", flush=True)

    t0 = time.time()
    program = runtime.FusedKernelProgram(context, str(compiled), MAIN)
    functions = program.make_program(1, {MAIN: {"use_cudagraph": "True"}}, inputs)
    enc = gen.generate_ciphertext_inputs(str(compiled / MAIN / "program_inputs"), inputs, enc_ctx)
    print(f"load program + encrypt: {time.time() - t0:.1f} s", flush=True)

    times = []
    for _ in range(args.repeats):
        functions[MAIN].copy_ciphertext_inputs_to_gpu(str(compiled / MAIN / "inputs"), 1, enc)
        t0 = time.time()
        program.run()
        outs = functions[MAIN].get_program_outputs()
        times.append(time.time() - t0)
    dec = {n: np.asarray(encryptor.decrypt_and_decode(outs[n], sprog.outputs[n])) for n in sprog.outputs}
    for n in sorted(dec):
        ref = sprog.sim_outputs[n]
        print(f"{n:22s} max|sim| {np.abs(ref).max():10.3e}  max|gpu - sim| {np.abs(dec[n] - ref).max():10.3e}  "
              f"log2 scale {np.log2(sprog.outputs[n]):.3f}", flush=True)
    res = compare(z, dec)
    sim_res = compare(z, sprog.sim_outputs)
    res.update(case=Path(args.case).name, run_seconds=times, bootstraps=sprog.bootstrap_calls,
               sim_max_err_vs_design=sim_res["max_err_vs_design"],
               max_err_vs_sim=float(max(np.abs(dec[n] - sprog.sim_outputs[n]).max() for n in dec)))
    print(json.dumps(res, indent=1))
    out = Path(args.out or f"tsm_results/{Path(args.case).stem}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix(".npz"), **{f"gpu_{n}": dec[n] for n in dec},
                        **{f"sim_{n}": sprog.sim_outputs[n] for n in dec})
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
