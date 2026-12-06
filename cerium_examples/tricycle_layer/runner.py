# SPDX-License-Identifier: Apache-2.0

"""Run the BERT-Base encoder layer's stages as one encrypted chain.

The layer input is encrypted once; each stage's program is loaded, given its
ciphertext inputs (the encrypted input or earlier stages' outputs, never
decrypted in between), timed, and released before the next. Every stage's
outputs are also decrypted on the side and compared with the NumPy execution
of the same program, and the final output with PyTorch's.

TRICYCLE_LAYER_STAGES limits the run to a prefix of the stages (comma list).
"""

import gc
import os
import random
import shutil
import time

import numpy as np
from examples.common import SLOTS, _secret_key, main_name, run_cli
from examples.primes import Primes
from examples.tricycle_layer.program import BOOTSTRAPPING, paths, stage_root
from examples.tricycle_nonlinear.program import load_bootstrap
from tricycle.bert_layer import HIDDEN, OUTPUTS, STAGES, TOKENS, D, X, LayerWeights, run_numpy, variant
from tricycle.encoding import decode


def main(gpus):
    import cerium.runtime as runtime

    weights_path, _ = paths()
    weights = LayerWeights(weights_path)
    only = os.environ.get("TRICYCLE_LAYER_STAGES")
    stages = [s for s in STAGES if not only or s.name in only.split(",")]
    warmup = int(os.environ.get("TRICYCLE_WARMUP", "2"))
    reps = int(os.environ.get("TRICYCLE_REPS", "5"))

    start = time.perf_counter()
    plan = []
    for stage, ev, outs, values in run_numpy(weights, Primes, stages):
        raw = dict(ev.scalars)
        expected = {n: (np.asarray(o.handle), o.scale) for n, o in outs.items()}
        plan.append((stage, raw, expected))
    x_raw = {n: values[n][0] for n in stages[0].inputs}
    x_scale = values[stages[0].inputs[0]][2]
    print(f"NumPy chain and plaintext data: {time.perf_counter() - start:.1f} s", flush=True)
    boot_raw = load_bootstrap().get_bootstrap_runner_inputs("b33", 16)

    rng = random.Random(10)
    seed = np.random.default_rng(10).integers(0, 2**32, size=8, dtype=np.uint64).tolist()
    context = runtime.Context(SLOTS, Primes)
    encryptor_context = runtime.CKKSEncryptorContext(
        context, _secret_key(rng, SLOTS), _secret_key(rng, 32), seed
    )
    encryptor = runtime.CKKSEncryptor(encryptor_context, seed)
    generator = runtime.IOGenerator(context)
    name = main_name(gpus)

    # The input is encrypted once at its full level; stages that declare it
    # lower read only its lowest limbs.
    source = next((s for s in stages if X[0] in s.inputs
                   and not any(X[0] in names for _, names in s.levels)), stages[0])
    first = stage_root(variant(source.name, weights)) / "compiled" / name / "program_inputs"
    ciphertexts = dict(generator.generate_ciphertext_inputs(
        str(first), runtime.RawInputsWrapper({n: (v, x_scale) for n, v in x_raw.items()}),
        encryptor_context))

    summary = []
    for stage, raw, expected in plan:
        compiled = stage_root(variant(stage.name, weights)) / "compiled"
        if not (compiled / name / "program_inputs").is_file():
            raise FileNotFoundError(f"Compile {variant(stage.name, weights)} first: {compiled / name}")
        if stage.name in BOOTSTRAPPING:
            raw.update(boot_raw)
        t0 = time.perf_counter()
        inputs = runtime.RawInputsWrapper(raw)
        for function_dir in sorted(p for p in compiled.iterdir() if p.is_dir()):
            function_inputs = function_dir / "program_inputs"
            if not function_inputs.is_file():
                continue
            generator.generate_and_serialize_evalkeys(
                str(function_dir / "evalkeys"), str(function_inputs), encryptor_context)
            generator.generate_and_serialize_plaintexts(
                str(function_dir / "plaintexts"), str(function_inputs), inputs)
        program = runtime.FusedKernelProgram(context, str(compiled), name)
        functions = program.make_program(gpus, {name: {"use_cudagraph": "True"}}, inputs)
        functions[name].copy_ciphertext_inputs_to_gpu(
            str(compiled / name / "inputs"), gpus, ciphertexts)
        setup = time.perf_counter() - t0

        t0 = time.perf_counter()
        program.run()
        cold = (time.perf_counter() - t0) * 1e3
        for _ in range(warmup):
            program.run()
        runs = []
        for _ in range(reps):
            t0 = time.perf_counter()
            program.run()
            runs.append((time.perf_counter() - t0) * 1e3)
        outputs = dict(functions[name].get_program_outputs())
        worst, largest = 0.0, 0.0
        for out_name, (want, scale) in expected.items():
            got = np.real(np.asarray(encryptor.decrypt_and_decode(outputs[out_name], scale)))
            worst = max(worst, float(np.max(np.abs(got - want))))
            largest = max(largest, float(np.max(np.abs(want))))
        median = float(np.median(runs)) if runs else cold
        summary.append((stage.name, median, worst))
        print(f"[{stage.name}] setup {setup:.1f} s; run cold {cold:.1f} ms, warm median "
              f"{median:.1f} ms (min {min(runs, default=cold):.1f}, {warmup} warmup, {reps} timed); "
              f"vs NumPy program max {worst:.3e} (largest |value| {largest:.3f})", flush=True)
        ciphertexts.update(outputs)
        del functions, program, inputs, outputs
        gc.collect()
        # Serialized plaintexts and keys of every stage together would fill the volume.
        for function_dir in compiled.iterdir():
            for generated in (*function_dir.glob("plaintexts*"), *function_dir.glob("evalkeys*")):
                if generated.is_dir():
                    shutil.rmtree(generated)
                else:
                    generated.unlink()

    total = sum(t for _, t, _ in summary)
    print("stage times (warm median, ms): "
          + ", ".join(f"{n} {t:.1f}" for n, t, _ in summary) + f"; total {total:.1f} ms")
    if all(n in ciphertexts for n in OUTPUTS):
        scale = plan[-1][2][OUTPUTS[0]][1]
        rows = []
        for n in OUTPUTS:
            got = np.real(np.asarray(encryptor.decrypt_and_decode(ciphertexts[n], scale)))
            rows.append(decode(got, (1, TOKENS, D))[0, :, :HIDDEN])
        out = 10 * np.concatenate(rows)
        n = weights.n_tokens                   # PAD rows are 0 in both
        err = np.abs(out[:n] - weights.raw["y"][:n])
        print(f"encrypted layer output vs PyTorch: max {err.max():.3e}, mean {err.mean():.3e} "
              f"(|y| max {np.abs(weights.raw['y']).max():.2f})")


if __name__ == "__main__":
    run_cli(main, __doc__)
