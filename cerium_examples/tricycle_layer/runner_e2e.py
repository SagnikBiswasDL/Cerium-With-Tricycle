# SPDX-License-Identifier: Apache-2.0

"""SST-2 end to end, encrypted: the 12 encoder layers and the classifier head
as one chain of Cerium programs.

TRICYCLE_SST2_DIRS lists directories from ``tricycle.export_sst2`` (comma
separated; ``layer1..12.npz`` and ``head.npz`` in each). Per sentence the
layer-1 input is encrypted once; every stage of every layer then runs on the
previous stages' ciphertexts (layer L's ``out{i}`` are layer L+1's ``x{i}``),
never decrypted in between, and the head turns the last layer's ``out0`` into
two logits. Each stage's outputs are also decrypted on the side and compared
with the NumPy execution of the same chain, each layer's output with
PyTorch's hidden state (real rows) and the logits with PyTorch's.

Programs: ``outputs/<variant>`` for the 8 stages and their per-layer variants
(``tricycle.bert_layer.variant``) and ``outputs/head``; ``run_pod.sh
compile-e2e`` compiles all 11. Plaintexts and keys are generated per stage
and deleted after it (disk). Times: one warm run per stage after a cold one
(TRICYCLE_WARMUP, TRICYCLE_REPS).
"""

import gc
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
from examples.common import SLOTS, _secret_key, main_name, run_cli
from examples.primes import Primes
from examples.tricycle_layer.program import bootstraps, stage_root
from examples.tricycle_nonlinear.program import load_bootstrap
from tricycle.bert_layer import (HIDDEN, LIMBS, OUTPUTS, TOKENS, D, X, BootstrapLog, LayerWeights,
                                 input_meta, run_numpy, variant)
from tricycle.encoding import decode
from tricycle.kernels import NumpyBackend
from tricycle.sst2_e2e import Head


def run_program(runtime, context, generator, encryptor_context, gpus, compiled_name, raw, ciphertexts,
                warmup, reps):
    name = main_name(gpus)
    compiled = stage_root(compiled_name) / "compiled"
    if not (compiled / name / "program_inputs").is_file():
        raise FileNotFoundError(f"Compile {compiled_name} first: {compiled / name}")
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
    functions[name].copy_ciphertext_inputs_to_gpu(str(compiled / name / "inputs"), gpus, ciphertexts)
    setup = time.perf_counter() - t0
    t0 = time.perf_counter()
    program.run()
    times = [(time.perf_counter() - t0) * 1e3]
    for _ in range(warmup):
        program.run()
    for _ in range(reps):
        t0 = time.perf_counter()
        program.run()
        times.append((time.perf_counter() - t0) * 1e3)
    outputs = dict(functions[name].get_program_outputs())
    del functions, program, inputs
    gc.collect()
    for function_dir in compiled.iterdir():
        for generated in (*function_dir.glob("plaintexts*"), *function_dir.glob("evalkeys*")):
            if generated.is_dir():
                shutil.rmtree(generated)
            else:
                generated.unlink()
    return outputs, setup, float(np.median(times[1:])) if reps else times[0]


def main(gpus):
    import cerium.runtime as runtime

    dirs = [Path(d) for d in os.environ["TRICYCLE_SST2_DIRS"].split(",") if d]
    warmup = int(os.environ.get("TRICYCLE_WARMUP", "0"))
    reps = int(os.environ.get("TRICYCLE_REPS", "1"))
    boot_raw = load_bootstrap().get_bootstrap_runner_inputs("b33", 16)
    rng = random.Random(10)
    seed = np.random.default_rng(10).integers(0, 2**32, size=8, dtype=np.uint64).tolist()
    context = runtime.Context(SLOTS, Primes)
    encryptor_context = runtime.CKKSEncryptorContext(
        context, _secret_key(rng, SLOTS), _secret_key(rng, 32), seed)
    encryptor = runtime.CKKSEncryptor(encryptor_context, seed)
    generator = runtime.IOGenerator(context)
    agree = 0
    run = lambda name, raw, cts: run_program(runtime, context, generator, encryptor_context, gpus,
                                             name, raw, cts, warmup, reps)

    def check(label, name, outputs, expected, setup, ms):
        worst = max(float(np.max(np.abs(np.real(np.asarray(
            encryptor.decrypt_and_decode(outputs[n], o.scale))) - np.asarray(o.handle))))
            for n, o in expected.items())
        print(f"  [{label}] {name}: {ms:.1f} ms (setup {setup:.0f} s); vs NumPy {worst:.3e}", flush=True)

    for directory in dirs:
        print(directory, flush=True)
        inputs, ciphertexts, total = None, None, 0.0
        # The NumPy chain runs one stage ahead of the GPU (each stage's plaintext
        # data is generated, used and dropped; all of them together would not fit).
        for L in range(1, 13):
            w = LayerWeights(directory / f"layer{L}.npz")
            layer_ms = 0.0
            for stage, ev, outs, values in run_numpy(w, Primes, inputs=inputs):
                if ciphertexts is None:
                    # Encrypted once at its full level; stages that declare it lower read its lowest limbs.
                    first = stage_root("k") / "compiled" / main_name(gpus) / "program_inputs"
                    x_raw = {n: (values[n][0], values[n][2]) for n in X}
                    ciphertexts = dict(generator.generate_ciphertext_inputs(
                        str(first), runtime.RawInputsWrapper(x_raw), encryptor_context))
                name = variant(stage.name, w)
                raw = dict(ev.scalars)
                if bootstraps(name):
                    raw.update(boot_raw)
                outputs, setup, ms = run(name, raw, ciphertexts)
                check(f"L{L} {stage.name}", name, outputs, outs, setup, ms)
                ciphertexts.update(outputs)
                layer_ms += ms
                del raw, ev
            scale = values[OUTPUTS[0]][2]
            rows = [decode(np.real(np.asarray(encryptor.decrypt_and_decode(ciphertexts[o], scale))),
                           (1, TOKENS, D))[0, :, :HIDDEN] for o in OUTPUTS]
            n = w.n_tokens
            err = np.abs(10 * np.concatenate(rows)[:n] - w.raw["y"][:n])
            print(f"  layer {L}: {layer_ms:.0f} ms; output vs PyTorch max {err.max():.3e}, "
                  f"mean {err.mean():.3e}", flush=True)
            total += layer_ms
            inputs = {f"x{i}": values[o][0] for i, o in enumerate(OUTPUTS)}
            for i, o in enumerate(OUTPUTS):
                ciphertexts[f"x{i}"] = ciphertexts[o]
        head = Head(directory / "head.npz")
        level, scale = input_meta(Primes)
        ev = BootstrapLog(NumpyBackend({"out0": inputs["x0"]}, SLOTS), Primes, LIMBS, 28 * LIMBS, "head")
        z = head.emit(ev, ev.input_value("out0", level, scale))
        ciphertexts["out0"] = ciphertexts[OUTPUTS[0]]
        outputs, setup, ms = run("head", dict(ev.scalars), ciphertexts)
        check("head", "head", outputs, {"logits": z}, setup, ms)
        total += ms
        got = decode(np.real(np.asarray(encryptor.decrypt_and_decode(outputs["logits"], z.scale))),
                     (1, TOKENS, D))[0, 0, :2]
        want = decode(np.asarray(z.handle), (1, TOKENS, D))[0, 0, :2]
        torch_logits, label = head.raw["logits"], int(head.raw["label"])
        agree += int(np.argmax(got) == np.argmax(torch_logits))
        print(f"{directory}: logits {got} (NumPy {want}, PyTorch {torch_logits}); label {label}; "
              f"GPU time {total / 1e3:.2f} s", flush=True)
    print(f"encrypted prediction agrees with PyTorch: {agree}/{len(dirs)}")


if __name__ == "__main__":
    run_cli(main, __doc__)
