# SPDX-License-Identifier: Apache-2.0

"""One stage of the BERT-Base encoder layer (``tricycle.bert_layer.STAGES``) as a Cerium program.

The argument names the stage, or ``head`` (pooler, tanh, classifier; its
weights are ``head.npz`` next to the layer file). TRICYCLE_LAYER_WEIGHTS is a
layer ``.npz`` from ``tricycle.export_sst2`` (or ``tricycle.export_bert_layer``)
and TRICYCLE_LAYER_META the boundary (level, scale) file ``python -m
tricycle.bert_layer`` writes. A stage compiles to ``outputs/<variant>``
(``tricycle.bert_layer.variant``: e.g. ``softmax_reciprocal_two_roots`` for
layer 3, ``ff2_newton`` for layers 10 and 11), with Cerium BERT's bootstrap
function when it bootstraps. Plaintext values are runtime inputs, so one
compiled variant serves every layer and sentence with that structure.
"""

import argparse
import json
import os
from pathlib import Path

from cerium.dsl import CeriumFunction, CeriumProgram, Output
from examples.common import SLOTS, SUPPORTED_GPUS, main_name
from examples.primes import Primes
from examples.tricycle_nonlinear.program import load_bootstrap
from tricycle.bert_layer import LIMBS, STAGES, TOP, LayerWeights, emit_stage, input_meta, variant
from tricycle.cerium_backend import CeriumBackend
from tricycle.poly import Evaluator

BOOTSTRAPPING = {"softmax", "pv", "ff2"}


def stage_by_name(name):
    for stage in STAGES:
        if stage.name == name:
            return stage
    raise KeyError(name)


def bootstraps(program_name):
    return program_name.split("_")[0] in BOOTSTRAPPING


def stage_root(name):
    return Path(__file__).resolve().parent / "outputs" / name


def paths():
    return os.environ["TRICYCLE_LAYER_WEIGHTS"], os.environ["TRICYCLE_LAYER_META"]


def build_program(gpus, name):
    """Returns (program, compiled name). ``name``: a stage, or a variant name
    (checked against the weights' layer), or ``head``."""
    weights_path, meta_path = paths()
    if name == "head":
        from tricycle.sst2_e2e import Head

        head = Head(Path(weights_path).parent / "head.npz")
        program = CeriumProgram("layer_head", rns_bit_size=28, num_gpus=gpus)
        with program:
            with CeriumFunction(main_name(gpus), gpus, 0):
                backend = CeriumBackend(28 * LIMBS, TOP, 28, SLOTS)
                ev = Evaluator(backend, Primes, LIMBS, 28 * LIMBS, "head")
                level, scale = input_meta(Primes)
                Output("logits", head.emit(ev, ev.input_value("out0", level, scale)).handle)
        print(f"head: {len(ev.scalars)} plaintexts, {ev.counts.get('rotations', 0)} rotations", flush=True)
        return program, "head"
    stage = stage_by_name(name.split("_")[0])
    with open(meta_path) as f:
        meta = {n: tuple(v) for n, v in json.load(f).items()}
    weights = LayerWeights(weights_path)
    compiled = variant(stage.name, weights)
    if name != stage.name and name != compiled:
        raise ValueError(f"{weights_path} (layer {weights.layer}) builds {compiled}, not {name}")
    program = CeriumProgram(f"layer_{compiled}", rns_bit_size=28, num_gpus=gpus)
    with program:
        if bootstraps(compiled):
            load_bootstrap().bootstrap_32K_33lvl_t1_function()
        with CeriumFunction(main_name(gpus), gpus, 0):
            backend = CeriumBackend(28 * LIMBS, TOP, 28, SLOTS)
            ev = Evaluator(backend, Primes, LIMBS, 28 * LIMBS, stage.name)
            outputs = emit_stage(stage, ev, weights, meta)
            for out_name, value in outputs.items():
                Output(out_name, value.handle)
    print(f"{compiled} (layer {weights.layer}): {len(stage.inputs)} inputs, {len(outputs)} outputs, "
          f"{len(ev.scalars)} plaintexts, {ev.counts.get('rotations', 0)} rotations, "
          f"{ev.counts.get('bootstraps', 0)} bootstraps", flush=True)
    return program, compiled


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    parser.add_argument("--gpus", type=int, choices=SUPPORTED_GPUS, default=1)
    parser.add_argument("--vregs", type=int, default=int(os.environ.get("CERIUM_VREGS", "8192")))
    parser.add_argument("--bcus", type=int, default=int(os.environ.get("CERIUM_BCUS", "128")))
    parser.add_argument("--emit-only", action="store_true",
                        help="build the DSL graph (checks scales and levels) without compiling")
    args = parser.parse_args()
    os.environ.setdefault("CERIUM_BLOCK_SIZE", "32")
    program, compiled = build_program(args.gpus, args.stage)
    if not args.emit_only:
        from cerium.compiler import cerium_compile

        cerium_compile(program, args.gpus, args.vregs, args.bcus, str(stage_root(compiled)))
