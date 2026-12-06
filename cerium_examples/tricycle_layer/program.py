# SPDX-License-Identifier: Apache-2.0

"""One stage of the BERT-Base encoder layer (``tricycle.bert_layer.STAGES``) as a Cerium program.

TRICYCLE_STAGE names the stage; TRICYCLE_LAYER_WEIGHTS is the ``.npz`` from
``tricycle.export_bert_layer`` and TRICYCLE_LAYER_META the boundary
(level, scale) file ``python -m tricycle.bert_layer`` writes. Each stage
compiles to ``outputs/<stage>`` with Cerium BERT's bootstrap function when it
bootstraps.
"""

import argparse
import json
import os
from pathlib import Path

from cerium.dsl import CeriumFunction, CeriumProgram, Output
from examples.common import SLOTS, SUPPORTED_GPUS, main_name
from examples.primes import Primes
from examples.tricycle_nonlinear.program import load_bootstrap
from tricycle.bert_layer import LIMBS, STAGES, TOP, LayerWeights, emit_stage
from tricycle.cerium_backend import CeriumBackend
from tricycle.poly import Evaluator

BOOTSTRAPPING = {"softmax", "pv", "ff2"}


def stage_by_name(name):
    for stage in STAGES:
        if stage.name == name:
            return stage
    raise KeyError(name)


def stage_root(name):
    return Path(__file__).resolve().parent / "outputs" / name


def paths():
    return os.environ["TRICYCLE_LAYER_WEIGHTS"], os.environ["TRICYCLE_LAYER_META"]


def build_program(gpus, name):
    stage = stage_by_name(name)
    weights_path, meta_path = paths()
    with open(meta_path) as f:
        meta = {n: tuple(v) for n, v in json.load(f).items()}
    weights = LayerWeights(weights_path)
    program = CeriumProgram(f"layer_{name}", rns_bit_size=28, num_gpus=gpus)
    with program:
        if name in BOOTSTRAPPING:
            load_bootstrap().bootstrap_32K_33lvl_t1_function()
        with CeriumFunction(main_name(gpus), gpus, 0):
            backend = CeriumBackend(28 * LIMBS, TOP, 28, SLOTS)
            ev = Evaluator(backend, Primes, LIMBS, 28 * LIMBS, name)
            outputs = emit_stage(stage, ev, weights, meta)
            for out_name, value in outputs.items():
                Output(out_name, value.handle)
    print(f"{name}: {len(stage.inputs)} inputs, {len(outputs)} outputs, "
          f"{len(ev.scalars)} plaintexts, {ev.counts.get('rotations', 0)} rotations, "
          f"{ev.counts.get('bootstraps', 0)} bootstraps", flush=True)
    return program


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
    program = build_program(args.gpus, args.stage)
    if not args.emit_only:
        from cerium.compiler import cerium_compile

        cerium_compile(program, args.gpus, args.vregs, args.bcus, str(stage_root(args.stage)))
