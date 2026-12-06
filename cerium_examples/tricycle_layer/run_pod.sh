#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# The BERT-Base encoder layer on a Runpod Pod set up with
# familiarization/pod/setup_pod.sh (no Docker).
#
# Usage: bash run_pod.sh compile STAGE...   compile stages or variants (vregs ladder VREGS_LADDER)
#        bash run_pod.sh run [STAGES]       run one layer's chain (comma list: a prefix of the stages)
#        bash run_pod.sh compile-e2e        compile the 11 programs of the 12-layer chain + head
#        bash run_pod.sh e2e DIR[,DIR...]   SST-2 end to end, encrypted (tricycle.export_sst2 dirs)
#
# TRICYCLE_LAYER_WEIGHTS: a layer from tricycle.export_sst2 (default data/sst2_s0/layer1.npz);
# compile with layer3.npz for softmax_reciprocal_two_roots, layer10.npz for ff2_newton.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
WORK="${CERIUM_WORK:-/workspace/cerium_work}"
source "${WORK}/env.sh"
export PYTHONPATH="${PYTHONPATH}:${ROOT}"
export TRICYCLE_LAYER_WEIGHTS="${TRICYCLE_LAYER_WEIGHTS:-${ROOT}/data/sst2_s0/layer1.npz}"
# Stage boundary levels and scales: the same for every layer and sentence (regenerated if missing)
export TRICYCLE_LAYER_META="${TRICYCLE_LAYER_META:-${ROOT}/data/sst2_layer_meta.json}"
export CERIUM_BLOCK_SIZE="${CERIUM_BLOCK_SIZE:-32}"

examples="${CERIUM_REPO}/examples"
python="${CERIUM_REPO}/venv_cerium/bin/python3"
logs="${WORK}/logs/layer"
mkdir -p "${logs}" "${examples}/tricycle_layer" "${examples}/tricycle_nonlinear"
cp "${SCRIPT_DIR}"/*.py "${examples}/tricycle_layer/"
cp "${ROOT}"/cerium_examples/tricycle_nonlinear/*.py "${examples}/tricycle_nonlinear/"
cd "${examples}"

if [[ ! -f "${TRICYCLE_LAYER_META}" ]]; then
    "${python}" -m tricycle.bert_layer "${TRICYCLE_LAYER_WEIGHTS}" "${TRICYCLE_LAYER_META}" \
        | tee "${logs}/numpy.log"
fi

compile_stage() {
    local stage="$1" out="${examples}/tricycle_layer/outputs/$1"
    for vregs in ${VREGS_LADDER:-8192 16384 32768}; do
        rm -rf "${out}"
        echo "== ${stage}: compiling with vregs ${vregs} $(date)"
        local start=$(date +%s)
        if "${python}" -m examples.tricycle_layer.program "${stage}" --vregs "${vregs}" \
            > "${logs}/${stage}_compile.log" 2>&1; then
            for fdir in "${out}"/*/; do
                local fname="$(basename "${fdir}")"
                [[ "${fname}" == compiled || "${fname}" == graphs ]] && continue
                make -C "${examples}" -j"${MAKE_JOBS:-16}" all "FNAME=${fname}" \
                    "DIRNAME=tricycle_layer/outputs/${stage}" >> "${logs}/${stage}_compile.log" 2>&1 \
                    || { echo "== ${stage}: make failed"; tail -5 "${logs}/${stage}_compile.log"; return 1; }
                mkdir -p "${out}/compiled/${fname}"
                cp -r "${fdir}/output/." "${out}/compiled/${fname}/"
            done
            echo "== ${stage}: compiled in $(( $(date +%s) - start ))s (vregs ${vregs})"
            grep -h "plaintexts" "${logs}/${stage}_compile.log" | tail -1
            return 0
        fi
        if ! grep -q "Evict Reg" "${logs}/${stage}_compile.log"; then
            echo "== ${stage}: failed (not registers)"; tail -8 "${logs}/${stage}_compile.log"; return 1
        fi
    done
    return 1
}

case "${1:?Usage: run_pod.sh compile STAGE... | run [STAGES]}" in
    compile)
        shift
        for stage in "$@"; do compile_stage "${stage}"; done
        ;;
    run)
        TRICYCLE_LAYER_STAGES="${2:-}" "${python}" -m examples.tricycle_layer.runner --gpus 1 \
            2>&1 | tee "${logs}/run_${2:-all}.log"
        ;;
    compile-e2e)
        dir="$(dirname "${TRICYCLE_LAYER_WEIGHTS}")"
        for stage in q k v softmax pv ff1a ff1b ff2 head; do
            TRICYCLE_LAYER_WEIGHTS="${dir}/layer1.npz" compile_stage "${stage}" || exit 1
        done
        TRICYCLE_LAYER_WEIGHTS="${dir}/layer3.npz" compile_stage softmax_reciprocal_two_roots || exit 1
        TRICYCLE_LAYER_WEIGHTS="${dir}/layer10.npz" compile_stage ff2_newton || exit 1
        ;;
    e2e)
        TRICYCLE_SST2_DIRS="${2:?e2e DIR[,DIR...]}" "${python}" -m examples.tricycle_layer.runner_e2e \
            --gpus 1 2>&1 | tee "${logs}/e2e_$(date +%Y%m%d_%H%M).log"
        ;;
esac
