#!/bin/bash
# Compile and run the tricyclic softmax on the GPU machine, in Cerium's container.
#
# Usage (on the AWS instance, this repo copied to ~/cwt):
#   bash ~/cwt/cerium_softmax/run_aws.sh compile            # DSL -> CUDA, once
#   bash ~/cwt/cerium_softmax/run_aws.sh run [case.npz ...]  # default: every case in inputs/
# Env: CERIUM (default ~/Cerium), COMPILE_CASE, CUDA_ARCHITECTURES (Makefile default 80 90 100).
set -euo pipefail

CERIUM="${CERIUM:-$HOME/Cerium}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BB="${CERIUM}/benchmarks/bert_base"
IMAGE="${CERIUM_IMAGE:-cerium/build-cu13.3:v1}"
PY="${CERIUM}/venv_cerium/bin/python3"
COMPILE_CASE="${COMPILE_CASE:-${REPO}/cerium_softmax/inputs/s104_L5_d59.npz}"
PREFIX="${PREFIX:-tsm_outputs}"
RESULTS="${RESULTS:-${REPO}/cerium_softmax/results}"
LOGS="${HOME}/logs"
mkdir -p "${LOGS}"

in_container() {
    docker run --rm --gpus all --ipc=host --user "$(id -u):$(id -g)" \
        -v "${CERIUM}:${CERIUM}" -v "${REPO}:${REPO}" -w "${BB}" \
        -e "PYTHONPATH=${CERIUM}/build/cerium/python:${BB}" \
        -e "LD_LIBRARY_PATH=${CERIUM}/build/cerium/runtime" -e "TSM_HEADROOM=${TSM_HEADROOM:-8}" \
        "${IMAGE}" "$@"
}

do_compile() {
    echo "== DSL compile ($(basename "${COMPILE_CASE}"))"
    in_container "${PY}" "${REPO}/cerium_softmax/program.py" --case "${COMPILE_CASE}" --prefix "${PREFIX}/"
    for f in bootstrap_32K_35lvl_t1_vec_1 main_tsm; do
        echo "== make ${f}"
        local arch=()
        [[ -n "${CUDA_ARCHITECTURES:-}" ]] && arch=("CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES}")
        in_container make -C "${BB}" all -j8 "FNAME=${f}" "DIRNAME=${PREFIX}" "${arch[@]}"
        mkdir -p "${BB}/${PREFIX}/compiled/${f}"
        cp -r "${BB}/${PREFIX}/${f}/output/." "${BB}/${PREFIX}/compiled/${f}/"
    done
}

do_run() {
    local cases=("$@")
    if (( ${#cases[@]} == 0 )); then
        cases=("${REPO}"/cerium_softmax/inputs/*.npz)
    fi
    local reuse=()
    for c in "${cases[@]}"; do
        echo "== run $(basename "${c}")"
        in_container "${PY}" "${REPO}/cerium_softmax/runner.py" --case "${c}" --prefix "${PREFIX}/" "${reuse[@]}" \
            --out "${RESULTS}/$(basename "${c}" .npz).json"
        reuse=(--reuse-keys)
    done
}

cmd="${1:-all}"
shift || true
case "${cmd}" in
    compile) do_compile 2>&1 | tee "${LOGS}/tsm_compile.log" ;;
    run) do_run "$@" 2>&1 | tee "${LOGS}/tsm_run.log" ;;
    all) { do_compile; do_run "$@"; } 2>&1 | tee "${LOGS}/tsm_all.log" ;;
    *) echo "usage: run_aws.sh compile|run|all [cases]" >&2; exit 2 ;;
esac
