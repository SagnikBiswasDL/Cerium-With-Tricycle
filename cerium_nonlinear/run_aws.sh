#!/bin/bash
# Compile and run the encrypted non-linear modules on the GPU machine, in Cerium's container.
#
# Usage (on the AWS instance, this repo copied to ~/cwt):
#   bash ~/cwt/cerium_nonlinear/run_aws.sh compile [module ...]   # default: all modules
#   bash ~/cwt/cerium_nonlinear/run_aws.sh run [module ...]
#   bash ~/cwt/cerium_nonlinear/run_aws.sh all [module ...]
# Modules: micro tanh ln ln_newton gelu. Env: CERIUM (default ~/Cerium), CUDA_ARCHITECTURES.
set -euo pipefail

CERIUM="${CERIUM:-$HOME/Cerium}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BB="${CERIUM}/benchmarks/bert_base"
IMAGE="${CERIUM_IMAGE:-cerium/build-cu13.3:v1}"
PY="${CERIUM}/venv_cerium/bin/python3"
LOGS="${HOME}/logs"
mkdir -p "${LOGS}"
B33="bootstrap_32K_33lvl_t1"

in_container() {
    docker run --rm --gpus all --ipc=host --user "$(id -u):$(id -g)" \
        -v "${CERIUM}:${CERIUM}" -v "${REPO}:${REPO}" -w "${BB}" \
        -e "PYTHONPATH=${CERIUM}/build/cerium/python:${BB}" \
        -e "LD_LIBRARY_PATH=${CERIUM}/build/cerium/runtime" \
        "${IMAGE}" "$@"
}

make_fn() {   # make_fn <prefix> <function>
    local arch=()
    [[ -n "${CUDA_ARCHITECTURES:-}" ]] && arch=("CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES}")
    in_container make -C "${BB}" all -j8 "FNAME=$2" "DIRNAME=$1" "${arch[@]}"
    mkdir -p "${BB}/$1/compiled/$2"
    cp -r "${BB}/$1/$2/output/." "${BB}/$1/compiled/$2/"
}

do_compile() {
    for m in "$@"; do
        local p="tnl_${m}"
        echo "== DSL compile ${m}"
        in_container "${PY}" "${REPO}/cerium_nonlinear/program.py" --module "${m}" --prefix "${p}/"
        echo "== make main_${m}"
        make_fn "${p}" "main_${m}"
        if grep -q '"b33"' "${BB}/${p}/names.json"; then
            # b33 is the same generated code for every module: build it once, copy after
            if [[ -d "${BB}/tnl_b33_built" ]]; then
                mkdir -p "${BB}/${p}/compiled/${B33}"
                cp -r "${BB}/tnl_b33_built/." "${BB}/${p}/compiled/${B33}/"
            else
                echo "== make ${B33}"
                make_fn "${p}" "${B33}"
                cp -r "${BB}/${p}/compiled/${B33}" "${BB}/tnl_b33_built"
            fi
        fi
    done
}

do_run() {
    for m in "$@"; do
        echo "== run ${m}"
        in_container "${PY}" "${REPO}/cerium_nonlinear/runner.py" --module "${m}" --prefix "tnl_${m}/" \
            --out "${REPO}/cerium_nonlinear/results/${m}.json"
    done
}

cmd="${1:-all}"
shift || true
mods=("$@")
(( ${#mods[@]} )) || mods=(micro tanh ln ln_newton gelu)
case "${cmd}" in
    compile) do_compile "${mods[@]}" 2>&1 | tee "${LOGS}/tnl_compile.log" ;;
    run) do_run "${mods[@]}" 2>&1 | tee "${LOGS}/tnl_run.log" ;;
    all) { do_compile "${mods[@]}"; do_run "${mods[@]}"; } 2>&1 | tee "${LOGS}/tnl_all.log" ;;
    *) echo "usage: run_aws.sh compile|run|all [module ...]" >&2; exit 2 ;;
esac
