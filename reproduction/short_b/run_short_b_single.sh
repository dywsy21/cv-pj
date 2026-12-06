#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
    printf 'Usage: %s RAW_PCD OUTPUT_DIRECTORY [GPU_UUID]\n' "$0" >&2
    exit 2
fi
base="$(dirname -- "$(realpath -- "$0")")"
root=/home/behavior/pcn-cv-pj-20261125/frontier-20261126.SR7SLnoa
python=/home/behavior/vla-experiments/platform/.venv/bin/python
input="$1"
output="$2"
if [[ $# -eq 3 ]]; then
    export CUDA_VISIBLE_DEVICES="$3"
fi
scratch="$(realpath -m -- "$output")/.runtime"
mkdir -p -- "$scratch/tmp" "$scratch/xdg" "$scratch/triton"
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TRITON_DEFAULT_FP_FUSION=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export TRITON_CACHE_DIR="$scratch/triton" TMPDIR="$scratch/tmp" XDG_CACHE_HOME="$scratch/xdg"
export PYTHONPATH="$root/ops/formal-short-warp-s17-v1/runtime:$root/ops/wide-e10-native-s17.RKHLlOJF/source:$root/flow/source-v15:$root/backbone/spatial-field-fm/joint6:$root/selector/native:$root/candidates:$root/candidates/deps:$root/ops/source:$root/backbone/mls"
arguments=(--profile "$base/single-b-profile.json" --raw "$input" --output "$output")
if [[ -n "${SHORT_B_CACHE:-}" ]]; then
    arguments+=(--cache "$SHORT_B_CACHE")
fi
exec "$python" -u "$base/short_b_single.py" "${arguments[@]}"
