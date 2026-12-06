#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
    printf 'Usage: %s RAW_PCD NEW_OUTPUT_DIRECTORY [GPU_UUID]\n' "$0" >&2
    exit 2
fi

base=$(dirname -- "$(realpath -- "$0")")
round=$(realpath -- "$base/../..")
dataset=$(realpath -m -- "$round/../data/PCN")
raw=$(realpath -m -- "$1")
output=$(realpath -m -- "$2")

case "$raw" in "$dataset/test"|"$dataset/test/"*)
    printf 'Use the registered evaluator for the official test split.\n' >&2
    exit 2
esac

check_destination() {
    case "$1" in
        "$dataset"|"$dataset/"*|"$round/ops/formal-short-warp-s17-v1"|"$round/ops/formal-short-warp-s17-v1/"*|\
        "$round/ops/formal-joint-release-v1"|"$round/ops/formal-joint-release-v1/"*|\
        "$round/ops/formal-release-handoff-v1"|"$round/ops/formal-release-handoff-v1/"*)
            printf 'Choose an output and cache directory outside the dataset and registered evaluation.\n' >&2
            exit 2
            ;;
    esac
}

check_destination "$output"
if [[ -n ${SHORT_B_CACHE:-} ]]; then
    SHORT_B_CACHE=$(realpath -m -- "$SHORT_B_CACHE")
    check_destination "$SHORT_B_CACHE"
    export SHORT_B_CACHE
fi

if [[ ! -f "$raw" || -e "$output" ]]; then
    printf 'Supply one original PCD and a new output directory.\n' >&2
    exit 2
fi

gpu=${3-${CUDA_VISIBLE_DEVICES-GPU-a8e2ade1-10ff-1d4a-303e-1b195183b2e5}}
exec "$base/run_short_b_single.sh" "$raw" "$output" "$gpu"
