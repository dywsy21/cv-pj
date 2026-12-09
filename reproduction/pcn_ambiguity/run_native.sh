#!/usr/bin/env bash
# Usage: bash run_native.sh screen|sample hyper-pcn|simba GPU --data ... --output ... [--selection ...]
set -eu
phase=$1 model=$2 gpu=$3
shift 3
script_dir=$(cd "$(dirname "$0")" && pwd)
deployment=${PCN_DEPLOYMENT:-/home/behavior/pcn-cv-pj-20261125/frontier-20261126.SR7SLnoa}
candidate_dir="$deployment/candidates"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONPATH="$candidate_dir:$deployment/ops/source"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python_bin=${PCN_MAIN_PYTHON:-/home/behavior/vla-experiments/platform/.venv/bin/python}
if [[ "$model" == simba ]]; then
    python_bin="$candidate_dir/simba-venv/bin/python"
    export CUDA_HOME=/usr/local/cuda
    export PATH="$candidate_dir/simba-venv/bin:$candidate_dir/deps/bin:$CUDA_HOME/bin:$PATH"
    export CPATH="$candidate_dir/py310headers/usr/include/python3.10:$candidate_dir/py310headers/usr/include${CPATH:+:$CPATH}"
    export TORCHINDUCTOR_CACHE_DIR="$candidate_dir/runtime-cache/inductor"
    export TRITON_CACHE_DIR="$candidate_dir/runtime-cache/triton"
    export XDG_CACHE_HOME="$candidate_dir/runtime-cache/xdg"
    export TMPDIR="$candidate_dir/runtime-cache/tmp"
else
    export PYTHONPATH="$candidate_dir:$candidate_dir/deps:$deployment/ops/source"
fi
exec "$python_bin" -u "$script_dir/infer.py" "$phase" "$model" "$@"
