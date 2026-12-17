#!/usr/bin/env bash
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
programmes_dir=${SMARTSSD_PROGRAMMES_DIR:-"$HOME/programmes"}
piperag_dir="$programmes_dir/qrecc-piperag"
common_dir="$programmes_dir/qrecc-ragperf"
python="$piperag_dir/.venv-generation/bin/python"
xrt_setup=${SMARTSSD_XRT_SETUP:-"$HOME/.local/opt/smartssd-xrt-202120.2.12.427/sdk/setup.sh"}

if [[ ! -x "$python" || ! -f "$piperag_dir/.venv-generation/gptq_matvec.so" ]]; then
    printf 'PipeRAG generation environment is missing from %s\n' "$piperag_dir" >&2
    exit 2
fi
if [[ -f "$xrt_setup" ]]; then
    source "$xrt_setup"
fi

export PYTHONPATH="$piperag_dir:$common_dir/retrieval-common:$common_dir:$project_dir/host"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false

exec "$python" -u -B "$project_dir/rag/run.py" "$@"
