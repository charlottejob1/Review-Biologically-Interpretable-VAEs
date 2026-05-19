#!/usr/bin/env bash
# Create Vega conda env (CPU or GPU).
# Usage:
#   bash environments/create_vega_env.sh cpu    # default
#   bash environments/create_vega_env.sh gpu    # Linux + NVIDIA only
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-cpu}"

if [[ "${MODE}" == "gpu" ]]; then
  if [[ "$(uname -s)" == "Darwin" ]]; then
    echo "Error: vega_env_gpu.yml is for Linux with NVIDIA GPU only." >&2
    exit 1
  fi
  echo "Creating GPU env (vega-gpu)..."
  conda env create -f "${REPO_ROOT}/environments/vega_env_gpu.yml" "${@:2}"
  echo "Done. Activate with: conda activate vega-gpu"
  exit 0
fi

echo "Creating CPU env (vega)..."
if [[ "$(uname -m)" == "arm64" && "$(uname -s)" == "Darwin" ]]; then
  echo "Apple Silicon: using CONDA_SUBDIR=osx-64 (x86 / Rosetta)."
  CONDA_SUBDIR=osx-64 conda env create -f "${REPO_ROOT}/environments/vega_env.yml" "${@:2}"
else
  conda env create -f "${REPO_ROOT}/environments/vega_env.yml" "${@:2}"
fi
echo "Done. Activate with: conda activate vega"
