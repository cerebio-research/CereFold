#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
conda_root=${CEREFOLD_CONDA_ROOT:-"$root/.conda"}
envs=${CEREFOLD_ENVS_DIR:-"$conda_root/envs"}
export CEREFOLD_ROOT="$root" CEREFOLD_ENVS_DIR="$envs" PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
exec "$envs/cerefold-control/bin/python" -m cerefold.cli doctor "$@"
