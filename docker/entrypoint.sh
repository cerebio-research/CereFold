#!/usr/bin/env bash
set -euo pipefail
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
exec "${CEREFOLD_ENVS_DIR:?}/cerefold-control/bin/python" -m cerefold.cli "$@"
