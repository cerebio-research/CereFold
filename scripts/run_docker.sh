#!/usr/bin/env bash
set -euo pipefail
image=${CEREFOLD_IMAGE:-cerefold:local}
outputs=${CEREFOLD_OUTPUTS_DIR:-"$PWD/outputs"}
cache=${CEREFOLD_CACHE_DIR:-"$PWD/.cache"}
mkdir -p "$outputs" "$cache"
options=(--rm --gpus all --shm-size "${CEREFOLD_SHM_SIZE:-64g}"
  --user "$(id -u):$(id -g)"
  --env OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
  --env MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
  --volume "$(realpath "$outputs"):/outputs"
  --volume "$(realpath "$cache"):/cache")
if [[ ${CUDA_VISIBLE_DEVICES+x} ]]; then
  options+=(--env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
fi
if [[ -n ${CEREFOLD_DATA_DIR:-} ]]; then
  options+=(--volume "$(realpath "$CEREFOLD_DATA_DIR"):/data:ro")
fi
if [[ -n ${CEREFOLD_WEIGHTS_DIR:-} ]]; then
  options+=(--volume "$(realpath "$CEREFOLD_WEIGHTS_DIR"):/weights:ro")
fi
if [[ -t 0 && -t 1 ]]; then options+=(-it); fi
if [[ -n ${CEREFOLD_CONFIG_FILE:-} ]]; then
  options+=(--volume "$(realpath "$CEREFOLD_CONFIG_FILE"):/config/local.yaml:ro")
fi
if [[ ${CEREFOLD_DOCKER_OFFLINE:-0} == 1 ]]; then
  options+=(--network none)
fi
exec docker run "${options[@]}" "$image" "$@"
