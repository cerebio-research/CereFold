# Docker

## Build the image

```bash
docker buildx build --load --tag cerefold:local .
```

The Dockerfile uses the pinned public NVIDIA CUDA 12.6.3 development image on `nvcr.io` (`--build-arg BASE_IMAGE=<image@sha256:digest>` to override). It installs system libraries, checksum-verified Miniforge, and all three isolated Conda environments. No GPU is required at build time.

To cache the environment layers separately during development:

```bash
docker buildx build --target environments --tag cerefold:envs .
```

## Run inference and evaluation

Requires a compatible NVIDIA driver and NVIDIA Container Toolkit on the host:

```bash
export CEREFOLD_IMAGE=cerefold:local
export CUDA_VISIBLE_DEVICES=0,2,4,6
export CEREFOLD_DATA_DIR=/absolute/path/to/data
export CEREFOLD_WEIGHTS_DIR=/absolute/path/to/weights
export CEREFOLD_OUTPUTS_DIR="$PWD/outputs"
export CEREFOLD_CACHE_DIR="$PWD/.cache"

bash scripts/run_docker.sh doctor --expected-gpus 4
bash scripts/run_docker.sh run \
  --config /opt/cerefold/configs/docker.yaml \
  --dataset foldbench_abag \
  --model mol-1-rsi \
  --output /outputs/abag
```

`scripts/run_docker.sh` preserves `CUDA_VISIBLE_DEVICES`, runs as the calling host UID/GID, mounts data and weights read-only at `/data` and `/weights`, and persists `/outputs` and `/cache`. Shared memory defaults to `64g` (override with `CEREFOLD_SHM_SIZE`). Ensure host RAM is sufficient for one resident model per visible GPU.

For custom paths or CPU worker counts, mount a custom YAML config via `CEREFOLD_CONFIG_FILE` (mounted read-only at `/config/local.yaml`, using in-container paths):

```bash
export CEREFOLD_CONFIG_FILE="$PWD/configs/my-docker.yaml"
bash scripts/run_docker.sh run \
  --config /config/local.yaml \
  --dataset cofold_arena \
  --model mol-1-rsi \
  --output /outputs/arena
```

Once resources are in place, set `CEREFOLD_DOCKER_OFFLINE=1` to run with `--network none`.
