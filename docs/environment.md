# Runtime Environments

CereFold isolates orchestration, model inference, and offline structure evaluation into three standard Conda environments defined under `envs/`.

## Hardware and OS requirements

- **OS**: Linux `x86_64` (validated on Ubuntu 22.04 LTS)
- **GPU**: NVIDIA A100 (`sm80`, 80 GB recommended for large multi-chain complexes) with an NVIDIA driver supporting CUDA 12.6+
- **System libraries**: `build-essential`, `hmmer`, `kalign`, `libtiff5` (required by OpenStructure 2.8 on Ubuntu 22.04), `libglib2.0-0`, `libgl1`, `libxrender1`, `pkg-config`, `curl`, `git`

The bundled A100 acceleration kernels under `third_party/accel_upstream/` target `sm80` with **Python 3.12 + PyTorch 2.7.1+cu126 + Triton 3.3.1**. See [kernels.md](kernels.md) for prebuilt verification and source rebuild instructions.

## Environment matrix

| Environment | Conda YAML | Role | Python | Key packages | Attached local source |
| --- | --- | --- | --- | --- | --- |
| `cerefold-control` | [`envs/cerefold-control.yaml`](../envs/cerefold-control.yaml) | `cerefold` CLI & multi-GPU scheduler | 3.11.14 | `PyYAML`, `packaging` | `src/cerefold/` |
| `cerefold-mol1` | [`envs/cerefold-mol1.yaml`](../envs/cerefold-mol1.yaml) | `mol-1-rsi` & `protenix-v2-rsi` GPU inference | 3.12.13 | `torch==2.7.1+cu126`, `triton==3.3.1`, `cuequivariance`, `rdkit`, `biotite`, `biopython` | `third_party/mol-1-rsi/` (`.pth`) + `third_party/protenix-v2-rsi/` (runtime cwd) |
| `cerefold-eval` | [`envs/cerefold-eval.yaml`](../envs/cerefold-eval.yaml) | Offline FoldBench / OpenStructure / `tinyprot` evaluation | 3.9.23 | `openstructure==2.8.0`, `biopython`, `lmdb`, `rustworkx`, `scipy` | `third_party/tinyprot/` |

You only ever need to activate `cerefold-control`; `cerefold` automatically spawns GPU workers in `cerefold-mol1` and CPU scoring workers in `cerefold-eval`.

## Setup with Conda (recommended on a GPU dev machine)

### 1. Install Ubuntu system packages

```bash
sudo bash scripts/setup_system.sh
```

### 2. Install Miniforge and all three Conda environments

```bash
bash scripts/bootstrap_conda.sh
bash scripts/setup_envs.sh
```

Useful environment variables and flags:

- Install a single environment:
  ```bash
  bash scripts/setup_envs.sh --env cerefold-mol1
  ```
- Reuse an existing Conda installation instead of `.conda/`:
  ```bash
  export CEREFOLD_CONDA_ROOT=/path/to/miniforge3
  export CEREFOLD_ENVS_DIR=/path/to/miniforge3/envs
  bash scripts/setup_envs.sh
  ```
- Use a mirror or pre-downloaded Miniforge installer when GitHub Releases is slow:
  ```bash
  CEREFOLD_MINIFORGE_INSTALLER=/path/to/Miniforge3-25.3.1-0-Linux-x86_64.sh bash scripts/bootstrap_conda.sh
  ```

### 3. Manual Conda creation (optional)

Each file under `envs/` is a standalone standard Conda environment specification. You can also create environments directly with `conda env create` and attach the local repository packages afterward:

```bash
for name in cerefold-control cerefold-mol1 cerefold-eval; do
  conda env create -p ".conda/envs/$name" -f "envs/$name.yaml"
done
bash scripts/setup_envs.sh --sources-only
```

## Verify the installation

```bash
source .conda/bin/activate .conda/envs/cerefold-control
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# Full GPU + kernel + OpenStructure check across all three environments
cerefold doctor --expected-gpus 8

# CPU-only environment verification (no GPU required)
cerefold doctor --cpu
```

## Setup with Docker

If you prefer a containerized runtime, see [docker.md](docker.md). The Dockerfile builds the same three Conda environments from `envs/*.yaml` on top of NVIDIA's CUDA 12.6.3 Ubuntu 22.04 development image.
