# Verification and Reproducibility

## Target environment

- **OS / CUDA**: Ubuntu 22.04, CUDA 12.6, Linux `x86_64`
- **Python / PyTorch**: Python 3.12, PyTorch 2.7.1+cu126, Triton 3.3.1
- **GPU**: NVIDIA A100-SXM4-80GB (`sm80`)
- **Container image**: built from the pinned public NVIDIA CUDA 12.6.3 devel base image on `nvcr.io`, with isolated environments for control, `mol-1-rsi`, and OST/`tinyprot` evaluation.

## Verification checks

### 1. Source and unit tests (CPU only)

```bash
python -m unittest discover -s tests -v
python scripts/release_check.py
```

Covers preset definitions, queue concurrency and whole-complex OOM isolation, resumable state handling, metric boundary/coverage validation, dataset entry validation, and source/manifest integrity checks.

### 2. Docker smoke check (GPU)

After downloading data and weights from HuggingFace per [assets.md](assets.md):

```bash
export CUDA_VISIBLE_DEVICES=0,1,2
export CEREFOLD_DOCKER_OFFLINE=1
bash scripts/run_docker.sh doctor --expected-gpus 3
bash scripts/run_docker.sh run \
  --config /opt/cerefold/configs/docker.yaml \
  --dataset foldbench_abag \
  --model mol-1-rsi \
  --limit 1 \
  --seeds 42 \
  --output /outputs/smoke

# Re-run the exact same command to verify receipt-checked resume:
bash scripts/run_docker.sh run \
  --config /opt/cerefold/configs/docker.yaml \
  --dataset foldbench_abag \
  --model mol-1-rsi \
  --limit 1 \
  --seeds 42 \
  --output /outputs/smoke
```

### 3. Single-GPU vs multi-GPU reproducibility and fault recovery (Conda)

With a local Conda setup, `foldbench_protein`, and the `mol-1-rsi` checkpoint prepared:

```bash
.conda/envs/cerefold-control/bin/python scripts/acceptance_local.py \
  --config configs/local.yaml \
  --output outputs/acceptance
```

### 4. Kernel verification (A100/sm80)

See [kernels.md](kernels.md) for prebuilt kernel gate verification, source rebuild instructions, and the large-MSA LayerNorm regression test.
