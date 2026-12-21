# Model Card: CereFold

## Supported models

### Mol-1-RSI (code + weights)

- **`mol-1-rsi`**: FP32 diffusion sampling (200 steps, 10 trunk cycles, diffusion chunk size 1) with precomputed paired/unpaired MSA and structural templates enabled (`third_party/mol-1-rsi/`).
- Two sanitized inference checkpoints are released on HuggingFace (`mol-1-rsi-v1.pt` and `mol-1-rsi-v2.pt`), each storing pure model weights (`model` state_dict, 4,048 FP32 tensors, compatible with `torch.load(..., weights_only=True)`).
- Supports `--mol-acceleration accelerated` (default, using local TF32RN / TF32x3 operator acceleration and CUDA graphs up to 1,200 tokens) and `--mol-acceleration off` (standard operator path). Note that accelerated mode uses mixed-precision local products and can increase peak GPU memory or produce small numerical differences compared to `--mol-acceleration off`.
- Optional diffusion sampling controls (`--fks`, `--sampler boltz_perturb`, or both) are available in both `cerefold run` and `cerefold infer`. Both are disabled by default (`--sampler edm`). Enabling either control automatically disables operator acceleration and diffusion conditioning/pair-bias caches, and can significantly increase runtime and peak VRAM. `--fks` uses model-predicted global ipTM (without reference structures) across all samples in a seed (`--samples >= 2`) and requires multi-chain inputs.

### Protenix-v2-RSI (inference code only — weights not distributed)

- **`protenix-v2-rsi`**: BF16 diffusion sampling (200 steps, 10 trunk cycles) with precomputed paired/unpaired MSA and structural templates enabled (`third_party/protenix-v2-rsi/`), sharing the same A100 acceleration stack (`third_party/accel_upstream/`), offline CCD caches, and optional `--fks` / `--sampler boltz_perturb` controls.
- **Weights are not distributed** in this release. Supply a compatible Protenix-v2 diffusion checkpoint via `configs/local.yaml` (`assets.protenix-v2-rsi.checkpoint`) or `cerefold infer --model protenix-v2-rsi -- --model protenix-v2-rsi --weights /path/to/checkpoint.pt ...`.

## Hardware support

The bundled acceleration kernels target Linux `x86_64` on NVIDIA A100 (`sm80`, 80 GB recommended) with Python 3.12, PyTorch 2.7.1, and CUDA 12.6. Native kernel sources, prebuilt `sm80` binaries, and numerical test vectors are retained under `third_party/accel_upstream/`. Running on other GPU architectures requires separate validation; CPU-only inference is not supported.

## Evaluation scope and limitations

- Benchmark panels, template date cutoffs, and feature formats are documented in [assets.md](assets.md); scoring rules and aggregation definitions are documented in [metrics.md](metrics.md).
- FoldBench uses `42, 2021, 333, 69, 1221` for both Mol-1-RSI checkpoints and `42, 66, 101, 2024, 8888` for Protenix-v2-RSI. Both models use `42, 66, 101, 2024, 8888` on AF3-AB and PXMeter-AB and `42` on CoFold-Arena. Each seed produces 5 samples by default.
- Very large complexes can exceed 80 GB VRAM in FP32 and are recorded as whole-complex CUDA OOM exclusions in `REPORT.md` and `summary.json`.
- Training-set overlap can vary by benchmark panel; results should be interpreted alongside panel-specific release-date cutoffs and homology considerations rather than assumed strictly zero-overlap across all panels.

## Intended use

This software and its associated weights are intended for research in biomolecular structure prediction and reproducible benchmarking.
