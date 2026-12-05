# A100 Kernel Source and Validation

## Large-MSA LayerNorm guard

The model runtime guards PyTorch 2.7.1 CUDA LayerNorm's unsigned 32-bit row offsets. A large MSA tensor can exceed `2**32` elements, causing the vectorized kernel to wrap offsets. Workers split only these oversized normalizations into independent row chunks, preserving dtype, learned parameters, epsilon, and every MSA row. See [the PyTorch kernel](https://github.com/pytorch/pytorch/blob/v2.7.1/aten/src/ATen/native/cuda/layer_norm_kernel.cu#L218) and [`native_layer_norm.py`](../src/cerefold/native_layer_norm.py).

Run the optional large-tensor CUDA regression (requires at least 32 GiB free GPU memory):

```bash
CEREFOLD_RUN_LARGE_GPU_TEST=1 .conda/envs/cerefold-mol1/bin/python \
  -m unittest discover -s tests -p test_native_layer_norm.py -v
```

## A100 (`sm80`) acceleration kernels

`mol-1-rsi` uses the pinned upstream acceleration sources, prebuilt `sm80` binaries (Python 3.12 / PyTorch 2.7.1 / CUDA 12.6), integrity manifests, and numerical test vectors under `third_party/accel_upstream/`. Native package `build/` directories and `.pt` test vectors are part of the source release and must not be filtered out of Git or Docker.

Verify the shipped prebuilt kernels on an A100:

```bash
.conda/envs/cerefold-mol1/bin/python scripts/rebuild_kernels.py \
  --verify-prebuilt --output .cache/kernel-gates
```

Rebuild triangle attention and triangular multiplication from the retained CUDA sources in a separate directory and run the numerical gates:

```bash
.conda/envs/cerefold-mol1/bin/python scripts/rebuild_kernels.py \
  --test --output .cache/kernel-rebuild
```

Building requires `nvcc` and a C++ compiler (included in the Docker image); testing requires an A100 (`sm80`). Do not use `--generate`, `vectors make`, or rewritten expected tensors to validate a new binary.
