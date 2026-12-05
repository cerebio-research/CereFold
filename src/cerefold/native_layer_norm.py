"""Bound CUDA LayerNorm row offsets without changing its per-row computation.

PyTorch 2.7.1's vectorized CUDA kernel multiplies blockIdx.x by the normalized
width in unsigned 32-bit arithmetic. Large MSA tensors can exceed that range.
Each chunk calls the original model implementation with its original dtype,
parameters and epsilon. No MSA rows or feature channels are removed.
"""
from __future__ import annotations

import functools
import importlib
import math

MAX_ELEMENTS = (1 << 32) - 1
CHUNK_ROWS = 1 << 20
_stats = {'calls': 0, 'chunks': 0, 'max_elements': 0}


def row_chunked(original, module, value, *, chunk_rows=CHUNK_ROWS):
    import torch
    width = math.prod(module.c_in)
    rows = value.reshape(-1, width)
    step = min(chunk_rows, MAX_ELEMENTS // width)
    if step < 1:
        raise ValueError('Normalized LayerNorm shape exceeds the CUDA indexing limit')
    output = torch.empty_like(rows)
    chunks = 0
    for start in range(0, rows.shape[0], step):
        stop = min(start + step, rows.shape[0])
        output[start:stop].copy_(original(module, rows[start:stop]))
        chunks += 1
    _stats['calls'] += 1
    _stats['chunks'] += chunks
    _stats['max_elements'] = max(_stats['max_elements'], value.numel())
    return output.reshape(value.shape)


def install(package):
    """Patch only the native model's OpenFold LayerNorm inference entry point."""
    cls = importlib.import_module(package + '.model.triangular.layers').OpenFoldLayerNorm
    if getattr(cls.forward, '_cerefold_bounded_rows', False):
        return
    original = cls.forward

    @functools.wraps(original)
    def forward(module, x):
        if x.device.type == 'cuda' and x.numel() > MAX_ELEMENTS:
            return row_chunked(original, module, x)
        return original(module, x)

    forward._cerefold_bounded_rows = True
    cls.forward = forward


def snapshot():
    return dict(_stats)
