import torch
import triton

def gated(x, wg, wp, mask=None, other=None, transpose=False, precision=1):
    from cuequivariance_ops.triton import fused_sigmoid_gated_dual_gemm_forward_kernel as kernel
    shape = x.shape
    x = x.reshape(-1, x.shape[-1]).contiguous()
    other = None if other is None else other.reshape_as(x).contiguous()
    (m, k) = x.shape
    n = wg.shape[0]
    if k not in (320, 448) or n % 64 or x.dtype != torch.float32:
        raise ValueError('A100 tuned gated GEMM requires FP32 C=320/448 and output width divisible by 64')
    (wg, wp) = (wg.contiguous(), wp.contiguous())
    mask = None if mask is None else mask.reshape(-1).contiguous()
    if mask is not None and mask.numel() != m:
        raise ValueError('Mask shape does not match rows')
    out = torch.empty((n, m) if transpose else (m, n), device=x.device, dtype=x.dtype)
    kernel[triton.cdiv(m, 64), n // 64, 1](x, other, wg, wp, None, None, mask, m, n, k, out, TILE_M=64, TILE_N=64, TILE_K=32, PRECISION=precision, APPLY_MASK=mask is not None, TRANSPOSE_OUT=transpose, TWO_INPUTS=other is not None, HAS_B1=False, HAS_B2=False, NEEDS_INT64=max(m * k, m * n) >= 2 ** 31 - 1, num_stages=3, num_warps=4)
    return out.reshape((n, *shape[:-1]) if transpose else (*shape[:-1], n))
