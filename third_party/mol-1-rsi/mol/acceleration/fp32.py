import math
import os
import torch
import triton
import triton.language as tl

@triton.jit
def _mm(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, AB: tl.constexpr, AM: tl.constexpr, AK: tl.constexpr, BB: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr, BN_TILE: tl.constexpr, BK_TILE: tl.constexpr, PRODUCT: tl.constexpr='tf32x3'):
    mi = tl.program_id(0) * BM + tl.arange(0, BM)
    ni = tl.program_id(1) * BN_TILE + tl.arange(0, BN_TILE)
    ki = tl.arange(0, BK_TILE)
    batch = tl.program_id(2)
    acc = tl.full((BM, BN_TILE), 0, tl.float32)
    for start in range(tl.cdiv(K, BK_TILE)):
        kk = start * BK_TILE + ki
        a = tl.load(A + batch * AB + mi[:, None] * AM + kk[None, :] * AK, (mi[:, None] < M) & (kk[None, :] < K), 0)
        b = tl.load(B + batch * BB + kk[:, None] * BK + ni[None, :] * BN, (kk[:, None] < K) & (ni[None, :] < N), 0)
        if PRODUCT == 'tf32rn':
            a = tl.inline_asm_elementwise('cvt.rna.tf32.f32 $0, $1;', constraints='=r,r', args=[a], dtype=tl.float32, is_pure=True, pack=1)
            b = tl.inline_asm_elementwise('cvt.rna.tf32.f32 $0, $1;', constraints='=r,r', args=[b], dtype=tl.float32, is_pure=True, pack=1)
            acc = tl.dot(a, b, acc, input_precision='tf32')
        else:
            acc = tl.dot(a, b, acc, input_precision='tf32x3')
    tl.store(Y + batch * M * N + mi[:, None] * N + ni[None, :], acc, (mi[:, None] < M) & (ni[None, :] < N))

def product():
    value = os.getenv('MOL_ACCEL_FP32_PRODUCT', 'tf32x3')
    if value not in ('tf32x3', 'tf32rn'):
        raise ValueError('MOL_ACCEL_FP32_PRODUCT must be tf32x3 or tf32rn')
    return value

def mm(a, b):
    if a.ndim not in (2, 3) or a.ndim != b.ndim or a.shape[-1] != b.shape[-2]:
        raise ValueError('mm expects compatible rank-2 or rank-3 operands')
    if a.dtype != torch.float32 or b.dtype != torch.float32 or (not a.is_cuda) or (a.device != b.device):
        raise ValueError('mm requires FP32 CUDA operands on the same device')
    if a.ndim == 3 and a.shape[0] != b.shape[0]:
        raise ValueError('mm batch dimensions must match')
    if os.getenv('MOL_ACCEL_FP32_CUBLAS', '0') == '1':
        if product() != 'tf32rn':
            raise ValueError('FP32 cuBLAS candidate requires explicit tf32rn')
        from .cublas import mm as cublas_mm
        return cublas_mm(a, b)
    (m, k) = a.shape[-2:]
    n = b.shape[-1]
    batches = a.shape[0] if a.ndim == 3 else 1
    y = torch.empty((*a.shape[:-1], n), device=a.device, dtype=torch.float32)
    if m * n * batches == 0:
        return y
    _mm[triton.cdiv(m, 32), triton.cdiv(n, 64), batches](a, b, y, m, n, k, a.stride(0) if a.ndim == 3 else 0, a.stride(-2), a.stride(-1), b.stride(0) if b.ndim == 3 else 0, b.stride(-2), b.stride(-1), 32, 64, 32, product(), num_warps=4, num_stages=3)
    return y

def install_fp32_matmul(model, stats):
    from mol.model.modules.primitives import Linear
    from mol.model.triangular.layers import OpenfoldLinear

    def bind(module):
        original = module.forward

        def forward(x):
            if module.training or torch.is_grad_enabled() or (not x.is_cuda) or (x.dtype != torch.float32) or (module.weight.dtype != torch.float32) or (torch.is_autocast_enabled('cuda') and torch.get_autocast_dtype('cuda') != torch.float32) or (getattr(module, 'precision', None) is not None) or (math.prod(x.shape[:-1]) < 256) or (min(module.weight.shape) < 32):
                stats['fp32_linear_fallback'] += 1
                return original(x)
            stats['fp32_linear_' + product()] += 1
            out = mm(x.reshape(-1, x.shape[-1]), module.weight.t())
            if module.bias is not None:
                out = out + module.bias
            return out.reshape(*x.shape[:-1], module.weight.shape[0])
        module.forward = forward
    for (name, module) in model.named_modules():
        if not name.startswith('diffusion_module.') and isinstance(module, (Linear, OpenfoldLinear)):
            bind(module)
