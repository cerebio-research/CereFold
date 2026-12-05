from __future__ import annotations
import numpy as np
import torch
import triton
import triton.language as tl
_F = np.float32
RCP3 = float(_F(1.0) / _F(3.0))

@triton.jit
def _add(a, b):
    return tl.inline_asm_elementwise('add.rn.f32 $0, $1, $2;', '=f,f,f', [a, b], dtype=tl.float32, is_pure=True, pack=1)

@triton.jit
def _sub(a, b):
    return tl.inline_asm_elementwise('sub.rn.f32 $0, $1, $2;', '=f,f,f', [a, b], dtype=tl.float32, is_pure=True, pack=1)

@triton.jit
def _mul(a, b):
    return tl.inline_asm_elementwise('mul.rn.f32 $0, $1, $2;', '=f,f,f', [a, b], dtype=tl.float32, is_pure=True, pack=1)

@triton.jit
def _fma(a, b, c):
    return tl.inline_asm_elementwise('fma.rn.f32 $0, $1, $2, $3;', '=f,f,f,f', [a, b, c], dtype=tl.float32, is_pure=True, pack=1)

@triton.jit
def _div(a, b):
    return tl.inline_asm_elementwise('div.rn.f32 $0, $1, $2;', '=f,f,f', [a, b], dtype=tl.float32, is_pure=True, pack=1)

@triton.jit
def _rsqrt(a):
    return tl.inline_asm_elementwise('rsqrt.approx.f32 $0, $1;', '=f,f', [a], dtype=tl.float32, is_pure=True, pack=1)

@triton.jit
def _const_like(x, v: tl.constexpr):
    return tl.zeros_like(x) + v

@triton.jit
def _online4(x0, x1, x2, x3, RCP3: tl.constexpr):
    zero = tl.zeros_like(x0)
    d = _sub(x0, zero)
    m = _fma(d, _const_like(x0, 1.0), zero)
    s = _fma(d, _sub(x0, m), zero)
    d = _sub(x1, m)
    m = _fma(d, _const_like(x0, 0.5), m)
    s = _fma(d, _sub(x1, m), s)
    d = _sub(x2, m)
    m = _fma(d, _const_like(x0, RCP3), m)
    s = _fma(d, _sub(x2, m), s)
    d = _sub(x3, m)
    m = _fma(d, _const_like(x0, 0.25), m)
    s = _fma(d, _sub(x3, m), s)
    return (m, s)

@triton.jit
def _combine(mb, sb, ma, sa, CB: tl.constexpr, CA: tl.constexpr):
    COEF: tl.constexpr = 1.0 / (CA + CB)
    NB: tl.constexpr = COEF * CB
    NA: tl.constexpr = CA * COEF
    delta = _sub(mb, ma)
    na = _const_like(ma, NA)
    nb = _const_like(mb, NB)
    ca = _const_like(ma, CA)
    mean = _fma(ma, na, _mul(nb, mb))
    dd = _mul(delta, delta)
    t = _mul(ca, dd)
    sig = _fma(nb, t, _add(sa, sb))
    return (mean, sig)

@triton.jit
def _combine_empty_A(mb, sb, CB: tl.constexpr):
    COEF: tl.constexpr = 1.0 / CB
    NB: tl.constexpr = COEF * CB
    zero = tl.zeros_like(mb)
    delta = _sub(mb, zero)
    mean = _fma(zero, zero, _mul(_const_like(mb, NB), mb))
    dd = _mul(delta, delta)
    t = _mul(zero, dd)
    sig = _fma(_const_like(mb, NB), t, _add(zero, sb))
    return (mean, sig)

@triton.jit
def _halve(m, s, W: tl.constexpr, CNT: tl.constexpr):
    m3 = tl.reshape(m, (m.shape[0], 2, W // 2))
    s3 = tl.reshape(s, (s.shape[0], 2, W // 2))
    m3 = tl.permute(m3, (0, 2, 1))
    s3 = tl.permute(s3, (0, 2, 1))
    (mb, ma) = tl.split(m3)
    (sb, sa) = tl.split(s3)
    return _combine(mb, sb, ma, sa, CNT, CNT)

@triton.jit
def _lanes4(x, LANES: tl.constexpr):
    x4 = tl.reshape(x, (x.shape[0], LANES, 2, 2))
    (xe, xo) = tl.split(x4)
    (x0, x2) = tl.split(xe)
    (x1, x3) = tl.split(xo)
    return (x0, x1, x2, x3)

@triton.jit
def mean_rstd_128(x, eps, RCP3: tl.constexpr):
    (x0, x1, x2, x3) = _lanes4(x, 32)
    (m, s) = _online4(x0, x1, x2, x3, RCP3)
    (m, s) = _halve(m, s, 32, 4.0)
    (m, s) = _halve(m, s, 16, 8.0)
    (m, s) = _halve(m, s, 8, 16.0)
    (m, s) = _halve(m, s, 4, 32.0)
    (m, s) = _halve(m, s, 2, 64.0)
    m = tl.reshape(m, (x.shape[0],))
    s = tl.reshape(s, (x.shape[0],))
    (m, s) = _combine_empty_A(m, s, 128.0)
    (m, s) = _combine_empty_A(m, s, 128.0)
    var = _div(s, _const_like(s, 128.0))
    rstd = _rsqrt(_add(var, tl.zeros_like(s) + eps))
    return (m, rstd)

@triton.jit
def mean_rstd_64(x, eps, RCP3: tl.constexpr):
    (x0, x1, x2, x3) = _lanes4(x, 16)
    (m, s) = _online4(x0, x1, x2, x3, RCP3)
    (m, s) = _combine_empty_A(m, s, 4.0)
    (m, s) = _halve(m, s, 16, 4.0)
    (m, s) = _halve(m, s, 8, 8.0)
    (m, s) = _halve(m, s, 4, 16.0)
    (m, s) = _halve(m, s, 2, 32.0)
    m = tl.reshape(m, (x.shape[0],))
    s = tl.reshape(s, (x.shape[0],))
    (m, s) = _combine_empty_A(m, s, 64.0)
    (m, s) = _combine_empty_A(m, s, 64.0)
    var = _div(s, _const_like(s, 64.0))
    rstd = _rsqrt(_add(var, tl.zeros_like(s) + eps))
    return (m, rstd)

@triton.jit
def affine_rows(x, mean, rstd, g, b, AFFINE: tl.constexpr):
    u = _mul(tl.broadcast_to(rstd[:, None], x.shape), _sub(x, tl.broadcast_to(mean[:, None], x.shape)))
    if AFFINE == 3:
        y = _fma(u, tl.broadcast_to(g[None, :], x.shape), tl.broadcast_to(b[None, :], x.shape))
    elif AFFINE == 1:
        y = _mul(u, tl.broadcast_to(g[None, :], x.shape))
    else:
        y = u
    return y

@triton.jit
def ln_rows_128(x, g, b, eps, AFFINE: tl.constexpr, RCP3: tl.constexpr):
    (mean, rstd) = mean_rstd_128(x, eps, RCP3)
    return affine_rows(x, mean, rstd, g, b, AFFINE)

@triton.jit
def ln_rows_64(x, g, b, eps, AFFINE: tl.constexpr, RCP3: tl.constexpr):
    (mean, rstd) = mean_rstd_64(x, eps, RCP3)
    return affine_rows(x, mean, rstd, g, b, AFFINE)

@triton.jit
def _ln_kernel(X, G, Bt, Y, rows, stride_row, eps, C: tl.constexpr, BM: tl.constexpr, AFFINE: tl.constexpr, OUT_BF16: tl.constexpr, RCP3: tl.constexpr):
    pid = tl.program_id(0)
    r = pid * BM + tl.arange(0, BM)
    c = tl.arange(0, C)
    msk = r < rows
    x = tl.load(X + r[:, None].to(tl.int64) * stride_row + c[None, :], mask=msk[:, None], other=0.0).to(tl.float32)
    if AFFINE & 1:
        g = tl.load(G + c).to(tl.float32)
    else:
        g = tl.zeros((C,), dtype=tl.float32) + 1.0
    if AFFINE & 2:
        b = tl.load(Bt + c).to(tl.float32)
    else:
        b = tl.zeros((C,), dtype=tl.float32)
    if C == 128:
        y = ln_rows_128(x, g, b, eps, AFFINE, RCP3)
    else:
        y = ln_rows_64(x, g, b, eps, AFFINE, RCP3)
    if OUT_BF16:
        y = y.to(tl.bfloat16)
    tl.store(Y + r[:, None].to(tl.int64) * C + c[None, :], y, mask=msk[:, None])

def layer_norm_triton(x2d: torch.Tensor, weight, bias, eps: float=1e-05, out_dtype=torch.float32, BM: int=16, num_warps: int=4) -> torch.Tensor:
    (rows, C) = (int(x2d.shape[0]), int(x2d.shape[1]))
    assert C in (64, 128) and x2d.stride(1) == 1
    aff = (1 if weight is not None else 0) | (2 if bias is not None else 0)
    assert aff in (0, 1, 3)
    y = torch.empty((rows, C), dtype=out_dtype, device=x2d.device)
    g = weight if weight is not None else x2d
    b = bias if bias is not None else x2d
    grid = (triton.cdiv(rows, BM),)
    _ln_kernel[grid](x2d, g, b, y, rows, x2d.stride(0), float(np.float32(eps)), C=C, BM=BM, AFFINE=aff, OUT_BF16=out_dtype == torch.bfloat16, RCP3=RCP3, num_warps=num_warps)
    return y
