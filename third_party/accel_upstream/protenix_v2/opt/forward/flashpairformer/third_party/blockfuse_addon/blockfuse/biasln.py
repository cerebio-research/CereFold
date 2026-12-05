from __future__ import annotations
import torch
import triton
import triton.language as tl
from fpf_mkpf.kernels import _ln_rows, HAS_WELFORD, _LN_ARITH

@triton.jit
def _bias_ln_kernel(Z, LNW, LNB, WB, BIAS, NI, NJ, s_zi, s_zj, eps, C: tl.constexpr, H: tl.constexpr, HB: tl.constexpr, BI: tl.constexpr, BJ: tl.constexpr, LN_ARITH: tl.constexpr, FMA_M2: tl.constexpr, FMA_MERGE: tl.constexpr, FMA_AFF: tl.constexpr):
    BM: tl.constexpr = BI * BJ
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    r = tl.arange(0, BM)
    ii = pid_i * BI + r // BJ
    jj = pid_j * BJ + r % BJ
    rmask = (ii < NI) & (jj < NJ)
    rc = tl.arange(0, C)
    ii64 = ii.to(tl.int64)
    jj64 = jj.to(tl.int64)
    zoff = ii64 * s_zi + jj64 * s_zj
    zt = tl.load(Z + zoff[:, None] + rc[None, :], mask=rmask[:, None], other=0.0)
    wln = tl.load(LNW + rc).to(tl.float32)
    bln = tl.load(LNB + rc).to(tl.float32)
    x = _ln_rows(zt, wln, bln, rmask, eps, C, BM, LN_ARITH, FMA_M2, FMA_MERGE, FMA_AFF)
    rb = tl.arange(0, HB)
    wbT = tl.load(WB + rb[None, :].to(tl.int64) * C + rc[:, None])
    accb = tl.dot(x, wbT)
    b32 = accb.to(tl.bfloat16).to(tl.float32)
    NJ64 = NJ.to(tl.int64)
    boff = (rb[None, :].to(tl.int64) * NI + ii64[:, None]) * NJ64 + jj64[:, None]
    tl.store(BIAS + boff, b32, mask=rmask[:, None] & (rb[None, :] < H))

def bias_ln(module, z, cch, ending: bool, ln_arith='welford', fma_flags=(True, True, True), cfg=None, out=None):
    assert z.dim() == 3 and z.dtype == torch.bfloat16 and (z.stride(-1) == 1)
    (C, H, HB) = (cch['C'], cch['H'], cch['HB'])
    if ending:
        (NI, NJ, s_zi, s_zj) = (int(z.shape[1]), int(z.shape[0]), z.stride(1), z.stride(0))
    else:
        (NI, NJ, s_zi, s_zj) = (int(z.shape[0]), int(z.shape[1]), z.stride(0), z.stride(1))
    la = _LN_ARITH[ln_arith]
    if la == 2:
        assert HAS_WELFORD and C == 256
    cfg = cfg or dict(BI=8, BJ=16, num_warps=8, num_stages=2)
    (BI, BJ) = (int(cfg['BI']), int(cfg['BJ']))
    bias = torch.empty((H, NI, NJ), dtype=torch.float32, device=z.device) if out is None else out
    assert tuple(bias.shape) == (H, NI, NJ) and bias.is_contiguous() and (bias.dtype == torch.float32)
    grid = (triton.cdiv(NI, BI), triton.cdiv(NJ, BJ))
    _bias_ln_kernel[grid](z, cch['lnw'], cch['lnb'], cch['wb'], bias, NI, NJ, s_zi, s_zj, float(cch['eps']), C=C, H=H, HB=HB, BI=BI, BJ=BJ, LN_ARITH=la, FMA_M2=bool(fma_flags[0]), FMA_MERGE=bool(fma_flags[1]), FMA_AFF=bool(fma_flags[2]), num_warps=int(cfg['num_warps']), num_stages=int(cfg.get('num_stages', 2)))
    return bias
