from __future__ import annotations
import types
from dataclasses import dataclass, field
import torch
import triton
import triton.language as tl
from torch import Tensor
import transformers.models.esmfold2.modeling_esmfold2_common as C
__all__ = ['enable', 'disable', 'trimul_residual', 'pair_trimul_residual', 'VARIANTS', 'Handle']
VARIANTS = ('fused', 'cueq_tiles')
PAD = 8
import transformers.models.esmfold2.kernels.fused_dual_gemm as _FDG
import transformers.models.esmfold2.kernels.trimul_with_residual as _TWR

@triton.jit
def _rows_of(offs_mp, N, Np):
    npnp = Np * Np
    b = offs_mp // npnp
    rem = offs_mp - b * npnp
    i = rem // Np
    j = rem - i * Np
    valid = (i < N) & (j < N)
    row = (b * N + i) * N + j
    return (valid, row)

@triton.jit
def _ln_tile(x, gam, bet, eps, CDIM: tl.constexpr):
    mean = tl.sum(x, axis=1) / CDIM
    xc = x - mean[:, None]
    var = tl.sum(xc * xc, axis=1) / CDIM
    rstd = 1.0 / tl.sqrt(var + eps)
    xhat = xc * rstd[:, None]
    return (xhat, rstd, (xhat * gam[None, :] + bet[None, :]).to(tl.bfloat16))

@triton.jit
def _ln_bwd_tile(dy, xhat, rstd, gam, CDIM: tl.constexpr):
    dxh = dy * gam[None, :]
    m1 = tl.sum(dxh, axis=1) / CDIM
    m2 = tl.sum(dxh * xhat, axis=1) / CDIM
    return (dxh - m1[:, None] - xhat * m2[:, None]) * rstd[:, None]

@triton.jit
def _k_ln_in(z_ptr, gam_ptr, bet_ptr, xp_ptr, xu_ptr, N, Np, M_pad, eps, CDIM: tl.constexpr, TILE_M: tl.constexpr):
    pid = tl.program_id(0)
    N = N.to(tl.int64)
    Np = Np.to(tl.int64)
    M_pad = M_pad.to(tl.int64)
    offs_mp = pid.to(tl.int64) * TILE_M + tl.arange(0, TILE_M).to(tl.int64)
    (valid, row) = _rows_of(offs_mp, N, Np)
    cols = tl.arange(0, CDIM)
    z = tl.load(z_ptr + row[:, None] * CDIM + cols[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    gam = tl.load(gam_ptr + cols)
    bet = tl.load(bet_ptr + cols)
    (_xh, _rs, xn) = _ln_tile(z, gam, bet, eps, CDIM)
    tl.store(xu_ptr + row[:, None] * CDIM + cols[None, :], xn, mask=valid[:, None])
    xn = tl.where(valid[:, None], xn, 0.0).to(tl.bfloat16)
    tl.store(xp_ptr + offs_mp[:, None] * CDIM + cols[None, :], xn)

@triton.jit
def _k_ln_out(o_ptr, gam_ptr, bet_ptr, x_ptr, N, Np, M_pad, eps, CDIM: tl.constexpr, TILE_M: tl.constexpr):
    pid = tl.program_id(0)
    N = N.to(tl.int64)
    Np = Np.to(tl.int64)
    M_pad = M_pad.to(tl.int64)
    offs_mp = pid.to(tl.int64) * TILE_M + tl.arange(0, TILE_M).to(tl.int64)
    (valid, row) = _rows_of(offs_mp, N, Np)
    cols = tl.arange(0, CDIM)
    cols64 = cols.to(tl.int64)
    o = tl.load(o_ptr + cols64[None, :] * M_pad + offs_mp[:, None]).to(tl.float32)
    gam = tl.load(gam_ptr + cols)
    bet = tl.load(bet_ptr + cols)
    (_xh, _rs, xn) = _ln_tile(o, gam, bet, eps, CDIM)
    tl.store(x_ptr + row[:, None] * CDIM + cols[None, :], xn, mask=valid[:, None])

@triton.jit
def _k_ln_out_bwd(o_ptr, gam_ptr, dx_ptr, do_ptr, N, Np, M_pad, eps, CDIM: tl.constexpr, TILE_M: tl.constexpr):
    pid = tl.program_id(0)
    N = N.to(tl.int64)
    Np = Np.to(tl.int64)
    M_pad = M_pad.to(tl.int64)
    offs_mp = pid.to(tl.int64) * TILE_M + tl.arange(0, TILE_M).to(tl.int64)
    (valid, row) = _rows_of(offs_mp, N, Np)
    cols = tl.arange(0, CDIM)
    cols64 = cols.to(tl.int64)
    o = tl.load(o_ptr + cols64[None, :] * M_pad + offs_mp[:, None]).to(tl.float32)
    gam = tl.load(gam_ptr + cols)
    (xh, rs, _y) = _ln_tile(o, gam, gam, eps, CDIM)
    dx = tl.load(dx_ptr + row[:, None] * CDIM + cols[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    d_o = _ln_bwd_tile(dx, xh, rs, gam, CDIM)
    d_o = tl.where(valid[:, None], d_o, 0.0)
    tl.store(do_ptr + cols64[None, :] * M_pad + offs_mp[:, None], d_o.to(tl.bfloat16))

@triton.jit
def _k_ln_in_bwd(z_ptr, gam_ptr, dxp_ptr, dxu_ptr, dn_ptr, dz_ptr, N, Np, M_pad, eps, CDIM: tl.constexpr, TILE_M: tl.constexpr):
    pid = tl.program_id(0)
    N = N.to(tl.int64)
    Np = Np.to(tl.int64)
    M_pad = M_pad.to(tl.int64)
    offs_mp = pid.to(tl.int64) * TILE_M + tl.arange(0, TILE_M).to(tl.int64)
    (valid, row) = _rows_of(offs_mp, N, Np)
    cols = tl.arange(0, CDIM)
    z = tl.load(z_ptr + row[:, None] * CDIM + cols[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    gam = tl.load(gam_ptr + cols)
    (xh, rs, _y) = _ln_tile(z, gam, gam, eps, CDIM)
    dx = tl.load(dxp_ptr + offs_mp[:, None] * CDIM + cols[None, :]).to(tl.float32)
    dx = dx + tl.load(dxu_ptr + row[:, None] * CDIM + cols[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    dz = _ln_bwd_tile(dx, xh, rs, gam, CDIM)
    dz = dz + tl.load(dn_ptr + row[:, None] * CDIM + cols[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    tl.store(dz_ptr + row[:, None] * CDIM + cols[None, :], dz.to(tl.bfloat16), mask=valid[:, None])
_LN_TILE_M = 16
_LN_WARPS = 4

def _padded(n: int) -> int:
    return -(-n // PAD) * PAD

def _weights(engine: 'C.TriangleMultiplicativeBlock', cache: dict) -> dict:
    key = id(engine)
    ver = tuple((int(p._version) for p in engine.parameters()))
    ent = cache.get(key)
    if ent is not None and ent['ver'] == ver:
        return ent
    bf = lambda t: t.detach().to(torch.bfloat16).contiguous()
    f32 = lambda t: t.detach().float().contiguous()
    (p_in, g_in) = engine.split_kernel_weights()
    ent = dict(ver=ver, engine_ref=engine, w_val=bf(p_in), w_gate=bf(g_in), g_in=f32(engine.norm_start.weight), b_in=f32(engine.norm_start.bias), g_out=f32(engine.norm_mix.weight), b_out=f32(engine.norm_mix.bias), w_p=bf(engine.proj_emit.weight), w_g=bf(engine.proj_gate.weight), flow=engine.flow)
    ent['w_in'] = torch.cat([ent['w_val'], ent['w_gate']], dim=0).contiguous()
    cache[key] = ent
    return ent

def _grid_rows(M_pad: int):
    return (triton.cdiv(M_pad, _LN_TILE_M),)

def _ln_in(z, w, N, Np, M, M_pad, Cd):
    xp = torch.empty((M_pad, Cd), device=z.device, dtype=torch.bfloat16)
    xu = torch.empty((M, Cd), device=z.device, dtype=torch.bfloat16)
    _k_ln_in[_grid_rows(M_pad)](z, w['g_in'], w['b_in'], xp, xu, N, Np, M_pad, C._EPS, CDIM=Cd, TILE_M=_LN_TILE_M, num_warps=_LN_WARPS)
    return (xp, xu)

def _ln_out(o, w, N, Np, M, M_pad, Cd):
    x = torch.empty((M, Cd), device=o.device, dtype=torch.bfloat16)
    _k_ln_out[_grid_rows(M_pad)](o, w['g_out'], w['b_out'], x, N, Np, M_pad, C._EPS, CDIM=Cd, TILE_M=_LN_TILE_M, num_warps=_LN_WARPS)
    return x
_GG_SM90 = {'dual_fwd': dict(route='kit', TILE_M=64, TILE_N=64, num_warps=4, STAGES=3), 'dual_bwd': dict(route='kit', TILE_M=64, TILE_N=64, num_warps=4, STAGES=4), 'og_fwd': dict(route='vendored_tiles', TILE_M=64, TILE_N=128, TILE_K=64, GROUP_M=8, num_warps=4, num_stages=4), 'og_bwd': dict(route='vendored_tiles', TILE_M=64, TILE_N=64, TILE_K=64, GROUP_M=8, num_warps=4, num_stages=3)}
_GG_BY_CC = {(9, 0): _GG_SM90}
GEMM_TABLE = {'use': True}
_GG_STATE = {'sms': {}}

def _gg_table(cc: tuple | None=None):
    if not GEMM_TABLE['use']:
        return (None, 'vendored:off')
    cc = _device_cc() if cc is None else tuple(cc)
    t = _GG_BY_CC.get(cc)
    return (t, f'sm_{cc[0]}{cc[1]}') if t is not None else (None, f'vendored:{CC_UNTUNED}:sm_{cc[0]}{cc[1]}')

def _gg_programs(dev: torch.device, nchunk: int, n_tiles: int) -> int:
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    sms = _GG_STATE['sms'].get(i)
    if sms is None:
        sms = _GG_STATE['sms'][i] = torch.cuda.get_device_properties(i).multi_processor_count
    return max(1, min(sms // nchunk, n_tiles))

def _gg_scratch(size: int, align: int, stream):
    return torch.empty(max(int(size), 1), dtype=torch.int8, device='cuda')

def _gg_tma_allocator() -> None:
    triton.set_allocator(_gg_scratch)

@triton.jit
def _k_gg_dual_fwd(x_ptr, w1_ptr, w2_ptr, mask_ptr, out_ptr, M, NPROG, N: tl.constexpr, K: tl.constexpr, TILE_M: tl.constexpr, TILE_N: tl.constexpr, HAS_MASK: tl.constexpr, STAGES: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_p = tl.program_id(1)
    n0 = pid_n * TILE_N
    offs_n = (n0 + tl.arange(0, TILE_N)).to(tl.int64)
    offs_k = tl.arange(0, K).to(tl.int64)
    w1c = tl.load(w1_ptr + offs_n[None, :] * K + offs_k[:, None])
    w2c = tl.load(w2_ptr + offs_n[None, :] * K + offs_k[:, None])
    x_desc = tl.make_tensor_descriptor(x_ptr, shape=[M, K], strides=[K, 1], block_shape=[TILE_M, K])
    out_desc = tl.make_tensor_descriptor(out_ptr, shape=[N, M], strides=[M.to(tl.int64), 1], block_shape=[TILE_N, TILE_M])
    num_mt = tl.cdiv(M, TILE_M)
    for mt in tl.range(pid_p, num_mt, NPROG, num_stages=STAGES):
        m0 = mt * TILE_M
        x = x_desc.load([m0, 0])
        gate = tl.dot(x, w1c)
        val = tl.dot(x, w2c)
        delta = tl.sigmoid(gate) * val
        if HAS_MASK:
            offs_m = m0 + tl.arange(0, TILE_M)
            mk = tl.load(mask_ptr + offs_m, mask=offs_m < M, other=0.0).to(tl.float32)
            delta = delta * mk[:, None]
        out_desc.store([n0, m0], tl.trans(delta).to(out_ptr.dtype.element_ty))

@triton.jit
def _k_gg_dual_bwd(dab_ptr, x_ptr, w1_ptr, w2_ptr, mask_ptr, gc_ptr, M, NPROG, N: tl.constexpr, K: tl.constexpr, TILE_M: tl.constexpr, TILE_N: tl.constexpr, HAS_MASK: tl.constexpr, STAGES: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_p = tl.program_id(1)
    n0 = pid_n * TILE_N
    offs_n = (n0 + tl.arange(0, TILE_N)).to(tl.int64)
    offs_k = tl.arange(0, K).to(tl.int64)
    w1c = tl.load(w1_ptr + offs_n[None, :] * K + offs_k[:, None])
    w2c = tl.load(w2_ptr + offs_n[None, :] * K + offs_k[:, None])
    x_desc = tl.make_tensor_descriptor(x_ptr, shape=[M, K], strides=[K, 1], block_shape=[TILE_M, K])
    dab_desc = tl.make_tensor_descriptor(dab_ptr, shape=[N, M], strides=[M.to(tl.int64), 1], block_shape=[TILE_N, TILE_M])
    gc_desc = tl.make_tensor_descriptor(gc_ptr, shape=[M, 2 * N], strides=[2 * N, 1], block_shape=[TILE_M, TILE_N])
    num_mt = tl.cdiv(M, TILE_M)
    for mt in tl.range(pid_p, num_mt, NPROG, num_stages=STAGES):
        m0 = mt * TILE_M
        x = x_desc.load([m0, 0])
        gate = tl.dot(x, w1c)
        val = tl.dot(x, w2c)
        g = tl.sigmoid(gate)
        go = tl.trans(dab_desc.load([n0, m0])).to(tl.float32)
        if HAS_MASK:
            offs_m = m0 + tl.arange(0, TILE_M)
            mk = tl.load(mask_ptr + offs_m, mask=offs_m < M, other=0.0).to(tl.float32)
            go = go * mk[:, None]
        d_val = (go * g).to(gc_ptr.dtype.element_ty)
        gc_desc.store([m0, n0], d_val)
        d_gate = (go * val * g * (1.0 - g)).to(gc_ptr.dtype.element_ty)
        gc_desc.store([m0, N + n0], d_gate)

def _gate_proj(xp, w, m_pad, M_pad, Cd):
    Nout = 2 * Cd
    ab = torch.empty((Nout, M_pad), device=xp.device, dtype=torch.bfloat16)
    t = _gg_table()[0]
    e = t['dual_fwd'] if t is not None else None
    if e is not None and e['route'] == 'kit':
        _gg_tma_allocator()
        nchunk = Nout // e['TILE_N']
        nprog = _gg_programs(xp.device, nchunk, triton.cdiv(M_pad, e['TILE_M']))
        _k_gg_dual_fwd[nchunk, nprog](xp, w['w_gate'], w['w_val'], m_pad if m_pad is not None else w['g_in'], ab, M_pad, nprog, N=Nout, K=Cd, TILE_M=e['TILE_M'], TILE_N=e['TILE_N'], HAS_MASK=m_pad is not None, STAGES=e['STAGES'], num_warps=e['num_warps'])
        return ab
    grid = lambda meta: (triton.cdiv(M_pad, meta['TILE_M']), Nout // meta['TILE_N'])
    _FDG._gated_dual_gemm_kernel[grid](xp, w['w_gate'], w['w_val'], m_pad if m_pad is not None else w['g_in'], ab, M_pad, Nout, Cd, HAS_MASK=m_pad is not None, TRANSPOSE_OUT=True, NEEDS_INT64=M_pad * Nout >= 2 ** 31 - 1)
    return ab

def _gate_proj_bwd(xp, w, m_pad, dab, M_pad, Cd):
    Nout = 2 * Cd
    gc = torch.empty((M_pad, 2 * Nout), device=xp.device, dtype=torch.bfloat16)
    t = _gg_table()[0]
    e = t['dual_bwd'] if t is not None else None
    if e is not None and e['route'] == 'kit':
        _gg_tma_allocator()
        nchunk = Nout // e['TILE_N']
        nprog = _gg_programs(xp.device, nchunk, triton.cdiv(M_pad, e['TILE_M']))
        _k_gg_dual_bwd[nchunk, nprog](dab, xp, w['w_gate'], w['w_val'], m_pad if m_pad is not None else w['g_in'], gc, M_pad, nprog, N=Nout, K=Cd, TILE_M=e['TILE_M'], TILE_N=e['TILE_N'], HAS_MASK=m_pad is not None, STAGES=e['STAGES'], num_warps=e['num_warps'])
        return torch.mm(gc, w['w_in'])
    g_val = gc[:, :Nout]
    g_gate = gc[:, Nout:]
    gmask = torch.empty((triton.cdiv(Nout, _FDG._BWD_TILE_N), M_pad) if m_pad is not None else (1,), device=xp.device, dtype=torch.float32)
    grid = lambda meta: (triton.cdiv(M_pad, meta['TILE_M']), Nout // meta['TILE_N'])
    _FDG._gated_dual_gemm_backward_kernel[grid](dab[:Cd], dab[Cd:], xp, w['w_gate'], w['w_val'], m_pad if m_pad is not None else w['g_in'], g_gate, g_val, gmask, M_pad, Nout, Cd, HALF_N=Cd, HAS_MASK=m_pad is not None, GRAD_OUT_TRANSPOSED=True, GRAD_OUT_SPLIT=True, NEEDS_INT64=M_pad * 2 * Nout >= 2 ** 31 - 1)
    return torch.mm(gc, w['w_in'])

def _tile_kw(e: dict) -> dict:
    return dict(TILE_M=e['TILE_M'], TILE_N=e['TILE_N'], TILE_K=e['TILE_K'], GROUP_M=e['GROUP_M'], num_warps=e['num_warps'], num_stages=e['num_stages'])

def _out_gate_residual(xu, x_out, w, z2d, N):
    t = _gg_table()[0]
    e = t['og_fwd'] if t is not None else None
    if e is not None and e['route'] == 'vendored_tiles':
        (M, K) = xu.shape
        Nc = w['w_g'].shape[0]
        out = z2d.new_empty((M, Nc))
        grid = (triton.cdiv(M, e['TILE_M']), triton.cdiv(Nc, e['TILE_N']))
        _TWR._gated_gemm_with_residual_kernel.fn[grid](xu, x_out, w['w_g'], w['w_p'], z2d, z2d, out, M, Nc, K, STRIDE_B=N * N, N_COL=N, PRECISION=0, HAS_DROP_MASK=False, NEEDS_INT64=M * K >= 2 ** 31 - 1 or M * Nc >= 2 ** 31 - 1, **_tile_kw(e))
        return out
    return _TWR._gated_gemm_with_residual_fwd(xu, x_out, w['w_g'], w['w_p'], z2d, None, N, N, precision=0)

def _out_gate_residual_bwd(dn2d, xu, x_out, w, N):
    (M, K) = xu.shape
    Nc = w['w_g'].shape[0]
    gg = torch.empty((M, Nc), device=xu.device, dtype=torch.bfloat16)
    gv = torch.empty((M, Nc), device=xu.device, dtype=torch.bfloat16)
    gdb = torch.empty((1,), device=xu.device, dtype=torch.float32)
    t = _gg_table()[0]
    e = t['og_bwd'] if t is not None else None
    if e is not None and e['route'] == 'vendored_tiles':
        grid = (triton.cdiv(M, e['TILE_M']), triton.cdiv(Nc, e['TILE_N']))
        _TWR._gated_gemm_with_residual_backward_kernel.fn[grid](dn2d, xu, x_out, w['w_g'], w['w_p'], gdb, gg, gv, gdb, M, Nc, K, STRIDE_B=N * N, N_COL=N, HAS_DROP_MASK=False, NEEDS_INT64=M * K >= 2 ** 31 - 1 or M * Nc >= 2 ** 31 - 1, **_tile_kw(e))
    else:
        grid = lambda meta: (triton.cdiv(M, meta['TILE_M']), triton.cdiv(Nc, meta['TILE_N']))
        _TWR._gated_gemm_with_residual_backward_kernel[grid](dn2d, xu, x_out, w['w_g'], w['w_p'], gdb, gg, gv, gdb, M, Nc, K, STRIDE_B=N * N, N_COL=N, HAS_DROP_MASK=False, NEEDS_INT64=M * K >= 2 ** 31 - 1 or M * Nc >= 2 ** 31 - 1)
    return (torch.mm(gg, w['w_g']), torch.mm(gv, w['w_p']))

class _TriMulResidual(torch.autograd.Function):

    @staticmethod
    def forward(ctx, pair: Tensor, mask: Tensor | None, w: dict):
        (B, N, N2, Cd) = pair.shape
        assert N == N2 and Cd % 64 == 0, pair.shape
        Np = _padded(N)
        M = B * N * N
        M_pad = B * Np * Np
        z = pair.contiguous()
        z2d = z.view(M, Cd)
        m_pad = None
        if mask is not None:
            m_pad = torch.zeros((B, Np, Np), device=z.device, dtype=torch.float32)
            m_pad[:, :N, :N] = mask.reshape(B, N, N)
            m_pad = m_pad.view(-1)
        (xp, xu) = _ln_in(z2d, w, N, Np, M, M_pad, Cd)
        ab = _gate_proj(xp, w, m_pad, M_pad, Cd).view(2 * Cd, B, Np, Np)
        del xp
        a = ab[:Cd].view(Cd * B, Np, Np)
        b = ab[Cd:].view(Cd * B, Np, Np)
        if w['flow'] == 'outgoing':
            o = torch.bmm(a, b.transpose(1, 2))
        else:
            o = torch.bmm(a.transpose(1, 2), b)
        x_out = _ln_out(o, w, N, Np, M, M_pad, Cd)
        new = _out_gate_residual(xu, x_out, w, z2d, N)
        ctx.save_for_backward(z, ab, o, *((m_pad,) if m_pad is not None else ()))
        ctx.has_mask = m_pad is not None
        ctx.w = w
        ctx.dims = (B, N, Np, M, M_pad, Cd)
        return new.view(B, N, N, Cd)

    @staticmethod
    def backward(ctx, dnew: Tensor):
        if ctx.has_mask:
            (z, ab, o, m_pad) = ctx.saved_tensors
        else:
            (z, ab, o) = ctx.saved_tensors
            m_pad = None
        w = ctx.w
        (B, N, Np, M, M_pad, Cd) = ctx.dims
        dn = dnew.contiguous().view(M, Cd)
        if dn.dtype != torch.bfloat16:
            dn = dn.to(torch.bfloat16)
        z2d = z.view(M, Cd)
        (xp, xu) = _ln_in(z2d, w, N, Np, M, M_pad, Cd)
        x_out = _ln_out(o, w, N, Np, M, M_pad, Cd)
        (dxu, dx_out) = _out_gate_residual_bwd(dn, xu, x_out, w, N)
        del xu, x_out
        d_o = torch.empty_like(o)
        _k_ln_out_bwd[_grid_rows(M_pad)](o, w['g_out'], dx_out, d_o, N, Np, M_pad, C._EPS, CDIM=Cd, TILE_M=_LN_TILE_M, num_warps=_LN_WARPS)
        del dx_out
        a = ab[:Cd].view(Cd * B, Np, Np)
        b = ab[Cd:].view(Cd * B, Np, Np)
        dab = torch.empty_like(ab)
        da = dab[:Cd].view(Cd * B, Np, Np)
        db = dab[Cd:].view(Cd * B, Np, Np)
        if w['flow'] == 'outgoing':
            torch.bmm(d_o, b, out=da)
            torch.bmm(d_o.transpose(1, 2), a, out=db)
        else:
            torch.bmm(b, d_o.transpose(1, 2), out=da)
            torch.bmm(a, d_o, out=db)
        del d_o
        dxp = _gate_proj_bwd(xp, w, m_pad, dab.view(2 * Cd, M_pad), M_pad, Cd)
        del dab, xp
        dz = torch.empty_like(z2d)
        _k_ln_in_bwd[_grid_rows(M_pad)](z2d, w['g_in'], dxp, dxu, dn, dz, N, Np, M_pad, C._EPS, CDIM=Cd, TILE_M=_LN_TILE_M, num_warps=_LN_WARPS)
        return (dz.view(B, N, N, Cd), None, None)

def trimul_residual(pair: Tensor, mask: Tensor | None, engine: 'C.TriangleMultiplicativeBlock', cache: dict) -> Tensor:
    assert pair.is_cuda and pair.dtype == torch.bfloat16, (pair.device, pair.dtype)
    if mask is not None and mask.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        mask = mask.to(torch.float32)
    return _TriMulResidual.apply(pair, mask, _weights(engine, cache))

def pair_trimul_residual(block: 'C.PairUpdateBlock', pair: Tensor, mask: Tensor | None, variant: str='fused', cache: dict | None=None) -> Tensor:
    if variant not in VARIANTS:
        raise ValueError(f'ef2_trimul: variant {variant!r} unknown; variants are {VARIANTS}')
    if variant == 'cueq_tiles':
        raise ValueError("ef2_trimul.pair_trimul_residual: 'cueq_tiles' is not a replacement path — it re-tiles the block's own cuEquivariance kernels; run the block's modules with enable(model, variant='cueq_tiles') in effect")
    cache = block.__dict__.setdefault('_ef2_trimul_cache', {}) if cache is None else cache
    pair = trimul_residual(pair, mask, block.tri_mul_out._engine, cache)
    pair = trimul_residual(pair, mask, block.tri_mul_in._engine, cache)
    return pair
_CUEQ_FN_FWD = 'fused_sigmoid_gated_dual_gemm_forward_kernel_wrapper'
_CUEQ_FN_BWD = 'fused_sigmoid_gated_dual_gemm_backward_pregemm_kernel_wrapper'
_CUEQ_TILES = dict(TILE_M=128, TILE_N=128, TILE_K=32, num_stages=4, num_warps=8)
_CUEQ_TILES_SM80 = dict(TILE_M=64, TILE_N=128, TILE_K=32, num_stages=4, num_warps=4)
_CUEQ_TILES_BY_CC = {(9, 0): _CUEQ_TILES, (8, 0): _CUEQ_TILES_SM80}
_CUEQ_ROWS_MIN = 65536
CC_UNTUNED = 'cc_untuned'

def _device_cc() -> tuple:
    return tuple(torch.cuda.get_device_capability()) if torch.cuda.is_available() else (0, 0)

def _cueq_tiles_for(cc: tuple | None=None):
    cc = _device_cc() if cc is None else tuple(cc)
    cfg = _CUEQ_TILES_BY_CC.get(cc)
    return (cfg, None) if cfg is not None else (None, CC_UNTUNED)

def _cueq_tile_entries(d_pair: int, cfg: dict | None=None) -> dict:
    from cuequivariance_ops_torch.gated_gemm_torch import forward_kernel_config_to_key as _fk, backward_kernel_config_to_key as _bk, Precision as _P
    if cfg is None:
        cfg = _cueq_tiles_for()[0]
        if cfg is None:
            return {}
    ents = {}
    for M in range(_CUEQ_ROWS_MIN, 8192 * 32 + 512, 512):
        for (n_out, two) in ((2 * d_pair, False), (d_pair, True)):
            ents[_CUEQ_FN_FWD, _fk(M, n_out, d_pair, torch.bfloat16, two, _P.DEFAULT.value)] = cfg
            ents[_CUEQ_FN_BWD, _bk(M, n_out, d_pair, torch.bfloat16, two)] = cfg
    return ents

def _cueq_tiles_install(d_pair: int, cfg: dict | None=None) -> dict:
    from cuequivariance_ops.triton.cache_manager import get_cache_manager
    cm = get_cache_manager()
    saved = {}
    for ((fn, key), cfg) in _cueq_tile_entries(d_pair, cfg).items():
        cm.get(fn, key)
        table = cm.gpu_cache[fn]
        saved[fn, key] = table.get(key)
        table[key] = {'config': dict(cfg), 'time': 0.0}
    return saved

def _cueq_tiles_restore(saved: dict) -> None:
    from cuequivariance_ops.triton.cache_manager import get_cache_manager
    cm = get_cache_manager()
    for ((fn, key), prev) in saved.items():
        table = cm.gpu_cache.get(fn)
        if table is None:
            continue
        if prev is None:
            table.pop(key, None)
        else:
            table[key] = prev

@dataclass
class Handle:
    variant: str = 'fused'
    only_under_grad: bool = True
    cache: dict = field(default_factory=dict)
    stats: dict = field(default_factory=lambda : {'served': 0, 'fallback': 0})
    cueq_saved: dict = field(default_factory=dict)
    cueq_reason: str = ''
    gemm: str = ''

@torch._dynamo.disable
def _tmu_forward(self: 'C.TriangleMultiplicativeUpdate', z: Tensor, mask: Tensor | None=None) -> Tensor:
    h: Handle = self._ef2_trimul_handle
    use = z.is_cuda and z.dtype == torch.bfloat16 and (torch.is_grad_enabled() or not h.only_under_grad) and (not (self.training and getattr(self._ef2_trimul_block.row_drop, '_r', 0.0) > 0.0))
    if not use:
        h.stats['fallback'] += 1
        return self._ef2_trimul_orig_forward(z, mask=mask)
    _patch_row_drop(self._ef2_trimul_block.row_drop)
    h.stats['served'] += 1
    out = trimul_residual(z, mask, self._engine, h.cache)
    out._ef2_trimul_residual_included = True
    return out

@torch._dynamo.disable
def _row_drop_forward(self: 'C.DropoutResidual', residual: Tensor, delta: Tensor) -> Tensor:
    if getattr(delta, '_ef2_trimul_residual_included', False):
        return delta
    return self._ef2_trimul_orig_forward(residual, delta)

def _patch_row_drop(rd: 'C.DropoutResidual') -> None:
    if not hasattr(rd, '_ef2_trimul_orig_forward'):
        rd._ef2_trimul_orig_forward = rd.forward
        rd.forward = types.MethodType(_row_drop_forward, rd)

def enable(model: torch.nn.Module, variant: str='fused', only_under_grad: bool=True) -> Handle:
    if variant not in VARIANTS:
        raise ValueError(f'ef2_trimul: variant {variant!r} unknown; variants are {VARIANTS}')
    h = Handle(variant=variant, only_under_grad=only_under_grad)
    blocks = [m for m in model.modules() if isinstance(m, C.PairUpdateBlock)]
    if isinstance(model, C.PairUpdateBlock) and model not in blocks:
        blocks = [model] + blocks
    if not blocks:
        raise RuntimeError('ef2_trimul.enable: no PairUpdateBlock in the model')
    if variant == 'cueq_tiles':
        if not C.CUE_AVAILABLE:
            raise RuntimeError("ef2_trimul.enable(variant='cueq_tiles'): cuequivariance_torch is not importable")
        if not any((getattr(b.tri_mul_out, '_kernel_backend', None) == C.BACKEND_CUEQ or getattr(b.tri_mul_out._engine, '_use_kernels', False) for b in blocks)):
            raise RuntimeError("ef2_trimul.enable(variant='cueq_tiles'): no PairUpdateBlock runs the cuequivariance backend (model.set_kernel_backend('cuequivariance') first) — the tile table would be inert")
        d_pair = blocks[0].tri_mul_out._engine.norm_start.weight.shape[0]
        cc = _device_cc()
        (cfg, why) = _cueq_tiles_for(cc)
        if cfg is None:
            h.cueq_reason = f'{why}:sm_{cc[0]}{cc[1]}'
        else:
            h.cueq_saved = _cueq_tiles_install(d_pair, cfg)
        model.__dict__['_ef2_trimul_handle'] = h
        return h
    h.gemm = _gg_table()[1]
    for blk in blocks:
        agk_cfg = getattr(blk, '_agk_cfg', None)
        if agk_cfg is not None and getattr(agk_cfg, 'trimul', None) is not None:
            raise RuntimeError(f'ef2_trimul.enable: block already runs ef2_autograd_kernels trimul={agk_cfg.trimul!r}; enable it with trimul=None')
        for tmu in (blk.tri_mul_out, blk.tri_mul_in):
            if not hasattr(tmu, '_ef2_trimul_orig_forward'):
                tmu._ef2_trimul_orig_forward = tmu.forward
            tmu._ef2_trimul_handle = h
            tmu.__dict__['_ef2_trimul_block'] = blk
            tmu.forward = types.MethodType(_tmu_forward, tmu)
        _patch_row_drop(blk.row_drop)
        blk.__dict__['_ef2_trimul_handle'] = h
    model.__dict__['_ef2_trimul_handle'] = h
    return h

def disable(model: torch.nn.Module) -> None:
    h = model.__dict__.get('_ef2_trimul_handle')
    if h is not None and h.cueq_saved:
        _cueq_tiles_restore(h.cueq_saved)
        h.cueq_saved = {}
    mods = list(model.modules())
    for m in mods:
        if isinstance(m, C.PairUpdateBlock):
            for sub in (m.tri_mul_out, m.tri_mul_in, m.row_drop):
                if hasattr(sub, '_ef2_trimul_orig_forward'):
                    sub.forward = sub._ef2_trimul_orig_forward
                    del sub._ef2_trimul_orig_forward
                for k in ('_ef2_trimul_handle', '_ef2_trimul_block'):
                    sub.__dict__.pop(k, None)
            m.__dict__.pop('_ef2_trimul_handle', None)
            m.__dict__.pop('_ef2_trimul_cache', None)
    model.__dict__.pop('_ef2_trimul_handle', None)

def describe(h: Handle | None) -> str:
    if h is None:
        return 'stock'
    if h.variant == 'cueq_tiles':
        return f'ef2_trimul variant=cueq_tiles entries={len(h.cueq_saved)}' + (f' reason={h.cueq_reason}' if h.cueq_reason else '')
    return f"ef2_trimul variant={h.variant} served={h.stats['served']} fallback={h.stats['fallback']} gemm={h.gemm or _gg_table()[1]}"
