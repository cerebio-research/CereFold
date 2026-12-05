import torch
import triton
import triton.language as tl
from .table import INT32_MAX
try:
    from triton.tools.tensor_descriptor import TensorDescriptor
    HAS_TD = True
except ImportError:
    TensorDescriptor = None
    HAS_TD = False
N_MIN_DESC = 512

def names_desc(k1, k3):
    return ((k1 or {}).get('impl') == 'tma2', (k3 or {}).get('impl') == 'tma')

def serves(z, Np, k1, k3):
    (n1, n3) = names_desc(k1, k3)
    ok = HAS_TD and z.dtype == torch.bfloat16 and (N_MIN_DESC <= int(Np)) and (int(Np) * int(Np) <= INT32_MAX)
    return (ok and n1 and (int(Np) >= int(k1['BM'])), ok and n3)

@triton.jit
def _k1d(z_desc, ab_desc, mask_ptr, lnw_ptr, lnb_ptr, wg_desc, wp_desc, bg_ptr, bp_ptr, N, Np, D, zrow_m, zcol_m, mask_sm, mask_sk, mask_sb, bplane0, eps, C: tl.constexpr, D2: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, W_STAGES: tl.constexpr, HAS_MASK: tl.constexpr, HAS_BIAS: tl.constexpr, TRANS: tl.constexpr):
    pid_k = tl.program_id(0)
    m = tl.program_id(1)
    b = tl.program_id(2)
    k0 = tl.minimum(pid_k * BM, Np - BM)
    m64 = m.to(tl.int64)
    b64 = b.to(tl.int64)
    ks = k0 + tl.arange(0, BM)
    valid = (ks < N) & (m < N)
    cols = tl.arange(0, C)
    lnw = tl.load(lnw_ptr + cols)
    lnb = tl.load(lnb_ptr + cols)
    if HAS_MASK:
        mv = tl.load(mask_ptr + b64 * mask_sb + m64 * mask_sm + ks.to(tl.int64) * mask_sk, mask=valid, other=0.0).to(tl.float32)
    if TRANS:
        zt = z_desc.load([b * N + k0, m * zcol_m])
    else:
        zt = z_desc.load([b * N * N + tl.minimum(m, N - 1) * zrow_m + k0, 0])
    zf = zt.to(tl.float32)
    mean = tl.sum(zf, axis=1) / C
    zc = zf - mean[:, None]
    var = tl.sum(zc * zc, axis=1) / C
    rstd = tl.rsqrt(var + eps)
    x = (zc * rstd[:, None] * lnw[None, :] + lnb[None, :]).to(tl.bfloat16)
    col0 = m * Np + k0
    ncols = tl.arange(0, BN)
    for nb in tl.range(0, D2 // BN, num_stages=W_STAGES):
        n0 = nb * BN
        wg = wg_desc.load([0, n0])
        wp = wp_desc.load([0, n0])
        acc_g = tl.dot(x, wg)
        acc_p = tl.dot(x, wp)
        if HAS_BIAS:
            acc_g = acc_g + tl.load(bg_ptr + n0 + ncols)[None, :]
            acc_p = acc_p + tl.load(bp_ptr + n0 + ncols)[None, :]
        val = tl.sigmoid(acc_g) * acc_p
        if HAS_MASK:
            val = val * mv[:, None]
        val = tl.where(valid[:, None], val, 0.0)
        which = n0 // D
        prow = which * bplane0 + b * D + (n0 - which * D)
        ab_desc.store([prow, col0], tl.trans(val.to(tl.bfloat16)))

@triton.jit
def _k3d(x_desc, z_desc, zres_desc, out_desc, lnow_ptr, lnob_ptr, lniw_ptr, lnib_ptr, woT_desc, wgT_desc, bo_ptr, bg_ptr, N, Np, eps, C: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, RESIDUAL: tl.constexpr, STOCK_ROUND: tl.constexpr, HAS_BIAS: tl.constexpr, W_STAGES: tl.constexpr):
    pid_j = tl.program_id(0)
    i = tl.program_id(1)
    b = tl.program_id(2)
    j0 = pid_j * BM
    tok0 = (b * N + i) * N + j0
    ch = tl.arange(0, D)
    cz = tl.arange(0, C)
    low = tl.load(lnow_ptr + ch)
    lob = tl.load(lnob_ptr + ch)
    liw = tl.load(lniw_ptr + cz)
    lib = tl.load(lnib_ptr + cz)
    xt = x_desc.load([b * D, i * Np + j0])
    zt = z_desc.load([tok0, 0])
    xf = xt.to(tl.float32)
    mean = tl.sum(xf, axis=0) / D
    xc = xf - mean[None, :]
    var = tl.sum(xc * xc, axis=0) / D
    rstd = tl.rsqrt(var + eps)
    y = (xc * rstd[None, :] * low[:, None] + lob[:, None]).to(tl.bfloat16)
    yT = tl.trans(y)
    zf = zt.to(tl.float32)
    mean2 = tl.sum(zf, axis=1) / C
    zc2 = zf - mean2[:, None]
    var2 = tl.sum(zc2 * zc2, axis=1) / C
    rstd2 = tl.rsqrt(var2 + eps)
    xg = (zc2 * rstd2[:, None] * liw[None, :] + lib[None, :]).to(tl.bfloat16)
    ncols = tl.arange(0, BN)
    for nb in tl.range(0, C // BN, num_stages=W_STAGES):
        n0 = nb * BN
        wo = woT_desc.load([0, n0])
        wg = wgT_desc.load([0, n0])
        acc_p = tl.dot(yT, wo)
        acc_g = tl.dot(xg, wg)
        if HAS_BIAS:
            acc_p = acc_p + tl.load(bo_ptr + n0 + ncols)[None, :]
            acc_g = acc_g + tl.load(bg_ptr + n0 + ncols)[None, :]
        o = tl.sigmoid(acc_g) * acc_p
        if STOCK_ROUND:
            o = o.to(tl.bfloat16).to(tl.float32)
        if RESIDUAL:
            o = o + zres_desc.load([tok0, n0]).to(tl.float32)
        out_desc.store([b * N + i, j0, n0], tl.reshape(o.to(tl.bfloat16), (1, BM, BN)))

def _t_weights(w):
    t = w.get('_desc')
    if t is None:
        t = {'woT': w['wz'].t().contiguous(), 'wogT': w['wg_out'].t().contiguous(), 'descs': {}}
        w['_desc'] = t
    return t

def _w_descs(w, which, BN):
    t = _t_weights(w)
    d = t['descs'].get((which, BN))
    if d is None:
        C = int(w['wgT_in'].shape[0])
        if which == 'k1':
            d = (TensorDescriptor.from_tensor(w['wgT_in'], [C, BN]), TensorDescriptor.from_tensor(w['wpT_in'], [C, BN]))
        else:
            D = int(t['woT'].shape[0])
            d = (TensorDescriptor.from_tensor(t['woT'], [D, BN]), TensorDescriptor.from_tensor(t['wogT'], [C, BN]))
        t['descs'][which, BN] = d
    return d

def launch_k1d(z4, w, mask, ab, N, Np, k1, eps, mask_sb, outgoing):
    (B, _, _, C) = z4.shape
    D = ab.shape[2]
    (BM, BN) = (int(k1['BM']), int(k1['BN']))
    if B * N * N > INT32_MAX:
        from .kernels import BatchLimit
        raise BatchLimit('tma_rows>int32', 'B*N*N = %d' % (B * N * N))
    if outgoing:
        z_desc = TensorDescriptor.from_tensor(z4.view(B * N * N, C), [BM, C])
        (zrow_m, zcol_m, msm, msk) = (N, 0, N, 1)
    else:
        z_desc = TensorDescriptor.from_tensor(z4.view(B * N, N * C), [BM, C])
        (zrow_m, zcol_m, msm, msk) = (0, C, 1, N)
    ab_desc = TensorDescriptor.from_tensor(ab.view(2 * B * D, Np * Np), [BN, BM])
    (wg_desc, wp_desc) = _w_descs(w, 'k1', BN)
    hb = bool(w.get('has_bias'))
    dummy = w['ln_in_w']
    grid = (triton.cdiv(Np, BM), Np, B)
    _k1d[grid](z_desc, ab_desc, mask if mask is not None else dummy, w['ln_in_w'], w['ln_in_b'], wg_desc, wp_desc, w['bg_in'] if hb else dummy, w['bp_in'] if hb else dummy, N, Np, D, zrow_m, zcol_m, msm, msk, mask_sb, B * D, eps, C=C, D2=2 * D, BM=BM, BN=BN, W_STAGES=int(k1['num_stages']), HAS_MASK=mask is not None, HAS_BIAS=hb, TRANS=not outgoing, num_warps=int(k1['num_warps']))
    return not outgoing

def launch_k3d(x, z4, w, out, N, Np, k3, residual, stock_round, eps):
    (B, _, _, C) = z4.shape
    D = x.shape[1]
    (BM, BN) = (int(k3['BM']), int(k3['BN']))
    if B * N * N > INT32_MAX:
        from .kernels import BatchLimit
        raise BatchLimit('tma_rows>int32', 'B*N*N = %d' % (B * N * N))
    x_desc = TensorDescriptor.from_tensor(x.view(B * D, Np * Np), [D, BM])
    z2 = z4.view(B * N * N, C)
    z_desc = TensorDescriptor.from_tensor(z2, [BM, C])
    zres_desc = TensorDescriptor.from_tensor(z2, [BM, BN])
    out_desc = TensorDescriptor.from_tensor(out.view(B * N, N, C), [1, BM, BN])
    (wo_desc, wg_desc) = _w_descs(w, 'k3', BN)
    hb = bool(w.get('has_bias'))
    dummy = w['ln_out_w']
    grid = (triton.cdiv(N, BM), N, B)
    _k3d[grid](x_desc, z_desc, zres_desc, out_desc, w['ln_out_w'], w['ln_out_b'], w['ln_in_w'], w['ln_in_b'], wo_desc, wg_desc, w['b_o'] if hb else dummy, w['b_og'] if hb else dummy, N, Np, eps, C=C, D=D, BM=BM, BN=BN, RESIDUAL=bool(residual), STOCK_ROUND=bool(stock_round), HAS_BIAS=hb, W_STAGES=int(k3['num_stages']), num_warps=int(k3['num_warps']))
