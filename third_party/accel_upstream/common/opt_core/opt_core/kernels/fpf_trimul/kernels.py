import torch, triton, triton.language as tl

@triton.jit
def _cvt_tf32_rn(x):
    return tl.inline_asm_elementwise('cvt.rna.tf32.f32 $0, $1;', '=r, r', [x], dtype=tl.float32, is_pure=True, pack=1)

@triton.jit
def _dot(a, b, acc, PREC: tl.constexpr):
    if PREC == 0:
        return tl.dot(a, b, acc)
    elif PREC == 1:
        return tl.dot(_cvt_tf32_rn(a), _cvt_tf32_rn(b), acc, input_precision='tf32')
    elif PREC == 2:
        return tl.dot(a, b, acc, input_precision='tf32x3')
    else:
        return tl.dot(a, b, acc, input_precision='ieee')

@triton.jit
def _k_proj(z_ptr, wp_ptr, wg_ptr, lnw_ptr, lnb_ptr, mask_ptr, ab_ptr, N, Np, C, NKT, eps, HAS_MASK: tl.constexpr, PREC: tl.constexpr, WDT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, NK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid = tl.program_id(1)
    i = pid // NKT
    kt = pid - i * NKT
    offs_k = kt * BM + tl.arange(0, BM)
    k_ok = offs_k < N
    offs_m = i.to(tl.int64) * N + offs_k
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_c = tl.arange(0, BK)
    s1 = tl.zeros((BM,), dtype=tl.float32)
    for kk in tl.static_range(NK):
        zt = tl.load(z_ptr + offs_m[:, None] * C + (kk * BK + offs_c)[None, :], mask=k_ok[:, None], other=0.0).to(tl.float32)
        s1 += tl.sum(zt, 1)
    mean = s1 / C
    s2 = tl.zeros((BM,), dtype=tl.float32)
    for kk in tl.static_range(NK):
        zt = tl.load(z_ptr + offs_m[:, None] * C + (kk * BK + offs_c)[None, :], mask=k_ok[:, None], other=0.0).to(tl.float32)
        d = tl.where(k_ok[:, None], zt - mean[:, None], 0.0)
        s2 += tl.sum(d * d, 1)
    rstd = tl.rsqrt(s2 / C + eps)
    acc_p = tl.zeros((BN, BM), dtype=tl.float32)
    acc_g = tl.zeros((BN, BM), dtype=tl.float32)
    for kk in tl.static_range(NK):
        c_idx = kk * BK + offs_c
        zt = tl.load(z_ptr + offs_m[:, None] * C + c_idx[None, :], mask=k_ok[:, None], other=0.0)
        w = tl.load(lnw_ptr + c_idx).to(tl.float32)
        b = tl.load(lnb_ptr + c_idx).to(tl.float32)
        x = (zt.to(tl.float32) - mean[:, None]) * rstd[:, None] * w[None, :] + b[None, :]
        x = x.to(zt.dtype).to(WDT)
        xT = tl.trans(x)
        wpt = tl.load(wp_ptr + offs_n[:, None] * C + c_idx[None, :])
        wgt = tl.load(wg_ptr + offs_n[:, None] * C + c_idx[None, :])
        acc_p = _dot(wpt, xT, acc_p, PREC)
        acc_g = _dot(wgt, xT, acc_g, PREC)
    g = 1.0 / (1.0 + tl.exp(-acc_g))
    o = g * acc_p
    if HAS_MASK:
        mk = tl.load(mask_ptr + offs_m, mask=k_ok, other=0.0).to(tl.float32)
        o = o * mk[None, :]
    optrs = ab_ptr + offs_n[:, None].to(tl.int64) * (Np * Np) + i.to(tl.int64) * Np + offs_k[None, :]
    tl.store(optrs, o.to(ab_ptr.dtype.element_ty), mask=k_ok[None, :])

@triton.jit
def _k_contract(a_ptr, b_ptr, x_ptr, Np, OUTGOING: tl.constexpr, PREC: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, DMAJOR: tl.constexpr):
    if DMAJOR:
        pid_d = tl.program_id(2)
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
    else:
        pid_d = tl.program_id(0)
        pid_m = tl.program_id(1)
        pid_n = tl.program_id(2)
    base = pid_d.to(tl.int64) * (Np * Np)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in range(0, tl.cdiv(Np, BK)):
        k_idx = kk * BK + offs_k
        if OUTGOING:
            at = tl.load(a_ptr + base + offs_m[:, None] * Np + k_idx[None, :])
            bt = tl.load(b_ptr + base + offs_n[:, None] * Np + k_idx[None, :])
            acc = _dot(at, tl.trans(bt), acc, PREC)
        else:
            at = tl.load(a_ptr + base + k_idx[:, None] * Np + offs_m[None, :])
            bt = tl.load(b_ptr + base + k_idx[:, None] * Np + offs_n[None, :])
            acc = _dot(tl.trans(at), bt, acc, PREC)
    xptrs = x_ptr + base + offs_m[:, None] * Np + offs_n[None, :]
    tl.store(xptrs, acc.to(x_ptr.dtype.element_ty))

@triton.jit
def _k_out(x_ptr, z_ptr, wpo_ptr, wgo_ptr, lniw_ptr, lnib_ptr, lnow_ptr, lnob_ptr, out_ptr, N, Np, C, NJT, eps, RESIDUAL: tl.constexpr, PREC: tl.constexpr, WDT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, NK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid = tl.program_id(1)
    i = pid // NJT
    jt = pid - i * NJT
    offs_j = jt * BM + tl.arange(0, BM)
    j_ok = offs_j < N
    offs_m = i.to(tl.int64) * N + offs_j
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_c = tl.arange(0, BK)
    NpNp = Np * Np
    xbase = x_ptr + i.to(tl.int64) * Np + offs_j[None, :]
    s1 = tl.zeros((BM,), dtype=tl.float32)
    for kk in tl.static_range(NK):
        c_idx = kk * BK + offs_c
        xt = tl.load(xbase + c_idx[:, None].to(tl.int64) * NpNp, mask=j_ok[None, :], other=0.0).to(tl.float32)
        s1 += tl.sum(xt, 0)
    mean_o = s1 / C
    s2 = tl.zeros((BM,), dtype=tl.float32)
    for kk in tl.static_range(NK):
        c_idx = kk * BK + offs_c
        xt = tl.load(xbase + c_idx[:, None].to(tl.int64) * NpNp, mask=j_ok[None, :], other=0.0).to(tl.float32)
        d = tl.where(j_ok[None, :], xt - mean_o[None, :], 0.0)
        s2 += tl.sum(d * d, 0)
    rstd_o = tl.rsqrt(s2 / C + eps)
    t1 = tl.zeros((BM,), dtype=tl.float32)
    for kk in tl.static_range(NK):
        zt = tl.load(z_ptr + offs_m[:, None] * C + (kk * BK + offs_c)[None, :], mask=j_ok[:, None], other=0.0).to(tl.float32)
        t1 += tl.sum(zt, 1)
    mean_i = t1 / C
    t2 = tl.zeros((BM,), dtype=tl.float32)
    for kk in tl.static_range(NK):
        zt = tl.load(z_ptr + offs_m[:, None] * C + (kk * BK + offs_c)[None, :], mask=j_ok[:, None], other=0.0).to(tl.float32)
        d = tl.where(j_ok[:, None], zt - mean_i[:, None], 0.0)
        t2 += tl.sum(d * d, 1)
    rstd_i = tl.rsqrt(t2 / C + eps)
    acc_p = tl.zeros((BM, BN), dtype=tl.float32)
    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in tl.static_range(NK):
        c_idx = kk * BK + offs_c
        xt = tl.load(xbase + c_idx[:, None].to(tl.int64) * NpNp, mask=j_ok[None, :], other=0.0)
        wo = tl.load(lnow_ptr + c_idx).to(tl.float32)
        bo = tl.load(lnob_ptr + c_idx).to(tl.float32)
        xo = (xt.to(tl.float32) - mean_o[None, :]) * rstd_o[None, :] * wo[:, None] + bo[:, None]
        xo = xo.to(xt.dtype).to(WDT)
        zt = tl.load(z_ptr + offs_m[:, None] * C + c_idx[None, :], mask=j_ok[:, None], other=0.0)
        wi = tl.load(lniw_ptr + c_idx).to(tl.float32)
        bi = tl.load(lnib_ptr + c_idx).to(tl.float32)
        xi = (zt.to(tl.float32) - mean_i[:, None]) * rstd_i[:, None] * wi[None, :] + bi[None, :]
        xi = xi.to(zt.dtype).to(WDT)
        wpt = tl.load(wpo_ptr + offs_n[None, :] * C + c_idx[:, None])
        wgt = tl.load(wgo_ptr + offs_n[None, :] * C + c_idx[:, None])
        acc_p = _dot(tl.trans(xo), wpt, acc_p, PREC)
        acc_g = _dot(xi, wgt, acc_g, PREC)
    g = 1.0 / (1.0 + tl.exp(-acc_g))
    o = (g * acc_p).to(x_ptr.dtype.element_ty)
    if RESIDUAL:
        zr = tl.load(z_ptr + offs_m[:, None] * C + offs_n[None, :], mask=j_ok[:, None], other=0.0)
        o = (o.to(tl.float32) + zr.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs_m[:, None] * C + offs_n[None, :], o.to(out_ptr.dtype.element_ty), mask=j_ok[:, None])

@triton.jit
def _k_proj3(z_ptr, wpT_ptr, wgT_ptr, lnw_ptr, lnb_ptr, mask_ptr, ab_ptr, N, Np, C, NKT, eps, HAS_MASK: tl.constexpr, PREC: tl.constexpr, WDT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, CK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid = tl.program_id(1)
    i = pid // NKT
    kt = pid - i * NKT
    offs_k = kt * BM + tl.arange(0, BM)
    k_ok = offs_k < N
    offs_m = i.to(tl.int64) * N + offs_k
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_c = tl.arange(0, CK)
    zt = tl.load(z_ptr + offs_m[:, None] * C + offs_c[None, :], mask=k_ok[:, None], other=0.0)
    zf = zt.to(tl.float32)
    mean = tl.sum(zf, 1) / C
    d = tl.where(k_ok[:, None], zf - mean[:, None], 0.0)
    var = tl.sum(d * d, 1) / C
    rstd = tl.rsqrt(var + eps)
    w = tl.load(lnw_ptr + offs_c).to(tl.float32)
    b = tl.load(lnb_ptr + offs_c).to(tl.float32)
    x = ((zf - mean[:, None]) * rstd[:, None] * w[None, :] + b[None, :]).to(zt.dtype).to(WDT)
    wp = tl.load(wpT_ptr + offs_c[:, None] * (2 * C) + offs_n[None, :])
    wg = tl.load(wgT_ptr + offs_c[:, None] * (2 * C) + offs_n[None, :])
    acc_p = _dot(x, wp, tl.zeros((BM, BN), dtype=tl.float32), PREC)
    acc_g = _dot(x, wg, tl.zeros((BM, BN), dtype=tl.float32), PREC)
    g = 1.0 / (1.0 + tl.exp(-acc_g))
    o = g * acc_p
    if HAS_MASK:
        mk = tl.load(mask_ptr + offs_m, mask=k_ok, other=0.0).to(tl.float32)
        o = o * mk[:, None]
    oT = tl.trans(o)
    optrs = ab_ptr + offs_n[:, None].to(tl.int64) * (Np * Np) + i.to(tl.int64) * Np + offs_k[None, :]
    tl.store(optrs, oT.to(ab_ptr.dtype.element_ty), mask=k_ok[None, :])

@triton.jit
def _k_out3(x_ptr, z_ptr, wpoT_ptr, wgoT_ptr, lniw_ptr, lnib_ptr, lnow_ptr, lnob_ptr, out_ptr, N, Np, C, NJT, eps, RESIDUAL: tl.constexpr, PREC: tl.constexpr, WDT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, CK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid = tl.program_id(1)
    i = pid // NJT
    jt = pid - i * NJT
    offs_j = jt * BM + tl.arange(0, BM)
    j_ok = offs_j < N
    offs_m = i.to(tl.int64) * N + offs_j
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_c = tl.arange(0, CK)
    NpNp = Np * Np
    xt = tl.load(x_ptr + offs_c[:, None].to(tl.int64) * NpNp + i.to(tl.int64) * Np + offs_j[None, :], mask=j_ok[None, :], other=0.0)
    xf = xt.to(tl.float32)
    mean_o = tl.sum(xf, 0) / C
    d = tl.where(j_ok[None, :], xf - mean_o[None, :], 0.0)
    rstd_o = tl.rsqrt(tl.sum(d * d, 0) / C + eps)
    wo = tl.load(lnow_ptr + offs_c).to(tl.float32)
    bo = tl.load(lnob_ptr + offs_c).to(tl.float32)
    xo = ((xf - mean_o[None, :]) * rstd_o[None, :] * wo[:, None] + bo[:, None]).to(xt.dtype).to(WDT)
    zt = tl.load(z_ptr + offs_m[:, None] * C + offs_c[None, :], mask=j_ok[:, None], other=0.0)
    zf = zt.to(tl.float32)
    mean_i = tl.sum(zf, 1) / C
    d2 = tl.where(j_ok[:, None], zf - mean_i[:, None], 0.0)
    rstd_i = tl.rsqrt(tl.sum(d2 * d2, 1) / C + eps)
    wi = tl.load(lniw_ptr + offs_c).to(tl.float32)
    bi = tl.load(lnib_ptr + offs_c).to(tl.float32)
    xi = ((zf - mean_i[:, None]) * rstd_i[:, None] * wi[None, :] + bi[None, :]).to(zt.dtype).to(WDT)
    wpo = tl.load(wpoT_ptr + offs_c[:, None] * C + offs_n[None, :])
    wgo = tl.load(wgoT_ptr + offs_c[:, None] * C + offs_n[None, :])
    acc_p = _dot(tl.trans(xo), wpo, tl.zeros((BM, BN), dtype=tl.float32), PREC)
    acc_g = _dot(xi, wgo, tl.zeros((BM, BN), dtype=tl.float32), PREC)
    g = 1.0 / (1.0 + tl.exp(-acc_g))
    o = (g * acc_p).to(x_ptr.dtype.element_ty)
    if RESIDUAL:
        zr = tl.load(z_ptr + offs_m[:, None] * C + offs_n[None, :], mask=j_ok[:, None], other=0.0)
        o = (o.to(tl.float32) + zr.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs_m[:, None] * C + offs_n[None, :], o.to(out_ptr.dtype.element_ty), mask=j_ok[:, None])

@triton.jit
def _k_rowstats(z_ptr, mean_ptr, rstd_ptr, M, C, eps, BM: tl.constexpr, CK: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid.to(tl.int64) * BM + tl.arange(0, BM)
    m_ok = offs_m < M
    offs_c = tl.arange(0, CK)
    zt = tl.load(z_ptr + offs_m[:, None] * C + offs_c[None, :], mask=m_ok[:, None], other=0.0).to(tl.float32)
    mean = tl.sum(zt, 1) / C
    d = tl.where(m_ok[:, None], zt - mean[:, None], 0.0)
    var = tl.sum(d * d, 1) / C
    tl.store(mean_ptr + offs_m, mean, mask=m_ok)
    tl.store(rstd_ptr + offs_m, tl.rsqrt(var + eps), mask=m_ok)

@triton.jit
def _k_colstats(x_ptr, mean_ptr, rstd_ptr, N, Np, C, NJT, eps, BM: tl.constexpr, CK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid // NJT
    jt = pid - i * NJT
    offs_j = jt * BM + tl.arange(0, BM)
    j_ok = offs_j < N
    offs_c = tl.arange(0, CK)
    xt = tl.load(x_ptr + offs_c[:, None].to(tl.int64) * (Np * Np) + i.to(tl.int64) * Np + offs_j[None, :], mask=j_ok[None, :], other=0.0).to(tl.float32)
    mean = tl.sum(xt, 0) / C
    d = tl.where(j_ok[None, :], xt - mean[None, :], 0.0)
    var = tl.sum(d * d, 0) / C
    offs_m = i * N + offs_j
    tl.store(mean_ptr + offs_m, mean, mask=j_ok)
    tl.store(rstd_ptr + offs_m, tl.rsqrt(var + eps), mask=j_ok)

@triton.jit
def _k_proj4(z_ptr, mean_ptr, rstd_ptr, wpT_ptr, wgT_ptr, lnw_ptr, lnb_ptr, mask_ptr, ab_ptr, N, Np, C, NKT, eps, HAS_MASK: tl.constexpr, PREC: tl.constexpr, WDT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, NK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid = tl.program_id(1)
    i = pid // NKT
    kt = pid - i * NKT
    offs_k = kt * BM + tl.arange(0, BM)
    k_ok = offs_k < N
    offs_m = i.to(tl.int64) * N + offs_k
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_c = tl.arange(0, BK)
    mean = tl.load(mean_ptr + offs_m, mask=k_ok, other=0.0)
    rstd = tl.load(rstd_ptr + offs_m, mask=k_ok, other=0.0)
    acc_p = tl.zeros((BM, BN), dtype=tl.float32)
    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in tl.static_range(NK):
        c_idx = kk * BK + offs_c
        zt = tl.load(z_ptr + offs_m[:, None] * C + c_idx[None, :], mask=k_ok[:, None], other=0.0)
        w = tl.load(lnw_ptr + c_idx).to(tl.float32)
        b = tl.load(lnb_ptr + c_idx).to(tl.float32)
        x = ((zt.to(tl.float32) - mean[:, None]) * rstd[:, None] * w[None, :] + b[None, :]).to(zt.dtype).to(WDT)
        wp = tl.load(wpT_ptr + c_idx[:, None] * (2 * C) + offs_n[None, :])
        wg = tl.load(wgT_ptr + c_idx[:, None] * (2 * C) + offs_n[None, :])
        acc_p = _dot(x, wp, acc_p, PREC)
        acc_g = _dot(x, wg, acc_g, PREC)
    g = 1.0 / (1.0 + tl.exp(-acc_g))
    o = g * acc_p
    if HAS_MASK:
        mk = tl.load(mask_ptr + offs_m, mask=k_ok, other=0.0).to(tl.float32)
        o = o * mk[:, None]
    oT = tl.trans(o)
    optrs = ab_ptr + offs_n[:, None].to(tl.int64) * (Np * Np) + i.to(tl.int64) * Np + offs_k[None, :]
    tl.store(optrs, oT.to(ab_ptr.dtype.element_ty), mask=k_ok[None, :])

@triton.jit
def _k_out4(x_ptr, z_ptr, mo_ptr, ro_ptr, mi_ptr, ri_ptr, wpoT_ptr, wgoT_ptr, lniw_ptr, lnib_ptr, lnow_ptr, lnob_ptr, out_ptr, N, Np, C, NJT, eps, RESIDUAL: tl.constexpr, PREC: tl.constexpr, WDT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, NK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid = tl.program_id(1)
    i = pid // NJT
    jt = pid - i * NJT
    offs_j = jt * BM + tl.arange(0, BM)
    j_ok = offs_j < N
    offs_m = i.to(tl.int64) * N + offs_j
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_c = tl.arange(0, BK)
    NpNp = Np * Np
    xbase = x_ptr + i.to(tl.int64) * Np + offs_j[None, :]
    mean_o = tl.load(mo_ptr + offs_m, mask=j_ok, other=0.0)
    rstd_o = tl.load(ro_ptr + offs_m, mask=j_ok, other=0.0)
    mean_i = tl.load(mi_ptr + offs_m, mask=j_ok, other=0.0)
    rstd_i = tl.load(ri_ptr + offs_m, mask=j_ok, other=0.0)
    acc_p = tl.zeros((BM, BN), dtype=tl.float32)
    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in tl.static_range(NK):
        c_idx = kk * BK + offs_c
        xt = tl.load(xbase + c_idx[:, None].to(tl.int64) * NpNp, mask=j_ok[None, :], other=0.0)
        wo = tl.load(lnow_ptr + c_idx).to(tl.float32)
        bo = tl.load(lnob_ptr + c_idx).to(tl.float32)
        xo = ((xt.to(tl.float32) - mean_o[None, :]) * rstd_o[None, :] * wo[:, None] + bo[:, None]).to(xt.dtype).to(WDT)
        zt = tl.load(z_ptr + offs_m[:, None] * C + c_idx[None, :], mask=j_ok[:, None], other=0.0)
        wi = tl.load(lniw_ptr + c_idx).to(tl.float32)
        bi = tl.load(lnib_ptr + c_idx).to(tl.float32)
        xi = ((zt.to(tl.float32) - mean_i[:, None]) * rstd_i[:, None] * wi[None, :] + bi[None, :]).to(zt.dtype).to(WDT)
        wpo = tl.load(wpoT_ptr + c_idx[:, None] * C + offs_n[None, :])
        wgo = tl.load(wgoT_ptr + c_idx[:, None] * C + offs_n[None, :])
        acc_p = _dot(tl.trans(xo), wpo, acc_p, PREC)
        acc_g = _dot(xi, wgo, acc_g, PREC)
    g = 1.0 / (1.0 + tl.exp(-acc_g))
    o = (g * acc_p).to(x_ptr.dtype.element_ty)
    if RESIDUAL:
        zr = tl.load(z_ptr + offs_m[:, None] * C + offs_n[None, :], mask=j_ok[:, None], other=0.0)
        o = (o.to(tl.float32) + zr.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs_m[:, None] * C + offs_n[None, :], o.to(out_ptr.dtype.element_ty), mask=j_ok[:, None])

@triton.jit
def _k_proj5(z_ptr, mean_ptr, rstd_ptr, wpT_ptr, wgT_ptr, lnw_ptr, lnb_ptr, mask_ptr, ab_ptr, N, Np, C, NKT, NT, eps, HAS_MASK: tl.constexpr, PREC: tl.constexpr, WDT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, CK: tl.constexpr, SPLIT: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_c = tl.arange(0, CK)
    wp = tl.load(wpT_ptr + offs_c[:, None] * (2 * C) + offs_n[None, :])
    wg = tl.load(wgT_ptr + offs_c[:, None] * (2 * C) + offs_n[None, :])
    w = tl.load(lnw_ptr + offs_c).to(tl.float32)
    b = tl.load(lnb_ptr + offs_c).to(tl.float32)
    NpNp = Np * Np
    for t in range(pid_s, NT, SPLIT):
        i = t // NKT
        kt = t - i * NKT
        offs_k = kt * BM + tl.arange(0, BM)
        k_ok = offs_k < N
        offs_m = i.to(tl.int64) * N + offs_k
        zt = tl.load(z_ptr + offs_m[:, None] * C + offs_c[None, :], mask=k_ok[:, None], other=0.0)
        mean = tl.load(mean_ptr + offs_m, mask=k_ok, other=0.0)
        rstd = tl.load(rstd_ptr + offs_m, mask=k_ok, other=0.0)
        x = ((zt.to(tl.float32) - mean[:, None]) * rstd[:, None] * w[None, :] + b[None, :]).to(zt.dtype).to(WDT)
        acc_p = _dot(x, wp, tl.zeros((BM, BN), dtype=tl.float32), PREC)
        acc_g = _dot(x, wg, tl.zeros((BM, BN), dtype=tl.float32), PREC)
        g = 1.0 / (1.0 + tl.exp(-acc_g))
        o = g * acc_p
        if HAS_MASK:
            mk = tl.load(mask_ptr + offs_m, mask=k_ok, other=0.0).to(tl.float32)
            o = o * mk[:, None]
        oT = tl.trans(o)
        optrs = ab_ptr + offs_n[:, None].to(tl.int64) * NpNp + i.to(tl.int64) * Np + offs_k[None, :]
        tl.store(optrs, oT.to(ab_ptr.dtype.element_ty), mask=k_ok[None, :])

@triton.jit
def _k_out5(x_ptr, z_ptr, mo_ptr, ro_ptr, mi_ptr, ri_ptr, wpoT_ptr, wgoT_ptr, lniw_ptr, lnib_ptr, lnow_ptr, lnob_ptr, out_ptr, N, Np, C, NJT, NT, eps, RESIDUAL: tl.constexpr, PREC: tl.constexpr, WDT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, CK: tl.constexpr, SPLIT: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_c = tl.arange(0, CK)
    wpo = tl.load(wpoT_ptr + offs_c[:, None] * C + offs_n[None, :])
    wgo = tl.load(wgoT_ptr + offs_c[:, None] * C + offs_n[None, :])
    wi = tl.load(lniw_ptr + offs_c).to(tl.float32)
    bi = tl.load(lnib_ptr + offs_c).to(tl.float32)
    wo = tl.load(lnow_ptr + offs_c).to(tl.float32)
    bo = tl.load(lnob_ptr + offs_c).to(tl.float32)
    NpNp = Np * Np
    for t in range(pid_s, NT, SPLIT):
        i = t // NJT
        jt = t - i * NJT
        offs_j = jt * BM + tl.arange(0, BM)
        j_ok = offs_j < N
        offs_m = i.to(tl.int64) * N + offs_j
        xt = tl.load(x_ptr + offs_c[:, None].to(tl.int64) * NpNp + i.to(tl.int64) * Np + offs_j[None, :], mask=j_ok[None, :], other=0.0)
        mean_o = tl.load(mo_ptr + offs_m, mask=j_ok, other=0.0)
        rstd_o = tl.load(ro_ptr + offs_m, mask=j_ok, other=0.0)
        xo = ((xt.to(tl.float32) - mean_o[None, :]) * rstd_o[None, :] * wo[:, None] + bo[:, None]).to(xt.dtype).to(WDT)
        zt = tl.load(z_ptr + offs_m[:, None] * C + offs_c[None, :], mask=j_ok[:, None], other=0.0)
        mean_i = tl.load(mi_ptr + offs_m, mask=j_ok, other=0.0)
        rstd_i = tl.load(ri_ptr + offs_m, mask=j_ok, other=0.0)
        xi = ((zt.to(tl.float32) - mean_i[:, None]) * rstd_i[:, None] * wi[None, :] + bi[None, :]).to(zt.dtype).to(WDT)
        acc_p = _dot(tl.trans(xo), wpo, tl.zeros((BM, BN), dtype=tl.float32), PREC)
        acc_g = _dot(xi, wgo, tl.zeros((BM, BN), dtype=tl.float32), PREC)
        g = 1.0 / (1.0 + tl.exp(-acc_g))
        o = (g * acc_p).to(x_ptr.dtype.element_ty)
        if RESIDUAL:
            zr = tl.load(z_ptr + offs_m[:, None] * C + offs_n[None, :], mask=j_ok[:, None], other=0.0)
            o = (o.to(tl.float32) + zr.to(tl.float32)).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + offs_m[:, None] * C + offs_n[None, :], o.to(out_ptr.dtype.element_ty), mask=j_ok[:, None])

@triton.jit
def _k_ln_rows(z_ptr, lnw_ptr, lnb_ptr, xin_ptr, M, C, eps, BM: tl.constexpr, CK: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid.to(tl.int64) * BM + tl.arange(0, BM)
    m_ok = offs_m < M
    offs_c = tl.arange(0, CK)
    c_ok = offs_c < C
    ok = m_ok[:, None] & c_ok[None, :]
    zt = tl.load(z_ptr + offs_m[:, None] * C + offs_c[None, :], mask=ok, other=0.0)
    zf = zt.to(tl.float32)
    mean = tl.sum(zf, 1) / C
    d = tl.where(ok, zf - mean[:, None], 0.0)
    rstd = tl.rsqrt(tl.sum(d * d, 1) / C + eps)
    w = tl.load(lnw_ptr + offs_c, mask=c_ok, other=0.0).to(tl.float32)
    b = tl.load(lnb_ptr + offs_c, mask=c_ok, other=0.0).to(tl.float32)
    x = ((zf - mean[:, None]) * rstd[:, None] * w[None, :] + b[None, :]).to(zt.dtype).to(xin_ptr.dtype.element_ty)
    tl.store(xin_ptr + offs_m[:, None] * C + offs_c[None, :], x, mask=ok)

@triton.jit
def _k_ln_cols_T(x_ptr, lnw_ptr, lnb_ptr, xo_ptr, N, Np, C, NJT, eps, BM: tl.constexpr, CK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid // NJT
    jt = pid - i * NJT
    offs_j = jt * BM + tl.arange(0, BM)
    j_ok = offs_j < N
    offs_c = tl.arange(0, CK)
    c_ok = offs_c < C
    ok = c_ok[:, None] & j_ok[None, :]
    xt = tl.load(x_ptr + offs_c[:, None].to(tl.int64) * (Np * Np) + i.to(tl.int64) * Np + offs_j[None, :], mask=ok, other=0.0)
    xf = xt.to(tl.float32)
    mean = tl.sum(xf, 0) / C
    d = tl.where(ok, xf - mean[None, :], 0.0)
    rstd = tl.rsqrt(tl.sum(d * d, 0) / C + eps)
    w = tl.load(lnw_ptr + offs_c, mask=c_ok, other=0.0).to(tl.float32)
    b = tl.load(lnb_ptr + offs_c, mask=c_ok, other=0.0).to(tl.float32)
    xo = ((xf - mean[None, :]) * rstd[None, :] * w[:, None] + b[:, None]).to(xt.dtype).to(xo_ptr.dtype.element_ty)
    offs_m = i.to(tl.int64) * N + offs_j
    tl.store(xo_ptr + offs_m[None, :] * C + offs_c[:, None], xo, mask=ok)

@triton.jit
def _k_proj6(xin_ptr, wp_ptr, wg_ptr, mask_ptr, ab_ptr, N, Np, C, NKT, HAS_MASK: tl.constexpr, PREC: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, NK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid = tl.program_id(1)
    i = pid // NKT
    kt = pid - i * NKT
    offs_k = kt * BM + tl.arange(0, BM)
    k_ok = offs_k < N
    offs_m = i.to(tl.int64) * N + offs_k
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_c = tl.arange(0, BK)
    acc_p = tl.zeros((BN, BM), dtype=tl.float32)
    acc_g = tl.zeros((BN, BM), dtype=tl.float32)
    for kk in tl.static_range(NK):
        c_idx = kk * BK + offs_c
        xt = tl.load(xin_ptr + offs_m[:, None] * C + c_idx[None, :], mask=k_ok[:, None], other=0.0)
        wp = tl.load(wp_ptr + offs_n[:, None] * C + c_idx[None, :])
        wg = tl.load(wg_ptr + offs_n[:, None] * C + c_idx[None, :])
        xT = tl.trans(xt)
        acc_p = _dot(wp, xT, acc_p, PREC)
        acc_g = _dot(wg, xT, acc_g, PREC)
    g = 1.0 / (1.0 + tl.exp(-acc_g))
    o = g * acc_p
    if HAS_MASK:
        mk = tl.load(mask_ptr + offs_m, mask=k_ok, other=0.0).to(tl.float32)
        o = o * mk[None, :]
    optrs = ab_ptr + offs_n[:, None].to(tl.int64) * (Np * Np) + i.to(tl.int64) * Np + offs_k[None, :]
    tl.store(optrs, o.to(ab_ptr.dtype.element_ty), mask=k_ok[None, :])

@triton.jit
def _k_out6(xo_ptr, xin_ptr, z_ptr, wpoT_ptr, wgoT_ptr, out_ptr, M, C, RESIDUAL: tl.constexpr, PREC: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, NK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m.to(tl.int64) * BM + tl.arange(0, BM)
    m_ok = offs_m < M
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_c = tl.arange(0, BK)
    acc_p = tl.zeros((BM, BN), dtype=tl.float32)
    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in tl.static_range(NK):
        c_idx = kk * BK + offs_c
        xo = tl.load(xo_ptr + offs_m[:, None] * C + c_idx[None, :], mask=m_ok[:, None], other=0.0)
        xi = tl.load(xin_ptr + offs_m[:, None] * C + c_idx[None, :], mask=m_ok[:, None], other=0.0)
        wpo = tl.load(wpoT_ptr + c_idx[:, None] * C + offs_n[None, :])
        wgo = tl.load(wgoT_ptr + c_idx[:, None] * C + offs_n[None, :])
        acc_p = _dot(xo, wpo, acc_p, PREC)
        acc_g = _dot(xi, wgo, acc_g, PREC)
    g = 1.0 / (1.0 + tl.exp(-acc_g))
    o = (g * acc_p).to(xo_ptr.dtype.element_ty)
    if RESIDUAL:
        zr = tl.load(z_ptr + offs_m[:, None] * C + offs_n[None, :], mask=m_ok[:, None], other=0.0)
        o = (o.to(tl.float32) + zr.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs_m[:, None] * C + offs_n[None, :], o.to(out_ptr.dtype.element_ty), mask=m_ok[:, None])

@triton.jit(do_not_specialize=['XS', 'PLANE'])
def _k_proj8(xin_ptr, wpT_ptr, wgT_ptr, mask_ptr, ab_ptr, N, XS, PLANE, C, NKT, HAS_MASK: tl.constexpr, PREC: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, NK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid = tl.program_id(1)
    i = pid // NKT
    kt = pid - i * NKT
    offs_k = kt * BM + tl.arange(0, BM)
    k_ok = offs_k < N
    offs_m = i.to(tl.int64) * N + offs_k
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_c = tl.arange(0, BK)
    acc_p = tl.zeros((BM, BN), dtype=tl.float32)
    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in tl.static_range(NK):
        c_idx = kk * BK + offs_c
        xt = tl.load(xin_ptr + offs_m[:, None] * C + c_idx[None, :], mask=k_ok[:, None], other=0.0)
        wp = tl.load(wpT_ptr + c_idx[:, None] * (2 * C) + offs_n[None, :])
        wg = tl.load(wgT_ptr + c_idx[:, None] * (2 * C) + offs_n[None, :])
        acc_p = _dot(xt, wp, acc_p, PREC)
        acc_g = _dot(xt, wg, acc_g, PREC)
    g = 1.0 / (1.0 + tl.exp(-acc_g))
    o = g * acc_p
    if HAS_MASK:
        mk = tl.load(mask_ptr + offs_m, mask=k_ok, other=0.0).to(tl.float32)
        o = o * mk[:, None]
    oT = tl.trans(o)
    optrs = ab_ptr + offs_n[:, None].to(tl.int64) * PLANE + i.to(tl.int64) * XS + offs_k[None, :]
    tl.store(optrs, oT.to(ab_ptr.dtype.element_ty), mask=k_ok[None, :])

@triton.jit(do_not_specialize=['XS', 'PLANE'])
def _k_proj6s(xin_ptr, wp_ptr, wg_ptr, mask_ptr, ab_ptr, N, XS, PLANE, C, NKT, HAS_MASK: tl.constexpr, PREC: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, NK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid = tl.program_id(1)
    i = pid // NKT
    kt = pid - i * NKT
    offs_k = kt * BM + tl.arange(0, BM)
    k_ok = offs_k < N
    offs_m = i.to(tl.int64) * N + offs_k
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_c = tl.arange(0, BK)
    acc_p = tl.zeros((BN, BM), dtype=tl.float32)
    acc_g = tl.zeros((BN, BM), dtype=tl.float32)
    for kk in tl.static_range(NK):
        c_idx = kk * BK + offs_c
        xt = tl.load(xin_ptr + offs_m[:, None] * C + c_idx[None, :], mask=k_ok[:, None], other=0.0)
        wp = tl.load(wp_ptr + offs_n[:, None] * C + c_idx[None, :])
        wg = tl.load(wg_ptr + offs_n[:, None] * C + c_idx[None, :])
        xT = tl.trans(xt)
        acc_p = _dot(wp, xT, acc_p, PREC)
        acc_g = _dot(wg, xT, acc_g, PREC)
    g = 1.0 / (1.0 + tl.exp(-acc_g))
    o = g * acc_p
    if HAS_MASK:
        mk = tl.load(mask_ptr + offs_m, mask=k_ok, other=0.0).to(tl.float32)
        o = o * mk[None, :]
    optrs = ab_ptr + offs_n[:, None].to(tl.int64) * PLANE + i.to(tl.int64) * XS + offs_k[None, :]
    tl.store(optrs, o.to(ab_ptr.dtype.element_ty), mask=k_ok[None, :])

@triton.jit(do_not_specialize=['XS', 'PLANE'])
def _k_proj9(xin_ptr, wp_ptr, wg_ptr, mask_ptr, ab_ptr, N, XS, PLANE, NKT, C: tl.constexpr, HAS_MASK: tl.constexpr, PREC: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid = tl.program_id(1)
    i = pid // NKT
    kt = pid - i * NKT
    offs_k = kt * BM + tl.arange(0, BM)
    k_ok = offs_k < N
    rows = (i * N + offs_k).to(tl.int64)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc_p = tl.zeros((BM, BN), dtype=tl.float32)
    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, C, BK):
        offs_c = k0 + tl.arange(0, BK)
        xt = tl.load(xin_ptr + rows[:, None] * C + offs_c[None, :], mask=k_ok[:, None], other=0.0)
        wp = tl.load(wp_ptr + offs_n[None, :] * C + offs_c[:, None])
        wg = tl.load(wg_ptr + offs_n[None, :] * C + offs_c[:, None])
        acc_p = _dot(xt, wp, acc_p, PREC)
        acc_g = _dot(xt, wg, acc_g, PREC)
    g = 1.0 / (1.0 + tl.exp(-acc_g))
    o = g * acc_p
    if HAS_MASK:
        mk = tl.load(mask_ptr + rows, mask=k_ok, other=0.0).to(tl.float32)
        o = o * mk[:, None]
    dst = ab_ptr + offs_n[None, :].to(tl.int64) * PLANE + i.to(tl.int64) * XS + offs_k[:, None].to(tl.int64)
    tl.store(dst, o.to(ab_ptr.dtype.element_ty), mask=k_ok[:, None])

@triton.jit
def _k_out9(xo_ptr, xin_ptr, z_ptr, wpo_ptr, wgo_ptr, out_ptr, M, C: tl.constexpr, RESIDUAL: tl.constexpr, PREC: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    m_ok = offs_m < M
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc_p = tl.zeros((BM, BN), dtype=tl.float32)
    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, C, BK):
        offs_c = k0 + tl.arange(0, BK)
        xo = tl.load(xo_ptr + offs_m[:, None] * C + offs_c[None, :], mask=m_ok[:, None], other=0.0)
        xi = tl.load(xin_ptr + offs_m[:, None] * C + offs_c[None, :], mask=m_ok[:, None], other=0.0)
        wpo = tl.load(wpo_ptr + offs_n[None, :] * C + offs_c[:, None])
        wgo = tl.load(wgo_ptr + offs_n[None, :] * C + offs_c[:, None])
        acc_p = _dot(xo, wpo, acc_p, PREC)
        acc_g = _dot(xi, wgo, acc_g, PREC)
    g = 1.0 / (1.0 + tl.exp(-acc_g))
    o = (g * acc_p).to(xo_ptr.dtype.element_ty)
    if RESIDUAL:
        zr = tl.load(z_ptr + offs_m[:, None] * C + offs_n[None, :], mask=m_ok[:, None], other=0.0)
        o = tl.inline_asm_elementwise('add.rn.f32 $0, $1, $2;', '=r,r,r', [o.to(tl.float32), zr.to(tl.float32)], dtype=tl.float32, is_pure=True, pack=1).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs_m[:, None] * C + offs_n[None, :], o.to(out_ptr.dtype.element_ty), mask=m_ok[:, None])

def plane_xs(N, pad):
    if pad <= 1:
        return N
    return (N + pad - 1) // pad * pad

@triton.jit(do_not_specialize=['XS', 'PLANE'])
def _k_proj10(z_ptr, mean_ptr, rstd_ptr, lnw_ptr, lnb_ptr, wp_ptr, wg_ptr, mask_ptr, ab_ptr, N, XS, PLANE, NKT, C: tl.constexpr, HAS_MASK: tl.constexpr, PREC: tl.constexpr, CDT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid = tl.program_id(1)
    i = pid // NKT
    kt = pid - i * NKT
    offs_k = kt * BM + tl.arange(0, BM)
    k_ok = offs_k < N
    rows = (i * N + offs_k).to(tl.int64)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mean = tl.load(mean_ptr + rows, mask=k_ok, other=0.0)
    rstd = tl.load(rstd_ptr + rows, mask=k_ok, other=0.0)
    acc_p = tl.zeros((BM, BN), dtype=tl.float32)
    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, C, BK):
        offs_c = k0 + tl.arange(0, BK)
        zt = tl.load(z_ptr + rows[:, None] * C + offs_c[None, :], mask=k_ok[:, None], other=0.0).to(tl.float32)
        w = tl.load(lnw_ptr + offs_c).to(tl.float32)
        b = tl.load(lnb_ptr + offs_c).to(tl.float32)
        xt = ((zt - mean[:, None]) * rstd[:, None] * w[None, :] + b[None, :]).to(z_ptr.dtype.element_ty).to(CDT)
        wp = tl.load(wp_ptr + offs_n[None, :] * C + offs_c[:, None])
        wg = tl.load(wg_ptr + offs_n[None, :] * C + offs_c[:, None])
        acc_p = _dot(xt, wp, acc_p, PREC)
        acc_g = _dot(xt, wg, acc_g, PREC)
    g = 1.0 / (1.0 + tl.exp(-acc_g))
    o = g * acc_p
    if HAS_MASK:
        mk = tl.load(mask_ptr + rows, mask=k_ok, other=0.0).to(tl.float32)
        o = o * mk[:, None]
    dst = ab_ptr + offs_n[None, :].to(tl.int64) * PLANE + i.to(tl.int64) * XS + offs_k[:, None].to(tl.int64)
    tl.store(dst, o.to(ab_ptr.dtype.element_ty), mask=k_ok[:, None])

@triton.jit(do_not_specialize=['XSA'])
def _k_proj14(xin_ptr, wpg_ptr, mask_ptr, ab_ptr, N, XSA, NKT, C: tl.constexpr, HAS_MASK: tl.constexpr, PREC: tl.constexpr, ALIGNED: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid = tl.program_id(1)
    i = pid // NKT
    kt = pid - i * NKT
    if ALIGNED:
        XS = XSA * 8
    else:
        XS = XSA
    PLANE = XS * XS
    offs_k = kt * BM + tl.arange(0, BM)
    k_ok = offs_k < N
    rows = (i * N + offs_k).to(tl.int64)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, C, BK):
        offs_c = k0 + tl.arange(0, BK)
        xt = tl.load(xin_ptr + rows[:, None] * C + offs_c[None, :], mask=k_ok[:, None], other=0.0)
        wt = tl.load(wpg_ptr + offs_n[None, :] * C + offs_c[:, None])
        acc = _dot(xt, wt, acc, PREC)
    pg = tl.reshape(acc, (BM, BN // 2, 2))
    (p, gg) = tl.split(pg)
    g = 1.0 / (1.0 + tl.exp(-gg))
    o = g * p
    if HAS_MASK:
        mk = tl.load(mask_ptr + rows, mask=k_ok, other=0.0).to(tl.float32)
        o = o * mk[:, None]
    offs_no = pid_n * (BN // 2) + tl.arange(0, BN // 2)
    if ALIGNED:
        oT = tl.trans(o.to(ab_ptr.dtype.element_ty))
        dst = ab_ptr + offs_no[:, None].to(tl.int64) * PLANE + i.to(tl.int64) * XS + offs_k[None, :]
        if (kt + 1) * BM <= N:
            tl.store(dst, oT)
        else:
            tl.store(dst, oT, mask=k_ok[None, :])
    else:
        dst = ab_ptr + offs_no[None, :].to(tl.int64) * PLANE + i.to(tl.int64) * XS + offs_k[:, None].to(tl.int64)
        tl.store(dst, o.to(ab_ptr.dtype.element_ty), mask=k_ok[:, None])

def _wPG(w):
    if 'pg_in_I' not in w:
        w['pg_in_I'] = torch.stack([w['p_in'], w['g_in']], dim=1).reshape(-1, w['p_in'].shape[1]).contiguous()
    return w['pg_in_I']
_TL_DT = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16, torch.float32: tl.float32}
DEFAULT_CFG = dict(A=dict(BM=128, BN=128, BK=64, num_warps=8, num_stages=3), B=dict(BM=128, BN=128, BK=64, num_warps=8, num_stages=3, DMAJOR=True), C=dict(BM=64, BN=256, BK=64, num_warps=8, num_stages=3), pad=64)

def fit_cfg(cfg, C):
    import copy
    c = copy.deepcopy(cfg)
    c['A']['BN'] = min(c['A']['BN'], 4 * C if c['A'].get('v', 2) == 14 else 2 * C)
    c['A']['BK'] = min(c['A'].get('BK', 64), C)
    c['C']['BN'] = min(c['C']['BN'], C)
    c['C']['BK'] = min(c['C'].get('BK', 64), C)
    if c.get('contract', 'triton') == 'triton':
        c['pad'] = max(c.get('pad', 64), c['B']['BM'], c['B']['BN'], c['B']['BK'])
    else:
        c['pad'] = c.get('pad', 16)
    return c

def default_cfg(C):
    return fit_cfg(DEFAULT_CFG, C)
_BUF = {}

def _prec_for(w_dtype: torch.dtype, act_dtype: torch.dtype):
    if w_dtype in (torch.bfloat16, torch.float16):
        return 0
    return 1 if torch.backends.cuda.matmul.allow_tf32 else 2

def _contract_prec(ab_dtype: torch.dtype):
    if ab_dtype in (torch.bfloat16, torch.float16):
        return 0
    return 1 if torch.backends.cuda.matmul.allow_tf32 else 2

def _planes(C, Np, N, dtype, device, key, stats, ln):
    k = None if key is None else (key, C, Np, dtype, str(device))
    ent = _BUF.get(k) if k is not None else None
    if ent is None:
        ab = torch.empty(2 * C, Np, Np, dtype=dtype, device=device)
        if Np != N:
            ab[:, N:, :].zero_()
            ab[:, :, N:].zero_()
        ent = [ab, torch.empty(C, Np, Np, dtype=dtype, device=device), N, None, None, None]
        if k is not None:
            _BUF[k] = ent
    elif ent[2] != N:
        ent[0].zero_()
        ent[2] = N
    if stats and ent[3] is None:
        ent[3] = torch.empty(4, Np * Np, dtype=torch.float32, device=device)
    if ln and ent[4] is None:
        ent[4] = torch.empty(Np * Np, C, dtype=dtype, device=device)
        ent[5] = torch.empty(Np * Np, C, dtype=dtype, device=device)
    return (ent[0], ent[1], ent[3], ent[4], ent[5])
CUDA_GRID_Y_MAX = 65535

def stage_grid_y(stage, N, tile):
    (v, BM) = (tile.get('v', 2), tile['BM'])
    if v == 5:
        return tile.get('SPLIT', 128)
    if stage == 'C' and v in (6, 7, 9):
        return -(-(N * N) // BM)
    return N * -(-N // BM)

def launch_grid_y(N, C, cfg):
    cfg = fit_cfg(dict(cfg), C)
    return max(stage_grid_y('A', N, cfg['A']), stage_grid_y('C', N, cfg['C']))

def trimul_forward(z, direction, mask, w, eps=1e-05, residual=False, out=None, cfg=None, contract=None, key=None, cdt=None):
    (N, N2, C) = z.shape
    cfg = dict(cfg) if cfg is not None else dict(DEFAULT_CFG)
    if contract is None:
        contract = cfg.get('contract', 'triton')
    cfg['contract'] = contract
    cfg = fit_cfg(cfg, C)
    assert N == N2 and z.is_contiguous()
    pad = cfg.get('pad', 64)
    Np = plane_xs(N, pad)
    M = N * N
    dev = z.device
    cdt = cdt or w['p_in'].dtype
    assert w['p_in'].dtype == cdt and w['p_out'].dtype == cdt, 'GEMM weights must be packed in the compute dtype (LN weights stay native)'
    wdt = cdt
    prec = _prec_for(wdt, z.dtype)
    WDT = _TL_DT[wdt]
    (cA, cB, cC) = (cfg['A'], cfg['B'], cfg['C'])
    (vA, vC) = (cA.get('v', 2), cC.get('v', 2))
    (ab, x, st, xin, xo) = _planes(C, Np, N, cdt, dev, key, stats=vA in (4, 5) or vC in (4, 5), ln=(vA in (6, 7, 9, 14) or vC in (6, 7, 9)) and cfg.get('ln_mode', 'fpf') != 'stock')
    assert C % cA['BK'] == 0 and (4 if cA.get('v', 2) == 14 else 2) * C % cA['BN'] == 0 and (C % cC['BK'] == 0) and (C % cC['BN'] == 0)
    mask_flat = None
    if mask is not None:
        mask_flat = mask.reshape(-1)
        if not mask_flat.is_floating_point():
            mask_flat = mask_flat.to(torch.float32)
        mask_flat = mask_flat.contiguous()
        assert mask_flat.numel() == M
    nkt = triton.cdiv(N, cA['BM'])
    grid_a = (2 * C // cA['BN'], N * nkt)
    if (cA.get('v', 2) in (3, 4, 5) or cC.get('v', 2) in (3, 4, 5)) and C & C - 1 != 0:
        raise ValueError('v3/v4/v5 kernels need a power-of-two C (engineering variants); use v2 or v6 for C=%d' % C)
    if cA.get('v', 2) in (6, 7, 9, 14) or cC.get('v', 2) in (6, 7, 9):
        if cfg.get('ln_mode', 'fpf') == 'stock':
            from cuequivariance_ops_torch.fused_layer_norm_torch import layer_norm_transpose as _lnt
            xin = _lnt(z[None], w['ln_in_w'], w['ln_in_b'], eps=eps, layout='bijd->bijd')[0].reshape(M, C).to(cdt)
        else:
            lnc = cfg.get('LN', dict(BM=64, num_warps=4))
            _k_ln_rows[triton.cdiv(M, lnc['BM']),](z, w['ln_in_w'], w['ln_in_b'], xin, M, C, eps, BM=lnc['BM'], CK=triton.next_power_of_2(C), num_warps=lnc['num_warps'])
    if cA.get('v', 2) == 14:
        aligned = Np % 8 == 0
        assert 4 * C % cA['BN'] == 0
        _k_proj14[4 * C // cA['BN'], N * nkt](xin, _wPG(w), mask_flat if mask_flat is not None else z, ab, N, Np // 8 if aligned else Np, nkt, C=C, HAS_MASK=mask_flat is not None, PREC=prec, ALIGNED=aligned, BM=cA['BM'], BN=cA['BN'], BK=cA['BK'], num_warps=cA['num_warps'], num_stages=cA['num_stages'])
    elif cA.get('v', 2) == 9:
        _k_proj9[grid_a](xin, w['p_in'], w['g_in'], mask_flat if mask_flat is not None else z, ab, N, Np, Np * Np, nkt, C=C, HAS_MASK=mask_flat is not None, PREC=prec, BM=cA['BM'], BN=cA['BN'], BK=cA['BK'], num_warps=cA['num_warps'], num_stages=cA['num_stages'])
    elif cA.get('v', 2) in (6, 7):
        _k_proj6[grid_a](xin, w['p_in'], w['g_in'], mask_flat if mask_flat is not None else z, ab, N, Np, C, nkt, HAS_MASK=mask_flat is not None, PREC=prec, BM=cA['BM'], BN=cA['BN'], BK=cA['BK'], NK=C // cA['BK'], num_warps=cA['num_warps'], num_stages=cA['num_stages'])
    elif cA.get('v', 2) == 5:
        _k_rowstats[triton.cdiv(M, 64),](z, st[0], st[1], M, C, eps, BM=64, CK=C, num_warps=4)
        _k_proj5[2 * C // cA['BN'], cA.get('SPLIT', 128)](z, st[0], st[1], _wT(w, 'p_in'), _wT(w, 'g_in'), w['ln_in_w'], w['ln_in_b'], mask_flat if mask_flat is not None else z, ab, N, Np, C, nkt, N * nkt, eps, HAS_MASK=mask_flat is not None, PREC=prec, WDT=WDT, BM=cA['BM'], BN=cA['BN'], CK=C, SPLIT=cA.get('SPLIT', 128), num_warps=cA['num_warps'], num_stages=cA['num_stages'])
    elif cA.get('v', 2) == 4:
        _k_rowstats[triton.cdiv(M, 64),](z, st[0], st[1], M, C, eps, BM=64, CK=C, num_warps=4)
        _k_proj4[grid_a](z, st[0], st[1], _wT(w, 'p_in'), _wT(w, 'g_in'), w['ln_in_w'], w['ln_in_b'], mask_flat if mask_flat is not None else z, ab, N, Np, C, nkt, eps, HAS_MASK=mask_flat is not None, PREC=prec, WDT=WDT, BM=cA['BM'], BN=cA['BN'], BK=cA['BK'], NK=C // cA['BK'], num_warps=cA['num_warps'], num_stages=cA['num_stages'])
    elif cA.get('v', 2) == 3:
        _k_proj3[grid_a](z, _wT(w, 'p_in'), _wT(w, 'g_in'), w['ln_in_w'], w['ln_in_b'], mask_flat if mask_flat is not None else z, ab, N, Np, C, nkt, eps, HAS_MASK=mask_flat is not None, PREC=prec, WDT=WDT, BM=cA['BM'], BN=cA['BN'], CK=C, num_warps=cA['num_warps'], num_stages=cA['num_stages'])
    else:
        _k_proj[grid_a](z, w['p_in'], w['g_in'], w['ln_in_w'], w['ln_in_b'], mask_flat if mask_flat is not None else z, ab, N, Np, C, nkt, eps, HAS_MASK=mask_flat is not None, PREC=prec, WDT=WDT, BM=cA['BM'], BN=cA['BN'], BK=cA['BK'], NK=C // cA['BK'], num_warps=cA['num_warps'], num_stages=cA['num_stages'])
    a = ab[:C]
    b = ab[C:]
    outgoing = direction == 'outgoing'
    if contract == 'triton':
        cprec = _contract_prec(ab.dtype)
        if cB.get('DMAJOR', True):
            grid_b = (Np // cB['BM'], Np // cB['BN'], C)
        else:
            grid_b = (C, Np // cB['BM'], Np // cB['BN'])
        assert Np % cB['BM'] == 0 and Np % cB['BN'] == 0 and (Np % cB['BK'] == 0), 'pad must cover the contraction tiles'
        _k_contract[grid_b](a, b, x, Np, OUTGOING=outgoing, PREC=cprec, BM=cB['BM'], BN=cB['BN'], BK=cB['BK'], DMAJOR=cB.get('DMAJOR', True), num_warps=cB['num_warps'], num_stages=cB['num_stages'])
    elif contract == 'cublas':
        if outgoing:
            torch.matmul(a, b.transpose(-1, -2), out=x)
        else:
            torch.matmul(a.transpose(-1, -2), b, out=x)
    else:
        raise ValueError(contract)
    if out is None:
        out = torch.empty(z.shape, dtype=z.dtype if residual else cdt, device=dev)
    njt = triton.cdiv(N, cC['BM'])
    grid_c = (C // cC['BN'], N * njt)
    if cC.get('v', 2) in (6, 7, 9):
        if cfg.get('ln_mode', 'fpf') == 'stock':
            assert Np == N, 'EXACT mode needs pad=1 (XS = N planes)'
            from cuequivariance_ops_torch.fused_layer_norm_torch import layer_norm_transpose as _lnt
            xo = _lnt(x[:, None], w['ln_out_w'], w['ln_out_b'], eps=eps, layout='dbij->bijd')[0].reshape(M, C).to(cdt)
        else:
            lnc = cfg.get('LNO', dict(BM=64, num_warps=4))
            _k_ln_cols_T[N * triton.cdiv(N, lnc['BM']),](x, w['ln_out_w'], w['ln_out_b'], xo, N, Np, C, triton.cdiv(N, lnc['BM']), eps, BM=lnc['BM'], CK=triton.next_power_of_2(C), num_warps=lnc['num_warps'])
        if cC.get('v', 2) == 9:
            _k_out9[C // cC['BN'], triton.cdiv(M, cC['BM'])](xo, xin, z, w['p_out'], w['g_out'], out, M, C=C, RESIDUAL=residual, PREC=prec, BM=cC['BM'], BN=cC['BN'], BK=cC['BK'], num_warps=cC['num_warps'], num_stages=cC['num_stages'])
        else:
            _k_out6[C // cC['BN'], triton.cdiv(M, cC['BM'])](xo, xin, z, _wT(w, 'p_out'), _wT(w, 'g_out'), out, M, C, RESIDUAL=residual, PREC=prec, BM=cC['BM'], BN=cC['BN'], BK=cC['BK'], NK=C // cC['BK'], num_warps=cC['num_warps'], num_stages=cC['num_stages'])
    elif cC.get('v', 2) == 5:
        if cA.get('v', 2) < 4:
            _k_rowstats[triton.cdiv(M, 64),](z, st[0], st[1], M, C, eps, BM=64, CK=C, num_warps=4)
        _k_colstats[N * triton.cdiv(N, 64),](x, st[2], st[3], N, Np, C, triton.cdiv(N, 64), eps, BM=64, CK=C, num_warps=4)
        _k_out5[C // cC['BN'], cC.get('SPLIT', 128)](x, z, st[2], st[3], st[0], st[1], _wT(w, 'p_out'), _wT(w, 'g_out'), w['ln_in_w'], w['ln_in_b'], w['ln_out_w'], w['ln_out_b'], out, N, Np, C, njt, N * njt, eps, RESIDUAL=residual, PREC=prec, WDT=WDT, BM=cC['BM'], BN=cC['BN'], CK=C, SPLIT=cC.get('SPLIT', 128), num_warps=cC['num_warps'], num_stages=cC['num_stages'])
    elif cC.get('v', 2) == 4:
        if cA.get('v', 2) < 4:
            _k_rowstats[triton.cdiv(M, 64),](z, st[0], st[1], M, C, eps, BM=64, CK=C, num_warps=4)
        _k_colstats[N * triton.cdiv(N, 64),](x, st[2], st[3], N, Np, C, triton.cdiv(N, 64), eps, BM=64, CK=C, num_warps=4)
        _k_out4[grid_c](x, z, st[2], st[3], st[0], st[1], _wT(w, 'p_out'), _wT(w, 'g_out'), w['ln_in_w'], w['ln_in_b'], w['ln_out_w'], w['ln_out_b'], out, N, Np, C, njt, eps, RESIDUAL=residual, PREC=prec, WDT=WDT, BM=cC['BM'], BN=cC['BN'], BK=cC['BK'], NK=C // cC['BK'], num_warps=cC['num_warps'], num_stages=cC['num_stages'])
    elif cC.get('v', 2) == 3:
        _k_out3[grid_c](x, z, _wT(w, 'p_out'), _wT(w, 'g_out'), w['ln_in_w'], w['ln_in_b'], w['ln_out_w'], w['ln_out_b'], out, N, Np, C, njt, eps, RESIDUAL=residual, PREC=prec, WDT=WDT, BM=cC['BM'], BN=cC['BN'], CK=C, num_warps=cC['num_warps'], num_stages=cC['num_stages'])
    else:
        _k_out[grid_c](x, z, w['p_out'], w['g_out'], w['ln_in_w'], w['ln_in_b'], w['ln_out_w'], w['ln_out_b'], out, N, Np, C, njt, eps, RESIDUAL=residual, PREC=prec, WDT=WDT, BM=cC['BM'], BN=cC['BN'], BK=cC['BK'], NK=C // cC['BK'], num_warps=cC['num_warps'], num_stages=cC['num_stages'])
    return out

def _wT(w, name):
    k = name + '_T'
    if k not in w:
        w[k] = w[name].t().contiguous()
    return w[k]

def pack_weights(ln_in_w, ln_in_b, p_in, g_in, ln_out_w, ln_out_b, p_out, g_out):
    return dict(ln_in_w=ln_in_w.contiguous(), ln_in_b=ln_in_b.contiguous(), p_in=p_in.contiguous(), g_in=g_in.contiguous(), ln_out_w=ln_out_w.contiguous(), ln_out_b=ln_out_b.contiguous(), p_out=p_out.contiguous(), g_out=g_out.contiguous())
