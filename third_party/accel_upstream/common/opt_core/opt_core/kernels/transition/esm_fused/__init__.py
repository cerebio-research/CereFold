import torch
import triton
import triton.language as tl
C_IN = 256
BK = 64
ROWS = (('sm90_bm128_bh32_w8_s3', lambda major, smem: major == 9 and smem >= 220 * 1024, {'BM': 128, 'BH': 32, 'num_warps': 8, 'NSTAGE': 3}), ('sm80_bm64_bh32_w4_s1', lambda major, smem: major == 8 and smem >= 96 * 1024, {'BM': 64, 'BH': 32, 'num_warps': 4, 'NSTAGE': 1, 'EPI': 1}))

@triton.jit
def _ld_chunk(X, offs_m, mrow, kk: tl.constexpr, C_: tl.constexpr, BK: tl.constexpr):
    offs_k = kk + tl.arange(0, BK)
    return tl.load(X + offs_m[:, None] * C_ + offs_k[None, :], mask=mrow[:, None], other=0.0)

@triton.jit
def _bfly(v, HALF: tl.constexpr, TREE: tl.constexpr):
    if TREE == 1:
        return tl.sum(tl.reshape(v, [v.shape[0], 2, HALF]), axis=1)
    else:
        (a, b) = tl.split(tl.permute(tl.reshape(v, [v.shape[0], 2, HALF]), (0, 2, 1)))
        return a + b

@triton.jit
def _warp_tree(xc, TREE: tl.constexpr):
    if TREE == 1:
        p = tl.sum(tl.reshape(xc, [xc.shape[0], 32, 2]), axis=2)
    else:
        (e0, e1) = tl.split(tl.reshape(xc, [xc.shape[0], 32, 2]))
        p = e0 + e1
    p = _bfly(p, 16, TREE)
    p = _bfly(p, 8, TREE)
    p = _bfly(p, 4, TREE)
    p = _bfly(p, 2, TREE)
    if TREE == 1:
        return tl.sum(p, axis=1)
    else:
        (a, b) = tl.split(p)
        return a + b

@triton.jit
def _stock_tree_sum(c0, c1, c2, c3, TREE: tl.constexpr):
    w0 = _warp_tree(c0, TREE)
    w1 = _warp_tree(c1, TREE)
    w2 = _warp_tree(c2, TREE)
    w3 = _warp_tree(c3, TREE)
    return w0 + w2 + (w1 + w3)

@triton.jit
def _stock_stats(x0, x1, x2, x3, eps, TREE: tl.constexpr):
    s = _stock_tree_sum(x0, x1, x2, x3, TREE)
    mean = s.to(tl.float32) / 256
    d0 = x0.to(tl.float32) - mean[:, None]
    d1 = x1.to(tl.float32) - mean[:, None]
    d2 = x2.to(tl.float32) - mean[:, None]
    d3 = x3.to(tl.float32) - mean[:, None]
    v = _stock_tree_sum(d0 * d0, d1 * d1, d2 * d2, d3 * d3, TREE)
    var = v / 256
    rstd = 1.0 / tl.sqrt(var + eps)
    return (mean.to(tl.bfloat16), rstd.to(tl.bfloat16))

@triton.jit
def _xhat_chunk(X_ptr, LN_W_ptr, LN_B_ptr, mean, rstd, offs_m, M, stride_xm, stride_xk, kk: tl.constexpr, BLOCK_SIZE_K: tl.constexpr, HAS_LN_BIAS: tl.constexpr):
    offs_k = kk + tl.arange(0, BLOCK_SIZE_K)
    x = tl.load(X_ptr + (offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk), mask=offs_m[:, None] < M, other=0.0)
    ln_w = tl.load(LN_W_ptr + offs_k)
    if HAS_LN_BIAS:
        ln_b = tl.load(LN_B_ptr + offs_k)
        x_hat = (x - mean[:, None]) * rstd[:, None] * ln_w[None, :] + ln_b[None, :]
    else:
        x_hat = (x - mean[:, None]) * rstd[:, None] * ln_w[None, :]
    return x_hat

@triton.jit
def _esm_fused_exact_kernel(X, W12I, W3T, LNW, LNB, Out, M, eps, BM: tl.constexpr, BH: tl.constexpr, C_: tl.constexpr, H: tl.constexpr, NSTAGE: tl.constexpr, RESIDUAL: tl.constexpr, EPI: tl.constexpr, INTERLEAVED: tl.constexpr):
    BK: tl.constexpr = 64
    pid = tl.program_id(0)
    offs_m = pid.to(tl.int64) * BM + tl.arange(0, BM)
    mrow = offs_m < M
    x0 = _ld_chunk(X, offs_m, mrow, 0, C_, BK)
    x1 = _ld_chunk(X, offs_m, mrow, 64, C_, BK)
    x2 = _ld_chunk(X, offs_m, mrow, 128, C_, BK)
    x3 = _ld_chunk(X, offs_m, mrow, 192, C_, BK)
    (mean, rstd) = _stock_stats(x0, x1, x2, x3, eps, 0)
    xh0 = _xhat_chunk(X, LNW, LNB, mean, rstd, offs_m, M, C_, 1, 0, BK, True)
    xh1 = _xhat_chunk(X, LNW, LNB, mean, rstd, offs_m, M, C_, 1, 64, BK, True)
    xh2 = _xhat_chunk(X, LNW, LNB, mean, rstd, offs_m, M, C_, 1, 128, BK, True)
    xh3 = _xhat_chunk(X, LNW, LNB, mean, rstd, offs_m, M, C_, 1, 192, BK, True)
    offs_k = tl.arange(0, BK)
    offs_c = tl.arange(0, C_)
    offs_h = tl.arange(0, BH)
    acc = tl.zeros((BM, C_), dtype=tl.float32)
    if INTERLEAVED:
        offs_2h = tl.arange(0, 2 * BH)
        for j in tl.range(0, H // BH, num_stages=NSTAGE):
            col = 2 * (j * BH) + offs_2h
            w0 = tl.load(W12I + (offs_k[:, None] + 0) * (2 * H) + col[None, :])
            w1 = tl.load(W12I + (offs_k[:, None] + 64) * (2 * H) + col[None, :])
            w2 = tl.load(W12I + (offs_k[:, None] + 128) * (2 * H) + col[None, :])
            w3 = tl.load(W12I + (offs_k[:, None] + 192) * (2 * H) + col[None, :])
            ab = tl.zeros((BM, 2 * BH), dtype=tl.float32)
            ab = tl.dot(xh0, w0, ab)
            ab = tl.dot(xh1, w1, ab)
            ab = tl.dot(xh2, w2, ab)
            ab = tl.dot(xh3, w3, ab)
            (a_acc, b_acc) = tl.split(tl.reshape(ab, [BM, BH, 2]))
            sig = tl.sigmoid(a_acc)
            silu_a = a_acc * sig
            swiglu = silu_a * b_acc
            h = swiglu.to(tl.bfloat16)
            rows_h = j * BH + offs_h
            w3t = tl.load(W3T + rows_h[:, None] * C_ + offs_c[None, :])
            acc = tl.dot(h, w3t, acc)
    else:
        for j in tl.range(0, H // BH, num_stages=NSTAGE):
            cola = j * BH + offs_h
            colb = H + j * BH + offs_h
            wa0 = tl.load(W12I + (offs_k[:, None] + 0) * (2 * H) + cola[None, :])
            wb0 = tl.load(W12I + (offs_k[:, None] + 0) * (2 * H) + colb[None, :])
            wa1 = tl.load(W12I + (offs_k[:, None] + 64) * (2 * H) + cola[None, :])
            wb1 = tl.load(W12I + (offs_k[:, None] + 64) * (2 * H) + colb[None, :])
            wa2 = tl.load(W12I + (offs_k[:, None] + 128) * (2 * H) + cola[None, :])
            wb2 = tl.load(W12I + (offs_k[:, None] + 128) * (2 * H) + colb[None, :])
            wa3 = tl.load(W12I + (offs_k[:, None] + 192) * (2 * H) + cola[None, :])
            wb3 = tl.load(W12I + (offs_k[:, None] + 192) * (2 * H) + colb[None, :])
            a_acc = tl.zeros((BM, BH), dtype=tl.float32)
            b_acc = tl.zeros((BM, BH), dtype=tl.float32)
            a_acc = tl.dot(xh0, wa0, a_acc)
            b_acc = tl.dot(xh0, wb0, b_acc)
            a_acc = tl.dot(xh1, wa1, a_acc)
            b_acc = tl.dot(xh1, wb1, b_acc)
            a_acc = tl.dot(xh2, wa2, a_acc)
            b_acc = tl.dot(xh2, wb2, b_acc)
            a_acc = tl.dot(xh3, wa3, a_acc)
            b_acc = tl.dot(xh3, wb3, b_acc)
            sig = tl.sigmoid(a_acc)
            silu_a = a_acc * sig
            swiglu = silu_a * b_acc
            h = swiglu.to(tl.bfloat16)
            rows_h = j * BH + offs_h
            w3t = tl.load(W3T + rows_h[:, None] * C_ + offs_c[None, :])
            acc = tl.dot(h, w3t, acc)
    optr = Out + offs_m[:, None] * C_ + offs_c[None, :]
    if RESIDUAL:
        xres = tl.load(X + offs_m[:, None] * C_ + offs_c[None, :], mask=mrow[:, None], other=0.0)
        if EPI == 0:
            y = acc.to(tl.bfloat16)
            o = xres + y
        else:
            o = (xres.to(tl.float32) + acc).to(tl.bfloat16)
        tl.store(optr, o, mask=mrow[:, None])
    else:
        tl.store(optr, acc.to(tl.bfloat16), mask=mrow[:, None])

def smem_optin(device=None):
    props = torch.cuda.get_device_properties(device)
    v = getattr(props, 'shared_memory_per_block_optin', None)
    if not v:
        v = 232448 if props.major == 9 else 166912 if (props.major, props.minor) == (8, 0) else 101376
    return int(v)

def select_cfg(device=None):
    props = torch.cuda.get_device_properties(device)
    smem = smem_optin(device)
    for (name, pred, cfg) in ROWS:
        if pred(props.major, smem):
            return (dict(cfg), name)
    raise RuntimeError('no launch row for cc %d.%d with %d B shared memory (rows: %s)' % (props.major, props.minor, smem, ', '.join((r[0] for r in ROWS))))

def pack_weights(W, interleaved=True):
    (wa, wb, wo) = (W.wa16, W.wb16, W.wo16)
    (H, C) = (int(wa.shape[0]), int(wa.shape[1]))
    if interleaved:
        w12i = torch.stack((wa.t(), wb.t()), dim=2).reshape(C, 2 * H).contiguous()
    else:
        w12i = torch.cat((wa.t(), wb.t()), dim=1).contiguous()
    return {'W12I': w12i, 'W3T': wo.t().contiguous(), 'ln_w16': W.ln_w.to(torch.bfloat16).contiguous(), 'ln_b16': W.ln_b.to(torch.bfloat16).contiguous(), 'H': H, 'C': C, 'eps': float(W.eps), 'interleaved': bool(interleaved)}

def admits_shape(c, hidden, bh=32):
    return int(c) == C_IN and int(hidden) > 0 and (int(hidden) % (2 * int(bh)) == 0)

def fused_transition(x2d, pack, residual=True, out=None, cfg=None, epi=None):
    if cfg is None:
        (cfg, _) = select_cfg(x2d.device)
    if epi is None:
        epi = cfg.get('EPI', 0)
    (M, C) = (int(x2d.shape[0]), int(x2d.shape[1]))
    H = pack['H']
    if C != C_IN or pack['C'] != C_IN or (not admits_shape(C, H, cfg['BH'])):
        raise RuntimeError("shape outside the kernel's envelope: c=%d hidden=%d (c must be 256, hidden a multiple of %d)" % (C, H, 2 * cfg['BH']))
    if x2d.dtype != torch.bfloat16 or not x2d.is_contiguous():
        raise RuntimeError('x must be bf16 and contiguous')
    if out is None:
        out = torch.empty_like(x2d)
    if M == 0:
        return out
    grid = (triton.cdiv(M, cfg['BM']),)
    _esm_fused_exact_kernel[grid](x2d, pack['W12I'], pack['W3T'], pack['ln_w16'], pack['ln_b16'], out, M, pack['eps'], BM=cfg['BM'], BH=cfg['BH'], C_=C_IN, H=H, NSTAGE=cfg['NSTAGE'], RESIDUAL=bool(residual), EPI=int(epi), INTERLEAVED=bool(pack['interleaved']), num_warps=cfg['num_warps'])
    return out
