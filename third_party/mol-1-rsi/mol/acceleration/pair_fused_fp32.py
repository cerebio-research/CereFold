import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from .fp32 import product
from .trunk_fp32 import _pack

@triton.jit
def _dot(a, b, acc, PRODUCT: tl.constexpr):
    if PRODUCT == 'tf32rn':
        a = tl.inline_asm_elementwise('cvt.rna.tf32.f32 $0, $1;', '=r,r', [a], dtype=tl.float32, is_pure=True, pack=1)
        b = tl.inline_asm_elementwise('cvt.rna.tf32.f32 $0, $1;', '=r,r', [b], dtype=tl.float32, is_pure=True, pack=1)
        return tl.dot(a, b, acc, input_precision='tf32')
    return tl.dot(a, b, acc, input_precision='tf32x3')

@triton.jit
def _pro(Z, W, LW, LB, QG, BIAS, N: tl.constexpr, C: tl.constexpr, H: tl.constexpr, SI: tl.constexpr, SJ: tl.constexpr, EPS: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, PRODUCT: tl.constexpr):
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    c = tl.arange(0, K)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    x = tl.load(Z + (r // N)[:, None] * SI + (r % N)[:, None] * SJ + c[None, :], (r[:, None] < N * N) & (c[None, :] < C), 0)
    mean = tl.sum(x, 1) / C
    xc = tl.where(c[None, :] < C, x - mean[:, None], 0.0)
    var = tl.sum(xc * xc, 1) / C
    lw = tl.load(LW + c, c < C, 0)
    lb = tl.load(LB + c, c < C, 0)
    y = xc * tl.rsqrt(var[:, None] + EPS) * lw[None, :] + lb[None, :]
    out = tl.full((BM, BN), 0, tl.float32)
    for start in range(tl.cdiv(C, 32)):
        kk = start * 32 + tl.arange(0, 32)
        yy = tl.gather(y, tl.broadcast_to(kk[None, :], (BM, 32)), 1)
        w = tl.load(W + col[None, :] * C + kk[:, None], (col[None, :] < 4 * C + H) & (kk[:, None] < C), 0)
        out = _dot(yy, w, out, PRODUCT)
    tl.store(QG + r[:, None] * (4 * C) + col[None, :], out, (r[:, None] < N * N) & (col[None, :] < 4 * C))
    boff = (col[None, :] - 4 * C) * N * N + r[:, None]
    tl.store(BIAS + boff, out, (r[:, None] < N * N) & (col[None, :] >= 4 * C) & (col[None, :] < 4 * C + H))

@triton.jit
def _epi(O, G, W, Z, M: tl.constexpr, N: tl.constexpr, C: tl.constexpr, GS: tl.constexpr, SI: tl.constexpr, SJ: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PRODUCT: tl.constexpr):
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(tl.cdiv(C, BK)):
        k = start * BK + kk
        mask = (r[:, None] < M) & (k[None, :] < C)
        o = tl.load(O + r[:, None] * C + k[None, :], mask, 0)
        g = tl.load(G + r[:, None] * GS + k[None, :], mask, 0)
        gated = o * libdevice.div_rn(1.0, 1.0 + libdevice.exp(-g))
        w = tl.load(W + n[None, :] * C + k[:, None], (n[None, :] < C) & (k[:, None] < C), 0)
        acc = _dot(gated, w, acc, PRODUCT)
    ptr = Z + (r // N)[:, None] * SI + (r % N)[:, None] * SJ + n[None, :]
    mask = (r[:, None] < M) & (n[None, :] < C)
    residual = tl.load(ptr, mask, 0)
    tl.store(ptr, residual + acc, mask)

def attention_residual(module, z, stats, chunk_size=None):
    from opt_core.kernels.apb.fpf_apb.apb_triton import apb_views
    (n, _, c) = z.shape
    (h, d) = (module.mha.no_heads, module.mha.c_hidden)
    if not module.starting:
        z = z.transpose(-2, -3)
    att = module.mha
    w = _pack(module, [att.linear_q.weight, att.linear_k.weight, att.linear_v.weight, att.linear_g.weight, module.linear.weight], 'f1_qkvgb')
    qg = torch.empty((n, n, 4 * c), device=z.device, dtype=z.dtype)
    bias = torch.empty((h, n, n), device=z.device, dtype=torch.float32)
    _pro[triton.cdiv(n * n, 16), triton.cdiv(4 * c + h, 64)](z, w, module.layer_norm.weight, module.layer_norm.bias, qg, bias, n, c, h, z.stride(0), z.stride(1), module.layer_norm.eps, triton.next_power_of_2(c), 16, 64, product(), num_warps=4, num_stages=1, enable_fp_fusion=False)
    stats['mkpf_f1_fp32'] += 1
    (q, k, v, g) = qg.chunk(4, -1)
    rows = n if chunk_size is None else int(chunk_size)
    for i in range(0, n, rows):
        nr = min(rows, n - i)
        (qq, kk, vv) = [x[i:i + nr].reshape(nr, n, h, d) for x in (q, k, v)]
        out = apb_views(qq, kk, vv, bias, opd=product(), scale=d ** (-0.5), cfg={'SG': 1, 'BIAS_TMA': False})
        zz = z[i:i + nr]
        gg = g[i:i + nr]
        _epi[triton.cdiv(nr * n, 32), triton.cdiv(c, 64)](out, gg, att.linear_o.weight, zz, nr * n, n, c, 4 * c, zz.stride(0), zz.stride(1), 32, 64, 32, product(), num_warps=4, num_stages=3, enable_fp_fusion=False)
        stats['glue_epilogue_fp32'] += 1
    stats['block_triatt_nomask'] += 1
    return z.transpose(-2, -3) if not module.starting else z

def install_block_path(model, stats):
    from mol.model.modules.pairformer import PairformerBlock

    def bind(block):
        original = block.forward

        def forward(s, z, pair_mask, triangle_multiplicative='torch', triangle_attention='torch', inplace_safe=False, chunk_size=None, pair_transition_chunk_size=None):
            if block.training or torch.is_grad_enabled() or (not inplace_safe) or (pair_mask is not None) or (not z.is_cuda) or (z.dtype != torch.float32) or (z.ndim != 3) or (not 100 < z.shape[0] <= 1200) or (z.shape[-1] not in (320, 448)) or (triangle_attention != 'cuequivariance') or (torch.is_autocast_enabled('cuda') and torch.get_autocast_dtype('cuda') != torch.float32):
                stats['block_fp32_fallback'] += 1
                return original(s, z, pair_mask, triangle_multiplicative, triangle_attention, inplace_safe, chunk_size, pair_transition_chunk_size)
            for mul in (block.tri_mul_out, block.tri_mul_in):
                z = mul(z, mask=None, inplace_safe=True, _add_with_inplace=True, triangle_multiplicative=triangle_multiplicative)
            z = attention_residual(block.tri_att_start, z, stats, chunk_size)
            zt = z.transpose(-2, -3)
            zt = attention_residual(block.tri_att_end, zt, stats, chunk_size)
            z = zt.transpose(-2, -3)
            z += block.pair_transition(z, chunk_size=pair_transition_chunk_size)
            if block.c_s > 0:
                s = s + block.attention_pair_bias(a=s, s=None, z=z)
                s = s + block.single_transition(s)
            stats['block_fp32_calls'] += 1
            return (s, z)
        block.forward = forward
    for module in model.modules():
        if isinstance(module, PairformerBlock):
            bind(module)
