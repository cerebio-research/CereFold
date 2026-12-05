import os
import torch
from .fp32 import mm, product

def _pack(module, parts, name):
    key = tuple(((id(p), p.data_ptr(), p._version, p.dtype, p.device) for p in parts))
    cache = getattr(module, '_mol_fp32_packs', {})
    if name not in cache or cache[name][0] != key:
        cache[name] = (key, torch.cat(parts, 0))
        module._mol_fp32_packs = cache
    return cache[name][1]

def install_trunk_fp32(model, stats):
    from mol.model.triangular.triangular import TriangleMultiplicativeUpdate, TriangleAttention
    from opt_core.kernels.apb.fpf_apb.apb_triton import apb_views
    from cuequivariance_ops_torch.fused_layer_norm_torch import layer_norm_transpose
    from cuequivariance_ops_torch.gated_gemm_torch import fused_sigmoid_gated_dual_gemm, fused_sigmoid_gated_dual_gemm_dual_x
    from cuequivariance_ops.triton.utils import Precision

    def eligible(module, z):
        return not module.training and (not torch.is_grad_enabled()) and z.is_cuda and (z.dtype == torch.float32) and (z.ndim == 3) and (z.shape[0] == z.shape[1]) and (z.shape[0] > 100) and (not torch.is_autocast_enabled('cuda') or torch.get_autocast_dtype('cuda') == torch.float32)

    def bind_mul(module):
        original = module.forward

        def forward(z, mask=None, inplace_safe=False, _add_with_inplace=False, _inplace_chunk_size=256, triangle_multiplicative='torch'):
            if not eligible(module, z) or module.c_z != module.c_hidden or triangle_multiplicative not in ('cuequivariance', 'flashpairformer'):
                stats['fp32_trimul_fallback'] += 1
                return original(z, mask, inplace_safe, _add_with_inplace, _inplace_chunk_size, triangle_multiplicative)
            pw = _pack(module, [module.linear_a_p.weight, module.linear_b_p.weight], 'projection')
            gw = _pack(module, [module.linear_a_g.weight, module.linear_b_g.weight], 'gate')
            x = layer_norm_transpose(z[None], module.layer_norm_in.weight, module.layer_norm_in.bias, eps=module.layer_norm_in.eps, layout='bijd->bijd')
            precision = (Precision.TF32x3 if product() == 'tf32x3' else Precision.TF32).value
            tuned = os.getenv('MOL_ACCEL_CUEQ_TILES', '0') == '1' and module.c_z in (320, 448)
            if tuned:
                from .gated import gated
                ab = gated(x, gw, pw, mask, transpose=True, precision=precision)
                stats['cueq_tuned_input'] += 1
            else:
                ab = fused_sigmoid_gated_dual_gemm(x, gw, pw, mask, transpose_out=True, precision=precision)
            (a, b) = ab.chunk(2, dim=0)
            (a, b) = (a.squeeze(1), b.squeeze(1))
            contraction = mm(a, b.transpose(-1, -2)) if module._outgoing else mm(a.transpose(-1, -2), b)
            norm = layer_norm_transpose(contraction[:, None], module.layer_norm_out.weight, module.layer_norm_out.bias, eps=module.layer_norm_out.eps, layout='dbij->bijd')
            if tuned:
                out = gated(x, module.linear_g.weight, module.linear_z.weight, other=norm, precision=precision).squeeze(0)
                stats['cueq_tuned_output'] += 1
            else:
                out = fused_sigmoid_gated_dual_gemm_dual_x(x, norm, module.linear_g.weight, module.linear_z.weight, precision=precision).squeeze(0)
            stats['fp32_trimul_' + product()] += 1
            if mask is None:
                stats['trimul_nomask'] += 1
            return out + z if inplace_safe and _add_with_inplace else out
        module.forward = forward

    def bind_att(module):
        original = module.forward

        def forward(x, mask=None, chunk_size=None, triangle_attention='torch', inplace_safe=False):
            if not eligible(module, x) or mask is not None or triangle_attention != 'cuequivariance':
                stats['fp32_triatt_fallback'] += 1
                return original(x, mask=mask, chunk_size=chunk_size, triangle_attention=triangle_attention, inplace_safe=inplace_safe)
            transposed = not module.starting
            if transposed:
                x = x.transpose(-2, -3)
            norm = module.layer_norm(x)
            bias = module.linear(norm).permute(2, 0, 1).contiguous()
            mha = module.mha
            weights = _pack(module, [mha.linear_q.weight, mha.linear_k.weight, mha.linear_v.weight, mha.linear_g.weight], 'qkvg')
            (n, c) = x.shape[-2:]
            (h, d) = (mha.no_heads, mha.c_hidden)
            out = torch.empty_like(x)
            rows = n if chunk_size is None else int(chunk_size)
            for i in range(0, n, rows):
                xx = norm[i:i + rows]
                (q, k, v, g) = mm(xx.reshape(-1, c), weights.t()).reshape(xx.shape[0], n, 4 * h * d).chunk(4, dim=-1)
                (q, k, v) = [t.reshape(xx.shape[0], n, h, d) for t in (q, k, v)]
                cfg = {'SG': 1, 'BIAS_TMA': False}
                if os.getenv('MOL_ACCEL_APB_TILES', '0') == '1' and d == 32:
                    cfg.update(BLOCK_M=128, BLOCK_N=32, num_warps=4, num_stages=2)
                    stats['triatt_a100_tile128x32'] += 1
                o = apb_views(q, k, v, bias, scale=d ** (-0.5), opd=os.getenv('MOL_ACCEL_TRIATT_PRODUCT', 'tf32x3'), cfg=cfg)
                o = o.reshape(xx.shape[0], n, h * d) * torch.sigmoid(g)
                out[i:i + rows] = mha.linear_o(o)
                stats['fp32_triatt_chunk_' + os.getenv('MOL_ACCEL_TRIATT_PRODUCT', 'tf32x3')] += 1
            stats['fp32_triatt_qkvg'] += 1
            stats['triatt_nomask'] += 1
            return out.transpose(-2, -3) if transposed else out
        module.forward = forward
    for module in model.modules():
        if isinstance(module, TriangleMultiplicativeUpdate):
            bind_mul(module)
        if isinstance(module, TriangleAttention):
            bind_att(module)
