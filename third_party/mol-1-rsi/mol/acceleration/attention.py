import math
import os
import torch

def install_attention(model, stats):
    from mol.model.modules.primitives import Attention
    from opt_core.kernels.apb.fpf_apb.apb_triton import apb_views
    from opt_core.kernels.apb.fpf_apb.atom_triton import atom_apb
    operand = os.getenv('MOL_ACCEL_APB_PRODUCT', 'tf32x3')
    if operand not in ('tf32x3', 'tf32rn', 'fp16'):
        raise ValueError('MOL_ACCEL_APB_PRODUCT must be tf32x3, tf32rn, or fp16')

    def bind(att):
        original = att.forward

        def forward(q_x, kv_x, attn_bias=None, trunked_attn_bias=None, n_queries=None, n_keys=None, inf=10000000000.0, inplace_safe=False, chunk_size=None):

            def fallback(reason):
                stats['apb_fallback:' + reason] += 1
                return original(q_x, kv_x, attn_bias=attn_bias, trunked_attn_bias=trunked_attn_bias, n_queries=n_queries, n_keys=n_keys, inf=inf, inplace_safe=inplace_safe, chunk_size=chunk_size)
            if att.training or torch.is_grad_enabled() or (not q_x.is_cuda) or (q_x.dtype != torch.float32) or (kv_x.dtype != torch.float32) or (torch.is_autocast_enabled('cuda') and torch.get_autocast_dtype('cuda') != torch.float32):
                return fallback('regime')
            local = bool(n_queries or n_keys)
            (h, d) = (att.num_heads, att.c_hidden)
            if q_x.shape != kv_x.shape or not att.use_efficient_implementation:
                return fallback('shape_or_backend')
            if local:
                if (h, d, n_queries, n_keys) != (4, 32, 32, 128) or trunked_attn_bias is None or attn_bias is not None:
                    return fallback('local_shape')
                bias = trunked_attn_bias
                while bias.ndim > 4 and bias.shape[0] == 1:
                    bias = bias[0]
                if bias.shape != (h, (q_x.shape[-2] + 31) // 32, 32, 128):
                    return fallback('local_bias')
            else:
                if (h, d) != (16, 48) or attn_bias is None or trunked_attn_bias is not None:
                    return fallback('global_shape')
                bias = attn_bias
                while bias.ndim > 3 and bias.shape[0] == 1:
                    bias = bias[0]
                if bias.shape != (h, q_x.shape[-2], q_x.shape[-2]):
                    return fallback('global_bias')
            n = q_x.shape[-2]
            (q, k, v) = [f(x).reshape(-1, n, h, d) for (f, x) in ((att.linear_q, q_x), (att.linear_k, kv_x), (att.linear_v, kv_x))]
            q = q / math.sqrt(d)
            bias = bias.float().contiguous()
            if local:
                out = atom_apb(q, k, v, bias, n_queries=32, n_keys=128, scale=1.0, opd=operand)
                stats['atom_attention_' + operand] += 1
            else:
                cfg = {'SG': 1, 'BIAS_TMA': False}
                if os.getenv('MOL_ACCEL_APB_TILES', '0') == '1':
                    cfg.update(BLOCK_M=32, BLOCK_N=64, num_warps=4, num_stages=2)
                    stats['dit_a100_tile32x64'] += 1
                out = apb_views(q, k, v, bias, scale=1.0, opd=operand, cfg=cfg)
                stats['dit_attention_' + operand] += 1
            return att._wrap_up(out.reshape(*q_x.shape[:-2], n, h, d), q_x)
        att.forward = forward
    for module in model.diffusion_module.modules():
        if isinstance(module, Attention):
            bind(module)
