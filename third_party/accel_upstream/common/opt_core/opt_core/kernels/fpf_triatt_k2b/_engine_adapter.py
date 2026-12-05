import sys
_P = sys.modules[__package__]

def _make(kernel):

    def fn(module, x, mask=None, chunk_size=None, triangle_attention='torch', inplace_safe=False):
        import protenix.model.triangular.layers as L
        STATS = _P.STATS
        MIN_TOKENS = _P.MIN_TOKENS
        STATS['calls'] += 1
        orig = L.cuequivariance_triangular_attn

        def attn(q, k, v, bias, mask_b, scale):
            if q.shape[-2] < MIN_TOKENS or q.shape[-1] not in (16, 32, 64, 128):
                STATS['stock_calls'] += 1
                return orig(q, k, v, bias, mask_b, scale)
            STATS['kernel_calls'] += 1
            if q.dim() == 5 and q.shape[0] > 1:
                import torch
                outs = [kernel(q[b:b + 1], k[b:b + 1], v[b:b + 1], bias[b:b + 1] if bias.shape[0] > 1 else bias, mask=None if mask_b is None else mask_b[b:b + 1] if mask_b.shape[0] > 1 else mask_b, scale=scale) for b in range(q.shape[0])]
                return torch.cat(outs, 0).unsqueeze(0)
            return kernel(q, k, v, bias, mask=mask_b, scale=scale)
        L.cuequivariance_triangular_attn = attn
        try:
            f = getattr(type(module).forward, '_fpf_orig', type(module).forward)
            return f(module, x, mask=mask, chunk_size=chunk_size, triangle_attention=triangle_attention, inplace_safe=inplace_safe)
        finally:
            L.cuequivariance_triangular_attn = orig
    return fn
fn = _make(_P.K2B.flash_triangle_attention)
fn_k2 = _make(_P.K2.flash_triangle_attention)
