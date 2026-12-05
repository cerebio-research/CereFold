import torch
import torch.nn.functional as F

def install_diffusion_fusion(model, stats):
    import dit_fuse as kernels
    from mol.model.modules.primitives import AdaptiveLayerNorm, Attention, Transition
    from mol.model.modules.transformer import DiffusionTransformerBlock

    def supported(*tensors):
        return all((t.is_cuda and t.dtype == torch.float32 for t in tensors))

    def gate(gl, x, residual=None):
        if supported(gl, x) and (residual is None or supported(residual)):
            gl = gl.expand_as(x).contiguous()
            stats['fused_gate_residual'] += 1
            return kernels.res_gate(gl, x.contiguous(), None if residual is None else residual.contiguous())
        result = torch.sigmoid(gl) * x
        return result if residual is None else result + residual

    def bind_ada(ada):
        original = ada.forward

        def forward(a, s):
            if ada.training or torch.is_grad_enabled():
                return original(a, s)
            an = ada.layernorm_a(a)
            sn = ada.layernorm_s(s)
            (gl, bias) = (ada.linear_s(sn), ada.linear_nobias_s(sn))
            if supported(an, gl, bias) and an.shape == gl.shape == bias.shape:
                stats['fused_adaln'] += 1
                return kernels.ada_tail(an.contiguous(), gl.contiguous(), bias.contiguous())
            return torch.sigmoid(gl) * an + bias
        ada.forward = forward

    def bind_block(block):
        (apb, ctb) = (block.attention_pair_bias, block.conditioned_transition_block)
        original = block.forward

        def forward(a, s, z, n_queries=None, n_keys=None, inplace_safe=False, chunk_size=None, enable_efficient_fusion=False, pair_bias=None):
            if block.training or torch.is_grad_enabled() or (not a.is_cuda):
                return original(a, s, z, n_queries=n_queries, n_keys=n_keys, inplace_safe=inplace_safe, chunk_size=chunk_size, enable_efficient_fusion=enable_efficient_fusion, pair_bias=pair_bias)
            x = apb.layernorm_a(a=a, s=s)
            kv = apb.layernorm_kv(a=x, s=s) if apb.cross_attention_mode else x
            if n_queries and n_keys:
                x = apb.local_multihead_attention(x, kv, z, n_queries, n_keys, inplace_safe=inplace_safe, chunk_size=chunk_size)
            else:
                x = apb.standard_multihead_attention(x, kv, z, inplace_safe=inplace_safe, enable_efficient_fusion=enable_efficient_fusion, pair_bias=pair_bias)
            attn = gate(apb.linear_a_last(s), x, a)
            an = ctb.adaln(attn, s)
            (a1, a2) = (ctb.linear_nobias_a1(an), ctb.linear_nobias_a2(an))
            if supported(a1, a2):
                b = kernels.swiglu(a1.contiguous(), a2.contiguous())
                stats['fused_swiglu'] += 1
            else:
                b = F.silu(a1) * a2
            return (gate(ctb.linear_s(s), ctb.linear_nobias_b(b), attn), s, z)
        block.forward = forward

    def bind_attention(att):
        original = att._wrap_up

        def wrap(o, q_x):
            if att.training or torch.is_grad_enabled() or (not supported(o)) or (att.linear_g is None):
                return original(o, q_x)
            logits = att.linear_g(q_x)
            if not supported(logits):
                return original(o, q_x)
            gated = kernels.attn_gate(o.transpose(-2, -3), logits.contiguous())
            stats['fused_attention_gate'] += 1
            return att.linear_o(gated)
        att._wrap_up = wrap

    def bind_transition(module):
        original = module._eval_chunk

        def forward(x):
            if module.training or torch.is_grad_enabled() or (not supported(x)):
                return original(x)
            y = module.layernorm1(x)
            (a, b) = (module.linear_no_bias_a(y), module.linear_no_bias_b(y))
            del y
            if supported(a, b):
                ac = a.contiguous()
                bc = b.contiguous()
                del a, b
                y = kernels.swiglu(ac, bc, out=ac)
                del bc
                stats['fused_transition_swiglu'] += 1
            else:
                y = F.silu(a) * b
                del a, b
            return module.linear_no_bias(y)
        module._eval_chunk = forward
    for module in model.modules() if hasattr(model, 'modules') else model.diffusion_module.modules():
        if isinstance(module, Transition):
            bind_transition(module)
    for module in model.diffusion_module.modules():
        if isinstance(module, Attention):
            bind_attention(module)
        if isinstance(module, AdaptiveLayerNorm):
            bind_ada(module)
        if isinstance(module, DiffusionTransformerBlock):
            bind_block(module)
