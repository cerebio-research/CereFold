import math
import os
import torch
import torch.nn.functional as F

def install_trunk(model, stats):
    from mol.model.triangular.triangular import TriangleAttention, TriangleMultiplicativeUpdate
    from opt_core.kernels import triattn

    def bind_attention(attention):
        mha = attention.mha
        original = mha.forward

        def forward(q_x, kv_x, biases=None, triangle_attention='torch'):
            if mha.training or torch.is_grad_enabled() or (not q_x.is_cuda) or (not torch.is_autocast_enabled('cuda')) or (torch.get_autocast_dtype('cuda') != torch.bfloat16) or (q_x.ndim != 3) or (q_x.shape[-2] <= 16) or (biases is None) or (len(biases) != 2) or (q_x.data_ptr() != kv_x.data_ptr()) or (q_x.shape != kv_x.shape) or (q_x.stride() != kv_x.stride()) or (mha.linear_g is None):
                stats['triattn_fallback_call'] += 1
                return original(q_x, kv_x, biases, triangle_attention)
            weights = (mha.linear_q.weight, mha.linear_k.weight, mha.linear_v.weight, mha.linear_g.weight)
            signature = tuple(((w.data_ptr(), w._version, w.dtype, w.device) for w in weights))
            if getattr(mha, '_mol_qkvg_signature', None) != signature:
                mha._mol_qkvg_weight = torch.cat(weights, dim=0)
                mha._mol_qkvg_signature = signature
            (q, k, v, gate) = F.linear(q_x, mha._mol_qkvg_weight).chunk(4, dim=-1)
            head_shape = (*q.shape[:-1], mha.no_heads, mha.c_hidden)
            (q, k, v) = [t.reshape(head_shape).transpose(-2, -3).unsqueeze(0) for t in (q, k, v)]
            try:
                out = triattn.triangle_attention(q, k, v, biases[1].float().unsqueeze(0), (biases[0] == 0).unsqueeze(0), scale=1 / math.sqrt(mha.c_hidden), word='triattn_native')
            except triattn.Refusal as exc:
                stats['triattn_refused:' + exc.kind] += 1
                return original(q_x, kv_x, biases, triangle_attention)
            stats[f'triattn_native_h{mha.no_heads}'] += 1
            stats['qkvg_fused_projections'] += 1
            out = out.squeeze(0).transpose(-2, -3)
            out = (out * torch.sigmoid(gate).reshape(head_shape)).flatten(-2)
            return mha.linear_o(out)
        mha.forward = forward
    for module in model.modules():
        if isinstance(module, TriangleAttention):
            bind_attention(module)
        elif isinstance(module, TriangleMultiplicativeUpdate):
            module._mol_fused_residual = True
            if module.c_z == module.c_hidden and module.c_z in (64, 128, 256, 384):
                module._mol_trimul_word = 'native'
            else:
                stats[f'trimul_tmk3_width_{module.c_z}'] += 1
