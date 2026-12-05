from contextvars import ContextVar
import os
import torch
_PWA = ContextVar('mol_msa_pair_weights', default=None)

def install_msa_cache(model, stats):
    from mol.model.modules.pairformer import MSAStack

    def bind(stack):
        pwa = stack.msa_pair_weighted_averaging
        (original_pwa, original_stack) = (pwa.forward, stack.inference_forward)

        def forward(m, z):
            context = _PWA.get()
            if context is None or context['module'] is not pwa or pwa.training or torch.is_grad_enabled():
                return original_pwa(m, z)
            m = pwa.layernorm_m(m)
            v = pwa.linear_no_bias_mv(m)
            v = v.reshape(*v.shape[:-1], pwa.n_heads, pwa.c)
            if context['weights'] is None:
                context['weights'] = pwa.softmax_w(pwa.linear_no_bias_z(pwa.layernorm_z(z)))
                stats['msa_pair_weights_builds'] += 1
            else:
                stats['msa_pair_weights_hits'] += 1
                if os.getenv('MOL_ACCEL_VERIFY') == '1':
                    reference = pwa.softmax_w(pwa.linear_no_bias_z(pwa.layernorm_z(z)))
                    if not torch.equal(reference, context['weights']):
                        raise RuntimeError('MSA pair weights changed between chunks')
                    stats['msa_pair_weights_verified'] += 1
            g = torch.sigmoid(pwa.linear_no_bias_mg(m))
            g = g.reshape(*g.shape[:-1], pwa.n_heads, pwa.c)
            wv = torch.einsum('...ijh,...mjhc->...mihc', context['weights'], v)
            return pwa.linear_no_bias_out((g * wv).reshape(*g.shape[:-2], pwa.n_heads * pwa.c))

        def inference(m, z, chunk_size=2048):
            if stack.training or torch.is_grad_enabled() or chunk_size is None or (m.shape[-3] <= chunk_size):
                return original_stack(m, z, chunk_size)
            context = {'module': pwa, 'weights': None}
            token = _PWA.set(context)
            try:
                return original_stack(m, z, chunk_size)
            finally:
                context.clear()
                _PWA.reset(token)
                stats['msa_pair_weights_released'] += 1
        (pwa.forward, stack.inference_forward) = (forward, inference)
    for module in model.modules():
        if isinstance(module, MSAStack):
            bind(module)
