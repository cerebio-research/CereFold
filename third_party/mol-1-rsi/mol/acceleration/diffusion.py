from contextvars import ContextVar
import os
import torch
REQUEST = ContextVar('mol_diffusion_acceleration_request', default=None)

def tensor_version(value):
    try:
        return value._version
    except RuntimeError:
        return None

class RequestCache:

    def __init__(self, stats, verify=False):
        (self.stats, self.verify) = (stats, verify)
        self.values = {}
        self.graphs = {}

    def cached(self, name, x, producer):
        key = (name, tuple(x.shape), x.dtype, x.device, torch.is_autocast_enabled('cuda'), torch.get_autocast_dtype('cuda'))
        if key not in self.values:
            value = producer()
            self.values[key] = (value, tensor_version(value))
            self.stats['hoist_records'] += 1
            return value
        (value, version) = self.values[key]
        if version is not None and tensor_version(value) != version:
            raise RuntimeError(f'Cached diffusion tensor was modified: {name}')
        if self.verify:
            reference = producer()
            if not torch.equal(reference, value):
                raise RuntimeError(f'Diffusion cache mismatch: {name}')
            self.stats['hoist_verified'] += 1
        self.stats['hoist_hits'] += 1
        return value

    def clear(self):
        self.graphs.clear()
        self.values.clear()

def memo(name, x, producer):
    request = REQUEST.get()
    if request is None or torch.is_grad_enabled():
        return producer()
    return request.cached(name, x, producer)

def _memo_module(module, name):
    original = module.forward

    def forward(x):
        return memo(name, x, lambda : original(x))
    module.forward = forward

def install_diffusion_cache(model, stats):
    dm = model.diffusion_module
    original_biases = dm.prepare_projected_pair_biases

    def prepare_biases(*args, **kwargs):
        result = original_biases(*args, **kwargs)
        if result is None:
            return None
        from mol.model.modules.transformer import ProjectedPairBiases
        blocks = []
        for bias in result.blocks:
            if bias.stride(-2) % 8:
                shape = (*bias.shape[:-1], (bias.shape[-1] + 7) // 8 * 8)
                aligned = bias.new_empty(shape)[..., :bias.shape[-1]]
                aligned.copy_(bias)
                blocks.append(aligned)
                stats['pair_bias_aligned'] += 1
            else:
                blocks.append(bias)
        return ProjectedPairBiases(tuple(blocks))
    dm.prepare_projected_pair_biases = prepare_biases
    cond = dm.diffusion_conditioning
    enc = dm.atom_attention_encoder
    dec = dm.atom_attention_decoder
    for (prefix, module, names) in (('condition', cond, ('layernorm_s', 'linear_no_bias_s')), ('encoder', enc, ('layernorm_s', 'linear_no_bias_s', 'linear_no_bias_cl', 'linear_no_bias_cm', 'small_mlp'))):
        for name in names:
            _memo_module(getattr(module, name), prefix + '.' + name)
    for (prefix, atom) in (('encoder', enc), ('decoder', dec)):
        for (i, block) in enumerate(atom.atom_transformer.diffusion_transformer.blocks):
            (apb, ctb) = (block.attention_pair_bias, block.conditioned_transition_block)
            for name in ('layernorm_a', 'layernorm_kv'):
                ada = getattr(apb, name, None)
                if ada is not None:
                    for leaf in ('layernorm_s', 'linear_s', 'linear_nobias_s'):
                        _memo_module(getattr(ada, leaf), f'{prefix}.{i}.{name}.{leaf}')
            for leaf in ('layernorm_z', 'linear_nobias_z', 'linear_a_last'):
                _memo_module(getattr(apb, leaf), f'{prefix}.{i}.apb.{leaf}')
            for leaf in ('layernorm_s', 'linear_s', 'linear_nobias_s'):
                _memo_module(getattr(ctb.adaln, leaf), f'{prefix}.{i}.ctb.adaln.{leaf}')
            _memo_module(ctb.linear_s, f'{prefix}.{i}.ctb.linear_s')
    original_cond = cond.forward

    def conditioning(*args, **kwargs):
        if REQUEST.get() is not None and kwargs.get('pair_z') is not None:
            kwargs['inplace_safe'] = False
        return original_cond(*args, **kwargs)
    cond.forward = conditioning
    original_sample = model.sample_diffusion

    def sample(**kwargs):
        if model.training or torch.is_grad_enabled():
            raise RuntimeError('Static diffusion caching is inference-only')
        if REQUEST.get() is not None:
            raise RuntimeError('Nested diffusion requests are not supported')
        request = RequestCache(stats, verify=os.getenv('MOL_ACCEL_VERIFY') == '1')
        token = REQUEST.set(request)
        pair_z = kwargs.get('pair_z')
        version = tensor_version(pair_z) if pair_z is not None else None
        try:
            result = original_sample(**kwargs)
            if version is not None and tensor_version(pair_z) != version:
                raise RuntimeError('Diffusion mutated read-only pair conditioning')
            return result
        finally:
            request.clear()
            REQUEST.reset(token)
            stats['hoist_requests_released'] += 1
    model.sample_diffusion = sample
    import mol.model.modules.primitives as p
    if not getattr(p.rearrange_to_dense_trunk, '_mol_request_cache', False):
        original_rearrange = p.rearrange_to_dense_trunk

        def rearrange(q, k, v, n_queries, n_keys, attn_bias=None, inf=10000000000.0):
            request = REQUEST.get()
            if request is None or attn_bias is not None:
                return original_rearrange(q, k, v, n_queries, n_keys, attn_bias, inf)
            key = ('padding', tuple(q.shape), q.dtype, q.device, n_queries, n_keys, inf)
            if key not in request.values:
                result = original_rearrange(q, k, v, n_queries, n_keys, attn_bias, inf)
                request.values[key] = (result[3], result[4])
                request.stats['padding_builds'] += 1
                return result
            (bias, q_pad) = request.values[key]
            (qt, kv, info) = p.rearrange_qk_to_dense_trunk(q=q, k=[k, v], dim_q=-2, dim_k=[-2, -2], n_queries=n_queries, n_keys=n_keys, compute_mask=False)
            assert info['q_pad'] == q_pad
            request.stats['padding_hits'] += 1
            return (qt, kv[0], kv[1], bias, q_pad)
        rearrange._mol_request_cache = True
        p.rearrange_to_dense_trunk = rearrange
