import importlib
import logging
import os
import sys
from collections import Counter
import torch
logger = logging.getLogger(__name__)
_REPORTED = set()

def _import_trimul():
    try:
        return importlib.import_module('opt_core.kernels.trimul')
    except ImportError:
        source_root = os.environ.get('OPT_CORE_DIR')
        if not source_root or not os.path.isdir(source_root):
            raise
        if source_root not in sys.path:
            sys.path.append(source_root)
        importlib.invalidate_caches()
        return importlib.import_module('opt_core.kernels.trimul')

def clear_flashpairformer_cache(model):
    for module in model.modules():
        module.__dict__.pop('_flashpairformer_cache', None)
        module.__dict__.pop('_flashpairformer_signature', None)

def flashpairformer_stats(model):
    counts = Counter()
    for module in model.modules():
        counts.update(getattr(module, '_flashpairformer_stats', {}))
    return dict(counts)

def _record(module, reason):
    counts = module.__dict__.setdefault('_flashpairformer_stats', Counter())
    counts[reason] += 1
    if reason not in _REPORTED:
        _REPORTED.add(reason)
        logger.info('FlashPairformer triangle multiplication: %s', reason)

def _weights(module):
    return {'ln_in_w': module.layer_norm_in.weight, 'ln_in_b': module.layer_norm_in.bias, 'w_ag': module.linear_a_g.weight, 'w_ap': module.linear_a_p.weight, 'w_bg': module.linear_b_g.weight, 'w_bp': module.linear_b_p.weight, 'ln_out_w': module.layer_norm_out.weight, 'ln_out_b': module.layer_norm_out.bias, 'w_o': module.linear_z.weight, 'w_og': module.linear_g.weight}

def _version(tensor):
    try:
        return tensor._version
    except RuntimeError:
        return None

def _weight_cache(module, weights, compute_dtype):
    signature = (compute_dtype, tuple(((name, id(t), t.data_ptr(), _version(t), tuple(t.shape), tuple(t.stride()), t.dtype, t.device) for (name, t) in weights.items())))
    if module.__dict__.get('_flashpairformer_signature') != signature:
        module._flashpairformer_cache = {}
        module._flashpairformer_signature = signature
    return module._flashpairformer_cache

def triangle_multiplication(module, z, mask=None, *, residual=False):
    if module.training or torch.is_grad_enabled():
        clear_flashpairformer_cache(module)
        _record(module, 'fallback:autograd_or_training')
        return None
    compute_dtype = torch.get_autocast_dtype('cuda') if z.is_cuda and torch.is_autocast_enabled('cuda') else module.linear_a_p.weight.dtype
    reason = None
    if not z.is_cuda:
        reason = 'cpu'
    elif compute_dtype != torch.bfloat16 or z.dtype not in (torch.bfloat16, torch.float32):
        reason = 'requires_bf16_compute'
    elif z.ndim != 3 or z.shape[-3] != z.shape[-2]:
        reason = 'requires_single_square_pair'
    elif module.c_z != module.c_hidden or module.c_z % 64:
        reason = 'unsupported_channels'
    elif mask is not None and (mask.shape != z.shape[:-1] or mask.device != z.device):
        reason = 'unsupported_mask_layout'
    if reason is not None:
        _record(module, 'fallback:' + reason)
        return None
    cueq = importlib.import_module('cuequivariance_ops_torch.triangle_multiplicative_update')
    threshold = max(100, getattr(cueq, 'CUEQ_TRIMUL_FALLBACK_THRESHOLD', 100))
    if z.shape[-2] <= threshold:
        _record(module, 'fallback:cueq_short_sequence')
        return None
    try:
        trimul = _import_trimul()
    except ImportError as exc:
        raise RuntimeError('triangle_multiplicative=flashpairformer requires Anthropic opt_core. Install the pinned dependency from requirements.txt, or point OPT_CORE_DIR at a source checkout of it; see docs/kernels.md.') from exc
    weights = _weights(module)
    cache = _weight_cache(module, weights, compute_dtype)
    word = getattr(module, '_mol_trimul_word', 'tmk3_exact')
    try:
        update = trimul.triangle_multiplication(z, mask, direction='outgoing' if module._outgoing else 'incoming', weights=weights, word=word, residual=residual, cache=cache, eps=module.layer_norm_in.eps)
    except trimul.Refusal as exc:
        _record(module, 'fallback:upstream_refusal:' + str(exc))
        return None
    _record(module, word + (':residual' if residual else ''))
    return update
