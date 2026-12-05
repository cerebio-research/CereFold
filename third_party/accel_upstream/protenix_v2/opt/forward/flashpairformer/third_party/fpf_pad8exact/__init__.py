import torch
__version__ = '0.1.0'
PROVIDER = {'name': 'pad8exact', 'label': 'EXACT-candidate', 'kv_pad': 8, 'bias_pad_fill': -1000000000.0, 'wants_kv_len': True, 'zero_kv_pad': True}
STATS = {'calls': 0, 'padded_calls': 0, 'aligned_calls': 0, 'refused': 0}

class Refused(Exception):
    pass

def attn(q, k, v, bias, mask=None, scale=None, kv_len=None, q_len=None, **kw):
    import protenix.model.triangular.layers as TL
    STATS['calls'] += 1
    if mask is not None:
        STATS['refused'] += 1
        raise Refused('dense_mask')
    (q4, k4, v4) = (t[0] if t.dim() == 5 and t.shape[0] == 1 else t for t in (q, k, v))
    b4 = bias if bias.dim() == 4 else bias.unsqueeze(0)
    if kv_len is not None and int(kv_len) < k4.shape[-2]:
        STATS['padded_calls'] += 1
    else:
        STATS['aligned_calls'] += 1
    o = TL.cuequivariance_triangular_attn(q4, k4, v4, b4 if b4.dtype == torch.float32 else b4.float(), None, scale)
    return o[0] if isinstance(o, (tuple, list)) else o

def attn_unpadded_marker(*a, **k):
    raise Refused('marker')
attn_unpadded_marker._fpf_pad8_marker = True
