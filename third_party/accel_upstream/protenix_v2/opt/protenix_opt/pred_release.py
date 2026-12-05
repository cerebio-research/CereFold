from __future__ import annotations
import functools
(TARGET, CLASS, METHOD) = ('runner.inference', 'InferenceRunner', 'predict')
(TAG, MARK, ENV) = ('protenix-opt', 'PRED_RELEASE:', 'PTX_PRED_RELEASE')
_STATE = {'on': False, 'patch': None, 'last': None, 'last_name': None, 'released': [], 'error': None}

def from_env(environ=None) -> bool:
    import os
    v = (environ if environ is not None else os.environ).get(ENV, '0')
    if v not in ('', '0', '1'):
        raise ValueError(f'{ENV}={v!r} is not 0|1')
    return v == '1'

def _purge(obj, depth: int=0) -> int:
    import torch
    if depth > 8:
        return 0
    n = 0
    items = list(obj.items()) if isinstance(obj, dict) else list(enumerate(obj)) if isinstance(obj, list) else []
    for (k, v) in items:
        if torch.is_tensor(v):
            if v.is_cuda:
                try:
                    n += v.untyped_storage().nbytes()
                except Exception:
                    pass
                obj[k] = None
        elif isinstance(v, (dict, list)):
            n += _purge(v, depth + 1)
    return n

def _item_name(data) -> str:
    try:
        return str(data.get('sample_name', '?')) if isinstance(data, dict) else '?'
    except Exception:
        return '?'

def make_wrapper(orig):

    @functools.wraps(orig)
    def predict(self, data, *a, **k):
        import torch
        (last, name) = (_STATE['last'], _STATE['last_name'])
        _STATE['last'] = None
        if last is not None:
            nbytes = _purge(last)
            del last
            alloc = 0.0
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                alloc = torch.cuda.memory_allocated() / 2 ** 30
            _STATE['released'].append((name, nbytes))
            print(f'[protenix-opt] PRED-RELEASE item={name} released_gib={nbytes / 2 ** 30:.2f} allocated_gib={alloc:.2f}', flush=True)
        out = orig(self, data, *a, **k)
        _STATE['last'] = out
        _STATE['last_name'] = _item_name(data)
        return out
    predict._pred_release = True
    return predict

def install() -> str:
    from opt_core.autoload import patch_attr_at_import
    _STATE['on'] = True
    _STATE['patch'] = patch_attr_at_import(TARGET, f'{CLASS}.{METHOD}', make_wrapper, tag=TAG, name='pred_release')
    return f"{MARK}{('patched' if _STATE['patch'].state == 'installed' else 'armed')}"

def state() -> dict:
    p = _STATE['patch']
    rel = _STATE['released']
    return {'on': _STATE['on'], 'patch': p.state if p is not None else None, 'items_released': len(rel), 'released_gib': round(sum((b for (_, b) in rel)) / 2 ** 30, 3), 'error': _STATE['error']}

def evidence() -> list:
    st = state()
    return [('patch', st['patch']), ('items_released', st['items_released']), ('released_gib', st['released_gib'])]
