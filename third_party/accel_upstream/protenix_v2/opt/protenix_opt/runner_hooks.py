from __future__ import annotations
import os
import sys
import logging
import re
ENV_GUARD = 'PTX_GUARD_LIFT'
TARGET = 'runner.inference'
FUNC = 'update_inference_configs'
GUARD_TOKENS = 2560
GUARD_MARK = '+guard-lifted'
_STATE = {'guard_lift': False, 'patched': False, 'guard_lifted_items': 0, 'sampler_fp32_items': 0, 'max_n_token': 0, 'finder': None, 'failures': [], 'handler': None, 'listeners': []}

def add_item_listener(fn) -> None:
    ls = _STATE.setdefault('listeners', [])
    if fn not in ls:
        ls.append(fn)

def guard_lift_from_env(environ=None) -> bool:
    v = (environ if environ is not None else os.environ).get(ENV_GUARD)
    if v in (None, '', '0'):
        return False
    if v != '1':
        raise ValueError(f'{ENV_GUARD}={v!r}: 1 (lift the stock n_token guard) or unset')
    return True

def _patch(module) -> None:
    orig = getattr(module, FUNC)
    if getattr(orig, '_ptx_runner_hooks', False):
        return

    def update_inference_configs(configs, n_token, _orig=orig):
        _STATE['max_n_token'] = max(_STATE['max_n_token'], int(n_token))
        for fn in list(_STATE.get('listeners') or ()):
            fn(int(n_token))
        lifted = _STATE['guard_lift'] and int(n_token) > GUARD_TOKENS and (getattr(configs, 'model_name', None) == 'protenix-v2')
        if lifted:
            name = configs.model_name
            configs.model_name = name + GUARD_MARK
            try:
                cfg = _orig(configs, n_token)
            finally:
                configs.model_name = name
            _STATE['guard_lifted_items'] += 1
            if not cfg.skip_amp.sample_diffusion:
                cfg.skip_amp.sample_diffusion = True
                _STATE['sampler_fp32_items'] += 1
        else:
            cfg = _orig(configs, n_token)
        return cfg
    update_inference_configs._ptx_runner_hooks = True
    update_inference_configs.__wrapped__ = orig
    setattr(module, FUNC, update_inference_configs)
    _STATE['patched'] = True

class _FailureHandler(logging.Handler):
    LINE = re.compile('\\[Rank \\d+\\]\\s+(?P<item>\\S+)\\s+failed:\\s*(?P<text>.*)', re.S)

    def emit(self, record):
        try:
            msg = record.getMessage()
        except Exception:
            return
        m = self.LINE.search(msg)
        if not m:
            return
        text = m.group('text').strip()
        cls = 'OOM' if re.search('out of memory|OutOfMemoryError|CUDA error: out of memory', text, re.I) else 'refused' if text.startswith('refused:') else 'other'
        _STATE['failures'].append({'item': m.group('item'), 'reason_class': cls, 'text': text[:400]})

def install_failure_record() -> None:
    log = logging.getLogger(TARGET)
    have = [h for h in log.handlers if isinstance(h, _FailureHandler)]
    if have:
        _STATE['handler'] = have[0]
        return
    _STATE['handler'] = _FailureHandler(level=logging.ERROR)
    log.addHandler(_STATE['handler'])

def failures() -> list:
    return list(_STATE['failures'])

class PostImportFinder:

    def __init__(self, target: str=TARGET, on_import=None):
        self.target = target
        self.on_import = on_import if on_import is not None else _patch

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.target:
            return None
        spec = None
        for finder in sys.meta_path:
            if finder is self:
                continue
            try:
                spec = finder.find_spec(fullname, path, target)
            except Exception:
                spec = None
            if spec is not None:
                break
        if spec is None or spec.loader is None:
            return None
        orig = spec.loader.exec_module
        me = self

        def exec_module(module, _orig=orig):
            _orig(module)
            try:
                me.on_import(module)
            finally:
                try:
                    sys.meta_path.remove(me)
                except ValueError:
                    pass
        spec.loader.exec_module = exec_module
        return spec
_PostImportFinder = PostImportFinder

def install(guard_lift: bool=False) -> list:
    _STATE['guard_lift'] = _STATE['guard_lift'] or guard_lift
    mod = sys.modules.get(TARGET)
    if mod is not None:
        _patch(mod)
        how = 'patched'
    else:
        if _STATE['finder'] is None:
            _STATE['finder'] = _PostImportFinder()
            sys.meta_path.insert(0, _STATE['finder'])
        how = 'armed'
    return [f'GUARD_LIFT:1({how})'] if guard_lift else []

def state() -> dict:
    return {'guard_lift': _STATE['guard_lift'], 'patched': _STATE['patched'], 'guard_lifted_items': _STATE['guard_lifted_items'], 'sampler_fp32_items': _STATE['sampler_fp32_items'], 'max_n_token': _STATE['max_n_token'], 'failures': failures()}
