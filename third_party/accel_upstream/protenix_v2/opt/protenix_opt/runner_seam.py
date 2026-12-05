from __future__ import annotations
from typing import Any, Callable, Dict, List, Tuple
from . import _core
from .report import TAG
TARGET = 'runner.inference'
(CLASS, METHOD) = ('InferenceRunner', '__init__')
SITE = f'{CLASS}.{METHOD}'
_INSTALLERS: List[Tuple[str, Callable[[Any], None]]] = []
_STATE: Dict[str, Any] = {'patch': None, 'runners': 0, 'ran': []}

def add(name: str, installer: Callable[[Any], None]) -> None:
    for (i, (n, _)) in enumerate(_INSTALLERS):
        if n == name:
            _INSTALLERS[i] = (name, installer)
            return
    _INSTALLERS.append((name, installer))

def names() -> List[str]:
    return [n for (n, _) in _INSTALLERS]

def make_wrapper(orig):

    def __init__(self, *a, **kw):
        orig(self, *a, **kw)
        for (name, installer) in list(_INSTALLERS):
            installer(self)
            _STATE['ran'].append(name)
        _STATE['runners'] += 1
    return __init__

def arm():
    from opt_core.autoload import patch_attr_at_import
    _STATE['patch'] = patch_attr_at_import(TARGET, SITE, make_wrapper, tag=TAG, name='runner_seam')
    return _STATE['patch']

def patched() -> bool:
    p = _STATE['patch']
    return p is not None and getattr(p, 'state', None) == 'installed'

def state() -> dict:
    return {'patched': patched(), 'installers': names(), 'runners': int(_STATE['runners']), 'ran': list(_STATE['ran'])}
