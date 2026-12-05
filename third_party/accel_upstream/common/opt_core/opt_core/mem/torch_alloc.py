from __future__ import annotations
import os
import sys
from typing import Dict, Mapping, MutableMapping, Optional
from . import MemLeverRefused
__all__ = ['POLICIES', 'ENV', 'conf_for', 'env_row', 'parse_conf', 'format_conf', 'torch_state', 'allocator_settings', 'write_conf', 'export', 'effective', 'facts']
ENV = 'PYTORCH_CUDA_ALLOC_CONF'
POLICIES = ('expandable', 'capped')
GC_THRESHOLD_DEFAULT = 0.5
_EXPANDABLE = 'expandable_segments:True'

def conf_for(policy: str, gc_threshold: float=GC_THRESHOLD_DEFAULT) -> str:
    if policy == 'expandable':
        return _EXPANDABLE
    if policy == 'capped':
        g = float(gc_threshold)
        if not 0.0 < g < 1.0:
            raise ValueError(f'gc_threshold must be in (0, 1) (got {gc_threshold!r})')
        return f'{_EXPANDABLE},garbage_collection_threshold:{g:g}'
    raise MemLeverRefused('alloc', f"unknown allocator policy {policy!r} (known: {','.join(POLICIES)})")

def env_row(policy: Optional[str], gc_threshold: float=GC_THRESHOLD_DEFAULT) -> Dict[str, str]:
    if policy in (None, '', 'off'):
        return {}
    return {ENV: conf_for(policy, gc_threshold)}

def parse_conf(value: Optional[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in (value or '').split(','):
        item = item.strip()
        if not item:
            continue
        if ':' not in item:
            raise ValueError(f'{ENV} entry {item!r} is not key:value')
        (k, _, v) = item.partition(':')
        out[k.strip()] = v.strip()
    return out

def format_conf(conf: Mapping[str, str]) -> str:
    return ','.join((f'{k}:{v}' for (k, v) in conf.items()))

def torch_state() -> Dict[str, object]:
    t = sys.modules.get('torch')
    if t is None:
        return {'imported': False, 'version': None, 'cuda_initialized': None, 'runtime_api': None}
    cuda = getattr(t, 'cuda', None)
    try:
        initialised = bool(cuda.is_initialized()) if cuda is not None else None
    except Exception:
        initialised = None
    mem = getattr(cuda, 'memory', None)
    return {'imported': True, 'version': getattr(t, '__version__', None), 'cuda_initialized': initialised, 'runtime_api': bool(mem is not None and hasattr(mem, '_set_allocator_settings'))}

def _cuda_initialized() -> Optional[bool]:
    return torch_state()['cuda_initialized']

def allocator_settings() -> Optional[Dict[str, object]]:
    t = sys.modules.get('torch')
    if t is None or not t.cuda.is_available() or (not t.cuda.is_initialized()):
        return None
    snap = t.cuda.memory._snapshot()
    s = snap.get('allocator_settings') if isinstance(snap, Mapping) else None
    return dict(s) if isinstance(s, Mapping) else None

def write_conf(conf: str, environ: Optional[MutableMapping[str, str]]=None, *, via: str='env') -> None:
    if via not in ('env', 'runtime_api'):
        raise ValueError(f'write_conf via {via!r} is not env|runtime_api')
    if via == 'runtime_api':
        t = sys.modules.get('torch')
        if t is None or not torch_state()['runtime_api']:
            raise MemLeverRefused('alloc', 'runtime_api write needs torch imported with torch.cuda.memory._set_allocator_settings')
        t.cuda.memory._set_allocator_settings(conf)
    if environ is not None or via == 'env':
        env = os.environ if environ is None else environ
        env[ENV] = conf

def export(policy: str, environ: Optional[MutableMapping[str, str]]=None, *, lever: str='alloc', gc_threshold: float=GC_THRESHOLD_DEFAULT, graphs_on: bool=False, allow_with_graphs: bool=False, cuda_initialized: Optional[bool]=None) -> Dict[str, object]:
    conf = conf_for(policy, gc_threshold)
    env = os.environ if environ is None else environ
    if graphs_on and (not allow_with_graphs):
        raise MemLeverRefused(lever, f'{ENV}={conf} with CUDA-graph capture on: graph private pools are not returned by the allocator policy (declare allow_with_graphs where the mode table composes them on purpose)')
    have = env.get(ENV)
    if have not in (None, '') and have != conf:
        raise MemLeverRefused(lever, f'{ENV}={have!r} in the environment names another allocator configuration (expected {conf!r} or unset)')
    this_process = environ is None or environ is os.environ
    inited = cuda_initialized if cuda_initialized is not None else _cuda_initialized() if this_process else False
    if inited:
        raise MemLeverRefused(lever, f"{ENV}={conf}: torch's CUDA allocator is already initialised in this process (the setting is read at the first CUDA allocation) — export before any CUDA work")
    if have == conf:
        return {'alloc': policy, 'alloc_conf': conf, 'alloc_export': 'present'}
    write_conf(conf, env)
    return {'alloc': policy, 'alloc_conf': conf, 'alloc_export': 'exported'}

def effective() -> Dict[str, object]:
    torch = sys.modules.get('torch')
    if torch is None:
        return {'expandable': None, 'source': 'pending:torch-not-imported'}
    try:
        if not torch.cuda.is_available():
            return {'expandable': False, 'source': 'no-cuda'}
        if not torch.cuda.is_initialized():
            return {'expandable': None, 'source': 'pending:cuda-not-initialized'}
        settings = allocator_settings()
        if settings is None or 'expandable_segments' not in settings:
            return {'expandable': False, 'source': f"unreadable:no-allocator_settings:torch{getattr(torch, '__version__', '?')}"}
        return {'expandable': bool(settings.get('expandable_segments')) is True, 'source': 'snapshot'}
    except Exception as exc:
        return {'expandable': False, 'source': f"unreadable:{type(exc).__name__}:torch{getattr(torch, '__version__', '?')}"}

def facts(policy: Optional[str], environ: Optional[MutableMapping[str, str]]=None) -> Dict[str, object]:
    env = os.environ if environ is None else environ
    eff = effective()
    e = eff['expandable']
    return {'alloc': policy or None, 'alloc_conf': env.get(ENV) or None, 'alloc_effective': 'pending' if e is None else str(bool(e)).lower(), 'alloc_source': eff['source']}
