from __future__ import annotations
import contextlib
import inspect
import threading
from typing import Any, Callable, Optional
from .. import MemLeverRefused
from ..patchset import PatchSet
from . import LEVER, _lazy
from . import shard as _shard
__all__ = ['PatchSet', 'wrap_method', 'rebind', 'stock_body', 'body_frame', 'running_init', 'in_region', 'region_depth', 'region', 'jit_apply']
_LOCAL = threading.local()

def region_depth() -> int:
    return int(getattr(_LOCAL, 'depth', 0))

def in_region() -> bool:
    return region_depth() > 0

def _internal_state_cm(rng: Any, lever: str):
    hk = _lazy.haiku(lever)
    try:
        from haiku._src import stateful
    except Exception as e:
        raise MemLeverRefused(lever, f'haiku._src.stateful unavailable ({e!r})') from None
    if not hasattr(stateful, 'temporary_internal_state') or not hasattr(stateful, 'InternalState'):
        raise MemLeverRefused(lever, 'haiku._src.stateful lacks temporary_internal_state/InternalState (certified on dm-haiku 0.0.16)')
    state = stateful.InternalState(params=None, state=None, rng=rng)
    params = inspect.signature(stateful.temporary_internal_state).parameters
    if 'share_python_state' in params:
        return stateful.temporary_internal_state(state, share_python_state=True)
    return stateful.temporary_internal_state(state)

def running_init(lever: str=LEVER) -> bool:
    hk = _lazy.haiku(lever)
    fn = getattr(hk, 'running_init', None)
    if fn is None:
        raise MemLeverRefused(lever, 'haiku.running_init is absent (certified on dm-haiku 0.0.16)')
    return bool(fn())

@contextlib.contextmanager
def body_frame(rng: Any=None, lever: str=LEVER):
    cm = None if running_init(lever) else _internal_state_cm(rng, lever)
    _LOCAL.depth = region_depth() + 1
    try:
        if cm is None:
            yield
        else:
            with cm:
                yield
    finally:
        _LOCAL.depth = region_depth() - 1

def wrap_method(cls: Any, name: str, fn: Callable, lever: str=LEVER) -> Callable:
    _lazy.haiku(lever)
    try:
        from haiku._src import module as hk_module
    except Exception as e:
        raise MemLeverRefused(lever, f'haiku._src.module unavailable ({e!r})') from None
    wm = getattr(hk_module, 'wrap_method', None)
    if wm is None:
        raise MemLeverRefused(lever, 'haiku._src.module.wrap_method is absent (certified on dm-haiku 0.0.16)')
    params = list(inspect.signature(wm).parameters)
    if 'cls_resolver' in params or len(params) >= 3:
        return wm(name, fn, lambda : cls)
    return wm(name, fn)

def stock_body(cls: Any, name: str='__call__') -> Callable:
    f = getattr(cls, name)
    return getattr(f, '__wrapped__', f)

def rebind(patches: PatchSet, cls: Any, name: str, fn: Callable, lever: Optional[str]=None) -> Callable:
    orig = stock_body(cls, name)
    patches.replace(cls, name, wrap_method(cls, name, fn, lever or patches.lever))
    return orig

def region(fn: Callable, rmesh: Any, in_specs: Any, out_specs: Any, rng: Any=None, lever: str=LEVER) -> Callable:

    def body(*args, **kwargs):
        with body_frame(rng, lever):
            return fn(*args, **kwargs)
    return _shard.shard_map(body, rmesh, in_specs, out_specs)

def jit_apply(apply_fn: Callable, rmesh: Any, n_args: Optional[int]=None, **jit_kwargs) -> Callable:
    jax = _lazy.jax()
    rep = _shard.named(rmesh, _shard.replicated_spec())
    ins = rep if n_args is None else tuple((rep for _ in range(int(n_args))))
    return jax.jit(apply_fn, in_shardings=ins, out_shardings=rep, **jit_kwargs)
