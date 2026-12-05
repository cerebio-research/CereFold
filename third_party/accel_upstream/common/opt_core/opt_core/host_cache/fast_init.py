from __future__ import annotations
import contextlib
from typing import Iterable, Iterator, Optional, Sequence
DEFAULT_NAMES = ('trunc_normal_init_',)

class FastInitError(RuntimeError):
    pass

class Record:

    def __init__(self, names: Sequence[str]):
        self.names = tuple(names)
        self.sites = []
        self.calls = {n: 0 for n in self.names}
        self.restored = False
        self.checked = False
        self.missing_keys = []
        self.unexpected_keys = []

    @property
    def skipped(self) -> int:
        return sum(self.calls.values())

    def fields(self) -> dict:
        return {'fast_init': f"{('skipped' if self.checked else 'unchecked')}:{self.skipped}"}

    def as_dict(self) -> dict:
        return {'names': list(self.names), 'sites': list(self.sites), 'calls': dict(self.calls), 'skipped': self.skipped, 'restored': self.restored, 'checked': self.checked, 'missing_keys': list(self.missing_keys), 'n_unexpected_keys': len(self.unexpected_keys)}

def off_fields() -> dict:
    return {'fast_init': 'off'}

def _namespace_label(ns) -> str:
    return getattr(ns, '__name__', None) or type(ns).__name__

@contextlib.contextmanager
def suppressed(*modules, names: Iterable[str]=DEFAULT_NAMES, record: Optional[Record]=None) -> Iterator[Record]:
    names = tuple(names)
    if not names:
        raise ValueError('fast_init.suppressed: no initialiser names given')
    rec = record if record is not None else Record(names)
    saved = []

    def make_noop(name):

        def _noop(*args, **kwargs):
            rec.calls[name] = rec.calls.get(name, 0) + 1
            return args[0] if args else None
        _noop.__name__ = name
        _noop.__qualname__ = f'fast_init_noop.{name}'
        _noop.fast_init_noop = True
        return _noop
    try:
        for ns in modules:
            if ns is None:
                continue
            for name in names:
                if hasattr(ns, name):
                    original = getattr(ns, name)
                    if getattr(original, 'fast_init_noop', False):
                        continue
                    saved.append((ns, name, original))
                    setattr(ns, name, make_noop(name))
                    rec.sites.append(f'{_namespace_label(ns)}.{name}')
        if not saved:
            raise FastInitError(f"fast_init.suppressed: none of {list(names)} found on the {len(modules)} namespace(s) given — the kit's site list is stale")
        yield rec
    finally:
        for (ns, name, original) in reversed(saved):
            setattr(ns, name, original)
        rec.restored = True

def check_loaded(result=None, *, record: Optional[Record]=None, missing_keys: Optional[Iterable[str]]=None, unexpected_keys: Optional[Iterable[str]]=None, allow_unexpected: bool=True, ignore_missing: Iterable[str]=()) -> Record:
    rec = record if record is not None else Record(DEFAULT_NAMES)
    if rec.checked:
        raise FastInitError('fast_init.check_loaded: record already checked')
    if missing_keys is None and (not hasattr(result, 'missing_keys')):
        raise FastInitError("fast_init.check_loaded: nothing to check — pass the load's result (an object with missing_keys) or missing_keys=[...]; an unchecked fast-init load is refused, not assumed complete")
    missing = list(missing_keys) if missing_keys is not None else list(getattr(result, 'missing_keys') or [])
    unexpected = list(unexpected_keys) if unexpected_keys is not None else list(getattr(result, 'unexpected_keys', []) or [])
    ignored = set(ignore_missing)
    missing = [k for k in missing if k not in ignored]
    (rec.missing_keys, rec.unexpected_keys, rec.checked) = (missing, unexpected, True)
    if missing:
        head = ', '.join(missing[:8]) + (f', … (+{len(missing) - 8})' if len(missing) > 8 else '')
        raise FastInitError(f'fast_init: checkpoint load left {len(missing)} parameter(s) unrestored while their initialisers were suppressed: {head}')
    if unexpected and (not allow_unexpected):
        raise FastInitError(f"fast_init: checkpoint carries {len(unexpected)} unexpected key(s): {', '.join(unexpected[:8])}")
    return rec
