from __future__ import annotations
import importlib.util
import sys
from typing import Callable, Dict, List, Optional
FLAG = '--upstream-fix'
NOT_APPLIED = 'UPSTREAM-FIX NOT APPLIED'
APPLIED_LINE = 'UPSTREAM-FIX {id} applied file={file} targets={targets}'
__all__ = ['FLAG', 'NOT_APPLIED', 'APPLIED_LINE', 'UnknownUpstreamFix', 'UpstreamFixRefused', 'Registry', 'parse', 'load_by_path', 'loaded', 'applied_line', 'ids_of']

class UnknownUpstreamFix(ValueError):
    pass

class UpstreamFixRefused(ValueError):
    pass

def parse(value: Optional[str]) -> List[str]:
    ids: List[str] = []
    for item in (value or '').split(','):
        item = item.strip()
        if item and item not in ids:
            ids.append(item)
    return ids

def applied_line(record: dict) -> str:
    return APPLIED_LINE.format(id=record['id'], file=record.get('file') or '-', targets=','.join(record.get('targets') or []) or '-')

def ids_of(records: Optional[List[dict]]) -> List[str]:
    return [r['id'] for r in records or []]

def load_by_path(module_name: str, path: str, fid: str):
    mod = sys.modules.get(module_name)
    if mod is not None:
        return mod
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load {path}')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    executed = False
    try:
        spec.loader.exec_module(mod)
        executed = True
    finally:
        if not executed:
            sys.modules.pop(module_name, None)
    if getattr(mod, 'ID', None) != fid or not callable(getattr(mod, 'apply', None)):
        sys.modules.pop(module_name, None)
        raise ImportError(f"{path}: an upstream issue file defines ID == {fid!r} (found {getattr(mod, 'ID', None)!r}) and apply()")
    return mod

def loaded(module_prefix: str) -> List[str]:
    return sorted((n[len(module_prefix) + 1:] for n in sys.modules if n.startswith(module_prefix + '.')))

class _Entry:
    __slots__ = ('fid', 'apply', 'summary', 'refuse', 'file', '_loader', '_extra')

    def __init__(self, fid, apply, summary, refuse, file, loader=None, extra=None):
        (self.fid, self.apply, self.summary, self.refuse, self.file, self._loader, self._extra) = (fid, apply, summary, refuse, file, loader, extra)

class Registry:

    def __init__(self, *, where: str=''):
        self.where = where
        self._entries: Dict[str, _Entry] = {}

    def register(self, fid: str, apply: Callable, *, summary: str='', refuse: Optional[Callable]=None, file: Optional[str]=None) -> None:
        if not fid or ',' in fid or fid != fid.strip():
            raise ValueError(f'an upstream fix ID is a non-empty token without commas or surrounding spaces (got {fid!r})')
        if fid in self._entries:
            raise ValueError(f'two upstream issue entries carry the ID {fid!r}')
        if not callable(apply):
            raise ValueError(f'upstream fix {fid!r}: apply is not callable')
        self._entries[fid] = _Entry(fid, apply, summary, refuse, file)

    def register_file(self, fid: str, path: str, *, module_name: str, file: Optional[str]=None, summary: str='', extra: Optional[Callable]=None) -> None:

        def loader(_name=module_name, _path=path, _fid=fid):
            return load_by_path(_name, _path, _fid)

        def apply(log=None, _loader=loader):
            return _loader().apply(log=log)

        def refuse(run, _loader=loader):
            check = getattr(_loader(), 'refuse', None)
            return check(dict(run)) if callable(check) else None
        self.register(fid, apply, summary=summary, refuse=refuse, file=file)
        (self._entries[fid]._loader, self._entries[fid]._extra) = (loader, extra)

    def ids(self) -> List[str]:
        return list(self._entries)

    def file_of(self, fid: str) -> Optional[str]:
        e = self._entries.get(fid)
        return e.file if e is not None else None

    def known(self) -> str:
        return ', '.join(sorted(self._entries)) or 'none'

    def resolve(self, ids: List[str], run: Optional[dict]=None) -> List[str]:
        ids = list(ids or [])
        if not ids:
            return []
        for fid in ids:
            if fid not in self._entries:
                raise UnknownUpstreamFix(f'unknown upstream fix {fid!r} ({FLAG}); known: {self.known()}{self.where}')
        if run is not None:
            for fid in ids:
                check = self._entries[fid].refuse
                words = check(dict(run)) if callable(check) else None
                if words:
                    raise UpstreamFixRefused(f'{FLAG} {fid} {words}')
        return ids

    def apply(self, ids: List[str], *, log: Callable[[str], None]) -> List[dict]:
        records: List[dict] = []
        for fid in self.resolve(ids):
            entry = self._entries[fid]
            rec = dict(entry.apply(log=log) or {})
            rec['id'] = fid
            if entry.file is not None:
                rec['file'] = entry.file
            if entry._extra is not None:
                rec.update(entry._extra(entry._loader()) or {})
            log(applied_line(rec))
            records.append(rec)
        return records
