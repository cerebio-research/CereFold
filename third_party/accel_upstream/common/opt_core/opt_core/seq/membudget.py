from __future__ import annotations
import sys
from collections import OrderedDict
from typing import Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple
from ..mem import Ledger
__all__ = ['ShapeTable', 'LinearNeed', 'Decision', 'DeviceBudget', 'ReasonCounter', 'free_device_bytes', 'CudaUnavailable', 'GIB', 'line_fields']
GIB = float(1 << 30)

class CudaUnavailable(RuntimeError):
    pass

class ShapeTable(object):

    def __init__(self, certified: Mapping[str, Iterable[Sequence[int]]]):
        self.certified = OrderedDict(((str(c), {tuple((int(x) for x in s)) for s in shapes}) for (c, shapes) in certified.items()))

    @classmethod
    def compose(cls, base: Mapping[str, Iterable[Sequence[int]]], added: Mapping[str, Iterable[Sequence[int]]]) -> 'ShapeTable':
        keys = list(base) + [k for k in added if k not in base]
        return cls(OrderedDict(((k, set(map(tuple, base.get(k, ()))) | set(map(tuple, added.get(k, ())))) for k in keys)))

    def device_class(self, device_name: Optional[str]) -> Optional[str]:
        name = device_name or ''
        hits = [(len(c), -i, c) for (i, c) in enumerate(self.certified) if c in name]
        return max(hits)[2] if hits else None

    def admit(self, shape: Sequence[int], device_name: Optional[str], blockers: Optional[Sequence[Tuple[str, object, str]]]=None) -> Tuple[str, Optional[str]]:
        for (tag, value, detail) in blockers or ():
            if value is not None:
                return ('stock', f'{tag}|{detail}')
        cls_ = self.device_class(device_name)
        if cls_ is None:
            return ('stock', f'device_class|{device_name!r} has no certified shapes')
        shp = tuple((int(x) for x in shape))
        if shp not in self.certified[cls_]:
            return ('stock', f'shape|{_fmt_shape(shp)} not certified on {cls_} (certified: {sorted(self.certified[cls_])})')
        return ('kit', None)

    def line(self, device_name: Optional[str]) -> str:
        cls_ = self.device_class(device_name)
        if cls_ is None:
            return f'shapes=none ({device_name!r} not in {sorted(self.certified)})'
        return f'shapes={cls_}:' + ';'.join((_fmt_shape(s) for s in sorted(self.certified[cls_])))

def _fmt_shape(shape: Sequence[int]) -> str:
    if len(shape) == 2:
        return f'(B={shape[0]}, L={shape[1]})'
    return '(' + ', '.join((str(x) for x in shape)) + ')'

class LinearNeed(object):

    def __init__(self, base_B: int, base_L: int, store_bytes: int, stock_peak_delta_bytes: int=0):
        (self.B0, self.L0) = (int(base_B), int(base_L))
        (self.store_bytes, self.stock_peak_delta_bytes) = (int(store_bytes), int(stock_peak_delta_bytes))

    def at(self, B: int, L: int) -> Tuple[int, int, str]:
        need = int(self.store_bytes * (float(L) / self.L0)) if self.L0 else int(self.store_bytes)
        stock = int(self.stock_peak_delta_bytes * (float(B) * L) / max(self.B0 * self.L0, 1))
        basis = f"the resident stores at L={self.L0} ({round(self.store_bytes / GIB, 2)} GiB) scaled by L/{self.L0}; the stock's peak delta at (B={self.B0}, L={self.L0}) ({round(self.stock_peak_delta_bytes / GIB, 2)} GiB) scaled by B·L"
        return (need, stock, basis)

class Decision(NamedTuple):
    key: Tuple
    ok: bool
    need_gib: float
    stock_need_gib: float
    free_gib: float
    margin_gib: float
    reason: str
    need_bytes: int = 0
    stock_need_bytes: int = 0

def free_device_bytes(device=None) -> Tuple[int, int]:
    from .numerics import require_torch
    from ..mem.budget import device_free_bytes
    torch = require_torch()
    free = device_free_bytes(device)
    if free is None:
        raise CudaUnavailable('free_device_bytes needs a CUDA device (torch.cuda.is_available() is False)')
    (_free_raw, total) = torch.cuda.mem_get_info(device)
    return (int(free), int(total))

class DeviceBudget(object):

    def __init__(self, *, margin_bytes: int, reserve_frac: float, total_bytes: Optional[int]=None, tag: str='membudget'):
        (self.margin_bytes, self.reserve_frac, self.total_bytes, self.tag) = (int(margin_bytes), float(reserve_frac), total_bytes, tag)
        self.decided = {}
        self.decisions = []

    def margin(self, total: Optional[int]) -> int:
        return self.margin_bytes + int(self.reserve_frac * (total or self.total_bytes or 0))

    def fits(self, key, need_bytes: int, stock_need_bytes: int=0, free_bytes: Optional[int]=None, total_bytes: Optional[int]=None, basis: str='', note: str='') -> Decision:
        key = tuple(key) if isinstance(key, (tuple, list)) else (key,)
        prev = self.decided.get(key)
        if prev is not None:
            if (prev.need_bytes, prev.stock_need_bytes) == (int(need_bytes), int(stock_need_bytes)):
                return prev
            note = (note + ' ' if note else '') + f'(re-decided: need {round(prev.need_bytes / GIB, 2)}+{round(prev.stock_need_bytes / GIB, 2)} GiB -> {round(int(need_bytes) / GIB, 2)}+{round(int(stock_need_bytes) / GIB, 2)} GiB)'
        if free_bytes is None:
            (free_bytes, total) = free_device_bytes()
        else:
            total = total_bytes if total_bytes is not None else self.total_bytes
        m = self.margin(total)
        ok = int(free_bytes) >= int(need_bytes) + int(stock_need_bytes) + m
        verdict = 'budget ok' if ok else 'budget FAILS'
        reason = f"shape {_fmt_shape(key)}: {verdict}{(' ' + note if note else '')} (kit stores ≈ {round(need_bytes / GIB, 2)} GiB + the stock ≈ {round(stock_need_bytes / GIB, 2)} GiB + margin {round(m / GIB, 2)} {('≤' if ok else '>')} free {round(free_bytes / GIB, 2)} GiB{('; ' + basis if basis else '')}){('' if ok else ' → the stock path for this shape; counted')}"
        d = Decision(key, ok, round(need_bytes / GIB, 2), round(stock_need_bytes / GIB, 2), round(free_bytes / GIB, 2), round(m / GIB, 2), reason, int(need_bytes), int(stock_need_bytes))
        self.decided[key] = d
        self.decisions.append(d)
        return d

    def forget(self, key) -> None:
        key = tuple(key) if isinstance(key, (tuple, list)) else (key,)
        self.decided.pop(key, None)

    def lines(self) -> List[str]:
        return [d.reason for d in self.decisions]

class ReasonCounter(object):

    def __init__(self, tag: str, verb: str='STOCK PATH', stream=None, ledger: Optional[Ledger]=None, prefix: str='routed_'):
        (self.tag, self.verb, self.stream, self.prefix) = (tag, verb, stream, prefix)
        self.ledger = ledger if ledger is not None else Ledger()
        self.announced = set()

    def record(self, reason: str) -> int:
        key = reason.split('|', 1)[0]
        n = self.ledger.count(self.prefix + key, 1)
        if key not in self.announced:
            self.announced.add(key)
            print(f'[{self.tag}] {self.verb} {reason}; counted', file=self.stream or sys.stderr, flush=True)
        return n

    @property
    def counts(self) -> Dict[str, int]:
        return {k[len(self.prefix):]: int(v) for (k, v) in self.ledger.facts().items() if k.startswith(self.prefix)}

    def line(self) -> str:
        c = self.counts
        if not c:
            return 'routed=none'
        return 'routed=' + ','.join((f'{k}:{v}' for (k, v) in sorted(c.items())))

def line_fields(table: Optional[ShapeTable]=None, device_name: Optional[str]=None, budget: Optional[DeviceBudget]=None, counter: Optional[ReasonCounter]=None) -> Dict[str, str]:
    out = {}
    if table is not None:
        out['shapes'] = table.line(device_name).split('=', 1)[1]
    if budget is not None:
        out['membudget'] = budget.decisions[-1].reason if budget.decisions else 'none decided'
    if counter is not None:
        out['routed'] = counter.line().split('=', 1)[1]
    return out
