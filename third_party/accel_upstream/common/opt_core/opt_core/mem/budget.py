from __future__ import annotations
from typing import Optional, Sequence
from . import MemLeverRefused
__all__ = ['nbytes', 'rows_within', 'device_free_bytes', 'budget_bytes']

def nbytes(shape: Sequence[int], itemsize: int) -> int:
    n = int(itemsize)
    for s in shape:
        n *= int(s)
    return n

def rows_within(budget_bytes: int, bytes_per_row: int, n: int, floor: int=1, multiple: int=1, lever: str='budget') -> int:
    (n, floor, multiple) = (int(n), max(1, int(floor)), max(1, int(multiple)))
    if n < 1:
        raise ValueError('rows_within: n must be >= 1')
    bpr = max(1, int(bytes_per_row))
    r = int(budget_bytes) // bpr
    if r >= n:
        return n
    r -= r % multiple
    if r < floor:
        raise MemLeverRefused(lever, f'budget {int(budget_bytes) / 2 ** 30:.2f} GiB fits {int(budget_bytes) // bpr} rows of {bpr / 2 ** 20:.1f} MiB; floor is {floor} (multiple {multiple})')
    return r

def _device_index(torch, device) -> int:
    if device is None:
        return int(torch.cuda.current_device())
    idx = getattr(torch.device(device) if isinstance(device, str) else device, 'index', device)
    return int(torch.cuda.current_device()) if idx is None else int(idx)

def device_free_bytes(device=None) -> Optional[int]:
    try:
        import torch
    except Exception:
        return None
    if not torch.cuda.is_available():
        return None
    from .. import arch
    free = arch.device_memory(_device_index(torch, device))['free_bytes']
    if free is None:
        return None
    return int(free) + int(torch.cuda.memory_reserved(device)) - int(torch.cuda.memory_allocated(device))

def budget_bytes(frac: float, reserve_bytes: int=0, device=None) -> Optional[int]:
    if not 0.0 < float(frac) <= 1.0:
        raise ValueError(f'budget frac must be in (0, 1] (got {frac!r})')
    free = device_free_bytes(device)
    if free is None:
        return None
    return max(0, int(free * float(frac)) - int(reserve_bytes))
