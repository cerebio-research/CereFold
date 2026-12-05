from __future__ import annotations
from typing import List, Optional, Tuple
from . import MemLeverRefused
__all__ = ['SCHEMES', 'SHARDING_NONE', 'MEMORY_MODE', 'REFUSE_MODE', 'REFUSE_VISIBLE', 'NGpuRefused', 'TP_LEVER', 'CERTIFIED_SM', 'TP_ARCH_NOTE', 'check_n_gpu', 'sharding_value', 'active_pairs', 'active_fields', 'refuse_unless_big', 'refuse_unless_visible', 'visible_refusal']
SCHEMES = ('rowpair', 'foldcp2d')
SHARDING_NONE = 'none'
MEMORY_MODE = 'big'
REFUSE_MODE = 'refused: n_gpu>1 requires --mode big (sharded reductions are not bitwise)'
REFUSE_VISIBLE = 'refused: n_gpu={P} visible={K}'
TP_LEVER = 'F7.tensor_parallel'
CERTIFIED_SM = ()
TP_ARCH_NOTE = "row-sharded pair stack: the framework's collectives + the engine's own statements; no arch-specific kernels, no sm floor"

def _declare_arch() -> None:
    from .. import arch
    arch.declare(TP_LEVER, certified=CERTIFIED_SM, note=TP_ARCH_NOTE)
_declare_arch()

class NGpuRefused(MemLeverRefused):

    def __init__(self, reason: str, lever: str='n_gpu'):
        super().__init__(lever, reason)

def check_n_gpu(n_gpu) -> int:
    try:
        p = int(n_gpu)
    except (TypeError, ValueError):
        raise ValueError(f'n_gpu={n_gpu!r}: a positive integer is required') from None
    if p < 1 or (isinstance(n_gpu, float) and n_gpu != p):
        raise ValueError(f'n_gpu={n_gpu!r}: a positive integer is required')
    return p

def sharding_value(P, scheme: str='rowpair') -> str:
    if scheme not in SCHEMES:
        raise ValueError(f'sharding scheme {scheme!r} not in {SCHEMES}')
    return scheme if check_n_gpu(P) > 1 else SHARDING_NONE

def active_pairs(P, scheme: str='rowpair') -> List[Tuple[str, object]]:
    p = check_n_gpu(P)
    return [('n_gpu', p), ('sharding', sharding_value(p, scheme))]

def active_fields(P, scheme: str='rowpair') -> str:
    from ..report import kv
    return kv(*active_pairs(P, scheme))

def refuse_unless_big(n_gpu, mode: Optional[str]) -> int:
    p = check_n_gpu(n_gpu)
    if p > 1 and (mode or '').strip().lower() != MEMORY_MODE:
        raise NGpuRefused(REFUSE_MODE)
    return p

def visible_refusal(P: int, K: int) -> str:
    return REFUSE_VISIBLE.format(P=int(P), K=int(K))

def refuse_unless_visible(n_gpu, visible: int) -> int:
    p = check_n_gpu(n_gpu)
    if p == 1:
        return p
    k = int(visible)
    if k < p:
        raise NGpuRefused(visible_refusal(p, k))
    return p
