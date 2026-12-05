from __future__ import annotations
from typing import Any, Dict, Tuple
from .. import MemLeverRefused
from . import LEVER, _lazy
from . import shard as _shard
SCHEDULES = ('gather', 'ring')
DEFAULT = 'ring'
EQUATIONS: Dict[str, Tuple[str, int, int]] = {'ikc,jkc->ijc': ('outgoing', 0, 1), 'kjc,kic->ijc': ('incoming', 0, 1), 'cik,cjk->cij': ('outgoing', 1, 2), 'ckj,cki->cij': ('incoming', 1, 2)}
NUMERICS_CLASS = 'complete_contraction'

def classify(equation: str, lever: str=LEVER) -> Tuple[str, int, int]:
    eq = str(equation).replace(' ', '')
    if eq not in EQUATIONS:
        raise MemLeverRefused(lever, f"refused: triangle-multiplication equation {equation!r} is not one of {','.join(EQUATIONS)}")
    return EQUATIONS[eq]

def contract(equation: str, a: Any, b: Any, axis: str, schedule: str=DEFAULT, precision: Any=None, lever: str=LEVER):
    (direction, row_dim, col_dim) = classify(equation, lever)
    eq = str(equation).replace(' ', '')
    if schedule not in SCHEDULES:
        raise MemLeverRefused(lever, f"refused: trimul schedule {schedule!r} is not one of {','.join(SCHEDULES)}")
    if a.ndim != 3 or b.ndim != 3 or a.shape != b.shape:
        raise MemLeverRefused(lever, f'refused: trimul operands must be two rank-3 blocks of one shape (got {tuple(a.shape)} and {tuple(b.shape)})')
    jnp = _lazy.jnp(lever)
    kw = {} if precision is None else {'precision': precision}
    if schedule == 'gather':
        if direction == 'outgoing':
            b_full = _shard.gather(b, axis, dim=row_dim)
            return jnp.einsum(eq, a, b_full, **kw)
        a_full = _shard.gather(a, axis, dim=row_dim)
        b_col = _shard.rows_to_cols(b, axis, row_dim, col_dim)
        return jnp.einsum(eq, a_full, b_col, **kw)
    return _ring(eq, direction, row_dim, col_dim, a, b, axis, kw, lever)

def _ring(eq: str, direction: str, row_dim: int, col_dim: int, a: Any, b: Any, axis: str, kw: dict, lever: str):
    jax = _lazy.jax(lever)
    jnp = _lazy.jnp(lever)
    p = _shard.axis_size(axis)
    me = jax.lax.axis_index(axis)
    n_loc = int(a.shape[row_dim])
    n_all = int(a.shape[col_dim])
    if n_loc * p != n_all:
        raise MemLeverRefused(lever, f'refused: ring trimul needs square blocks: rows {n_loc} x P {p} != cols {n_all}')
    if direction == 'outgoing':
        mover = b
        fixed = a

        def partial(mv):
            return jnp.einsum(eq, fixed, mv, **kw)
    else:
        mover = _shard.rows_to_cols(a, axis, row_dim, col_dim)
        fixed = _shard.rows_to_cols(b, axis, row_dim, col_dim)

        def partial(mv):
            return jnp.einsum(eq, mv, fixed, **kw)
    out = None
    for t in range(p):
        blk = partial(mover)
        src = (me - t) % p
        if out is None:
            shape = list(blk.shape)
            shape[col_dim] = n_all
            out = jnp.zeros(tuple(shape), blk.dtype)
        out = jax.lax.dynamic_update_slice_in_dim(out, blk, src * n_loc, axis=col_dim)
        if t + 1 < p:
            mover = _shard.ppermute_shift(mover, axis, shift=1)
    return out

def transient_bytes(n_rows: int, channels: int, itemsize: int, n_gpu: int, schedule: str=DEFAULT, direction: str='outgoing') -> Dict[str, int]:
    (n, c, b, p) = (int(n_rows), int(channels), int(itemsize), int(n_gpu))
    full = n * n * c * b
    block = full // max(p, 1)
    if direction not in ('outgoing', 'incoming'):
        raise ValueError(f'transient_bytes: direction {direction!r} is not outgoing|incoming')
    if schedule == 'gather':
        extra = block if direction == 'incoming' else 0
        return {'full_operand': full, 'column_block': extra, 'total': full + extra}
    if schedule == 'ring':
        k = 3 if direction == 'outgoing' else 4
        return {'blocks': k, 'block_bytes': block, 'total': k * block}
    raise ValueError(f"transient_bytes: schedule {schedule!r} is not one of {','.join(SCHEDULES)}")
