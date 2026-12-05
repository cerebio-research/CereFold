from __future__ import annotations
import os
from typing import Callable, Optional, Sequence, Tuple
from . import RowpairRefused
from ._torch import torch
from .dist import Layout, require_sharded, transpose_shards, zadd, zblocks, zlen, env_flag as _env_flag
from .evidence import record_schedule
from .trimul import ContractStats, TriMulFns, trimul_update_
__all__ = ['PairBlockFns', 'bind', 'transition_update_', 'pair_block_', 'pair_stack_', 'mask_transposed', 'env_flag', 'transition_rows_word', 'ENV_TRANSITION_ROWS']

def env_flag(name: str, default: bool) -> bool:
    return _env_flag('ROWPAIR_' + name, default)

class PairBlockFns(object):

    def __init__(self, trimul_out: Callable, trimul_in: Callable, triatt_start: Callable, triatt_end: Callable, transition: Callable, apb: Optional[Callable]=None, single_transition: Optional[Callable]=None):
        (self.trimul_out, self.trimul_in, self.triatt_start, self.triatt_end, self.transition) = (trimul_out, trimul_in, triatt_start, triatt_end, transition)
        (self.apb, self.single_transition) = (apb, single_transition)

def transition_update_(fn: Callable[[object, object], object], z_shard, mask_shard, rows: int, *, add: bool=True, residual_in_fn: bool=False):
    R = zlen(z_shard)
    mask_u = (z_shard.new_ones((R, int(z_shard.shape[1]))) if mask_shard is None else mask_shard).unsqueeze(-1)
    if residual_in_fn:
        for (i0, i1) in zblocks(R, max(1, int(rows))):
            blk = z_shard[i0:i1]
            y = fn(blk, mask_u[i0:i1])
            if y is not blk and (getattr(y, 'data_ptr', None) is None or y.data_ptr() != blk.data_ptr() or tuple(y.shape) != tuple(blk.shape)):
                blk.copy_(y)
            del y, blk
        return z_shard
    for (i0, i1) in zblocks(R, max(1, int(rows))):
        delta = fn(z_shard[i0:i1], mask_u[i0:i1])
        if add:
            zadd(z_shard, i0, i1, delta)
        else:
            z_shard[i0:i1] = delta
        del delta
    return z_shard
ENV_TRANSITION_ROWS = 'ROWPAIR_TRANSITION_ROWS'

def transition_rows_word(rows=None) -> Optional[int]:
    if rows is not None:
        return max(1, int(rows))
    import os
    v = os.environ.get(ENV_TRANSITION_ROWS, '').strip().lower()
    if v in ('', '0', 'chunk', 'none', 'off'):
        return None
    try:
        n = int(v)
    except ValueError:
        raise RowpairRefused(f'{ENV_TRANSITION_ROWS}={v!r}: a positive row count (or unset / chunk) is required') from None
    if n < 1:
        raise RowpairRefused(f'{ENV_TRANSITION_ROWS}={v!r}: a positive row count (or unset / chunk) is required')
    return n

def bind(*, trimul_out: TriMulFns, trimul_in: TriMulFns, triatt_start: TriAttFns, triatt_end: TriAttFns, transition: Callable[[object, object], object], chunk: int, apb: Optional[Callable]=None, single_transition: Optional[Callable]=None, stream: bool=True, tb_rows: Optional[int]=None, trimul_kw: Optional[dict]=None, stats: Optional[dict]=None, triatt_bias: Optional[str]=None, transition_rows: Optional[int]=None) -> PairBlockFns:
    from .triatt import triatt_update_, triatt_update_jit_, triatt_bias_word, jit_fields_missing
    tkw = dict(trimul_kw or {})
    chunk = max(1, int(chunk))
    triatt_ = triatt_update_
    if triatt_bias_word(triatt_bias) == 'jit':
        missing = sorted(set(jit_fields_missing(triatt_start)) | set(jit_fields_missing(triatt_end)))
        if missing:
            record_schedule(triatt_bias='gather:fields_missing:' + '+'.join(missing))
        else:
            triatt_ = triatt_update_jit_

    def _st(key):
        if stats is None:
            return None
        return stats.setdefault(key, ContractStats())
    res_in_fn = bool(getattr(transition, 'residual_in_fn', False))
    if transition_rows is None:
        transition_rows = transition_rows_word()
    if transition_rows is None and (not res_in_fn):
        transition_bound = lambda z, m, lay: transition_update_(transition, z, m, chunk)
    else:
        trows = chunk if transition_rows is None else max(1, int(transition_rows))
        facts = {}
        if transition_rows is not None:
            facts['transition_rows'] = trows
        if res_in_fn:
            facts['transition_residual'] = 'fn'
        record_schedule(**facts)
        if res_in_fn:
            transition_bound = lambda z, m, lay: transition_update_(transition, z, m, trows, residual_in_fn=True)
        else:
            transition_bound = lambda z, m, lay: transition_update_(transition, z, m, trows)
    return PairBlockFns(trimul_out=lambda z, m, lay: trimul_update_(trimul_out, z, m, lay, outgoing=True, stats=_st('trimul_out'), **tkw), trimul_in=lambda z, m, lay: trimul_update_(trimul_in, z, m, lay, outgoing=False, stats=_st('trimul_in'), **tkw), triatt_start=lambda z, m, lay: triatt_(triatt_start, z, m, lay, rows=chunk, stream=stream, tb_rows=tb_rows), triatt_end=lambda zT, mT, lay: triatt_(triatt_end, zT, mT, lay, rows=chunk, stream=stream, tb_rows=tb_rows), transition=transition_bound, apb=apb, single_transition=single_transition)

def mask_transposed(mask_shard, layout: Layout):
    if mask_shard is None:
        return None
    return transpose_shards(mask_shard.unsqueeze(-1).contiguous(), layout)[..., 0].contiguous()

def _check(z_shard, mask_shard, layout: Layout, what: str) -> None:
    require_sharded(layout, what)
    if getattr(z_shard, 'dim', lambda : 3)() != 3 or zlen(z_shard) != layout.R or int(z_shard.shape[1]) != layout.N:
        raise RowpairRefused(f"{what}: z_shard {tuple(z_shard.shape)} vs layout R={layout.R} N={layout.N} ([R, N, C] expected; a kit's [1, R, N, C] shard passes z[0])")
    if mask_shard is not None and tuple(mask_shard.shape) != (layout.R, layout.N):
        raise RowpairRefused(f'{what}: mask_shard {tuple(mask_shard.shape)} vs (R, N)=({layout.R}, {layout.N})')

def pair_block_(fns: PairBlockFns, z_shard, mask_shard, layout: Layout, *, s=None, maskT_shard=None, transition_mask: bool=True, transpose_inplace: Optional[bool]=None, end_free: Optional[bool]=None, reuse_storage: bool=True, census: bool=True):
    _check(z_shard, mask_shard, layout, 'pair_block_')
    tin = env_flag('TRANSPOSE_INPLACE', False) if transpose_inplace is None else bool(transpose_inplace)
    efree = env_flag('TRIATT_END_FREE', True) if end_free is None else bool(end_free)
    if maskT_shard is None and mask_shard is not None:
        maskT_shard = mask_transposed(mask_shard, layout)
    z = fns.trimul_out(z_shard, mask_shard, layout)
    z = fns.trimul_in(z, mask_shard, layout)
    z = fns.triatt_start(z, mask_shard, layout)
    freed = 'off'
    if tin:
        from .ring import transpose_shard_inplace_
        zT = transpose_shard_inplace_(z, layout)
        form = 'inplace'
    else:
        from .ring import transpose_shard
        from .shard import owns_whole_storage, regrow_storage_, release_storage_, storage_resizable
        zT = transpose_shard(z, layout)
        form = 'p2p'
        if efree and reuse_storage:
            if not owns_whole_storage(z):
                freed = 'skipped:not-storage-owner'
            elif not storage_resizable(z):
                freed = 'skipped:storage_not_resizable'
            else:
                nbytes = release_storage_(z)
                freed = 'applied'
    zT = fns.triatt_end(zT, maskT_shard, layout)
    if tin:
        z = transpose_shard_inplace_(zT, layout)
    else:
        if freed == 'applied':
            regrow_storage_(z, nbytes)
        z = transpose_shard(zT, layout, out=z if reuse_storage else None)
        del zT
    if census:
        record_schedule(pairstack_transpose=form, pairstack_end_free=freed, pairstack_reuse_storage=bool(reuse_storage))
    z = fns.transition(z, mask_shard if transition_mask else None, layout)
    if fns.apb is not None:
        if s is None:
            raise RowpairRefused('pair_block_: fns.apb is set but s is None (Pairformer blocks carry the single representation)')
        s = fns.apb(s, z, layout)
        if fns.single_transition is not None:
            s = fns.single_transition(s)
    return (z, s)

def pair_stack_(blocks: Sequence[PairBlockFns], z_shard, mask_shard, layout: Layout, *, s=None, block_callback: Optional[Callable[[int, object, object], None]]=None, between_blocks: Optional[Callable[[int], None]]=None, **block_kw) -> Tuple[object, object]:
    _check(z_shard, mask_shard, layout, 'pair_stack_')
    maskT = mask_transposed(mask_shard, layout) if mask_shard is not None else None
    record_schedule(pairstack_blocks=len(blocks))
    times = _block_times_log(z_shard) if os.environ.get(ENV_PAIRSTACK_TIMES, '').strip() not in ('', '0') else None
    z = z_shard
    for (i, b) in enumerate(blocks):
        if between_blocks is not None:
            between_blocks(i)
        (z, s) = pair_block_(b, z, mask_shard, layout, s=s, maskT_shard=maskT, census=i == 0, **block_kw)
        if times is not None:
            times(i, len(blocks))
        if block_callback is not None:
            block_callback(i, s, z)
    return (z, s)
ENV_PAIRSTACK_TIMES = 'ROWPAIR_PAIRSTACK_TIMES'

def _block_times_log(z_shard):
    import time as _time
    from .dist import comm
    dev = getattr(z_shard, 'device', None)
    cuda = bool(getattr(dev, 'type', '') == 'cuda')
    if cuda:
        torch.cuda.synchronize(dev)
    st = {'t': _time.perf_counter()}

    def f(i, n):
        if cuda:
            torch.cuda.synchronize(dev)
        t = _time.perf_counter()
        extra = ''
        if cuda:
            extra = ' alloc %.2f GiB peak %.2f GiB reserved %.2f GiB' % (torch.cuda.memory_allocated(dev) / 2.0 ** 30, torch.cuda.max_memory_allocated(dev) / 2.0 ** 30, torch.cuda.memory_reserved(dev) / 2.0 ** 30)
        try:
            comm().log('[pairstack] block %d/%d %.2fs%s' % (i + 1, n, t - st['t'], extra))
        except Exception as e:
            from ..oom import is_oom
            if is_oom(e):
                raise
            print('[pairstack] block %d/%d %.2fs%s' % (i + 1, n, t - st['t'], extra), flush=True)
        st['t'] = _time.perf_counter()
    return f
