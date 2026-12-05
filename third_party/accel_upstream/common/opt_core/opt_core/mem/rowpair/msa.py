from __future__ import annotations
import os
from typing import Callable, Iterable, Mapping, Optional, Tuple
from . import RowpairRefused
from ._torch import torch
from .dist import Layout, agreed_free_bytes, allreduce_checksum, broadcast_obj, checksum, env_float, env_int, is_dist, require_sharded, world, zmeta, zrows
from .evidence import record_schedule
from .shard import choose_block_rows, iter_row_blocks, unshard_rows
from .transition import opm_rows
from .trimul import INT32_MAX, _share
__all__ = ['opm_rows_budgeted', 'default_opm_rows', 'pwa_bias_rows', 'pwa_rows', 'default_pwa_qblock', 'msa_transition_rows', 'msa_block_sharded', 'msa_module_sharded', 'draw_replicated', 'M_LAYOUTS', 'OPM_FRAC', 'ENV_OPM_ROWS', 'ENV_ROWBLK_MB', 'ROWBLK_MB_DEFAULT', 'ENV_PWA_QBLOCK', 'ENV_PWA_MAX_GB', 'PWA_MAX_GB_DEFAULT', 'PWA_QBLOCK_AUTO', 'ENV_LN_GUARD_ELEMS', 'LN_GUARD_DEFAULT']
OPM_FRAC = 0.25
ENV_OPM_ROWS = 'ROWPAIR_OPM_ROWS'
ENV_ROWBLK_MB = 'ROWPAIR_ROWBLK_MB'
ROWBLK_MB_DEFAULT = 512
ENV_PWA_QBLOCK = 'ROWPAIR_PWA_QBLOCK'
ENV_PWA_MAX_GB = 'ROWPAIR_PWA_MAX_GB'
PWA_MAX_GB_DEFAULT = 8.0
PWA_QBLOCK_AUTO = 256
ENV_LN_GUARD_ELEMS = 'ROWPAIR_LN_GUARD_ELEMS'
LN_GUARD_DEFAULT = 2 ** 31

def _env_float(name: str, default: float) -> float:
    try:
        return env_float(name, default)
    except ValueError as e:
        raise RowpairRefused(str(e)) from None
M_LAYOUTS = ('replicated', 'token_sharded')

def _m_layout(m_layout: str, what: str) -> str:
    if m_layout not in M_LAYOUTS:
        raise RowpairRefused(f'{what}: m_layout={m_layout!r}: one of {M_LAYOUTS} is required')
    return m_layout

def _env_pinned_rows(name: str, what: str) -> Optional[int]:
    if not os.environ.get(name, '').strip():
        return None
    try:
        v = env_int(name, 0)
    except ValueError as e:
        raise RowpairRefused(f'{what}: {e}') from None
    if v < 1:
        raise RowpairRefused(f'{what}: {name}={v}: a positive row count is required')
    return int(v)

def default_opm_rows(N: int, C_z: int, Rmax: int, *, elt_bytes: int=4, bytes_per_row: Optional[int]=None, align: Optional[int]=None, budget_bytes: Optional[int]=None) -> Tuple[int, str]:
    if Rmax is None or int(Rmax) < 1:
        raise RowpairRefused(f"default_opm_rows: Rmax={Rmax!r} (this rank's row capacity) is required and >= 1")
    (N, C_z) = (int(N), int(C_z))
    epr = max(1, N * 2 * C_z)
    per_row = int(bytes_per_row) if bytes_per_row else epr * int(elt_bytes)
    kw = dict(bytes_per_row=per_row, elems_per_row=epr, cap_elems=INT32_MAX, align=int(align) if align else 1, n_max=int(Rmax))
    pinned = _env_pinned_rows(ENV_OPM_ROWS, 'default_opm_rows')
    if pinned is not None:
        (rows, source) = choose_block_rows(rows=pinned, **kw)
        return (rows, source.replace('given', f'env:{ENV_OPM_ROWS}', 1))
    (rows, source) = choose_block_rows(env=ENV_ROWBLK_MB, default_mb=ROWBLK_MB_DEFAULT, **kw)
    if budget_bytes is not None:
        (rb, sb) = choose_block_rows(budget_bytes=int(budget_bytes), env=None, **kw)
        if rb < rows:
            (rows, source) = (rb, sb)
    return (rows, source)

def opm_rows_budgeted(a, b, layout: Layout, outer_fn: Callable, rows: Optional[int]=None, *, C_z: int, out=None, add: bool=False, align: Optional[int]=None, global_rows: bool=False, row_dim: int=1, a_local: bool=False, bytes_per_row: Optional[int]=None, budget_bytes: Optional[int]=None, allow_unsharded: bool=False):
    unsharded = bool(allow_unsharded) and (layout.P == 1 or layout.replicated or (not is_dist()))
    if not unsharded:
        require_sharded(layout, 'opm_rows_budgeted')
    if out is not None and int(out.shape[0]) != layout.R:
        raise RowpairRefused(f"opm_rows_budgeted: out {tuple(out.shape)} must hold this rank's R={layout.R} rows on dim 0")
    if rows is not None:
        if int(rows) < 1:
            raise RowpairRefused(f'opm_rows_budgeted: rows={rows}: a positive row count is required')
        epr = max(1, layout.N * 2 * int(C_z))
        (r_, source) = choose_block_rows(rows=int(rows), bytes_per_row=epr * int(a.element_size()), elems_per_row=epr, cap_elems=INT32_MAX, align=int(align) if align else 1, n_max=layout.Rmax)
    else:
        budget = int(budget_bytes) if budget_bytes is not None else _share(OPM_FRAC, agreed_free_bytes())
        (r_, source) = default_opm_rows(layout.N, int(C_z), layout.Rmax, elt_bytes=int(a.element_size()), bytes_per_row=bytes_per_row, align=align, budget_bytes=budget)
    facts = dict(opm_rows=r_, opm_rows_source=source, opm_align=int(align) if align else 1, opm_inplace=bool(add), msa_m='token_sharded' if a_local else 'replicated')
    if unsharded:
        facts['opm_layout'] = 'unsharded'
    record_schedule(**facts)
    return opm_rows(a, b, layout, outer_fn, r_, out=out, add=add, global_rows=global_rows, row_dim=row_dim, align=align, a_local=a_local, allow_unsharded=allow_unsharded)

def pwa_bias_rows(prep_fn: Callable[[object, int, int], object], z_shard, layout: Layout, rows: Optional[int]=None):
    require_sharded(layout, 'pwa_bias_rows')
    (R, N, C, _dtype, _device) = zmeta(z_shard)
    if int(R) != layout.R or int(N) != layout.N:
        raise RowpairRefused(f'pwa_bias_rows: z shard {(int(R), int(N), int(C))} vs layout R={layout.R} N={layout.N}')
    if rows is None:
        guard = int(_env_float(ENV_LN_GUARD_ELEMS, LN_GUARD_DEFAULT))
        rows = R if int(R) * int(N) * int(C) < guard else max(1, 2 ** 30 // max(1, int(N) * int(C)))
    rows = max(1, min(int(rows), max(1, int(R))))
    record_schedule(pwa_bias_rows=int(rows))
    if rows >= R:
        y = prep_fn(zrows(z_shard, 0, R), layout.r0, layout.r1)
        if y.dim() < 2 or int(y.shape[-2]) != R or int(y.shape[-1]) != N:
            raise RowpairRefused(f'pwa_bias_rows: prep_fn returned {tuple(y.shape)}; [..., H, rows, N] (query rows on dim -2) is required')
        return y
    from ..torch_rowchunk import rowchunk_apply
    return rowchunk_apply(lambda i0, i1: prep_fn(zrows(z_shard, i0, i1), layout.r0 + i0, layout.r0 + i1), int(R), int(rows), row_dim=-2, lever='rowpair')

def default_pwa_qblock(R: int, N: int, H: int, chunk: int, elt_bytes: int=4, q_block: Optional[int]=None) -> Tuple[int, str]:
    (R, N, H, chunk) = (max(1, int(R)), int(N), int(H), max(1, int(chunk)))
    if q_block is not None:
        if int(q_block) < 1:
            raise RowpairRefused(f'default_pwa_qblock: q_block={q_block}: a positive row count is required')
        (q, source) = (int(q_block), 'given')
    else:
        pinned = _env_pinned_rows(ENV_PWA_QBLOCK, 'default_pwa_qblock')
        if pinned is not None:
            (q, source) = (pinned, 'env')
        else:
            nbytes = chunk * H * R * N * int(elt_bytes)
            if nbytes <= _env_float(ENV_PWA_MAX_GB, PWA_MAX_GB_DEFAULT) * 2 ** 30:
                (q, source) = (R, 'whole')
            else:
                (q, source) = (PWA_QBLOCK_AUTO, 'auto')
    cap = max(1, INT32_MAX // max(1, chunk * H * N))
    if q > cap:
        (q, source) = (cap, source + '+int32')
    return (max(1, min(q, R)), source)

def pwa_rows(m, bias_shard, layout: Layout, *, values_fn: Callable[[object], object], attend_fn: Callable[[object, object, int, int], object], out_fn: Callable[[object], object], softmax_fn: Optional[Callable[[object], object]]=None, s_chunk: Optional[int]=None, q_block: Optional[int]=None, out=None, m_layout: str='replicated'):
    require_sharded(layout, 'pwa_rows')
    tok_sharded = _m_layout(m_layout, 'pwa_rows') == 'token_sharded'
    m_rows = layout.R if tok_sharded else layout.N
    if m.dim() != 3 or int(m.shape[1]) != m_rows:
        raise RowpairRefused(f"pwa_rows: m {tuple(m.shape)} must be the {('token-sharded [S, R' if tok_sharded else 'replicated [S, N')}, c_m] MSA representation ({m_rows} tokens on dim 1; flatten leading dims into S)")
    if bias_shard.dim() != 3 or int(bias_shard.shape[1]) != layout.R or int(bias_shard.shape[2]) != layout.N:
        raise RowpairRefused(f'pwa_rows: bias_shard {tuple(bias_shard.shape)} must be [H, R, N] with R={layout.R} N={layout.N} (pwa_bias_rows)')
    (S, N) = (int(m.shape[0]), layout.N)
    (H, R) = (int(bias_shard.shape[0]), layout.R)
    step = S if s_chunk is None else max(1, min(int(s_chunk), S))
    (q, q_source) = default_pwa_qblock(R, N, H, step, int(bias_shard.element_size()), q_block)
    record_schedule(pwa_qblock=int(q), pwa_qblock_source=q_source, pwa_s_chunk=int(step), msa_m='token_sharded' if tok_sharded else 'replicated')
    if softmax_fn is None:
        softmax_fn = lambda x: torch.softmax(x, dim=-1)
    for s0 in range(0, S, step):
        s1 = min(S, s0 + step)
        m_chunk = unshard_rows(m[s0:s1].contiguous(), layout, dim=1) if tok_sharded else m[s0:s1]
        state = values_fn(m_chunk)
        del m_chunk

        def o_rows(g0: int, g1: int, state=state, n=s1 - s0):
            w = softmax_fn(bias_shard[:, g0 - layout.r0:g1 - layout.r0, :])
            y = attend_fn(w, state, g0, g1)
            del w
            if y.dim() != 3 or int(y.shape[0]) != n or int(y.shape[1]) != g1 - g0:
                raise RowpairRefused(f'pwa_rows: attend_fn returned {tuple(y.shape)} for chunk={n}, query rows [{g0}, {g1}); [chunk, q, F] is required')
            return y
        if q >= R:
            o = o_rows(layout.r0, layout.r1)
        else:
            o = None
            for (b0, b1, g0, g1) in iter_row_blocks(layout, q, 1):
                y = o_rows(g0, g1)
                if o is None:
                    o = y.new_empty((s1 - s0, R, int(y.shape[2])))
                o[:, b0:b1].copy_(y)
                del y
        del state
        if tok_sharded:
            y = out_fn(o.contiguous())
            n_out = R
        else:
            o_full = unshard_rows(o.contiguous(), layout, dim=-2)
            del o
            y = out_fn(o_full)
            del o_full
            n_out = N
        if y.dim() < 2 or int(y.shape[0]) != s1 - s0 or int(y.shape[1]) != n_out:
            raise RowpairRefused(f'pwa_rows: out_fn returned {tuple(y.shape)}; [chunk={s1 - s0}, {n_out}, c_out] is required')
        if out is None:
            out = y.new_empty((S,) + tuple((int(x) for x in y.shape[1:])))
        elif int(out.shape[0]) != S or tuple((int(x) for x in out.shape[1:])) != tuple((int(x) for x in y.shape[1:])):
            raise RowpairRefused(f'pwa_rows: out {tuple(out.shape)} vs the update {(S,) + tuple((int(x) for x in y.shape[1:]))}')
        out[s0:s1].copy_(y)
        del y
    return out

def msa_transition_rows(fn: Callable[[object, int, int], object], m, layout: Layout, *, shard_tokens: bool, token_dim: int=-2, m_layout: str='replicated'):
    require_sharded(layout, 'msa_transition_rows')
    if shard_tokens not in (True, False):
        raise RowpairRefused(f"msa_transition_rows: shard_tokens={shard_tokens!r}: True | False is required (the adapter's explicit choice)")
    td = token_dim % m.dim()
    if _m_layout(m_layout, 'msa_transition_rows') == 'token_sharded':
        if not shard_tokens:
            raise RowpairRefused("msa_transition_rows: m_layout='token_sharded' runs the statement on the token shard: shard_tokens=True is required")
        if int(m.shape[td]) != layout.R:
            raise RowpairRefused(f"msa_transition_rows: token-sharded m {tuple(m.shape)} must hold this rank's R={layout.R} tokens on dim {token_dim}")
        record_schedule(msa_transition='token_sharded', msa_m='token_sharded')
        y = fn(m, layout.r0, layout.r1)
        if int(y.shape[td]) != layout.R:
            raise RowpairRefused(f"msa_transition_rows: fn returned {tuple(y.shape)} for this rank's {layout.R} tokens on dim {token_dim}")
        return y
    if int(m.shape[td]) != layout.N:
        raise RowpairRefused(f'msa_transition_rows: m {tuple(m.shape)} token_dim={token_dim} vs layout.N={layout.N}')
    if not shard_tokens:
        record_schedule(msa_transition='replicated')
        return fn(m, 0, layout.N)
    record_schedule(msa_transition='token_sharded')
    y = fn(m.narrow(td, layout.r0, layout.R), layout.r0, layout.r1)
    if int(y.shape[td]) != layout.R:
        raise RowpairRefused(f"msa_transition_rows: fn returned {tuple(y.shape)} for this rank's {layout.R} tokens on dim {token_dim}")
    return unshard_rows(y.contiguous(), layout, dim=td)

def msa_block_sharded(m, z_shard, layout: Layout, *, opm: Callable[[object, object], object], pair_block: Callable[[object], object], msa_update: Optional[Callable[[object, object], object]]=None, opm_first: bool=True):
    require_sharded(layout, 'msa_block_sharded')
    if opm_first:
        z_shard = opm(m, z_shard)
    if msa_update is not None:
        m = msa_update(m, z_shard)
        if not opm_first:
            z_shard = opm(m, z_shard)
    z_shard = pair_block(z_shard)
    return (m, z_shard)

def msa_module_sharded(m, z_shard, layout: Layout, blocks: Iterable[Mapping[str, object]], *, between_blocks: Optional[Callable[[int], None]]=None):
    require_sharded(layout, 'msa_module_sharded')
    n = 0
    for (i, blk) in enumerate(blocks):
        if between_blocks is not None:
            between_blocks(i)
        (m, z_shard) = msa_block_sharded(m, z_shard, layout, **dict(blk))
        n += 1
    record_schedule(msa_blocks=n, msa_m='replicated')
    return z_shard

def draw_replicated(draw_fn: Callable[[], object], name: str='msa_indices', device=None):
    if not is_dist():
        t = draw_fn()
        return t.to(device) if device is not None else t
    (P, r) = world()
    drawn = None
    if r == 0:
        drawn = draw_fn()
        if not hasattr(drawn, 'detach'):
            raise RowpairRefused(f'draw_replicated({name}): draw_fn must return a tensor (got {type(drawn).__name__})')
        drawn = drawn.detach().cpu()
    t = broadcast_obj(drawn, src=0)
    allreduce_checksum(t, name=name, raise_on_mismatch=True)
    (n, s) = checksum(t)[:2]
    record_schedule(msa_draw='rank0_bcast', msa_draw_n=n, msa_draw_sum=s)
    return t.to(device) if device is not None else t
