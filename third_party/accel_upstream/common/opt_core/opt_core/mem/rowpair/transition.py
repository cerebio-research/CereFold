from __future__ import annotations
from typing import Callable, Optional
from . import RowpairRefused
from ._torch import torch
from .dist import is_dist, require_sharded, Layout, all_gather_rows
from .evidence import record_schedule
from .shard import local_rows_, produce_rows_
from .trimul import max_rows_per_launch
__all__ = ['transition_rows', 'opm_rows', 'apb_local_queries', 'max_rows', 'transition_face_fn', 'transition_face_word', 'max_rows_hidden', 'INT32_MAX', 'ENV_TRANSITION_FACE', 'TRANSITION_FACE_OFF_WORDS']
INT32_MAX = 2 ** 31 - 1
ENV_TRANSITION_FACE = 'ROWPAIR_TRANSITION_FACE'
TRANSITION_FACE_OFF_WORDS = ('', '0', 'off', 'engine', 'none', 'no', 'false')

def transition_face_word(word: Optional[str]=None) -> str:
    import os
    w = (os.environ.get(ENV_TRANSITION_FACE, '') if word is None else str(word)).strip()
    return '' if w.lower() in TRANSITION_FACE_OFF_WORDS else w

def max_rows(N: int, C: int) -> int:
    return max_rows_per_launch(N, C)

def max_rows_hidden(N: int, c: int, factor: int=4, cap_elems: int=INT32_MAX) -> int:
    return max(1, int(cap_elems) // max(1, int(N) * int(factor) * int(c)))

def transition_face_fn(weights=None, *, word: Optional[str]=None, n_tokens: int, engine_fn: Optional[Callable[[object, object], object]]=None, residual: bool=False, w_o=None, w_a=None, w_b=None, w_ab=None, ln_w=None, ln_b=None, eps: float=1e-05, device=None, family: str='pair', form: str='swiglu', name: str='pair_transition', log: Optional[Callable[[str], None]]=None):
    word = transition_face_word(word)
    if word == '':
        if engine_fn is None:
            raise RowpairRefused(f"transition_face_fn({name}): the face is off ({ENV_TRANSITION_FACE} unset / off) and no engine_fn was bound — bind the engine's transition statement as engine_fn (it serves whenever the face is off or refuses)")
        return engine_fn
    from ...kernels import transition as KT
    W = weights if weights is not None else KT.pack(w_o=w_o, w_a=w_a, w_b=w_b, w_ab=w_ab, ln_w=ln_w, ln_b=ln_b, eps=eps, device=device)
    (c, hidden) = (int(W.c), int(W.hidden))
    N = int(n_tokens)
    if N < 1:
        raise RowpairRefused(f"transition_face_fn({name}): n_tokens={n_tokens}: the fold's token count (layout.N) is required")
    factor = max(1, hidden // max(1, c))
    cap = max_rows_hidden(N, c, factor)
    state = {'served': 0, 'engine': 0, 'refusal': None, 'sel': None, 'line': None}
    record_schedule(transition=f'face:{word}', transition_face_ntokens=N, transition_face_cap_rows=cap)
    say = log if log is not None else lambda _m: None

    def _engine(x_rows, mask_u_rows):
        state['engine'] += 1
        if engine_fn is not None:
            return engine_fn(x_rows, mask_u_rows)
        x2d = x_rows.reshape(-1, c)
        m1 = mask_u_rows.reshape(-1) if mask_u_rows is not None else None
        (y2d, _sel) = KT.transition(x2d, W, word='torch_swiglu', mask=m1, n_tokens=N, family=family, form=form)
        return y2d.reshape(x_rows.shape)

    def _refuse(r, x_rows, s0):
        kind = str(getattr(r, 'kind', None) or r).split(' ')[0]
        state['refusal'] = kind
        record_schedule(transition=f'engine:fallback({kind})', transition_face_refusal=str(r))
        say(f"[transition] {name}: the provider refused word={word!r} by name ({r}); rows from {s0} of this block and every later block run the engine statement ({('engine_fn' if engine_fn is not None else 'torch_swiglu row')})")

    def fn(x_rows, mask_u_rows):
        rows = int(x_rows.shape[0])
        if int(x_rows.shape[-1]) != c:
            raise RowpairRefused(f'transition_face_fn({name}): x rows {tuple(x_rows.shape)} vs packed c={c}')
        if state['refusal'] is not None:
            delta = _engine(x_rows, mask_u_rows)
            if residual:
                x_rows.add_(delta)
                return x_rows
            return delta
        out = x_rows if residual else torch.empty_like(x_rows)
        s0 = 0
        try:
            while s0 < rows:
                s1 = min(rows, s0 + cap)
                xb = x_rows[s0:s1]
                x2d = xb.view(-1, c)
                m1 = mask_u_rows[s0:s1].reshape(-1) if mask_u_rows is not None else None
                if residual:
                    (y2d, sel) = KT.transition(x2d, W, word=word, mask=m1, residual=True, out=x2d, n_tokens=N, family=family, form=form)
                    if y2d.data_ptr() != x2d.data_ptr():
                        x2d.copy_(y2d)
                else:
                    o2d = out[s0:s1].view(-1, c)
                    (y2d, sel) = KT.transition(x2d, W, word=word, mask=m1, out=o2d, n_tokens=N, family=family, form=form)
                    if y2d.data_ptr() != o2d.data_ptr():
                        o2d.copy_(y2d)
                del y2d
                if state['sel'] is None:
                    state['sel'] = sel
                    state['line'] = sel.line() if hasattr(sel, 'line') else str(sel)
                    record_schedule(transition_face=state['line'], transition_face_cell=str(getattr(sel, 'cell_key', None)), transition_face_beyond=int(bool(getattr(sel, 'beyond_measured', False))))
                    say(f"[transition] {name}: {state['line']} n_tokens={N} rows/call<={cap} residual={('epilogue' if residual else 'delta')}" + (" BEYOND the table's largest measured size (recorded; no key added)" if getattr(sel, 'beyond_measured', False) else ''))
                state['served'] += 1
                s0 = s1
        except KT.Refusal as r:
            _refuse(r, x_rows, s0)
            rest = x_rows[s0:]
            delta = _engine(rest, mask_u_rows[s0:] if mask_u_rows is not None else None)
            if residual:
                rest.add_(delta)
            else:
                out[s0:].copy_(delta)
            del delta
        record_schedule(transition_face_calls=state['served'], transition_engine_calls=state['engine'])
        return out
    fn.residual_in_fn = bool(residual)
    fn.face_state = state
    fn.weights = W
    fn.word = word
    fn.n_tokens = N
    fn.cap_rows = cap
    return fn

def transition_rows(fn: Callable, z_shard, layout: Layout, rows: Optional[int]=None, *, add: bool=False, ledger=None, key: Optional[str]=None):
    require_sharded(layout, 'transition_rows')
    return local_rows_(fn, z_shard, rows, add=add, ledger=ledger, key=key)

def opm_rows(a, b, layout: Layout, outer_fn: Callable, rows: Optional[int]=None, out=None, *, add: bool=False, global_rows: bool=False, row_dim: int=1, align: Optional[int]=None, a_local: bool=False, allow_unsharded: bool=False):
    unsharded = bool(allow_unsharded) and (layout.P == 1 or layout.replicated or (not is_dist()))
    if unsharded:
        if a_local:
            raise RowpairRefused('opm_rows: allow_unsharded=True with a_local=True: an unsharded layout has no token-sharded operand to take rows from')
        if not (layout.r0 == 0 and layout.R == layout.N):
            raise RowpairRefused(f'opm_rows: allow_unsharded=True needs the whole-row layout (r0=0, R=N); got r0={layout.r0} R={layout.R} N={layout.N}')
    else:
        require_sharded(layout, 'opm_rows')
    rd = row_dim % a.dim()
    want = layout.R if a_local else layout.N
    if int(a.shape[rd]) != want or b.dim() <= rd or int(b.shape[rd]) != layout.N:
        raise RowpairRefused(f"opm_rows: a {tuple(a.shape)} b {tuple(b.shape)} row_dim={row_dim} a_local={a_local} vs layout N={layout.N} R={layout.R} (a: {('this rank`s R' if a_local else 'all N')} token rows; b: all N token rows)")
    a_off = layout.r0 if a_local else 0
    R = layout.R
    if add and out is None:
        raise RowpairRefused('opm_rows: add=True accumulates into the z shard: out=<z_shard [R, N, C_z]> is required')
    if out is not None and int(out.shape[0]) != R:
        raise RowpairRefused(f"opm_rows: out {tuple(out.shape)} must hold this rank's R={R} rows on dim 0")
    first = {}

    def rows_fn(g0: int, g1: int):
        if g0 in first:
            return first.pop(g0)
        a_blk = a.narrow(rd, g0 - a_off, g1 - g0)
        y = outer_fn(a_blk, b, g0, g1) if global_rows else outer_fn(a_blk, b)
        if y.dim() < 1 or int(y.shape[0]) != g1 - g0:
            raise RowpairRefused(f'opm_rows: outer_fn returned {tuple(y.shape)} for a block of {g1 - g0} rows (output token rows belong on dim 0)')
        return y
    block_rows = R if rows is None else max(1, int(rows))
    if out is None:
        from .shard import iter_row_blocks
        (_b0, _b1, g0, g1) = iter_row_blocks(layout, block_rows, align)[0]
        y0 = rows_fn(g0, g1)
        out = y0.new_empty((R,) + tuple((int(v) for v in y0.shape[1:])))
        first[g0] = y0
    return produce_rows_(out, layout, rows_fn, op='add' if add else 'set', block_rows=block_rows, row_dim=0, unit=align)

def apb_local_queries(attn_fn: Callable[[object, object, object], object], s_full, z_shard, layout: Layout, *, gather: bool=True):
    require_sharded(layout, 'apb_local_queries')
    if int(s_full.shape[-2]) != layout.N:
        raise RowpairRefused(f'apb_local_queries: s {tuple(s_full.shape)} vs layout.N={layout.N}')
    q = s_full[..., layout.r0:layout.r1, :]
    out = attn_fn(q, s_full, z_shard)
    if not gather:
        return out
    if out.dim() == 2:
        return all_gather_rows(out.contiguous(), layout)
    return all_gather_rows(out.movedim(-2, 0).contiguous(), layout).movedim(0, -2)
