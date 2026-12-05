from __future__ import annotations
import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union
from . import RowpairRefused
from ._torch import torch
from .dist import Layout, agreed_free_bytes, all_gather_rows, alltoall_window, env_int, require_schedule_dtype, require_sharded, ring_blocks, transpose_shards
from .ring import transpose_band
from .shard import choose_block_rows
from .evidence import record_schedule
__all__ = ['INT32_MAX', 'gemm_a_layout', 'gemm_b_layout', 'max_rows_per_launch', 'default_rows_a', 'default_rows_b', 'default_sub', 'slab_grid', 'inplace_chunk_bounds', 'grid_bounds', 'grid_windows', 'zT_band', 'mm_row_pieces', 'deferred_peak_bytes', 'ContractStats', 'rowshard_outer_contract', 'colshard_inner_contract', 'trimul_outgoing', 'trimul_incoming', 'trimul_dense', 'tile_writer', 'TriMulFns', 'trimul_update_', 'ablock_rows', 'require_ablock_agreement', 'describe_ablock', 'host_mirror', 'host_mirror_bytes', 'release_host_mirror', 'release_leased_mirror', 'pass_windows', 'ABLOCK', 'ENV_ABLOCK']
INT32_MAX = 2 ** 31 - 1
(ABUF_FRAC, BBUF_FRAC) = (0.3, 0.2)

def gemm_a_layout(x_rows):
    return x_rows.permute(2, 0, 1).contiguous()

def gemm_b_layout(x_rows):
    return x_rows.permute(2, 1, 0).contiguous()

def max_rows_per_launch(N: int, C: int) -> int:
    env = os.environ.get('ROWPAIR_ELEM_ROWS')
    if env:
        return max(1, int(env))
    return max(1, INT32_MAX // (int(N) * int(C)))

def _budget(frac: float, budget_bytes: Optional[int]) -> Optional[int]:
    if budget_bytes is not None:
        return int(budget_bytes)
    from ..budget import budget_bytes as dev_budget
    return dev_budget(frac)

def _share(frac: float, free: Optional[int]) -> Optional[int]:
    return None if free is None else max(0, int(int(free) * float(frac)))

def default_rows_a(N: int, C: int, elt_bytes: int=2, Rmax: Optional[int]=None, budget_bytes: Optional[int]=None) -> int:
    env = os.environ.get('ROWPAIR_TRIMUL_ROWS_A')
    if env:
        ra = int(env)
    else:
        b = _budget(ABUF_FRAC, budget_bytes)
        ra = int(Rmax or 128) if b is None else max(128, int(b // (N * C * elt_bytes)) // 128 * 128)
    if Rmax is not None:
        ra = min(ra, int(Rmax))
    return max(1, ra)

def default_rows_b(N: int, C: int, elt_bytes: int=2, Rmax: Optional[int]=None, budget_bytes: Optional[int]=None) -> int:
    env = os.environ.get('ROWPAIR_TRIMUL_ROWS_B')
    if env:
        rb = int(env)
    else:
        b = _budget(BBUF_FRAC, budget_bytes)
        rb = int(Rmax or 128) if b is None else max(128, int(b // (2 * N * C * elt_bytes)) // 128 * 128)
    if Rmax is not None:
        rb = min(rb, int(Rmax))
    return max(1, rb)

class ContractStats(object):

    def __init__(self):
        self.passes = 0
        self.slabs = 0
        self.ring_steps = 0
        self.tiles = 0
        self.matmul_flops = 0.0
        self.bytes_streamed = 0
        self.mode = ''
        self.RA = None
        self.RB = None
        self.tiles_source = None
        self.mm_pieces = 0
        self.deferred_tiles = 0
        self.deferred_peak_bytes = 0
        self.grid = None

    def facts(self) -> dict:
        return {'passes': self.passes, 'slabs': self.slabs, 'ring_steps': self.ring_steps, 'tiles': self.tiles, 'matmul_tflop': round(self.matmul_flops / 1000000000000.0, 3), 'gb_streamed': round(self.bytes_streamed / 1000000000.0, 3), 'mode': self.mode or None, 'RA': self.RA, 'RB': self.RB, 'mm_pieces': self.mm_pieces, 'deferred_tiles': self.deferred_tiles, 'deferred_peak_gb': round(self.deferred_peak_bytes / 1000000000.0, 3), 'grid': self.grid}

    def __repr__(self):
        return 'ContractStats(' + ', '.join((f'{k}={v!r}' for (k, v) in self.facts().items())) + ')'

def default_sub(N: int) -> int:
    return 512 if int(N) <= 16384 else 128

def _sub_rows(N: int, RB: Optional[int]) -> Tuple[int, str]:
    env = os.environ.get('ROWPAIR_TRIMUL_SUB', '').strip()
    if env:
        return (max(1, int(env)), 'env')
    if RB:
        return (max(1, int(RB)), 'fixed')
    return (default_sub(N), 'table')

def slab_grid(layout: Layout, RB: int, col_bounds: Optional[Sequence[int]]=None) -> List[List[Tuple[int, int]]]:
    (N, RB) = (layout.N, max(1, int(RB)))
    bset = {0, N}
    for (q0, q1) in layout.bounds:
        bset.add(q0)
        bset.add(q1)
    if col_bounds:
        bset |= {int(b) for b in col_bounds if 0 <= int(b) <= N}
    bounds = sorted(bset)
    blocks = []
    for (g0, g1) in zip(bounds[:-1], bounds[1:]):
        for s0 in range(g0, g1, RB):
            blocks.append((s0, min(s0 + RB, g1)))
    grid = [[(j0 - q0, j1 - q0) for (j0, j1) in blocks if q0 <= j0 and j1 <= q1] for (q0, q1) in layout.bounds]
    if sum((len(g) for g in grid)) != len(blocks):
        raise RowpairRefused('slab_grid: violated: ' + repr((blocks, layout.bounds)))
    return grid

def inplace_chunk_bounds(N: int, chunk: int) -> List[int]:
    (N, chunk) = (int(N), max(1, int(chunk)))
    half_n = N // 2 + N % 2
    return sorted(set(list(range(0, half_n, chunk)) + list(range(half_n, N, chunk)) + [N]))

def grid_bounds(N: int, grid: Optional[str]=None, inplace_chunk: Optional[int]=None) -> Tuple[Optional[List[int]], str]:
    word = (grid or os.environ.get('ROWPAIR_TRIMUL_GRID', '') or 'stock').strip().lower()
    if word == 'stock':
        if inplace_chunk is None or int(inplace_chunk) < 1:
            raise RowpairRefused("grid_bounds: grid='stock' needs inplace_chunk (the engine's in-place column chunk)")
        return (inplace_chunk_bounds(N, int(inplace_chunk)), word)
    if word == 'rank':
        return (None, word)
    raise RowpairRefused(f"ROWPAIR_TRIMUL_GRID/grid must be 'stock' or 'rank', got {word!r}")

def grid_windows(layout: Layout, grid: List[List[Tuple[int, int]]], t: int) -> List[Tuple[int, int]]:
    return [(layout.bounds[q][0] + g[t][0], layout.bounds[q][0] + g[t][1]) if t < len(g) else (0, 0) for (q, g) in enumerate(grid)]

def zT_band(z_shard, layout: Layout, windows: Sequence[Tuple[int, int]]):
    record_schedule(trimul_band='ring')
    return transpose_band(z_shard, layout, list(windows))

def mm_row_pieces(rows: int, N: int, C: int, mm_rows=None) -> List[Tuple[int, int]]:
    rows = int(rows)
    if mm_rows is None or rows <= 0:
        return [(0, rows)]
    spec = (os.environ.get('ROWPAIR_TRIMUL_ROWS', '').strip().lower() or str(mm_rows)).strip().lower()
    if spec == '0':
        return [(0, rows)]
    if spec == 'auto':
        (capped, _) = choose_block_rows(int(N), int(C), rows=rows, env=None, cap_elems=INT32_MAX)
        if capped >= rows:
            return [(0, rows)]
        Rp = capped // 256 * 256 or capped
    else:
        Rp = max(1, int(spec))
    return [(p, min(p + Rp, rows)) for p in range(0, rows, Rp)]

def deferred_peak_bytes(layout: Layout, grid: List[List[Tuple[int, int]]], C: int, elt: int, rank: Optional[int]=None) -> int:
    r = layout.rank if rank is None else int(rank)
    own = grid[r]
    R = layout.nrows(r)
    T = max((len(g) for g in grid))
    (live, peak) = (0, 0)
    per_t2: Dict[int, int] = {}
    for t in range(T):
        live -= per_t2.pop(t, 0)
        hi = own[t][1] if t < len(own) else R
        cols = sum((g[t][1] - g[t][0] for g in grid if t < len(g)))
        for t2 in range(t + 1, len(own)):
            (l0, l1) = own[t2]
            add = (l1 - l0) * cols * int(C) * int(elt) if l0 >= hi else max(0, l1 - max(l0, hi)) * cols * int(C) * int(elt)
            per_t2[t2] = per_t2.get(t2, 0) + add
            live += add
        peak = max(peak, live)
    return peak

def _ring_slabs(slab, layout: Layout, grid, t: int, RB: int, dim: int=2, uniform: bool=True):
    if uniform:
        for (q, blk) in ring_blocks(slab, layout, rows=(t * RB, RB), dim=dim):
            yield (q, blk)
        return

    def width(q):
        g = grid[q]
        return g[t][1] - g[t][0] if t < len(g) else 0
    unit_me = min(layout.R, RB)
    own = slab
    if int(slab.shape[dim]) != unit_me:
        shape = list(slab.shape)
        shape[dim] = unit_me
        own = slab.new_zeros(shape)
        if slab.shape[dim] > 0:
            own.narrow(dim, 0, int(slab.shape[dim])).copy_(slab)
    for (q, blk) in ring_blocks(own, layout, rows=(0, RB), dim=dim):
        yield (q, blk.narrow(dim, 0, width(q)))

def _tiles(A, i0: int, i1: int, Bq, pieces: List[Tuple[int, int]], C: int, N: int, st: 'ContractStats'):
    v = int(Bq.shape[2])
    for (a0, a1) in pieces:
        if a1 <= a0:
            continue
        if not C * (a1 - a0) * v <= INT32_MAX:
            raise RowpairRefused('rowpair.trimul: violated: ' + repr(('tile too large', C, a1 - a0, v)))
        Ap = A if a0 == 0 and a1 == int(A.shape[1]) else A[:, a0:a1]
        T = torch.matmul(Ap, Bq)
        st.tiles += 1
        st.mm_pieces += 1
        st.matmul_flops += 2.0 * C * (a1 - a0) * v * N
        yield (T, (i0 + a0, i0 + a1))

def _b_slab(b_source, jb: int, j0: int, j1: int, C: int, N: int, dtype, device):
    if j1 <= j0:
        return torch.empty((C, N, 0), dtype=dtype, device=device)
    if callable(b_source):
        s = b_source(j0, j1)
    elif torch.is_tensor(b_source):
        s = b_source[:, :, j0:j1]
    else:
        s = b_source[jb]
    if not s.shape == (C, N, j1 - j0):
        raise RowpairRefused('rowpair.trimul: violated: ' + repr((tuple(s.shape), (C, N, j1 - j0))))
    require_schedule_dtype(s, dtype, device, 'trimul: the b projection (proj(..., is_a=False))')
    return s.contiguous()

def _b_plane(b_t, z_shard, C_h: int, w: int, N: int, dtype, device):
    if b_t is not None and b_t(z_shard):
        return torch.empty((C_h, N, w), dtype=dtype, device=device).transpose(1, 2)
    return torch.empty((C_h, w, N), dtype=dtype, device=device)

def rowshard_outer_contract(a_provider: Callable[[int, int], object], b_source, layout: Layout, epilogue_fn: Callable[[object, Tuple[int, int], Tuple[int, int]], None], *, N: int, C: int, dtype, device, RA: Optional[int]=None, RB: Optional[int]=None, stats: Optional[ContractStats]=None, col_bounds: Optional[Sequence[int]]=None, mm_rows=None, defer_pending_rows: bool=False, slab_hook: Optional[Callable[[int], None]]=None, pass_hook: Optional[Callable[[int, int, int], None]]=None) -> ContractStats:
    require_sharded(layout, 'rowshard_outer_contract')
    st = stats or ContractStats()
    (R, Rmax) = (layout.R, layout.Rmax)
    elt = torch.empty((), dtype=dtype).element_size()
    src = 'fixed' if RA and RB else 'env' if os.environ.get('ROWPAIR_TRIMUL_ROWS_A') or os.environ.get('ROWPAIR_TRIMUL_ROWS_B') else 'budget'
    free = None if RA and RB else agreed_free_bytes()
    RA = int(RA or default_rows_a(N, C, elt, Rmax, _share(ABUF_FRAC, free)))
    RB = int(RB or default_rows_b(N, C, elt, Rmax, _share(BBUF_FRAC, free)))
    (st.RA, st.RB, st.tiles_source) = (RA, RB, src)
    grid = slab_grid(layout, RB, col_bounds)
    st.grid = 'bounds' if col_bounds else 'rank'
    npass = -(-Rmax // RA)
    if defer_pending_rows and npass != 1:
        raise RowpairRefused(f'rowshard_outer_contract: defer_pending_rows needs one A pass (RA={RA} < Rmax={Rmax}): a later pass would re-read source rows the epilogue already wrote')
    if defer_pending_rows and (not callable(b_source)):
        raise RowpairRefused('rowshard_outer_contract: defer_pending_rows is the schedule of a CALLABLE b_source (a cached b needs no deferral)')
    record_schedule(trimul_RA=RA, trimul_RB=RB, tiles_source=src, layout_B=layout.B, trimul_grid=st.grid, trimul_mm_rows='one' if mm_rows is None else os.environ.get('ROWPAIR_TRIMUL_ROWS', '').strip().lower() or str(mm_rows), trimul_defer=bool(defer_pending_rows))
    T_slabs = max((len(g) for g in grid))
    own = grid[layout.rank]
    deferred: Dict[int, list] = {}
    live = 0
    for p in range(npass):
        (i0, i1) = (min(R, p * RA), min(R, (p + 1) * RA))
        A = a_provider(i0, i1) if i1 > i0 else None
        if A is not None:
            if not (A.shape == (C, i1 - i0, N) and A.is_contiguous()):
                raise RowpairRefused('rowpair.trimul: violated: ' + repr((tuple(A.shape), (C, i1 - i0, N))))
        pieces = mm_row_pieces(i1 - i0, N, C, mm_rows)
        st.passes += 1
        for jb in range(T_slabs):
            (j0, j1) = own[jb] if jb < len(own) else (R, R)
            if slab_hook is not None:
                slab_hook(jb)
            slab = _b_slab(b_source, jb, j0, j1, C, N, dtype, device)
            produced_hi = j1 if jb < len(own) else R
            if defer_pending_rows:
                for (cols, q0, q1, Tq) in deferred.pop(jb, []):
                    live -= Tq.numel() * Tq.element_size()
                    epilogue_fn(Tq, (q0, q1), cols)
                    del Tq
            st.slabs += 1
            for (q, Bq) in _ring_slabs(slab, layout, grid, jb, RB, dim=2, uniform=not col_bounds):
                st.ring_steps += 1
                if q != layout.rank:
                    st.bytes_streamed += C * N * RB * elt
                v = Bq.shape[2]
                if A is None or v == 0:
                    continue
                c0 = layout.bounds[q][0] + grid[q][jb][0]
                cols = (c0, c0 + v)
                for (T, (p0, p1)) in _tiles(A, i0, i1, Bq, pieces, C, N, st):
                    if not defer_pending_rows or produced_hi >= p1:
                        epilogue_fn(T, (p0, p1), cols)
                    else:
                        hi = max(p0, min(p1, produced_hi))
                        if hi > p0:
                            epilogue_fn(T[:, :hi - p0], (p0, hi), cols)
                        d0 = max(p0, produced_hi)
                        for t2 in range(jb + 1, len(own)):
                            (l0, l1) = own[t2]
                            (q0, q1) = (max(l0, d0), min(l1, p1))
                            if q1 > q0:
                                Tq = T[:, q0 - p0:q1 - p0].clone()
                                live += Tq.numel() * Tq.element_size()
                                st.deferred_tiles += 1
                                st.deferred_peak_bytes = max(st.deferred_peak_bytes, live)
                                deferred.setdefault(t2, []).append((cols, q0, q1, Tq))
                    del T
            del slab
        del A
        if pass_hook is not None:
            pass_hook(p, i0, i1)
    if deferred:
        raise RowpairRefused(f'rowshard_outer_contract: internal: undelivered deferred tiles for slabs {sorted(deferred)}')
    st.mode = st.mode or ('b:tensor' if torch.is_tensor(b_source) else 'b:provider' if callable(b_source) else 'b:slabs')
    return st

def colshard_inner_contract(pa_window: Callable[[int, int], object], pb_window: Callable[[int, int], object], layout: Layout, epilogue_fn: Callable[[object, Tuple[int, int], Tuple[int, int]], None], *, N: int, C: int, dtype, device, RA: Optional[int]=None, RB: Optional[int]=None, cache_b: bool=True, b_slabs: Optional[List[object]]=None, a2a_chunks: Optional[int]=None, stats: Optional[ContractStats]=None, mm_rows=None, a_window_rows: Optional[int]=None) -> ContractStats:
    require_sharded(layout, 'colshard_inner_contract')
    st = stats or ContractStats()
    (R, Rmax) = (layout.R, layout.Rmax)
    elt = torch.empty((), dtype=dtype).element_size()
    src = 'fixed' if RA and RB else 'env' if os.environ.get('ROWPAIR_TRIMUL_ROWS_A') or os.environ.get('ROWPAIR_TRIMUL_ROWS_B') else 'budget'
    free = None if RA and RB else agreed_free_bytes()
    RA = int(RA or default_rows_a(N, C, elt, Rmax, _share(ABUF_FRAC, free)))
    RB = int(RB or default_rows_b(N, C, elt, Rmax, _share(BBUF_FRAC, free)))
    (st.RA, st.RB, st.tiles_source) = (RA, RB, src)
    st.grid = 'rank'
    record_schedule(trimul_RA=RA, trimul_RB=RB, tiles_source=src, layout_B=layout.B, trimul_grid=st.grid, trimul_mm_rows='one' if mm_rows is None else os.environ.get('ROWPAIR_TRIMUL_ROWS', '').strip().lower() or str(mm_rows), trimul_a_window_rows=int(a_window_rows or 0))
    nslab = -(-Rmax // RB)

    def make_slab(jb):
        return alltoall_window(pb_window, layout, jb * RB, RB, C=C, dtype=dtype, device=device, out_layout='gemm_b', chunks=a2a_chunks)

    def make_A(p):
        (i0, i1) = (min(R, p * RA), min(R, (p + 1) * RA))
        if not a_window_rows or int(a_window_rows) >= RA:
            return alltoall_window(pa_window, layout, p * RA, RA, C=C, dtype=dtype, device=device, out_layout='gemm_a', chunks=a2a_chunks)
        Wb = max(1, int(a_window_rows))
        A = torch.empty((C, i1 - i0, N), dtype=dtype, device=device)
        for w0 in range(0, RA, Wb):
            W = min(Wb, RA - w0)
            (l0, l1) = (min(R, p * RA + w0), min(R, p * RA + w0 + W))
            alltoall_window(pa_window, layout, p * RA + w0, W, C=C, dtype=dtype, device=device, out_layout='gemm_a', chunks=a2a_chunks, out=A[:, l0 - i0:l1 - i0, :])
        return A
    if b_slabs is None and cache_b:
        b_slabs = [make_slab(jb) for jb in range(nslab)]
        st.mode = 'colshard:b-cached'
    elif b_slabs is not None:
        st.mode = 'colshard:b-given'
    else:
        st.mode = 'colshard:b-per-pass'
    npass = -(-Rmax // RA)
    for p in range(npass):
        A = make_A(p)
        (i0, i1) = (min(R, p * RA), min(R, (p + 1) * RA))
        if not A.shape == (C, i1 - i0, N):
            raise RowpairRefused('rowpair.trimul: violated: ' + repr((tuple(A.shape), (C, i1 - i0, N))))
        pieces = mm_row_pieces(i1 - i0, N, C, mm_rows)
        st.passes += 1
        for jb in range(nslab):
            slab = b_slabs[jb] if b_slabs is not None else make_slab(jb)
            st.slabs += 1
            for (q, Bq) in ring_blocks(slab, layout, rows=(jb * RB, RB), dim=2):
                st.ring_steps += 1
                if q != layout.rank:
                    st.bytes_streamed += C * N * RB * elt
                v = Bq.shape[2]
                if i1 <= i0 or v == 0:
                    continue
                c0 = layout.bounds[q][0] + jb * RB
                for (T, (p0, p1)) in _tiles(A, i0, i1, Bq, pieces, C, N, st):
                    epilogue_fn(T, (p0, p1), (c0, c0 + v))
                    del T
            if b_slabs is None:
                del slab
        del A
    return st

def tile_writer(x_shard):

    def epilogue(T, rows: Tuple[int, int], cols: Tuple[int, int]) -> None:
        (i0, i1) = rows
        (c0, c1) = cols
        x_shard[i0:i1, c0:c1, :].copy_(T.permute(1, 2, 0))
    return epilogue

def trimul_outgoing(a_shard, b_shard, layout: Layout, epilogue_fn: Optional[Callable]=None, *, out=None, RA: Optional[int]=None, RB: Optional[int]=None, stats: Optional[ContractStats]=None):
    (R, N, C) = (int(a_shard.shape[0]), int(a_shard.shape[1]), int(a_shard.shape[2]))
    if tuple(b_shard.shape) != (R, N, C) or R != layout.R or N != layout.N:
        raise RowpairRefused(f'trimul_outgoing: a {tuple(a_shard.shape)} b {tuple(b_shard.shape)} vs layout R={layout.R} N={layout.N}')
    if epilogue_fn is None:
        if out is None:
            out = a_shard.new_empty((R, N, C))
        epilogue_fn = tile_writer(out)
    b_gemm = gemm_b_layout(b_shard)
    st = rowshard_outer_contract(lambda i0, i1: gemm_a_layout(a_shard[i0:i1]), b_gemm, layout, epilogue_fn, N=N, C=C, dtype=a_shard.dtype, device=a_shard.device, RA=RA, RB=RB, stats=stats)
    return (out, st)

def trimul_incoming(a_shard, b_shard, layout: Layout, epilogue_fn: Optional[Callable]=None, *, out=None, RA: Optional[int]=None, RB: Optional[int]=None, cache_b: bool=True, a2a_chunks: Optional[int]=None, stats: Optional[ContractStats]=None):
    (R, N, C) = (int(a_shard.shape[0]), int(a_shard.shape[1]), int(a_shard.shape[2]))
    if tuple(b_shard.shape) != (R, N, C) or R != layout.R or N != layout.N:
        raise RowpairRefused(f'trimul_incoming: a {tuple(a_shard.shape)} b {tuple(b_shard.shape)} vs layout R={layout.R} N={layout.N}')
    if epilogue_fn is None:
        if out is None:
            out = a_shard.new_empty((R, N, C))
        epilogue_fn = tile_writer(out)
    st = colshard_inner_contract(lambda c0, c1: a_shard[:, c0:c1, :], lambda c0, c1: b_shard[:, c0:c1, :], layout, epilogue_fn, N=N, C=C, dtype=a_shard.dtype, device=a_shard.device, RA=RA, RB=RB, cache_b=cache_b, a2a_chunks=a2a_chunks, stats=stats)
    return (out, st)

def trimul_dense(a, b, outgoing: bool):
    if outgoing:
        p = torch.matmul(a.permute(2, 0, 1), b.permute(2, 1, 0))
    else:
        p = torch.matmul(a.permute(2, 1, 0), b.permute(2, 0, 1))
    return p.permute(1, 2, 0)

class TriMulFns(object):

    def __init__(self, proj: Callable, out: Callable, gate: Optional[Callable], C_h: int):
        (self.proj, self.out, self.gate, self.C_h) = (proj, out, gate, int(C_h))
ENV_ABLOCK = 'ROWPAIR_TRIMUL_ABLOCK'
ABLOCK_WHOLE_FRAC = 0.8
ABLOCK_BLOCK_FRAC = 0.4
_AUTO_FREE: Dict[Tuple[str, int, int, int, int], Optional[int]] = {}
ABLOCK: Dict[str, object] = {'calls': 0, 'multipass_calls': 0, 'ra': None, 'passes': None, 'source': None, 'host': 'none', 'host_gib': 0.0, 'chunks': 0, 'pinned_gib': 0.0, 'd2h_bytes': 0, 'h2d_bytes': 0}
_MIRRORS: Dict[Tuple[str, int, int], object] = {}
_LEASED_SAID: Dict[Tuple[str, int, int], str] = {}
_MIRROR_LOCK = __import__('threading').Lock()

def ablock_auto_cap(Rmax: int, N: int, C: int, elt_bytes: int, free_bytes: Optional[int]) -> Tuple[int, str]:
    (Rmax, N, C, elt) = (max(1, int(Rmax)), int(N), int(C), int(elt_bytes))
    if free_bytes is None:
        return (Rmax, 'whole')
    row = N * C * elt
    if Rmax * row <= ABLOCK_WHOLE_FRAC * int(free_bytes):
        return (Rmax, 'whole')
    cap = int(ABLOCK_BLOCK_FRAC * int(free_bytes)) // (2 * row) // 128 * 128
    cap = max(128, cap)
    return (Rmax, 'whole') if cap >= Rmax else (cap, 'auto')

def ablock_rows(Rmax: int, RA: Optional[int]=None, *, N: Optional[int]=None, C: Optional[int]=None, elt_bytes: int=2, free_bytes: Optional[int]=None) -> Tuple[int, int, str]:
    Rmax = max(1, int(Rmax))
    if os.environ.get(ENV_ABLOCK, '').strip().lower() in ('0', 'off', 'false', 'no'):
        return (Rmax, 1, 'off')
    env = os.environ.get('ROWPAIR_TRIMUL_ROWS_A', '').strip()
    if RA is not None and int(RA) > 0:
        (cap, src) = (int(RA), 'fixed')
    elif env:
        try:
            cap = int(env)
        except ValueError:
            raise RowpairRefused(f'trimul_update_: ROWPAIR_TRIMUL_ROWS_A={env!r}: a row count is required') from None
        if cap < 1:
            raise RowpairRefused(f'trimul_update_: ROWPAIR_TRIMUL_ROWS_A={env!r}: must be >= 1')
        src = 'env'
    elif N is not None and C is not None:
        (cap, src) = ablock_auto_cap(Rmax, int(N), int(C), int(elt_bytes), free_bytes)
    else:
        (cap, src) = (Rmax, 'whole')
    cap = min(cap, Rmax)
    npass = -(-Rmax // cap)
    if npass == 1:
        return (Rmax, 1, src)
    ra = -(-Rmax // npass)
    ra16 = -(-ra // 16) * 16
    ra = ra16 if ra16 <= cap else ra
    return (ra, -(-Rmax // ra), src)

def require_ablock_agreement(layout: Layout, ra: int, passes: int, source: str, gather: Optional[Callable[[object], list]]=None) -> None:
    if gather is None:
        from .dist import comm as _comm, is_dist
        if not is_dist():
            return
        c = _comm()
        if not getattr(c, 'active', False) or int(getattr(c, 'P', 1)) <= 1:
            return
        gather = c.allgather_obj
    allv = gather((int(layout.rank), int(ra), int(passes), str(source)))
    if len({(int(v[1]), int(v[2])) for v in allv}) > 1:
        detail = '; '.join((f'rank {int(v[0])} ra={int(v[1])} passes={int(v[2])} src={v[3]}' for v in sorted(allv)))
        raise RowpairRefused(f'refused: trimul_ablock_ranks_differ: {detail} (RA must be ONE value on every rank: ROWPAIR_TRIMUL_ROWS_A or the same RA= argument; the schedule derives the passes from layout.Rmax)')

def describe_ablock() -> Dict[str, object]:
    d = dict(ABLOCK)
    if not d['calls']:
        d['words'] = 'ablock=idle'
    else:
        d['words'] = f"ablock=on ablock_ra={d['ra']} ablock_passes={d['passes']} ablock_src={d['source']} ablock_calls={d['multipass_calls']}/{d['calls']} ablock_host={d['host']} ablock_host_gib={d['host_gib']} ablock_chunks={d['chunks']}" + (f" ablock_host_slab={d['host_slab']}" if 'host_slab' in d else '')
    return d

def _say(log: Optional[Callable[[str], None]], text: str) -> None:
    if log is not None:
        log(text)
        return
    from ...report import emit
    emit('[rowpair] ' + text)

def host_mirror(z_shard, layout: Layout, log: Optional[Callable[[str], None]]=None):
    from .trunk import host_alloc, host_slab_lease, host_slab_mode, park_pool
    key = (str(z_shard.device), int(layout.rank), int(layout.P))
    nbytes = int(z_shard.numel()) * int(z_shard.element_size())
    if host_slab_mode() == 'lease':
        lease = host_slab_lease(z_shard.device, pin=bool(z_shard.is_cuda))
        (hc, where, _fallback, _pinned) = host_alloc(lease, z_shard, 'trimul row mirror', lambda m: _say(log, m))
        leased = bool(getattr(hc, 'leased', False))
        with _MIRROR_LOCK:
            said = ('lease' if leased else 'second') + ':' + str(where)
            first = _LEASED_SAID.get(key) != said
            _LEASED_SAID[key] = said
        ABLOCK.update(host=where, host_gib=round(nbytes / 2 ** 30, 3), chunks=hc.n_chunks, pinned_gib=round(hc.pinned_bytes / 2 ** 30, 3), host_slab='lease' if leased else 'second')
        record_schedule(trimul_ablock_host=where, trimul_ablock_host_gib=round(nbytes / 2 ** 30, 3), trimul_ablock_chunks=hc.n_chunks, trimul_ablock_pinned_gib=round(hc.pinned_bytes / 2 ** 30, 3), trimul_ablock_host_slab='lease' if leased else 'second')
        if first:
            _say(log, f"[trimul] row mirror {tuple(z_shard.shape)} {nbytes / 2 ** 30:.2f} GiB -> {where} chunks={hc.n_chunks} pinned_gib={hc.pinned_bytes / 2 ** 30:.2f} ({('LEASED host slab, per call' if leased else 'PRIVATE buffer: the host slab is held by ' + str(lease.holder))})")
        return hc
    with _MIRROR_LOCK:
        hc = _MIRRORS.get(key)
        if hc is not None and hc.nbytes >= nbytes and (not hc.released):
            return hc
        if hc is not None:
            hc.release()
        pool = park_pool(pin=bool(z_shard.is_cuda))
        (hc, where, _fallback, _pinned) = host_alloc(pool, z_shard, 'trimul row mirror', log)
        _MIRRORS[key] = hc
        ABLOCK.update(host=where, host_gib=round(nbytes / 2 ** 30, 3), chunks=hc.n_chunks, pinned_gib=round(hc.pinned_bytes / 2 ** 30, 3))
        record_schedule(trimul_ablock_host=where, trimul_ablock_host_gib=round(nbytes / 2 ** 30, 3), trimul_ablock_chunks=hc.n_chunks, trimul_ablock_pinned_gib=round(hc.pinned_bytes / 2 ** 30, 3))
        _say(log, f'[trimul] row mirror {tuple(z_shard.shape)} {nbytes / 2 ** 30:.2f} GiB -> {where} chunks={hc.n_chunks} pinned_gib={hc.pinned_bytes / 2 ** 30:.2f}')
        return hc

def host_mirror_bytes() -> Tuple[int, int, int]:
    with _MIRROR_LOCK:
        live = [hc for hc in _MIRRORS.values() if not hc.released]
        return (len(live), sum((int(hc.n_chunks) for hc in live)), sum((int(hc.pinned_bytes if hc.pinned else hc.alloc_bytes) for hc in live)))

def release_leased_mirror(mirror) -> bool:
    if mirror is None or getattr(mirror, 'released', True):
        return False
    with _MIRROR_LOCK:
        held = any((mirror is hc for hc in _MIRRORS.values()))
    if held:
        return False
    mirror.release()
    return True

def release_host_mirror() -> int:
    with _MIRROR_LOCK:
        n = 0
        for hc in _MIRRORS.values():
            hc.release()
            n += 1
        _MIRRORS.clear()
        return n

def pass_windows(layout: Layout, grid: List[List[Tuple[int, int]]], t: int, RA: int, p: int) -> List[Tuple[int, int]]:
    out = []
    for (q, g) in enumerate(grid):
        if t < len(g):
            (l0, l1) = g[t]
            (i0, i1) = (p * RA, (p + 1) * RA)
            if min(l1, i1) > max(l0, i0):
                out.append((layout.bounds[q][0] + l0, layout.bounds[q][0] + l1))
                continue
        out.append((0, 0))
    return out

def trimul_update_(fns: TriMulFns, z_shard, mask_shard, layout: Layout, *, outgoing: bool, add: bool=True, RB: Optional[int]=None, grid: Optional[str]=None, inplace_chunk: Optional[int]=None, mm_rows='auto', a2a_chunks: Optional[int]=None, RA: Optional[int]=None, stats: Optional[ContractStats]=None, log: Optional[Callable[[str], None]]=None):
    require_sharded(layout, 'trimul_update_')
    if inplace_chunk is None or int(inplace_chunk) < 1:
        raise RowpairRefused("trimul_update_: inplace_chunk (the engine's in-place triangle-multiplication column chunk) is required")
    (R, N, C_z) = (int(z_shard.shape[0]), int(z_shard.shape[1]), int(z_shard.shape[2]))
    if R != layout.R or N != layout.N or z_shard.dim() != 3:
        raise RowpairRefused(f'trimul_update_: z_shard {tuple(z_shard.shape)} vs layout R={layout.R} N={layout.N} ([R, N, C] expected)')
    if not z_shard.is_contiguous():
        raise RowpairRefused('trimul_update_: z_shard must be contiguous (it is written in place)')
    if mask_shard is None:
        mask_shard = z_shard.new_ones((R, N))
    if tuple(mask_shard.shape) != (R, N):
        raise RowpairRefused(f'trimul_update_: mask_shard {tuple(mask_shard.shape)} vs (R, N)=({R}, {N})')
    mask_u = mask_shard.unsqueeze(-1)
    C_h = int(fns.C_h)
    proj_into = getattr(fns, 'proj_into', None)
    tile_epilogue = getattr(fns, 'tile_epilogue', None)
    od = getattr(fns, 'operand_dtype', None)
    b_t = getattr(fns, 'b_transposed', None)
    served_dtype = od(z_shard) if callable(od) else od
    dtype = served_dtype or z_shard.dtype
    device = z_shard.device
    (RB_, sub_src) = _sub_rows(N, RB)
    (col_bounds, grid_word) = grid_bounds(N, grid, inplace_chunk)
    st = stats or ContractStats()
    record_schedule(trimul_sub_source=sub_src, trimul_grid_word=grid_word, trimul_inplace_chunk=int(inplace_chunk))
    (C_row, elt_row) = (int(z_shard.shape[-1]), int(torch.empty((), dtype=dtype).element_size()))
    akey = (str(device), int(N), int(layout.Rmax), C_row, elt_row)
    if akey not in _AUTO_FREE:
        _AUTO_FREE[akey] = agreed_free_bytes(device) if z_shard.is_cuda else None
    (RA_, npass, ra_src) = ablock_rows(layout.Rmax, RA, N=N, C=C_row, elt_bytes=elt_row, free_bytes=_AUTO_FREE[akey])
    if ra_src in ('fixed', 'env', 'auto'):
        require_ablock_agreement(layout, RA_, npass, ra_src)
    multipass = npass > 1
    if multipass and (not int(ABLOCK['multipass_calls'])):
        _say(log, f"[trimul] ablock schedule ra={RA_} passes={npass} src={ra_src} free_gib={(_AUTO_FREE.get(akey) or 0) / 2 ** 30:.1f} rank={layout.rank} R={layout.R} Rmax={layout.Rmax} N={int(z_shard.shape[-2])} ({('outgoing' if outgoing else 'incoming')}; z read-only, output row block + host row mirror)")
    record_schedule(trimul_ablock_ra=RA_, trimul_ablock_passes=npass, trimul_ablock_source=ra_src, trimul_ablock_free_gib=round((_AUTO_FREE.get(akey) or 0) / 2 ** 30, 1))
    ABLOCK.update(calls=int(ABLOCK['calls']) + 1, multipass_calls=int(ABLOCK['multipass_calls']) + int(multipass), ra=RA_, passes=npass, source=ra_src)
    r0 = layout.r0
    elt_z = int(z_shard.element_size())
    mirror = host_mirror(z_shard, layout, log) if multipass else None
    outblk = torch.empty((min(RA_, R), N, C_z), dtype=z_shard.dtype, device=device) if multipass else None
    cur = {'o0': 0}

    def zdst(i0, i1, c0, c1):
        blk = z_shard[i0:i1, c0:c1, :]
        if not multipass:
            return blk
        dst = outblk[i0 - cur['o0']:i1 - cur['o0'], c0:c1, :]
        dst.copy_(blk)
        return dst

    def epilogue(T, rows, cols):
        (i0, i1) = rows
        (c0, c1) = cols
        zb = zdst(i0, i1, c0, c1)
        if tile_epilogue is not None:
            if tile_epilogue(T, zb, add):
                return
            if served_dtype is not None and T.dtype != z_shard.dtype:
                T = T.to(z_shard.dtype)
        x = fns.out(T.permute(1, 2, 0))
        if fns.gate is not None:
            g = fns.gate(zb)
            x = x.mul_(g) if x.is_contiguous() else x * g
            del g
        if add:
            zb += x
        else:
            zb.copy_(x)
        del x

    def pass_hook(p, i0, i1):
        if multipass and i1 > i0:
            mirror.store_range(outblk[:i1 - i0], i0 * N * C_z * elt_z, non_blocking=True)
            ABLOCK['d2h_bytes'] = int(ABLOCK['d2h_bytes']) + (i1 - i0) * N * C_z * elt_z

    def proj_rows(dst, l0, l1, i0, i1, zsrc, msrc, m_u):
        (k0, k1) = (max(l0, i0), min(l1, i1))
        if k1 <= k0:
            return
        whole = (k0, k1) == (l0, l1)
        tgt = dst[:, k0 - i0:k1 - i0, :] if whole else torch.empty((C_h, l1 - l0, N), dtype=dtype, device=device)
        if proj_into is None or not proj_into(tgt, zsrc, msrc, True):
            tgt[...] = fns.proj(zsrc, m_u, True).permute(2, 0, 1)
        if not whole:
            dst[:, k0 - i0:k1 - i0, :] = tgt[:, k0 - l0:k1 - l0, :]
        del tgt
    if outgoing:

        def a_provider(i0, i1):
            A = torch.empty((C_h, i1 - i0, N), dtype=dtype, device=device)
            for (g0, g1) in layout.chunks(max(1, int(inplace_chunk))):
                (l0, l1) = (g0 - r0, g1 - r0)
                proj_rows(A, l0, l1, i0, i1, z_shard[l0:l1], mask_shard[l0:l1], mask_u[l0:l1])
            return A

        def b_provider(j0, j1):
            if proj_into is not None:
                plane = _b_plane(b_t, z_shard, C_h, j1 - j0, N, dtype, device)
                if proj_into(plane, z_shard[j0:j1], mask_shard[j0:j1], False):
                    return plane.transpose(1, 2)
                b = gemm_b_layout(fns.proj(z_shard[j0:j1], mask_u[j0:j1], False))
                return b.to(dtype) if served_dtype is not None else b
            return gemm_b_layout(fns.proj(z_shard[j0:j1], mask_u[j0:j1], False))

        def pass_hook_out(p, i0, i1):
            pass_hook(p, i0, i1)
            cur['o0'] = (p + 1) * RA_
        rowshard_outer_contract(a_provider, b_provider, layout, epilogue, N=N, C=C_h, dtype=dtype, device=device, RA=RA_, RB=RB_, stats=st, col_bounds=col_bounds, mm_rows=mm_rows, defer_pending_rows=not multipass, pass_hook=pass_hook_out)
    else:
        grid_ = slab_grid(layout, RB_, col_bounds)
        own = grid_[layout.rank]
        T_sub = max((len(g) for g in grid_))
        maskT_u = transpose_shards(mask_u.contiguous(), layout, chunks=a2a_chunks)
        held = {}

        def a_provider(i0, i1):
            A = torch.empty((C_h, i1 - i0, N), dtype=dtype, device=device)
            p = i0 // RA_
            for t in range(T_sub):
                wins = pass_windows(layout, grid_, t, RA_, p)
                if all((w1 <= w0 for (w0, w1) in wins)):
                    continue
                band = zT_band(z_shard, layout, wins)
                if band is not None:
                    (l0, l1) = own[t]
                    proj_rows(A, l0, l1, i0, i1, band, maskT_u[l0:l1, :, 0], maskT_u[l0:l1])
                del band
            return A

        def a_provider_ranked(i0, i1):
            return a_provider(i0, i1) if i1 > i0 else None

        def slab_hook(jb):
            if jb == 0 and cur.get('pending_pass') is not None:
                p = cur.pop('pending_pass')
                for t in range(T_sub):
                    wins = pass_windows(layout, grid_, t, RA_, p)
                    if all((w1 <= w0 for (w0, w1) in wins)):
                        continue
                    band = zT_band(z_shard, layout, wins)
                    del band
            held['band'] = zT_band(z_shard, layout, grid_windows(layout, grid_, jb))

        def b_provider(j0, j1):
            band = held.pop('band')
            if proj_into is not None:
                plane = _b_plane(b_t, z_shard, C_h, j1 - j0, N, dtype, device)
                if proj_into(plane, band, maskT_u[j0:j1, :, 0], False):
                    return plane.transpose(1, 2)
                b = gemm_b_layout(fns.proj(band, maskT_u[j0:j1], False))
                return b.to(dtype) if served_dtype is not None else b
            return gemm_b_layout(fns.proj(band, maskT_u[j0:j1], False))

        def pass_hook_in(p, i0, i1):
            pass_hook(p, i0, i1)
            cur['o0'] = (p + 1) * RA_
            if p + 1 < npass and min(R, (p + 2) * RA_) <= min(R, (p + 1) * RA_):
                cur['pending_pass'] = p + 1
        if min(R, RA_) <= 0:
            cur['pending_pass'] = 0
        rowshard_outer_contract(a_provider_ranked, b_provider, layout, epilogue, N=N, C=C_h, dtype=dtype, device=device, RA=RA_, RB=RB_, stats=st, col_bounds=col_bounds, mm_rows=mm_rows, defer_pending_rows=False, slab_hook=slab_hook, pass_hook=pass_hook_in)
        held.clear()
        del maskT_u
    if multipass:
        del outblk
        mirror.load_range(z_shard, 0, non_blocking=True)
        ABLOCK['h2d_bytes'] = int(ABLOCK['h2d_bytes']) + R * N * C_z * elt_z
        release_leased_mirror(mirror)
    st.mode = ('update:outgoing:' if outgoing else 'update:incoming:') + (st.mode or '')
    return z_shard
