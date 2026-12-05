from opt_core.oom import is_oom
import os, sys, ast, math
import torch
import torch.nn.functional as F
import ptx_transition_core as _TRC
try:
    import triton
    import triton.language as tl
    try:
        from triton.language.extra import libdevice as _ld
    except Exception:
        try:
            from triton.language.extra.cuda import libdevice as _ld
        except Exception:
            _ld = None
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _ld = None
    _HAS_TRITON = False
if _HAS_TRITON:
    _HAS_LD = tl.constexpr(_ld is not None)

    @triton.jit
    def _silu_mul_kernel(A, B, OUT, n_elem, BLOCK: tl.constexpr, ROUND_SILU: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elem
        a = tl.load(A + offs, mask=m, other=0.0)
        b = tl.load(B + offs, mask=m, other=0.0)
        af = a.to(tl.float32)
        if _HAS_LD:
            e = _ld.exp(-af)
        else:
            e = tl.exp(-af)
        sv = af / (1.0 + e)
        if ROUND_SILU:
            sv = sv.to(a.dtype).to(tl.float32)
        h = b.to(tl.float32) * sv
        tl.store(OUT + offs, h.to(a.dtype), mask=m)

    @triton.jit
    def _silu_mul_2d_kernel(A, B, OUT, NC, sa, sb, so, BLOCK_N: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        cb = tl.program_id(1)
        cols = cb * BLOCK_N + tl.arange(0, BLOCK_N)
        m = cols < NC
        a = tl.load(A + row * sa + cols, mask=m, other=0.0)
        b = tl.load(B + row * sb + cols, mask=m, other=0.0)
        af = a.to(tl.float32)
        if _HAS_LD:
            e = _ld.exp(-af)
        else:
            e = tl.exp(-af)
        sv = af / (1.0 + e)
        sv = sv.to(a.dtype).to(tl.float32)
        h = b.to(tl.float32) * sv
        tl.store(OUT + row * so + cols, h.to(a.dtype), mask=m)

    @triton.jit
    def _gate_out_kernel(O, G, OUT, J, H, D: tl.constexpr, so_i, so_h, so_j, sg_i, sg_j, BLOCK_J: tl.constexpr, HD_P2: tl.constexpr):
        i = tl.program_id(0).to(tl.int64)
        jb = tl.program_id(1)
        js = jb * BLOCK_J + tl.arange(0, BLOCK_J).to(tl.int64)
        c = tl.arange(0, HD_P2)
        h = c // D
        d = c - h * D
        jm = js < J
        cm = c < H * D
        m2 = jm[:, None] & cm[None, :]
        o_off = i * so_i + h[None, :].to(tl.int64) * so_h + js[:, None] * so_j + d[None, :]
        g_off = i * sg_i + js[:, None] * sg_j + c[None, :]
        o = tl.load(O + o_off, mask=m2, other=0.0)
        g = tl.load(G + g_off, mask=m2, other=0.0)
        gf = g.to(tl.float32)
        if _HAS_LD:
            e = _ld.exp(-gf)
        else:
            e = tl.exp(-gf)
        sg = (1.0 / (1.0 + e)).to(g.dtype).to(tl.float32)
        r = o.to(tl.float32) * sg
        out_off = (i * J + js[:, None]) * (H * D) + c[None, :]
        tl.store(OUT + out_off, r.to(o.dtype), mask=m2)

    @triton.jit
    def _gate_out_kernel2(O, G, OUT, J, so_i, so_h, so_j, sg_i, sg_j, H: tl.constexpr, D: tl.constexpr, BLOCK_J: tl.constexpr):
        i = tl.program_id(0).to(tl.int64)
        jb = tl.program_id(1)
        js = jb * BLOCK_J + tl.arange(0, BLOCK_J).to(tl.int64)
        d = tl.arange(0, D)
        jm = js < J
        for h in tl.static_range(H):
            o = tl.load(O + i * so_i + h * so_h + js[:, None] * so_j + d[None, :], mask=jm[:, None], other=0.0)
            g = tl.load(G + i * sg_i + js[:, None] * sg_j + h * D + d[None, :], mask=jm[:, None], other=0.0)
            gf = g.to(tl.float32)
            if _HAS_LD:
                e = _ld.exp(-gf)
            else:
                e = tl.exp(-gf)
            sg = (1.0 / (1.0 + e)).to(g.dtype).to(tl.float32)
            r = o.to(tl.float32) * sg
            tl.store(OUT + (i * J + js[:, None]) * (H * D) + h * D + d[None, :], r.to(o.dtype), mask=jm[:, None])

    @triton.jit
    def _bgemm_kernel(A, B, C, M, N, K, s_ab, s_am, s_ak, s_bb, s_bk, s_bn, s_cb, s_cm, s_cn, LAYOUT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr):
        pid = tl.program_id(0)
        bid = tl.program_id(1).to(tl.int64)
        num_m = tl.cdiv(M, BM)
        num_n = tl.cdiv(N, BN)
        num_in_group = GROUP * num_n
        group_id = pid // num_in_group
        first_m = group_id * GROUP
        gsz = min(num_m - first_m, GROUP)
        pid_m = first_m + pid % num_in_group % gsz
        pid_n = pid % num_in_group // gsz
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        A += bid * s_ab
        B += bid * s_bb
        C += bid * s_cb
        a_ptrs = A + (rm[:, None] * s_am + rk[None, :] * s_ak)
        b_ptrs = B + (rk[:, None] * s_bk + rn[None, :] * s_bn)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        mm = rm < M
        nn = rn < N
        for k0 in range(0, K, BK):
            km = k0 + rk < K
            a = tl.load(a_ptrs, mask=mm[:, None] & km[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=km[:, None] & nn[None, :], other=0.0)
            acc = tl.dot(a, b, acc)
            a_ptrs += BK * s_ak
            b_ptrs += BK * s_bk
        c_ptrs = C + rm[:, None] * s_cm + rn[None, :] * s_cn
        tl.store(c_ptrs, acc.to(C.dtype.element_ty), mask=mm[:, None] & nn[None, :])

    @triton.jit
    def _swap_mid_copy(X, Y, I, J, C, sxb, sxi, sxj, syb, syi, syj, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
        pid = tl.program_id(0)
        b = tl.program_id(1)
        r = pid.to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        n_rows = I.to(tl.int64) * J
        rm = r < n_rows
        j = r // I
        i = r - j * I
        xoff = b.to(tl.int64) * sxb + i * sxi + j * sxj
        yoff = b.to(tl.int64) * syb + i * syi + j * syj
        for c0 in range(0, C, BLOCK_C):
            cc = c0 + tl.arange(0, BLOCK_C)
            cm = cc < C
            m2 = rm[:, None] & cm[None, :]
            v = tl.load(X + xoff[:, None] + cc[None, :], mask=m2)
            tl.store(Y + yoff[:, None] + cc[None, :], v, mask=m2)
_STATS = {'t1_calls': 0, 't1_fallback': 0, 't2_calls': 0, 't2_mode': None, 't1_mode': None, 'applied': []}
_ARCH = {}

def gpu_arch(device=None) -> str:
    idx = torch.device(device).index if device is not None and torch.device(device).index is not None else torch.cuda.current_device()
    a = _ARCH.get(idx)
    if a is None:
        (mj, mn) = torch.cuda.get_device_capability(idx)
        a = {(8, 0): 'sm80', (8, 6): 'sm86', (8, 9): 'sm89', (9, 0): 'sm90', (10, 0): 'sm100', (12, 0): 'sm120'}.get((mj, mn), f'sm{mj}{mn}')
        _ARCH[idx] = a
    return a
_ARCH_VERIFIED_BLK2 = {'sm90'}
_TRIATT_MIN_TOKENS = {}
try:
    _cells_path = os.environ.get('FPF_CELLS_JSON') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'CELLS.json')
    if os.path.exists(_cells_path):
        import json as _json
        _CELLS = _json.load(open(_cells_path))
        try:
            import triton as _tr
            _tv = '.'.join(_tr.__version__.split('.')[:2])
            _ov = (_CELLS.get('by_triton') or {}).get(_tv)
            if _ov:
                if 'blk2_arch' in _ov:
                    _CELLS['blk2_arch'] = list(_ov['blk2_arch'])
                print(f'[FPF] CELLS.json: triton {_tv} overlay applied ({sorted((k for k in _ov))})', file=sys.stderr, flush=True)
        except Exception as _e:
            print(f'[FPF] CELLS.json: triton overlay skipped: {_e!r}', file=sys.stderr, flush=True)
        _ARCH_VERIFIED_BLK2 |= set(_CELLS.get('blk2_arch', []))
        _TRIATT_MIN_TOKENS.update({str(_a): int(_v) for (_a, _v) in (_CELLS.get('blk2_triatt_min_tokens') or {}).items() if int(_v) > 0})
        try:
            from opt_core.attn import pair_fused as _PFC
            try:
                import triton as _trc
                _tvc = '.'.join(_trc.__version__.split('.')[:2])
            except Exception:
                _tvc = '*'
            _ARCHW = {'8.0': 'sm80', '9.0': 'sm90', '10.0': 'sm100', '10.3': 'sm103', '12.0': 'sm120'}
            for (_sec, _var, _kf) in (('prologue', 'v3', lambda a: (256, 256, a)), ('epilogue', 'v2', lambda a: (256, 8, 32, a))):
                _rows = {}
                for (_ccw, _aw) in _ARCHW.items():
                    _dc = _PFC.lookup_cell('fpf', _sec, (256, 8, 32), variant=_var, stack=(_ccw, _tvc))
                    if _dc.row is not None and str(_dc.served_by).startswith(_ccw + '|') and isinstance(_dc.row.get('cfg'), dict):
                        _rows[str(_kf(_aw))] = dict(_dc.row['cfg'])
                if _rows:
                    _CELLS[_sec] = {**_rows, **(_CELLS.get(_sec) or {})}
            print(f"[FPF] CELLS: prologue/epilogue cells from opt_core.attn.pair_fused rows (triton {_tvc}): prologue={sorted(_CELLS.get('prologue', {}))} epilogue={sorted(_CELLS.get('epilogue', {}))}", file=sys.stderr, flush=True)
        except Exception as _e:
            print(f'[FPF] CELLS: provider prologue/epilogue rows not read ({_e!r}); the carried kernels keep their built-in cells', file=sys.stderr, flush=True)
        for (_mod, _attr) in (('fpf_triatt_pro.prologue', 'PINNED_CONFIG'), ('fpf_triatt_epi.epilogue', 'PINNED_CONFIG')):
            _tab = _CELLS.get(_mod.split('.')[-1].replace('prologue', 'prologue').split('_')[-1], None) or _CELLS.get(_mod, None)
            if _tab:
                try:
                    import importlib as _il
                    _m = _il.import_module(_mod)
                    _T = getattr(_m, _attr)
                    for (_k, _cfg) in _tab.items():
                        _key = tuple(ast.literal_eval(_k)) if isinstance(_k, str) else tuple(_k)
                        _T[_key] = _cfg
                except Exception as _e:
                    print(f'[FPF] CELLS.json: could not merge cells for {_mod}: {_e!r}', file=sys.stderr, flush=True)
        print(f'[FPF] CELLS.json loaded: blk2_arch={sorted(_ARCH_VERIFIED_BLK2)}' + (f' blk2_triatt_min_tokens={dict(sorted(_TRIATT_MIN_TOKENS.items()))}' if _TRIATT_MIN_TOKENS else ''), file=sys.stderr, flush=True)
except Exception as _e:
    print(f'[FPF] CELLS.json ignored: {_e!r}', file=sys.stderr, flush=True)
_ONCE = set()

def _say_once(key, line):
    if key not in _ONCE:
        _ONCE.add(key)
        print(line, flush=True)
        _STATS.setdefault('portability_lines', []).append(line)

def _triatt_below_floor(z):
    if not _TRIATT_MIN_TOKENS:
        return False
    arch = gpu_arch(z.device)
    floor = _TRIATT_MIN_TOKENS.get(arch, 0)
    if not floor:
        return False
    _STATS['blk2_triatt_min_tokens'] = floor
    _STATS.setdefault('blk_triatt_below_tokens', 0)
    n = int(z.shape[-2])
    if n >= floor:
        return False
    _STATS['blk_triatt_below_tokens'] += 1
    if ('triatt_floor', arch) not in _ONCE:
        _ONCE.add(('triatt_floor', arch))
        line = f"[FPF] BLK: fused tri-attention statement -> stock tri-attention statement below {floor} tokens on gpu_arch={arch} (first such call N_token={n}; the fused statement's bitwise measurement on this arch starts at the floor: CELLS.json blk2_triatt_min_tokens; exact by construction, counted as blk_triatt_below_tokens)"
        print(line, flush=True)
        _STATS.setdefault('triatt_floor_lines', []).append(line)
    return True

def report():
    try:
        import sys as _s
        _lnc = _s.modules.get('protenix_ptx_ln_core')
        if _lnc is not None and _lnc.report()['installed']:
            _STATS['ln_core'] = _lnc.report()
            print(_lnc.summary_line(), file=sys.stderr, flush=True)
    except Exception as _e:
        _STATS['ln_core_err'] = repr(_e)
    try:
        _STATS['xl'] = _xl_ledger()
        print('[FPF] XLMEM ' + ' '.join((f'{k}={v}' for (k, v) in _STATS['xl'].items())), file=sys.stderr, flush=True)
    except Exception as _e:
        _STATS['xl_err'] = repr(_e)
    try:
        import sys as _s
        m = _s.modules.get('ptx_trimul_routes')
        if m is not None:
            _STATS['trimul_routes'] = m.report()
        e = _s.modules.get('fpf_triatt_epi.epilogue')
        if e is not None:
            _STATS['fpf_epi_stats'] = dict(getattr(e, '_STATS', {}))
        p = _s.modules.get('fpf_triatt_pro.prologue')
        if p is not None:
            _STATS['fpf_pro_stats'] = dict(getattr(p, 'STATS', getattr(p, '_STATS', {})) or {})
    except Exception as _e:
        _STATS['report_err'] = repr(_e)
    try:
        _SN = sys.modules.get('fpf_smalln')
        if _SN is None:
            raise LookupError('fpf_smalln not loaded')
        _c = getattr(_SN, 'COUNTS', {}) or {}
        _STATS['blk_att_served'] = {'k2b': _c.get('att_k2b_calls'), 'cueq': _c.get('att_cueq_calls'), 'routed_to_tier2_branch': _STATS.get('blk_att_k2b_routed', 0)}
        print(f"[FPF] attention core: routed_to_tier2_branch={_STATS.get('blk_att_k2b_routed', 0)} served k2b={_c.get('att_k2b_calls')} cueq={_c.get('att_cueq_calls')} (routed = entered the Tier-2 branch of the block core; served = kernel actually executed after fpf_smalln's size/cell gate)", file=sys.stderr, flush=True)
    except Exception:
        if _STATS.get('blk_att_k2b_routed'):
            _STATS['blk_att_served'] = {'k2b': _STATS.get('blk_att_k2b_routed'), 'cueq': None, 'routed_to_tier2_branch': _STATS.get('blk_att_k2b_routed'), 'note': 'fpf_smalln absent: routed == served'}
    try:
        if _DXA_REPORT is not None:
            _STATS['dit_attn_exact'] = _DXA_REPORT()
    except Exception as _e:
        _STATS['dit_attn_exact'] = {'report_error': repr(_e)}
    try:
        if _TXA_REPORT is not None:
            _STATS['triatt_exact'] = _TXA_REPORT()
    except Exception as _e:
        _STATS['triatt_exact'] = {'report_error': repr(_e)}
    try:
        _STATS['transition_core'] = _TRC.report()
    except Exception as _e:
        _STATS['transition_core'] = {'report_error': repr(_e)}
    return dict(_STATS)
_CAT_OK = {}

def catgemm_exact(key, fused_parts, stock_fn):
    ok = _CAT_OK.get(key)
    if ok is None:
        if os.environ.get('PTX_CATGEMM_GUARD', '1') == '0':
            ok = True
        else:
            ref = stock_fn()
            ok = all((torch.equal(f, r) for (f, r) in zip(fused_parts, ref)))
            _CAT_LAST[key] = ref
            _STATS.setdefault('catgemm_guard', {})[str(key)] = bool(ok)
        _CAT_OK[key] = ok
    return ok
_CAT_LAST = {}
_T1_KERNEL = None

def _build_t1_kernel():
    global _T1_KERNEL
    assert _HAS_TRITON, 'triton not available'
    _T1_KERNEL = _silu_mul_kernel

def silu_mul_(a, b):
    assert a.is_contiguous() and b.is_contiguous() and (a.shape == b.shape) and (a.dtype == b.dtype)
    n = a.numel()
    BLOCK = 2048
    grid = ((n + BLOCK - 1) // BLOCK,)
    _T1_KERNEL[grid](a, b, a, n, BLOCK=BLOCK, ROUND_SILU=True, num_warps=8)
    return a

def _apply_t1(mode):
    import protenix.model.modules.primitives as PR
    _build_t1_kernel()
    _orig_forward = PR.Transition.forward

    def forward(self, x):
        if not (x.is_cuda and x.dtype in (torch.bfloat16, torch.float16, torch.float32)):
            _STATS['t1_fallback'] += 1
            return _orig_forward(self, x)
        _STATS['t1_calls'] += 1
        return _t1_forward_body(self, x)
    PR.Transition.forward = forward
    _STATS['t1_mode'] = mode
    _STATS['applied'].append(f'T1:{mode}')

def _t1_forward_body(self, x):
    other_dims = x.shape[:-1]
    dim_size = x.shape[-1]
    size = x.shape[-2]
    x = x.reshape(-1, dim_size)
    chunk_num = 1 if size < 3200 else 8
    chunks = torch.chunk(x, chunk_num, dim=-2)
    outputs = torch.empty((x.shape[0], self.c_in), dtype=x.dtype, device=x.device)
    start = 0
    mode = _STATS.get('t1_mode')
    for chunk in chunks:
        y = self.layernorm1(chunk)
        if mode == 'fused' and _HAS_TRITON:
            a = self.linear_no_bias_a(y)
            b = self.linear_no_bias_b(y)
            del y
            if a.dtype not in (torch.bfloat16, torch.float16) or not a.is_contiguous() or (not b.is_contiguous()):
                a = F.silu(a, True)
                b *= a
                h = b
            else:
                h = silu_mul_(a, b)
            del b
            h = self.linear_no_bias(h)
            outputs[start:start + h.shape[0]] = h
            start += h.shape[0]
            del a, h
            continue
        if mode == 'dual':
            W = _t1_cat_weight(self)
            ab = F.linear(y, W)
            nc = W.shape[0] // 2
            a = ab[:, :nc]
            b = ab[:, nc:]
            key = ('T1', y.shape[0], y.shape[1], nc, str(ab.dtype))
            if not catgemm_exact(key, (a, b), lambda : (self.linear_no_bias_a(y), self.linear_no_bias_b(y))):
                _STATS['t1_dual_fallback'] = _STATS.get('t1_dual_fallback', 0) + 1
                a = self.linear_no_bias_a(y) if key not in _CAT_LAST else _CAT_LAST[key][0]
                b = self.linear_no_bias_b(y) if key not in _CAT_LAST else _CAT_LAST[key][1]
                _CAT_LAST.pop(key, None)
                del y, ab
                if a.dtype not in (torch.bfloat16, torch.float16):
                    a = F.silu(a, True)
                    b *= a
                    h = b
                else:
                    h = silu_mul_(a, b)
            else:
                _CAT_LAST.pop(key, None)
                del y
                if ab.dtype in (torch.bfloat16, torch.float16):
                    h = torch.empty((ab.shape[0], nc), dtype=ab.dtype, device=ab.device)
                    silu_mul_strided(a, b, h)
                else:
                    h = F.silu(a) * b
                del ab
            del a, b
        else:
            a = self.linear_no_bias_a(y)
            b = self.linear_no_bias_b(y)
            del y
            if a.dtype not in (torch.bfloat16, torch.float16) or not a.is_contiguous() or (not b.is_contiguous()):
                a = F.silu(a, True)
                b *= a
                h = b
            else:
                h = silu_mul_(a, b)
            del a, b
        h = self.linear_no_bias(h)
        outputs[start:start + h.shape[0]] = h
        start += h.shape[0]
        del h
    outputs = outputs.reshape(*other_dims, self.c_in)
    return outputs
_T1_WCACHE = {}

def _t1_cat_weight(self):
    key = id(self)
    W = _T1_WCACHE.get(key)
    wa = self.linear_no_bias_a.weight
    if W is None or W.device != wa.device or W.dtype != wa.dtype:
        W = torch.cat([wa, self.linear_no_bias_b.weight], 0).detach().contiguous()
        _T1_WCACHE[key] = W
    return W

def silu_mul_strided(a, b, out):
    (M, NC) = out.shape
    assert a.stride(1) == 1 and b.stride(1) == 1 and out.is_contiguous()
    BLOCK_N = triton_next_pow2(NC) if NC <= 2048 else 1024
    grid = (M, (NC + BLOCK_N - 1) // BLOCK_N)
    _silu_mul_2d_kernel[grid](a, b, out, NC, a.stride(0), b.stride(0), out.stride(0), BLOCK_N=BLOCK_N, num_warps=4)
    return out

def _apply_t2(mode):
    import protenix.model.triangular.layers as TL
    _orig_prep = TL.Attention._prep_qkv
    _cache = {}

    def _prep_qkv(self, q_x, kv_x, apply_scale=True):
        if apply_scale or q_x is not kv_x or mode == 'view':
            if mode == 'view':
                _STATS['t2_calls'] += 1
            return _orig_prep(self, q_x, kv_x, apply_scale=apply_scale)
        (H, D) = (self.no_heads, self.c_hidden)
        _STATS['t2_calls'] += 1
        if mode == 'samegemm':
            q = self.linear_q(q_x)
            k = self.linear_k(kv_x)
            v = self.linear_v(kv_x)
            q = q.view(q.shape[:-1] + (H, -1)).transpose(-2, -3).contiguous()
            k = k.view(k.shape[:-1] + (H, -1)).transpose(-2, -3).contiguous()
            v = v.view(v.shape[:-1] + (H, -1)).transpose(-2, -3).contiguous()
            return (q, k, v)
        if mode in ('fused', 'fusedg'):
            gmode = mode == 'fusedg' and self.linear_g is not None
            key = id(self)
            W = _cache.get(key)
            if W is None or W.device != q_x.device:
                ws = [self.linear_q.weight, self.linear_k.weight, self.linear_v.weight] + ([self.linear_g.weight] if gmode else [])
                W = torch.cat(ws, 0).detach()
                _cache[key] = W
            y = F.linear(q_x, W)
            HD = H * D
            if gmode:
                key = ('T2g', tuple(q_x.shape), HD, str(y.dtype))
                if not catgemm_exact(key, (y[..., :HD], y[..., HD:2 * HD], y[..., 2 * HD:3 * HD], y[..., 3 * HD:]), lambda : (self.linear_q(q_x), self.linear_k(kv_x), self.linear_v(kv_x), self.linear_g(q_x))):
                    _STATS['t2_fused_fallback'] = _STATS.get('t2_fused_fallback', 0) + 1
                    _CAT_LAST.pop(key, None)
                    del y
                    q = self.linear_q(q_x)
                    k = self.linear_k(kv_x)
                    v = self.linear_v(kv_x)
                    q = q.view(q.shape[:-1] + (H, -1)).transpose(-2, -3).contiguous()
                    k = k.view(k.shape[:-1] + (H, -1)).transpose(-2, -3).contiguous()
                    v = v.view(v.shape[:-1] + (H, -1)).transpose(-2, -3).contiguous()
                    return (q, k, v)
                _CAT_LAST.pop(key, None)
                self._t2g_gate = y[..., 3 * HD:]
                y3 = y[..., :3 * HD].unflatten(-1, (3, H, D))
                nd = y3.dim()
                perm = [nd - 3] + list(range(nd - 4)) + [nd - 2, nd - 4, nd - 1]
                y3 = y3.permute(*perm).contiguous()
                return (y3[0], y3[1], y3[2])
            key = ('T2', tuple(q_x.shape), HD, str(y.dtype))
            if not catgemm_exact(key, (y[..., :HD], y[..., HD:2 * HD], y[..., 2 * HD:]), lambda : (self.linear_q(q_x), self.linear_k(kv_x), self.linear_v(kv_x))):
                _STATS['t2_fused_fallback'] = _STATS.get('t2_fused_fallback', 0) + 1
                _CAT_LAST.pop(key, None)
                del y
                q = self.linear_q(q_x)
                k = self.linear_k(kv_x)
                v = self.linear_v(kv_x)
                q = q.view(q.shape[:-1] + (H, -1)).transpose(-2, -3).contiguous()
                k = k.view(k.shape[:-1] + (H, -1)).transpose(-2, -3).contiguous()
                v = v.view(v.shape[:-1] + (H, -1)).transpose(-2, -3).contiguous()
                return (q, k, v)
            _CAT_LAST.pop(key, None)
            y = y.view(y.shape[:-1] + (3, H, D))
            nd = y.dim()
            perm = [nd - 3] + list(range(nd - 4)) + [nd - 2, nd - 4, nd - 1]
            y = y.permute(*perm).contiguous()
            (q, k, v) = (y[0], y[1], y[2])
            return (q, k, v)
        raise ValueError(mode)
    TL.Attention._prep_qkv = _prep_qkv
    _STATS['t2_mode'] = mode
    _STATS['applied'].append(f'T2:{mode}')
_T2B_KERNEL = None

def _build_t2b_kernel():
    global _T2B_KERNEL
    assert _HAS_TRITON, 'triton not available'
    _T2B_KERNEL = _swap_mid_copy

def swap_mid_contiguous(x):
    if _T2B_KERNEL is None or not x.is_cuda or x.dim() < 3 or (x.stride(-1) != 1):
        return x.transpose(-2, -3).contiguous()
    lead = x.shape[:-3]
    (I, J, C) = (x.shape[-3], x.shape[-2], x.shape[-1])
    xb = x.reshape((-1, I, J, C)) if len(lead) != 1 else x
    if xb.dim() == 3:
        xb = xb.unsqueeze(0)
    if xb.data_ptr() != x.data_ptr() and len(lead) > 1:
        return x.transpose(-2, -3).contiguous()
    B = xb.shape[0]
    y = torch.empty((B, J, I, C), dtype=x.dtype, device=x.device)
    BLOCK_R = 16
    BLOCK_C = min(256, triton_next_pow2(C))
    grid = ((I * J + BLOCK_R - 1) // BLOCK_R, B)
    _T2B_KERNEL[grid](xb, y, I, J, C, xb.stride(0), xb.stride(1), xb.stride(2), y.stride(0), y.stride(2), y.stride(1), BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C, num_warps=4)
    return y.reshape(tuple(lead) + (J, I, C))

def triton_next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p

def _apply_t2b(mode):
    import protenix.model.modules.pairformer as PF
    _build_t2b_kernel()
    _orig = PF.PairformerBlock.forward
    import types
    from protenix.model.modules.fused_ops import dropout_add_rowwise

    def forward(self, s, z, pair_mask, triangle_multiplicative='torch', triangle_attention='torch', inplace_safe=False, chunk_size=None):
        if not inplace_safe:
            return _orig(self, s, z, pair_mask, triangle_multiplicative=triangle_multiplicative, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size)
        _STATS['zt_calls'] = _STATS.get('zt_calls', 0) + 1
        z = self.tri_mul_out(z, mask=pair_mask, inplace_safe=inplace_safe, _add_with_inplace=True, triangle_multiplicative=triangle_multiplicative)
        z = self.tri_mul_in(z, mask=pair_mask, inplace_safe=inplace_safe, _add_with_inplace=True, triangle_multiplicative=triangle_multiplicative)
        z += self.tri_att_start(z, mask=pair_mask, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size)
        z = swap_mid_contiguous(z)
        z += self.tri_att_end(z, mask=pair_mask.transpose(-1, -2) if pair_mask is not None else None, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size)
        z = swap_mid_contiguous(z)
        z += self.pair_transition(z)
        if self.c_s > 0:
            s = s + self.attention_pair_bias(a=s, s=None, z=z)
            s = s + self.single_transition(s)
        return (s, z)
    PF.PairformerBlock.forward = forward
    _STATS['zt_mode'] = mode
    _STATS['applied'].append(f'ZT:{mode}')

def bgemm_tri(A, Bm):
    (b, M, K) = A.shape
    N = Bm.shape[2]
    C = torch.empty((b, M, N), dtype=A.dtype, device=A.device)
    grid = lambda META: (triton.cdiv(M, META['BM']) * triton.cdiv(N, META['BN']), b)
    LAYOUT = int(A.stride(2) == 1) * 2 + int(Bm.stride(2) == 1)
    _bgemm_kernel[grid](A, Bm, C, M, N, K, A.stride(0), A.stride(1), A.stride(2), Bm.stride(0), Bm.stride(1), Bm.stride(2), C.stride(0), C.stride(1), C.stride(2), LAYOUT=LAYOUT)
    return C

def _apply_t5(mode):
    import importlib, sys as _sys
    importlib.import_module('cuequivariance_ops_torch.triangle_multiplicative_update')
    TMU = _sys.modules['cuequivariance_ops_torch.triangle_multiplicative_update']
    assert hasattr(TMU, '_tri_mul_update') and hasattr(TMU, 'torch'), 'unexpected cuequivariance_ops_torch layout'
    _orig_einsum = torch.einsum

    def _einsum_hook(eq, *ops):
        if len(ops) == 2 and eq in ('dbik,dbjk->dbij', 'dbki,dbkj->dbij') and (ops[0].dim() == 4):
            (a, b) = ops
            _STATS['t5_calls'] = _STATS.get('t5_calls', 0) + 1
            (c, B, N, K) = a.shape if eq == 'dbik,dbjk->dbij' else (a.shape[0], a.shape[1], a.shape[3], a.shape[2])
            A = a.reshape(c * B, a.shape[2], a.shape[3])
            Bm = b.reshape(c * B, b.shape[2], b.shape[3])
            if mode == 'bmm':
                if eq == 'dbik,dbjk->dbij':
                    x = torch.bmm(A, Bm.transpose(1, 2))
                else:
                    x = torch.bmm(A.transpose(1, 2), Bm)
                return x.view(c, B, x.shape[1], x.shape[2])
            elif mode in ('pad', 'padk'):
                if a.dtype in (torch.bfloat16, torch.float16):
                    N_i = A.shape[1] if eq == 'dbik,dbjk->dbij' else A.shape[2]
                    K = A.shape[2] if eq == 'dbik,dbjk->dbij' else A.shape[1]
                    if K % 8 == 0 and (mode == 'padk' or N_i % 8 == 0):
                        return _orig_einsum(eq, *ops)
                    PM = int(os.environ.get('PTX_T5_PADMULT', '8'))
                    Kp = (K + PM - 1) // PM * PM
                    cB = A.shape[0]
                    if mode == 'padk':
                        if eq == 'dbik,dbjk->dbij':
                            Ap = F.pad(A, (0, Kp - K))
                            Bp = F.pad(Bm, (0, Kp - K))
                            x = torch.bmm(Ap, Bp.transpose(1, 2))
                        else:
                            Ap = F.pad(A, (0, 0, 0, Kp - K))
                            Bp = F.pad(Bm, (0, 0, 0, Kp - K))
                            x = torch.bmm(Ap.transpose(1, 2), Bp)
                        _STATS['t5_pad_calls'] = _STATS.get('t5_pad_calls', 0) + 1
                        return x.view(c, B, x.shape[1], x.shape[2])
                    else:
                        Np = (N_i + PM - 1) // PM * PM
                        Ap = F.pad(A, (0, Kp - K if eq == 'dbik,dbjk->dbij' else Np - N_i, 0, Np - N_i if eq == 'dbik,dbjk->dbij' else Kp - K))
                        Bp = F.pad(Bm, (0, Kp - K if eq == 'dbik,dbjk->dbij' else Np - N_i, 0, Np - N_i if eq == 'dbik,dbjk->dbij' else Kp - K))
                        if eq == 'dbik,dbjk->dbij':
                            x = torch.bmm(Ap, Bp.transpose(1, 2))
                        else:
                            x = torch.bmm(Ap.transpose(1, 2), Bp)
                        x = x[:, :N_i, :N_i].contiguous()
                        _STATS['t5_pad_calls'] = _STATS.get('t5_pad_calls', 0) + 1
                        return x.view(c, B, N_i, N_i)
            elif mode == 'tri':
                if a.dtype in (torch.bfloat16, torch.float16):
                    if eq == 'dbik,dbjk->dbij':
                        x = bgemm_tri(A, Bm.transpose(1, 2))
                    else:
                        x = bgemm_tri(A.transpose(1, 2), Bm)
                    return x.view(c, B, x.shape[1], x.shape[2])
        return _orig_einsum(eq, *ops)
    TMU.torch = _TorchProxy(torch, einsum=_einsum_hook)
    _STATS['t5_mode'] = mode
    _STATS.setdefault('t5_calls', 0)
    _STATS.setdefault('t5_pad_calls', 0)
    _STATS['applied'].append(f'T5:{mode}')

class _TorchProxy:

    def __init__(self, mod, **over):
        object.__setattr__(self, '_mod', mod)
        object.__setattr__(self, '_over', over)

    def __getattr__(self, name):
        over = object.__getattribute__(self, '_over')
        if name in over:
            return over[name]
        return getattr(object.__getattribute__(self, '_mod'), name)

def _apply_og(mode):
    import protenix.model.triangular.layers as TL
    from protenix.model.utils import flatten_final_dims
    _orig_wrap = TL.Attention._wrap_up

    def _wrap_up(self, o, q_x):
        if self.linear_g is None or o.dim() != 4 or o.dtype not in (torch.bfloat16, torch.float16) or (not o.transpose(-2, -3).is_contiguous()) or (q_x.dim() != 3):
            _STATS['og_fallback'] = _STATS.get('og_fallback', 0) + 1
            return _orig_wrap(self, o, q_x)
        _STATS['og_calls'] = _STATS.get('og_calls', 0) + 1
        (I, J, H, D) = o.shape
        g_pre = getattr(self, '_t2g_gate', None)
        if g_pre is not None and g_pre.shape[-1] == H * D and (tuple(g_pre.shape[:-1]) == tuple(q_x.shape[:-1])) and (g_pre.dtype == o.dtype):
            g_lin = g_pre
            self._t2g_gate = None
            _STATS['og_gate_from_t2g'] = _STATS.get('og_gate_from_t2g', 0) + 1
        else:
            g_lin = self.linear_g(q_x)
        if g_lin.dtype != o.dtype or g_lin.stride(-1) != 1:
            _STATS['og_fallback'] = _STATS.get('og_fallback', 0) + 1
            return _orig_wrap(self, o, q_x)
        ob = o.transpose(-2, -3)
        out = torch.empty((I, J, H * D), dtype=o.dtype, device=o.device)
        BLOCK_J = 8
        grid = (I, (J + BLOCK_J - 1) // BLOCK_J)
        if mode == 'fuse2':
            BJ2 = 64 if J >= 512 else 32
            _gate_out_kernel2[I, (J + BJ2 - 1) // BJ2](ob, g_lin, out, J, ob.stride(0), ob.stride(1), ob.stride(2), g_lin.stride(0), g_lin.stride(1), H=H, D=D, BLOCK_J=BJ2, num_warps=4)
        else:
            _gate_out_kernel[grid](ob, g_lin, out, J, H, D, ob.stride(0), ob.stride(1), ob.stride(2), g_lin.stride(0), g_lin.stride(1), BLOCK_J=BLOCK_J, HD_P2=triton_next_pow2(H * D), num_warps=4)
        return self.linear_o(out)
    TL.Attention._wrap_up = _wrap_up
    _STATS['og_mode'] = mode
    _STATS['applied'].append(f'OG:{mode}')
_SM100F_STATE = {'decided': False, 'build_exposed': False, 'why': '', 'printed': False}

def _cueq_build_has_sm100f() -> bool:
    st = _SM100F_STATE
    if st['decided']:
        return st['build_exposed']
    st['decided'] = True
    ovr = os.environ.get('PTX_SM100F_GUARD', '')
    try:
        cc = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
    except Exception:
        cc = (0, 0)
    if ovr == '0':
        st.update(build_exposed=False, why='PTX_SM100F_GUARD=0 (guard disabled by user)')
        return False
    if ovr == '1':
        st.update(build_exposed=True, why='PTX_SM100F_GUARD=1 (forced)')
        return True
    if cc[0] != 10:
        st.update(build_exposed=False, why=f'cc={tuple(cc)} (not 10.x)')
        return False
    why = []
    exposed = None
    try:
        import importlib.metadata as _md
        names = [d.metadata['Name'] for d in _md.distributions() if (d.metadata['Name'] or '').lower().startswith('cuequivariance')]
        why.append('dists=' + ','.join(sorted(set(names)))[:120])
        if any(('cu13' in n.lower() for n in names)):
            exposed = True
        elif any(('cu12' in n.lower() or 'cu11' in n.lower() for n in names)):
            exposed = False
    except Exception as e:
        why.append(f'dist-probe:{e!r}'[:80])
    if exposed is None:
        try:
            import cuequivariance_ops_torch as _cot
            syms = [a for a in dir(_cot) if 'sm100' in a.lower()]
            try:
                import cuequivariance_ops as _co
                syms += [a for a in dir(_co) if 'sm100' in a.lower()]
            except Exception:
                pass
            if syms:
                exposed = True
                why.append('symbols=' + ','.join(syms)[:80])
        except Exception as e:
            why.append(f'ops-probe:{e!r}'[:60])
    if exposed is None:
        exposed = True
        why.append('undetermined on cc 10.x -> treated as exposed (fail towards stock mask)')
    st.update(build_exposed=bool(exposed), why='; '.join(why))
    return st['build_exposed']

def _cueq_sm100f_exposed(n_kv: int) -> bool:
    ex = _cueq_build_has_sm100f() and int(n_kv) % 8 == 0
    st = _SM100F_STATE
    if not st['printed'] and (ex or (st['build_exposed'] and (not st['printed']))):
        st['printed'] = True
        print(f"[FPF] NOMASK exactness guard: cuEq sm100f-capable build on cc 10.x ({st['why']}) -> stock bool mask passed at N%8==0 (first such N={int(n_kv)}: {('MASK' if ex else 'None')})", flush=True)
        _STATS['sm100f_guard'] = dict(st)
    if ex:
        _STATS['sm100f_guard_masked_calls'] = _STATS.get('sm100f_guard_masked_calls', 0) + 1
    return ex

def _stock_true_mask(q, n_q_rows: int, n_kv: int):
    lead = q.shape[:-4]
    return torch.ones(tuple(lead) + (int(n_q_rows), 1, 1, int(n_kv)), dtype=torch.bool, device=q.device)

def _apply_nomask():
    import math as _math
    import protenix.model.triangular.triangular as TT
    import protenix.model.triangular.layers as TL
    from protenix.model.utils import permute_final_dims
    if os.environ.get('PF_TRIATTN', '').strip():
        _STATS['applied'].append('NM:skipped(flash tri-att patch set)')
        return
    _orig_tt = TT.TriangleAttention.forward
    _orig_att = TL.Attention.forward

    def tt_forward(self, x, mask=None, chunk_size=None, triangle_attention='torch', inplace_safe=False):
        if mask is not None or triangle_attention != 'cuequivariance' or chunk_size is not None or (x.shape[-2] <= 16):
            return _orig_tt(self, x, mask=mask, chunk_size=chunk_size, triangle_attention=triangle_attention, inplace_safe=inplace_safe)
        _STATS['nm_calls'] = _STATS.get('nm_calls', 0) + 1
        if not self.starting:
            x = x.transpose(-2, -3)
        x = self.layer_norm(x)
        triangle_bias = permute_final_dims(self.linear(x), (2, 0, 1)).unsqueeze(-4)
        x = self.mha(q_x=x, kv_x=x, biases=[None, triangle_bias], triangle_attention=triangle_attention)
        if not self.starting:
            x = x.transpose(-2, -3)
        return x

    def att_forward(self, q_x, kv_x, biases=None, triangle_attention='torch'):
        if triangle_attention == 'cuequivariance' and biases is not None and (len(biases) == 2) and (biases[0] is None):
            (q, k, v) = self._prep_qkv(q_x, kv_x, apply_scale=False)
            scale = 1.0 / _math.sqrt(self.c_hidden)
            o = TL.cuequivariance_triangular_attn(q, k, v, biases[1].float(), _stock_true_mask(q, q.shape[-4], k.shape[-2]) if _cueq_sm100f_exposed(k.shape[-2]) else None, scale)[0]
            o = o.transpose(-2, -3)
            return self._wrap_up(o, q_x)
        return _orig_att(self, q_x, kv_x, biases=biases, triangle_attention=triangle_attention)
    TT.TriangleAttention.forward = tt_forward
    TL.Attention.forward = att_forward
    _STATS.setdefault('nm_calls', 0)
    _STATS['applied'].append('NM:1')

def _apply_blk():
    import protenix.model.modules.pairformer as PF
    try:
        from fpf_triatt_epi.epilogue import fn_block_residual as _epi_block
    except Exception as e:
        _STATS['applied'].append(f'BLK:unavailable({e!r})')
        return
    _orig = PF.PairformerBlock.forward

    def blk_forward(self, s, z, pair_mask=None, triangle_multiplicative='torch', triangle_attention='torch', inplace_safe=False, chunk_size=None):
        if not inplace_safe or triangle_attention != 'cuequivariance' or pair_mask is not None or (chunk_size is not None) or (z.dtype != torch.bfloat16) or (z.shape[-2] <= 16) or self.training:
            _STATS['blk_fallback'] = _STATS.get('blk_fallback', 0) + 1
            return _orig(self, s, z, pair_mask=pair_mask, triangle_multiplicative=triangle_multiplicative, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size)
        if int(self.tri_att_start.c_in) != 256 or int(self.tri_att_start.mha.no_heads) != 8:
            _STATS['blk_fallback_c'] = _STATS.get('blk_fallback_c', 0) + 1
            return _orig(self, s, z, pair_mask=pair_mask, triangle_multiplicative=triangle_multiplicative, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size)
        z = self.tri_mul_out(z, mask=pair_mask, inplace_safe=inplace_safe, _add_with_inplace=True, triangle_multiplicative=triangle_multiplicative)
        z = self.tri_mul_in(z, mask=pair_mask, inplace_safe=inplace_safe, _add_with_inplace=True, triangle_multiplicative=triangle_multiplicative)
        _epi_block(self.tri_att_start, z, ending=False, mask=None, triangle_attention=triangle_attention)
        _epi_block(self.tri_att_end, z, ending=True, mask=None, triangle_attention=triangle_attention)
        if os.environ.get('PTX_BLK_TRANS', 'fusion') == 'fusion':
            z = _TRC.block_pair_transition(self.pair_transition, z)
        else:
            z += self.pair_transition(z)
        _STATS['blk_calls'] = _STATS.get('blk_calls', 0) + 1
        if self.c_s > 0:
            s = s + self.attention_pair_bias(a=s, s=None, z=z)
            s = s + self.single_transition(s)
            return (s, z)
        return (s, z)
    PF.PairformerBlock.forward = blk_forward
    _STATS['applied'].append('BLK:1' + '+transition_core')
_BLK_ATT = {}
_T_MIN_TOK = 0 if os.environ.get('FPF_SMALLN', '0') not in ('', '0') else int(os.environ.get('PTX_T_MIN_TOKENS', '0') or 0)
_BLK_ATT_MIN_TOK = int(os.environ.get('PTX_BLK_ATT_MIN_TOKENS', '0') or 0) or _T_MIN_TOK
_T_CERT_MAX = 1775
_T_MAX_TOK = int(os.environ.get('PTX_T_MAX_TOKENS', '0') or 0)

def _t_ceiling(n, what):
    if _T_MAX_TOK and n > _T_MAX_TOK:
        _STATS['t_gated_large_' + what] = _STATS.get('t_gated_large_' + what, 0) + 1
        _say_once('tmax_' + what, f'[FPF] ARM=T: N={n} > PTX_T_MAX_TOKENS={_T_MAX_TOK} -> {what} routed to the exact E sub-path')
        return True
    if n > _T_CERT_MAX:
        _STATS['t_unverified_at_n_' + what] = _STATS.get('t_unverified_at_n_' + what, 0) + 1
        _say_once('tcert_' + what, f'[FPF] ARM=T: N={n} above op-tested max {_T_CERT_MAX} tok — Tier-2 kernel {what} serving UNTESTED-AT-N (set PTX_T_MAX_TOKENS={_T_CERT_MAX} to route it to the exact path above that)')
    return False

def _blk_core_att(n):
    att = _BLK_ATT.get('fn')
    if att is not None and (n < _BLK_ATT_MIN_TOK or _t_ceiling(int(n), 'K2B')):
        _STATS['blk_att_gated_small'] = _STATS.get('blk_att_gated_small', 0) + 1
        return None
    if getattr(att, '_fpf_pad8_marker', False):
        return None
    return att
_BLK_CHUNKED = os.environ.get('PTX_BLK_CHUNKED', '0')
_XL_MODEL = {'base_gb': 4.0, 'full_gb_at_ref': 45.0, 'ref_ntok': 1981, 'headroom': 0.85}

def _xl_auto(name, default='0'):
    v = (os.environ.get(name, default) or '0').strip().lower()
    if v in ('0', 'off', ''):
        return 0
    if v != 'auto':
        return int(v)
    try:
        tot = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 2 ** 30
        n = _XL_MODEL['ref_ntok'] * math.sqrt(max(0.0, _XL_MODEL['headroom'] * tot - _XL_MODEL['base_gb']) / _XL_MODEL['full_gb_at_ref'])
        n = max(1024, int(n // 128) * 128)
        if tot <= 90.0:
            n = min(n, 2299)
        return n
    except Exception:
        return 0
_XL_CHUNK_TOK = _xl_auto('PTX_FPF_CHUNK_TOK')
_XL_PAD8_MAX = _xl_auto('PTX_XL_PAD8_MAX_TOK')
_XL_CHUNK_MODE = (os.environ.get('PTX_FPF_CHUNK_MODE', 'stock') or 'stock').strip().lower()
_XL_MEM = {'lean_k2b_chunks': 0, 'lean_cueq_chunks': 0, 'max_ntok': 0, 'lean_triatt_stmts': 0, 'lean_prologue_calls': 0, 'pad8_skipped_gt_max': 0, 'chunk_mode': _XL_CHUNK_MODE}

def _xl_lean(z):
    n = int(z.shape[-2])
    if n > _XL_MEM['max_ntok']:
        _XL_MEM['max_ntok'] = n
    return _XL_CHUNK_TOK > 0 and n > _XL_CHUNK_TOK and (_XL_CHUNK_MODE != 'prologue')

def _xl_lean_prologue(n):
    return _XL_CHUNK_TOK > 0 and int(n) > _XL_CHUNK_TOK and (_XL_CHUNK_MODE == 'prologue')

def _xl_ledger():
    n = _XL_MEM['max_ntok']
    gb = 2 ** 30
    d = dict(_XL_MEM, chunk_tok=_XL_CHUNK_TOK, pad8_max_tok=_XL_PAD8_MAX, alloc_conf=os.environ.get('PYTORCH_CUDA_ALLOC_CONF'), est_fused_prologue_transient_gb=round(4 * n * n * 256 * 2 / gb, 2), est_pad8_copies_gb=round((3 * ((n + 7) // 8 * 8) ** 2 * 128 * 2 + 4 * ((n + 7) // 8 * 8) ** 2 * 4) / gb, 2) if n % 8 else 0.0, lean_active=bool(_XL_CHUNK_TOK and n > _XL_CHUNK_TOK), pad8_off_by_max=bool(_XL_PAD8_MAX and n > _XL_PAD8_MAX))
    try:
        d['torch_max_allocated_gb'] = round(torch.cuda.max_memory_allocated() / gb, 2)
        d['torch_max_reserved_gb'] = round(torch.cuda.max_memory_reserved() / gb, 2)
        (fr, tot) = torch.cuda.mem_get_info()
        d['device_total_gb'] = round(tot / gb, 1)
    except Exception:
        pass
    return d
_BLK_LN = os.environ.get('PTX_BLK_LN', 'stock')
if _BLK_LN not in ('stock', 'welford', 'fused'):
    _BLK_LN = 'stock'
_BLK_LN_FMA = tuple((x.strip() == '1' for x in (os.environ.get('FPF_BLK_LN_FMA', '1,1,1') + ',1,1').split(',')[:3]))
_BLK_LN_SCOPE = os.environ.get('PTX_BLK_LN_SCOPE', 'both')

def _blk_ln_mode(module, x, ending):
    if _BLK_LN == 'stock' or (_BLK_LN_SCOPE == 'ending' and (not ending)) or (_BLK_LN == 'welford' and x.shape[-1] != 256):
        return ('stock', module.layer_norm(x))
    _STATS['blk_ln_' + _BLK_LN] = _STATS.get('blk_ln_' + _BLK_LN, 0) + 1
    return (_BLK_LN, None)
_BLK_PADDED = int(os.environ.get('PTX_BLK_PADDED', '0') or 0)
_BLK_PADDED_ASSERT = os.environ.get('PTX_BLK_PADDED_ASSERT', '0') == '1'
_BLK_ATT_META = {'kv_pad': 1, 'bias_pad_fill': None, 'wants_kv_len': False, 'name': 'cueq', 'label': 'EXACT', 'refused_exc': (), 'raw': None, 'min_tokens': 512}
_PAD_BUFS = {}
_PAD_STATS_KEYS = ('blk_att_padded_calls', 'blk_att_padded_provider_refused', 'blk_att_padded_bufs')

def _pad8_marker(*a, **k):
    raise RuntimeError('pad8 marker called')
_pad8_marker._fpf_pad8_marker = True

def _padded_bufs(module, N: int, H: int, D: int, HD: int, dev, fill):
    P = (N + _BLK_PADDED - 1) // _BLK_PADDED * _BLK_PADDED
    key = (P, int(H), int(D), int(HD), str(dev))
    b = _PAD_BUFS.get(key)
    _capturing = bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    if b is None or b['N'] != N or b['fill'] != fill or _capturing:
        if b is None:
            if _capturing:
                _STATS['blk_att_padded_alloc_during_capture'] = _STATS.get('blk_att_padded_alloc_during_capture', 0) + 1
            b = {'q': torch.zeros((P, H, P, D), dtype=torch.bfloat16, device=dev), 'k': torch.zeros((P, H, P, D), dtype=torch.bfloat16, device=dev), 'v': torch.zeros((P, H, P, D), dtype=torch.bfloat16, device=dev), 'bias': torch.zeros((1, H, P, P), dtype=torch.float32, device=dev), 'g': torch.zeros((P, P, HD), dtype=torch.bfloat16, device=dev), 'P': P, 'N': None, 'fill': None}
            b['bytes'] = sum((t.numel() * t.element_size() for t in (b['q'], b['k'], b['v'], b['bias'], b['g'])))
            _STATS['blk_att_padded_bufs'] = _STATS.get('blk_att_padded_bufs', 0) + 1
            _STATS['blk_att_padded_buf_bytes'] = _STATS.get('blk_att_padded_buf_bytes', 0) + b['bytes']
            nP = len({k[0] for k in _PAD_BUFS} | {P})
            assert _STATS['blk_att_padded_bufs'] <= nP * 2, f"padded buffer sets {_STATS['blk_att_padded_bufs']} exceed 2 x distinct P ({nP})"
            if _STATS['blk_att_padded_bufs'] <= 3 or os.environ.get('FPF_VERBOSE'):
                print(f"[FPF] padded buffers: new shared set P={P} (H={H},D={D}) {b['bytes'] / 2 ** 20:.0f} MiB; sets={_STATS['blk_att_padded_bufs']} total={_STATS['blk_att_padded_buf_bytes'] / 2 ** 30:.2f} GiB", flush=True)
        else:
            for t in (b['q'], b['k'], b['v'], b['g']):
                t.zero_()
            b['bias'].zero_()
            _STATS['blk_att_padded_rezero'] = _STATS.get('blk_att_padded_rezero', 0) + 1
        if fill is not None and N < P:
            b['bias'][..., N:] = float(fill)
        b['bias']._fpf_padfilled = True
        b['bias']._fpf_zeroed = True
        for t in (b['q'], b['k'], b['v']):
            t._fpf_zeroed = True
        b['N'] = N
        b['fill'] = fill
        _PAD_BUFS[key] = b
    return b

def _triatt_block_pro_epi(module, z, ending, epi_block_kernel, prologue, get_cache, chunk_size=None):
    import protenix.model.triangular.layers as TL
    x = z.transpose(-2, -3) if ending else z
    (_lnm, x_ln) = _blk_ln_mode(module, x, ending)
    att = _BLK_ATT.get('fn')
    if att is not None and (x.shape[-2] < _BLK_ATT_MIN_TOK or _t_ceiling(int(x.shape[-2]), 'K2B')):
        att = None
        _STATS['blk_att_gated_small'] = _STATS.get('blk_att_gated_small', 0) + 1
    _rawp = _BLK_ATT_META.get('raw')
    _att_is_marker = getattr(att, '_fpf_pad8_marker', False)
    if _rawp is not None and _XL_PAD8_MAX > 0 and _BLK_ATT_META.get('only_unaligned') and (int(x.shape[-2]) > _XL_PAD8_MAX):
        _rawp = None
        _XL_MEM['pad8_skipped_gt_max'] += 1
    if att is not None and _rawp is not None and (_BLK_PADDED > 1) and (_BLK_ATT_META.get('kv_pad', 1) > 1) and (x.dim() == 3) and (not (_BLK_ATT_META.get('only_unaligned') and int(x.shape[-2]) % 8 == 0)) and (int(x.shape[-2]) >= max(int(_BLK_ATT_META.get('min_tokens', 0) or 0), int(_BLK_ATT_MIN_TOK or 0), int(os.environ.get('FPF_SMALLN_K2B_MIN_TOKENS', '0') or 0))):
        from fpf_triatt_pro.prologue import triatt_prologue_padded as _pro_pad
        if torch.cuda.is_current_stream_capturing() and _BLK_ATT_META.get('only_unaligned'):
            _pw = getattr(_rawp, '__self__', None)
            _STATS['blk_att_padded_calls_in_capture'] = _STATS.get('blk_att_padded_calls_in_capture', 0) + 1
        N = int(x.shape[-2])
        Hh = module.mha.num_heads if hasattr(module.mha, 'num_heads') else module.mha.linear_q.weight.shape[0] // module.mha.c_hidden
        Dd = module.mha.c_hidden
        bufs = _padded_bufs(module, N, Hh, Dd, Hh * Dd, z.device, _BLK_ATT_META.get('bias_pad_fill'))
        (qP, kP, vP, gv, bP) = _pro_pad(module, x if x_ln is None else x_ln, bufs, ending=False, ln_mode=_lnm, x_ln=x_ln, fma_flags=_BLK_LN_FMA)
        scale = 1.0 / math.sqrt(module.mha.c_hidden)
        cch = getattr(module, '_fpf_cache', None)
        if cch is None:
            cch = {}
            module._fpf_cache = cch
        ns = cch.setdefault('trunk2', {})
        wo16 = ns.get('wo16')
        if wo16 is None or wo16.device != z.device:
            wo16 = module.mha.linear_o.weight.detach().to(torch.bfloat16).contiguous()
            ns['wo16'] = wo16
        cch.setdefault('wo16', wo16)
        P = bufs['P']
        rngs = [(0, N)] if chunk_size is None or _BLK_CHUNKED == 'unchunked' else [(i0, min(N, i0 + int(chunk_size))) for i0 in range(0, N, int(chunk_size))]
        try:
            for (i0, i1) in rngs:
                full = i0 == 0 and i1 == N and (len(rngs) == 1)
                q5 = (qP if full else qP[i0:i1]).unsqueeze(0)
                k5 = (kP if full else kP[i0:i1]).unsqueeze(0)
                v5 = (vP if full else vP[i0:i1]).unsqueeze(0)
                if _BLK_PADDED_ASSERT and P > N:
                    assert bool(torch.isfinite(kP[:, :, N:]).all()) and bool(torch.isfinite(vP[:, :, N:]).all()) and bool(torch.isfinite(kP[N:]).all()) and bool(torch.isfinite(vP[N:]).all()), 'padded K/V pad slice not finite'
                    assert float(kP[:, :, N:].abs().max()) == 0.0 and float(vP[:, :, N:].abs().max()) == 0.0, 'padded K/V pad columns not zero'
                    _STATS['blk_att_padded_assert_checks'] = _STATS.get('blk_att_padded_assert_checks', 0) + 1
                o = _rawp(q5, k5, v5, bP, mask=None, scale=scale, kv_len=N, q_len=N if full else i1 - i0)
                o = o[0] if isinstance(o, (tuple, list)) else o
                if o.dim() == 5:
                    assert o.shape[0] == 1, f'provider output leading dim {tuple(o.shape)}'
                    o = o[0]
                ov = o[:N if full else i1 - i0, :, :N, :]
                assert ov.stride(-1) == 1, 'provider output last-dim stride must be 1'
                zr = (z[:, i0:i1] if ending else z[i0:i1]) if not full else z
                epi_block_kernel(ov, gv[i0:i1] if not full else gv, wo16, zr, ending=bool(ending), residual=True)
                del o, ov
            _STATS['blk_att_padded_calls'] = _STATS.get('blk_att_padded_calls', 0) + 1
            return z
        except _BLK_ATT_META.get('refused_exc', ()) as _e:
            _STATS['blk_att_padded_provider_refused'] = _STATS.get('blk_att_padded_provider_refused', 0) + 1
            rs = _STATS.setdefault('blk_att_padded_refusals', {})
            k_ = repr(_e)[:60]
            rs[k_] = rs.get(k_, 0) + 1
            pass
    if _att_is_marker:
        att = None
    if chunk_size is not None and _xl_lean_prologue(x.shape[-2]):
        att_lean = None if _att_is_marker else att
        _kw = {'fma_flags': _BLK_LN_FMA} if _lnm == 'welford' else {}
        xin = x if x_ln is None else x_ln
        NI = int(x.shape[-3]) if x.dim() == 3 else int(x.shape[0])
        NI = int(xin.shape[0])
        rngs = [(i0, min(NI, i0 + int(chunk_size))) for i0 in range(0, NI, int(chunk_size))]
        parts = []
        for (i0, i1) in rngs:
            _o = prologue(module, xin[i0:i1], ending=False, ln_mode=_lnm, x_ln=x_ln[i0:i1] if x_ln is not None else None, **_kw)
            parts.append(_o[4])
            del _o
        bias = torch.cat(parts, dim=1).contiguous()
        del parts
        b4 = bias.unsqueeze(0)
        scale = 1.0 / math.sqrt(module.mha.c_hidden)
        cch = getattr(module, '_fpf_cache', None)
        if cch is None:
            cch = {}
            module._fpf_cache = cch
        ns = cch.setdefault('trunk2', {})
        wo16 = ns.get('wo16')
        if wo16 is None or wo16.device != z.device:
            wo16 = module.mha.linear_o.weight.detach().to(torch.bfloat16).contiguous()
            ns['wo16'] = wo16
        cch.setdefault('wo16', wo16)
        for (i0, i1) in rngs:
            (q, k, v, g, _b) = prologue(module, xin[i0:i1], ending=False, ln_mode=_lnm, x_ln=x_ln[i0:i1] if x_ln is not None else None, **_kw)
            del _b
            if att_lean is None:
                o_r = TL.cuequivariance_triangular_attn(q, k, v, b4, _stock_true_mask(q, i1 - i0, k.shape[-2]) if _cueq_sm100f_exposed(k.shape[-2]) else None, scale)
                _XL_MEM['lean_cueq_chunks'] += 1
            else:
                o_r = att_lean(*(t if t.dim() == 5 else t.unsqueeze(0) for t in (q, k, v)), b4, mask=None, scale=scale)
                _XL_MEM['lean_k2b_chunks'] += 1
                _STATS['blk_att_k2b_routed'] = _STATS.get('blk_att_k2b_routed', 0) + 1
                _STATS['blk_att_k2b_calls'] = _STATS['blk_att_k2b_routed']
            o_r = o_r[0] if isinstance(o_r, (tuple, list)) else o_r
            if o_r.dim() == 5:
                assert o_r.shape[0] == 1, f'attention output leading dim {o_r.shape}'
                o_r = o_r[0]
            assert o_r.dim() == 4 and o_r.shape[0] == i1 - i0 and (o_r.shape[1] == q.shape[-3]), f'lean-prologue attention output layout {tuple(o_r.shape)} rows {i0}:{i1}'
            zr = z[:, i0:i1] if ending else z[i0:i1]
            epi_block_kernel(o_r, g, wo16, zr, ending=bool(ending), residual=True)
            del o_r, q, k, v, g
        del bias, b4
        _XL_MEM['lean_prologue_calls'] += 1
        _STATS['blk2_tri_chunked_calls'] = _STATS.get('blk2_tri_chunked_calls', 0) + 1
        _STATS['blk2_tri_chunks'] = _STATS.get('blk2_tri_chunks', 0) + len(rngs)
        return z
    (q, k, v, g, bias) = prologue(module, x if x_ln is None else x_ln, ending=False, ln_mode=_lnm, x_ln=x_ln, **{'fma_flags': _BLK_LN_FMA} if _lnm == 'welford' else {})
    scale = 1.0 / math.sqrt(module.mha.c_hidden)
    if chunk_size is not None and (not (_BLK_CHUNKED == 'k2b' and att is not None)):
        if att is not None:
            _STATS['blk_att_chunked_cueq_instead_of_k2b'] = _STATS.get('blk_att_chunked_cueq_instead_of_k2b', 0) + 1
        cch = getattr(module, '_fpf_cache', None)
        if cch is None:
            cch = {}
            module._fpf_cache = cch
        ns = cch.setdefault('trunk2', {})
        wo16 = ns.get('wo16')
        if wo16 is None or wo16.device != z.device:
            wo16 = module.mha.linear_o.weight.detach().to(torch.bfloat16).contiguous()
            ns['wo16'] = wo16
        cch.setdefault('wo16', wo16)
        NI = q.shape[0]
        b4 = bias.unsqueeze(0)
        if _BLK_CHUNKED == 'unchunked':
            rngs = [(0, NI)]
        else:
            rngs = [(i0, min(NI, i0 + int(chunk_size))) for i0 in range(0, NI, int(chunk_size))]
        for (i0, i1) in rngs:
            o_r = TL.cuequivariance_triangular_attn(q[i0:i1], k[i0:i1], v[i0:i1], b4, _stock_true_mask(q[i0:i1], i1 - i0, k.shape[-2]) if _cueq_sm100f_exposed(k.shape[-2]) else None, scale)
            o_r = o_r[0] if isinstance(o_r, (tuple, list)) else o_r
            if o_r.dim() == 5:
                assert o_r.shape[0] == 1, f'attention output leading dim {o_r.shape}'
                o_r = o_r[0]
            assert o_r.dim() == 4 and o_r.shape[0] == i1 - i0 and (o_r.shape[1] == q.shape[-3]), f'chunked attention output layout {tuple(o_r.shape)} rows {i0}:{i1}'
            zr = z[:, i0:i1] if ending else z[i0:i1]
            epi_block_kernel(o_r, g[i0:i1], wo16, zr, ending=bool(ending), residual=True)
            del o_r
        _STATS['blk2_tri_chunked_calls'] = _STATS.get('blk2_tri_chunked_calls', 0) + 1
        _STATS['blk2_tri_chunks'] = _STATS.get('blk2_tri_chunks', 0) + len(rngs)
        return z
    if att is None:
        o = TL.cuequivariance_triangular_attn(q, k, v, bias.unsqueeze(0), _stock_true_mask(q, q.shape[-4], k.shape[-2]) if _cueq_sm100f_exposed(k.shape[-2]) else None, scale)
    else:
        (q5, k5, v5) = (t if t.dim() == 5 else t.unsqueeze(0) for t in (q, k, v))
        o = att(q5, k5, v5, bias.unsqueeze(0) if bias.dim() == 3 else bias, mask=None, scale=scale)
        _STATS['blk_att_k2b_routed'] = _STATS.get('blk_att_k2b_routed', 0) + 1
        _STATS['blk_att_k2b_calls'] = _STATS['blk_att_k2b_routed']
    o = o[0] if isinstance(o, (tuple, list)) else o
    if o.dim() == 5:
        assert o.shape[0] == 1, f'attention output leading dim {o.shape}'
        o = o[0]
    assert o.dim() == 4 and o.shape[0] == q.shape[-4] and (o.shape[1] == q.shape[-3]), f'attention output layout {tuple(o.shape)} vs q {tuple(q.shape)}'
    cch = getattr(module, '_fpf_cache', None)
    if cch is None:
        cch = {}
        module._fpf_cache = cch
    ns = cch.setdefault('trunk2', {})
    wo16 = ns.get('wo16')
    if wo16 is None or wo16.device != z.device:
        wo16 = module.mha.linear_o.weight.detach().to(torch.bfloat16).contiguous()
        ns['wo16'] = wo16
    cch.setdefault('wo16', wo16)
    epi_block_kernel(o, g, wo16, z, ending=bool(ending), residual=True)
    return z
_BLK2_TRI_OK = {'v': True}

def _blk2_triatt_or_stock(module, z, ending, epi_k, pro, gc, triangle_attention, inplace_safe, chunk_size):
    try:
        _triatt_block_pro_epi(module, z, ending, epi_k, pro, gc, chunk_size=chunk_size if _BLK_CHUNKED not in ('', '0') else None)
        return
    except (KeyError, NotImplementedError, AssertionError, RuntimeError) as e:
        if _STATS.get('blk2_tri_calls', 0) > 0 and (not isinstance(e, (KeyError, NotImplementedError))):
            raise
        _BLK2_TRI_OK['v'] = False
        _STATS['blk2_tri_stock_fallback'] = repr(e)[:200]
        _say_once(('blk2tri', gpu_arch(z.device)), f'BLK2: tri-att prologue/epilogue -> stock on gpu_arch={gpu_arch(z.device)} ({type(e).__name__}: {str(e)[:90]})')
    x = z.transpose(-2, -3) if ending else z
    u = module(x, mask=None, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size)
    z += u.transpose(-2, -3) if ending else u

def _apply_blk2():
    if os.environ.get('PTX_GLUE_V2', '0') not in ('', '0'):
        try:
            import fpf_glue_v2 as _GL2
            _GL2.install(verbose=True)
            _st = _GL2.stats() if hasattr(_GL2, 'stats') else {}
            _STATS['applied'].append('GLUE_V2:' + ('on(' + ','.join(sorted(_st.get('patched', []) or [])) + ')' if (_st.get('installed') if isinstance(_st, dict) else True) else f"refused({_st.get('why', '')})"))
            _STATS['glue_v2'] = _GL2._STATE.get('calls') if hasattr(_GL2, '_STATE') else _st
        except Exception as _e:
            _STATS['applied'].append(f'GLUE_V2:unavailable({_e!r})'[:160])
            print(f'[FPF] PTX_GLUE_V2 unavailable -> shipped kernels: {_e!r}', file=sys.stderr, flush=True)
    _mk_tokens = [x.strip() for x in os.environ.get('PTX_MK_PF', '').split(',') if x.strip()]
    _mk_for_mkpf = list(_mk_tokens)
    if _mk_for_mkpf and ','.join(_mk_for_mkpf) not in ('', '0'):
        try:
            import fpf_mkpf as _MK
            _mk_env_saved = os.environ.get('PTX_MK_PF')
            os.environ['PTX_MK_PF'] = ','.join(_mk_for_mkpf)
            try:
                _mkst = _MK.install(verbose=True) or {}
            finally:
                os.environ['PTX_MK_PF'] = _mk_env_saved
            _mkst = _MK.stats() if hasattr(_MK, 'stats') else _mkst
            _mkS = getattr(_MK, '_STATE', {}) or {}
            _mkc = _mkS.get('cells') or {}
            _STATS['applied'].append('MK_PF:on(' + ','.join(sorted(_mkst.get('levers') or _mkst.get('patched') or [])) + f",arith={os.environ.get('FPF_MKPF_LN') or _mkc.get('ln_arith')},class={str(_mkc.get('class', '?')).split(' ')[0]},cells={_mkS.get('why')},rebound={_mkS.get('rebound_closure_cells')})")
            _STATS['mkpf'] = getattr(_MK, '_STATE', {}).get('calls')
            print(f"[FPF] PTX_MK_PF={os.environ.get('PTX_MK_PF')} -> fpf_mkpf installed: {_mkst.get('levers') or _mkst.get('patched')} arith={_mkc.get('ln_arith')} class={_mkc.get('class')} cells={_mkS.get('why')} (EXACT only with welford cells; two-pass cells are TIER-2, opt-in, gated at PTX_T_MIN_TOKENS)", file=sys.stderr, flush=True)
        except Exception as _e:
            _STATS['applied'].append(f'MK_PF:refused({_e!r})'[:200])
            print(f'[FPF] PTX_MK_PF refused -> default path unchanged: {_e!r}', file=sys.stderr, flush=True)
    if os.environ.get('PTX_TRIATT_PROCUDA', '0') not in ('', '0'):
        try:
            import protenix_fpf_triatt_procuda as _PC
            from protenix_fpf_triatt_procuda import binding as _PCB
            from protenix_opt.binary_sums import binary_refusal as _binary_refusal
            _so = os.path.join(_PCB.PREBUILT_DIR, _PCB.SO_NAME)
            _held = _binary_refusal(_so) if os.path.isfile(_so) else None
            if _held is not None:
                raise RuntimeError(f'protenix_fpf_triatt_procuda: prebuilt binary {_PCB.SO_NAME} refused: {_held}')
            _PC.install(verbose=True)
        except Exception as _e:
            _STATS['applied'].append(f'PROCUDA:unavailable({_e!r})'[:200])
            print(f'[FPF] PTX_TRIATT_PROCUDA unavailable: {_e!r}', file=sys.stderr, flush=True)
    import protenix.model.modules.pairformer as PF
    try:
        from fpf_triatt_epi.epilogue import triatt_epilogue as _epi_k, fn_block_residual as _epi_block
        from fpf_triatt_pro.prologue import triatt_prologue as _pro, get_cache as _gc, PINNED_CONFIG as _PC
    except Exception as e:
        _STATS['applied'].append(f'BLK2:unavailable({e!r})')
        return
    _orig = PF.PairformerBlock.forward
    _VERIFIED = {(256, 256)}

    def supported(module, z):
        try:
            if gpu_arch(z.device) not in _ARCH_VERIFIED_BLK2:
                _say_once(('blk2arch', gpu_arch(z.device)), f'BLK2: no cells for gpu_arch={gpu_arch(z.device)}: tri-att prologue/epilogue + fused transition -> stock path (exact); block path stays stock on this card')
                return False
            return (int(module.c_in), int(module.mha.no_heads * module.mha.c_hidden)) in _VERIFIED and z.shape[-1] == 256
        except Exception:
            return False

    def blk_forward(self, s, z, pair_mask=None, triangle_multiplicative='torch', triangle_attention='torch', inplace_safe=False, chunk_size=None):
        if not inplace_safe or triangle_attention != 'cuequivariance' or pair_mask is not None or (chunk_size is not None and _BLK_CHUNKED in ('', '0')) or (z.dtype != torch.bfloat16) or (z.shape[-2] <= 16) or self.training or (z.dim() != 3):
            _STATS['blk_fallback'] = _STATS.get('blk_fallback', 0) + 1
            return _orig(self, s, z, pair_mask=pair_mask, triangle_multiplicative=triangle_multiplicative, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size)
        if not supported(self.tri_att_start, z):
            _STATS['blk_fallback_c'] = _STATS.get('blk_fallback_c', 0) + 1
            return _orig(self, s, z, pair_mask=pair_mask, triangle_multiplicative=triangle_multiplicative, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size)
        shape0 = tuple(z.shape)
        if getattr(self.tri_mul_out, '_deadskip', False):
            _STATS['blk_deadskip_stmts'] = _STATS.get('blk_deadskip_stmts', 0) + 1
        else:
            z = self.tri_mul_out(z, mask=pair_mask, inplace_safe=inplace_safe, _add_with_inplace=True, triangle_multiplicative=triangle_multiplicative)
        if getattr(self.tri_mul_in, '_deadskip', False):
            _STATS['blk_deadskip_stmts'] = _STATS.get('blk_deadskip_stmts', 0) + 1
        else:
            z = self.tri_mul_in(z, mask=pair_mask, inplace_safe=inplace_safe, _add_with_inplace=True, triangle_multiplicative=triangle_multiplicative)
        ptr0 = z.data_ptr()
        if getattr(self.tri_att_start, '_deadskip', False):
            _STATS['blk_deadskip_stmts'] = _STATS.get('blk_deadskip_stmts', 0) + 1
        elif _xl_lean(z):
            z += self.tri_att_start(z, mask=None, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size)
            _XL_MEM['lean_triatt_stmts'] += 1
        elif _BLK2_TRI_OK.get('v', True) and (not _triatt_below_floor(z)):
            _blk2_triatt_or_stock(self.tri_att_start, z, False, _epi_k, _pro, _gc, triangle_attention, inplace_safe, chunk_size)
        else:
            z += self.tri_att_start(z, mask=None, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size)
        if getattr(self.tri_att_end, '_deadskip', False):
            _STATS['blk_deadskip_stmts'] = _STATS.get('blk_deadskip_stmts', 0) + 1
        elif _xl_lean(z):
            z += self.tri_att_end(z.transpose(-2, -3), mask=None, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size).transpose(-2, -3)
            _XL_MEM['lean_triatt_stmts'] += 1
        elif _BLK2_TRI_OK.get('v', True) and (not _triatt_below_floor(z)):
            _blk2_triatt_or_stock(self.tri_att_end, z, True, _epi_k, _pro, _gc, triangle_attention, inplace_safe, chunk_size)
        else:
            z += self.tri_att_end(z.transpose(-2, -3), mask=None, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size).transpose(-2, -3)
        assert tuple(z.shape) == shape0 and z.data_ptr() == ptr0, f'BLK2: z shape/aliasing changed across tri-att ({shape0} -> {tuple(z.shape)})'
        _STATS['blk2_tri_calls'] = _STATS.get('blk2_tri_calls', 0) + 2
        if getattr(self.pair_transition, '_deadskip', False):
            _STATS['blk_deadskip_stmts'] = _STATS.get('blk_deadskip_stmts', 0) + 1
        elif os.environ.get('PTX_BLK_TRANS', 'fusion') == 'fusion':
            z = _TRC.block_pair_transition(self.pair_transition, z)
        else:
            z += self.pair_transition(z)
        _STATS['blk_calls'] = _STATS.get('blk_calls', 0) + 1
        if chunk_size is not None:
            _STATS['blk_calls_chunked'] = _STATS.get('blk_calls_chunked', 0) + 1
        assert tuple(z.shape) == shape0, f'BLK2: z shape changed across block ({shape0} -> {tuple(z.shape)})'
        if self.c_s > 0:
            s = s + self.attention_pair_bias(a=s, s=None, z=z)
            s = s + self.single_transition(s)
        return (s, z)
    attname = 'cueq'
    sel = os.environ.get('PTX_BLK_ATT', '')
    if ':' in sel:
        try:
            import importlib
            (_modp, _attr) = sel.split(':', 1)
            _prov = getattr(importlib.import_module(_modp.strip()), _attr.strip())
            _pmin = int(os.environ.get('PTX_BLK_ATT_PROVIDER_MIN_TOKENS', '512') or 0)
            _below = None
            try:
                if not os.environ.get('PF_TRIATTN_TABLE'):
                    _kc = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'third_party', 'fpf_triatt_k2b', 'K2B_CELLS.json')
                    if os.path.exists(_kc):
                        os.environ['PF_TRIATTN_TABLE'] = _kc
                import fpf_triatt_k2b as _K
                _below = _K.attn_k2b
            except Exception as _e:
                _below = None

            def _routed(q5, k5, v5, bias, mask=None, scale=None, _p=_prov, _b=_below, _pmin=_pmin):
                n = int(q5.shape[-2])
                if n >= _pmin:
                    _STATS['blk_att_provider_calls'] = _STATS.get('blk_att_provider_calls', 0) + 1
                    return _p(q5, k5, v5, bias, mask=mask, scale=scale)
                if _b is not None:
                    _STATS['blk_att_k2b_calls_below_provider_min'] = _STATS.get('blk_att_k2b_calls_below_provider_min', 0) + 1
                    return _b(q5, k5, v5, bias, mask=mask, scale=scale)
                import protenix.model.triangular.layers as TL
                (q, k, v) = (t[0] if t.dim() == 5 and t.shape[0] == 1 else t for t in (q5, k5, v5))
                return TL.cuequivariance_triangular_attn(q, k, v, bias if bias.dim() == 4 else bias.unsqueeze(0), None, scale)
            _routed.__name__ = f'provider[{sel}]'
            _routed.__module__ = 'ptx_trunk2_levers'
            _BLK_ATT['fn'] = _routed
            try:
                _pm = importlib.import_module(_modp.strip())
                _meta = dict(getattr(_pm, 'PROVIDER', {}) or {})
                _BLK_ATT_META.update(kv_pad=int(_meta.get('kv_pad', 1) or 1), bias_pad_fill=_meta.get('bias_pad_fill'), wants_kv_len=bool(_meta.get('wants_kv_len', False)), name=str(_meta.get('name', sel)), label=str(_meta.get('label', 'TIER2')), refused_exc=(getattr(_pm, 'Refused'),) if hasattr(_pm, 'Refused') else (), raw=_prov, min_tokens=_pmin)
                if _BLK_PADDED > 1 and _BLK_ATT_META['kv_pad'] > 1:
                    print(f"[FPF] ARM=T padded layout ACTIVE: PTX_BLK_PADDED={_BLK_PADDED}, provider {_BLK_ATT_META['name']} kv_pad={_BLK_ATT_META['kv_pad']} bias_pad_fill={_BLK_ATT_META['bias_pad_fill']} (zeroed per-(module,P) buffers; strided-view epilogue; Tier-2)", flush=True)
                    attname += f',padded={_BLK_PADDED}'
                elif _BLK_PADDED > 1:
                    print(f"[FPF] ARM=T padded layout requested (PTX_BLK_PADDED={_BLK_PADDED}) but provider kv_pad={_BLK_ATT_META['kv_pad']} -> unpadded path", flush=True)
            except Exception as _e:
                _STATS['applied'].append(f'BLK_ATT:provider meta unavailable({_e!r})')
            attname = f"PROVIDER({sel},tier2,min_tokens={_pmin},below={('k2b' if _below is not None else 'cueq')})"
            print(f"[FPF] ARM=T attention provider: {sel} at N>={_pmin} (below: {('K2B' if _below is not None else 'cuEq')}); label TIER-2 unless separately tested", flush=True)
        except Exception as e:
            _STATS['applied'].append(f'BLK_ATT:provider {sel} unavailable({e!r}) -> cueq')
            attname = 'cueq'
    elif sel in ('k2b', 'k2'):
        try:
            if not os.environ.get('PF_TRIATTN_TABLE'):
                _kc = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'third_party', 'fpf_triatt_k2b', 'K2B_CELLS.json')
                if os.path.exists(os.environ.get('FPF_K2B_CELLS_JSON', _kc)):
                    os.environ['PF_TRIATTN_TABLE'] = os.environ.get('FPF_K2B_CELLS_JSON', _kc)
            import fpf_triatt_k2b as _K
            _BLK_ATT['fn'] = _K.attn_k2b if sel == 'k2b' else _K.attn_k2
            attname = sel.upper() + '(tier2)' + (f',min_tokens={_BLK_ATT_MIN_TOK}' if _BLK_ATT_MIN_TOK else ',min_tokens=0(off)')
            try:
                import triatt_k2b as _TK
                _eff = dict((_TK._CONFIG_TABLE.get(32) or [(None, {})])[-1][1])
                _key = getattr(_TK, '_PF_TABLE_KEY', None)
                _src = f'K2B_CELLS[{_key}]' if _key else 'package default'
                if _key and str(_key).upper().find('UNTESTED') >= 0:
                    _src += ' (an UNTESTED entry: in use, named — its outputs are not checked on this compute capability)'
                    print(f'[FPF] ARM=T K2B launch cells: {_src}', flush=True)
                if os.environ.get('PTX_K2B_MAXNREG', ''):
                    _mx = int(os.environ['PTX_K2B_MAXNREG'])
                    for _D in (16, 32):
                        _TK._CONFIG_TABLE[_D] = [(ms, dict(c, MAXNREG=_mx)) for (ms, c) in _TK._CONFIG_TABLE[_D]]
                    _eff = dict(_TK._CONFIG_TABLE[32][-1][1])
                    _src += ' + PTX_K2B_MAXNREG'
                _STATS['k2b_cells'] = {'key': _key, 'source': _src, 'effective_D32': _eff, 'table': os.environ.get('PF_TRIATTN_TABLE', '')}
                print(f'[FPF] ARM=T K2B launch cells (via package loader v1.1.1): {_src}: D32 {_eff}', flush=True)
                attname += f",cells={('package' if _src.startswith('package') else _key)},maxnreg={_eff.get('MAXNREG')}"
            except Exception as _e:
                _STATS['k2b_cells'] = {'error': repr(_e)[:160]}
            print(f"[FPF] ARM=T size gate owned by fpf_smalln: exact TriMul + cuEq attention below {os.environ.get('FPF_SMALLN_K2B_MIN_TOKENS')} tokens, K2B + triton TriMul at/above (PTX_T_MIN_TOKENS={os.environ.get('PTX_T_MIN_TOKENS')})" if os.environ.get('FPF_SMALLN', '0') not in ('', '0') else f'[FPF] ARM=T size gates (in-levers fallback, fpf_smalln absent): K2B min_tokens={_BLK_ATT_MIN_TOK}, partner-TriMul min_tokens={_T_MIN_TOK} (0=off; below the gate the block path is the exact E path)', flush=True)
        except Exception as e:
            _STATS['applied'].append(f'BLK_ATT:{sel} unavailable({e!r}) -> cueq')
    PF.PairformerBlock.forward = blk_forward
    _STATS['applied'].append(f'BLK:2(pro+{attname}+epi' + '+transition_core' + (f',chunked={_BLK_CHUNKED}' if _BLK_CHUNKED not in ('', '0') else '') + ')')
_DXA_REPORT = None
_TXA_REPORT = None

def apply_from_env():
    t1 = os.environ.get('PTX_T1_TRANS', '')
    if t1:
        _apply_t1(t1)
    trw = os.environ.get('PTX_TRANSITION', '')
    if trw:
        _STATS['applied'].append(_TRC.apply(trw))
    t2 = os.environ.get('PTX_T2_NOCOPY', '')
    if t2:
        _apply_t2(t2)
    zt = os.environ.get('PTX_ZT', '')
    if zt:
        _apply_t2b(zt)
    t5 = os.environ.get('PTX_T5_EINSUM', '')
    if t5:
        _apply_t5(t5)
    og = os.environ.get('PTX_OG', '')
    if og:
        _apply_og(og)
    if os.environ.get('PTX_BLK', '') == '1':
        _apply_blk()
    elif os.environ.get('PTX_BLK', '') == '2':
        _apply_blk2()
    if os.environ.get('PTX_DEADSKIP', ''):
        _apply_deadskip(os.environ['PTX_DEADSKIP'])
    if os.environ.get('PTX_PWA_ZCACHE', '') == '1':
        try:
            from ptx_msa_adapt import pwa_zcache as _PZ
            _STATS['applied'].append('PWAZ:' + str(_PZ.install()))
        except Exception as e:
            _STATS['applied'].append(f'PWAZ:unavailable({e!r})')
    if os.environ.get('PTX_NOMASK', '') == '1':
        _apply_nomask()
    if os.environ.get('PTX_LN_TIER', ''):
        try:
            import protenix_ptx_ln_core as _lnc
            _st = _lnc.install()
            _STATS['applied'].append(f"LNCORE:on(word={_st['word']},core={_st['opt_core']})")
        except Exception as _e:
            _STATS['applied'].append(f'LNCORE:unavailable({_e})'[:200])
            print(f"[FPF] LNCORE unavailable -> every LayerNorm on the module's statement by name: {_e}", file=sys.stderr, flush=True)
    if os.environ.get('PTX_E_PAD8', '') not in ('', '0'):
        try:
            _cc = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
            if _cc[0] not in (8, 9):
                _STATS['applied'].append(f'E_PAD8:refused(cc={_cc})')
                print(f'[FPF] PTX_E_PAD8 refused: cc={_cc} not in (8.x, 9.x) -> unpadded exact path', file=sys.stderr, flush=True)
            elif _BLK_ATT_META.get('raw') is not None or _BLK_ATT.get('fn') is not None or os.environ.get('PTX_BLK_ATT', ''):
                _STATS['applied'].append('E_PAD8:refused(PTX_BLK_ATT set: Tier-2 attention owns the slot)')
                print('[FPF] PTX_E_PAD8 refused: PTX_BLK_ATT (K2B/provider) is configured — PAD8-EXACT is an exact-attention (cuEq) lever', file=sys.stderr, flush=True)
            else:
                try:
                    import fpf_cueq_pad8exact as _P8
                except ImportError:
                    import fpf_pad8exact as _P8
                global _BLK_PADDED
                _BLK_PADDED = 8
                _pmin = int(os.environ.get('PTX_E_PAD8_MIN_TOKENS', '256') or 0)
                _BLK_ATT['fn'] = _pad8_marker
                _BLK_ATT_META.update(kv_pad=8, bias_pad_fill=-1000000000.0, wants_kv_len=True, name='pad8exact(stock cuEq on padded views)', label='EXACT-candidate', refused_exc=(_P8.Refused,), raw=_P8.attn, min_tokens=max(_pmin, int((getattr(_P8, 'PROVIDER', {}) or {}).get('min_tokens', 0) or 0)), only_unaligned=True, provider_module=_P8.__name__)
                _STATS['applied'].append(f"E_PAD8:on({_P8.__name__},min_tokens={_BLK_ATT_META['min_tokens']},cc={_cc[0]}.{_cc[1]})")
                _STATS['pad8'] = getattr(_P8, 'STATS', None) or getattr(_P8, '_STATE', None) or {}
                print(f"[FPF] PTX_E_PAD8 ON via {_P8.__name__}: stock cuEq on ceil8-padded views for N%8!=0, N>={_BLK_ATT_META['min_tokens']} (cc {_cc[0]}.{_cc[1]}); EXACT-candidate until CLI DET certifies; counters _STATS['pad8'] + provider report()", file=sys.stderr, flush=True)
        except Exception as _e:
            _STATS['applied'].append(f'E_PAD8:unavailable({_e!r})'[:160])
            print(f'[FPF] PTX_E_PAD8 unavailable -> unpadded path: {_e!r}', file=sys.stderr, flush=True)
    import protenix_ptx_keep_pool as _kp, protenix_ptx_summary_host as _sh
    if _kp.enabled():
        _STATS['applied'].append(_kp.MARK + ':' + _kp.install())
    if _sh.enabled():
        try:
            _STATS['applied'].append(_sh.MARK + ':' + _sh.install())
        except Exception as _e:
            _STATS['applied'].append(f'{_sh.MARK}:unavailable({_e!r})'[:200])
            print(f'[FPF] PTX_SUMMARY_HOST unavailable: {_e!r}', file=sys.stderr, flush=True)
    if os.environ.get('PTX_DIT_ATTN_EXACT', '0') not in ('', '0'):
        try:
            from protenix_opt import apb_core as _dx
            _STATS['applied'].append(_dx.apply())
            global _DXA_REPORT
            _DXA_REPORT = _dx.report
            print(f"[FPF] dit_attn_exact: {_STATS['applied'][-1]}", file=sys.stderr, flush=True)
        except Exception as _e:
            _STATS['applied'].append(f'DITATTN:unavailable({_e!r})'[:200])
            print(f'[FPF] PTX_DIT_ATTN_EXACT unavailable: {_e!r}', file=sys.stderr, flush=True)
    if os.environ.get('PTX_TRIATT_EXACT', '0') not in ('', '0'):
        try:
            from fpf import triatt_exact as _tx
            _STATS['applied'].append(_tx.apply())
            global _TXA_REPORT
            _TXA_REPORT = _tx.report
            print(f"[FPF] triatt_exact: {_STATS['applied'][-1]}", file=sys.stderr, flush=True)
        except Exception as _e:
            _STATS['applied'].append(f'TRIATT_EXACT:unavailable({_e!r})'[:200])
            print(f'[FPF] PTX_TRIATT_EXACT unavailable: {_e!r}', file=sys.stderr, flush=True)
    return report()

def triatt_pro_exactln_c256(module, x, mask=None, chunk_size=None, triangle_attention='torch', inplace_safe=False):
    import fpf
    if int(module.c_in) == 256 and int(module.mha.no_heads * module.mha.c_hidden) == 256 and (x.shape[-1] == 256):
        from fpf_triatt_pro.triatt import fn_exactln
        _STATS['pro_calls'] = _STATS.get('pro_calls', 0) + 1
        return fn_exactln(module, x, mask=mask, chunk_size=chunk_size, triangle_attention=triangle_attention, inplace_safe=inplace_safe)
    _STATS['pro_fallback_c'] = _STATS.get('pro_fallback_c', 0) + 1
    return fpf.original('triatt')(module, x, mask=mask, chunk_size=chunk_size, triangle_attention=triangle_attention, inplace_safe=inplace_safe)

def _apply_deadskip(manifest_path):
    import json
    try:
        import deadskip as _DS
        import runner.inference as RI
    except Exception as e:
        _STATS['applied'].append(f'DEADSKIP:unavailable({e!r})')
        return
    man = json.load(open(manifest_path))
    _orig_load = RI.InferenceRunner.load_checkpoint

    def init_model(self):
        _orig_load(self)
        ckpt = os.path.join(self.configs.load_checkpoint_dir, f'{self.configs.model_name}.pt')
        if not os.path.exists(ckpt):
            ckpt = man.get('checkpoint_path')
        skipped = _DS.install(self.model, man, ckpt, reprobe=True)
        mods = dict(self.model.named_modules())
        n_tm = 0
        for pth in skipped:
            mod = mods[pth]
            mod._deadskip = True
            if type(mod).__name__.startswith('TriangleMultiplication') or 'tri_mul' in pth.split('.')[-1]:

                def _tm_fwd(z, mask=None, inplace_safe=False, _add_with_inplace=False, _inplace_chunk_size=256, triangle_multiplicative='torch', **kw):
                    if inplace_safe and _add_with_inplace:
                        return z
                    dt = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else z.dtype
                    return torch.zeros(z.shape, device=z.device, dtype=dt)
                mod.forward = _tm_fwd
                n_tm += 1
        expected = [m['path'] for m in man['modules'] if m.get('probe_pass')]
        on_stock = sorted(set(expected) - set(skipped))
        _rep = getattr(_DS.install, 'last_report', None) or []
        reasons = {r['path']: r.get('reason', '?').split(' ')[0] for r in _rep if r.get('action') == 'STOCK'} or {p: '?' for p in on_stock}
        msg = f"deadskip: {len(skipped)}/{len(expected)} modules skipped (ckpt sha ok; per-module live re-probe exactly 0 on this process{'; trimul inplace-safe: %d' % n_tm}); on stock: {(reasons if on_stock else 'none')}"
        _STATS['deadskip'] = {'n': len(skipped), 'n_expected': len(expected), 'on_stock': on_stock, 'n_trimul_inplace_safe': n_tm, 'manifest_n': len(man['modules']), 'msg': msg, 'gpu_arch': gpu_arch()}
        print(msg, flush=True)
    RI.InferenceRunner.load_checkpoint = init_model
    _STATS['applied'].append('DEADSKIP:hooked(load_checkpoint)')
_BLOCKFUSE_STATE = {'requested': os.environ.get('PTX_BLOCKFUSE_XL', '0') == '1', 'installed': False, 'why': 'not requested'}

def _blockfuse_hook():
    if not _BLOCKFUSE_STATE['requested']:
        return
    if _XL_CHUNK_MODE != 'prologue' or not _XL_CHUNK_TOK:
        _BLOCKFUSE_STATE['why'] = f'inert: chunk_mode={_XL_CHUNK_MODE} chunk_tok={_XL_CHUNK_TOK}'
        return
    try:
        import blockfuse_xl as _bf
        _bf.install(L=sys.modules[__name__], verbose=True)
        _BLOCKFUSE_STATE.update(installed=True, why=_bf._STATE.get('why', 'installed'), stats=_bf.stats)
    except Exception as e:
        _BLOCKFUSE_STATE['why'] = f'refused: {e!r}'[:400]
        print(f"[FPF] blockfuse_xl NOT installed ({_BLOCKFUSE_STATE['why']}); XL lean-prologue branch uses the bundle statement", file=sys.stderr, flush=True)
_blockfuse_hook()

def _blockfuse_report():
    st = dict(_BLOCKFUSE_STATE)
    f = st.pop('stats', None)
    if f is not None:
        try:
            st['stats'] = f()
        except Exception as e:
            st['stats'] = repr(e)
    return st
import atexit as _bf_atexit
_bf_atexit.register(lambda : print(f'[FPF] BLOCKFUSE {_blockfuse_report()}', file=sys.stderr, flush=True))
