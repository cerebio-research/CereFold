import hashlib, json, os, sys, torch
from . import kernels as K
V6_CFG = dict(A=dict(v=6, BM=128, BN=64, BK=64, num_warps=4, num_stages=3), B=dict(BM=128, BN=128, BK=64, num_warps=8, num_stages=3, DMAJOR=True), C=dict(v=6, BM=64, BN=128, BK=64, num_warps=4, num_stages=3), LN=dict(BM=64, num_warps=4), LNO=dict(BM=64, num_warps=4), pad=int(os.environ.get('FPF_TRIMUL_PAD', '8')), contract=os.environ.get('FPF_TRIMUL_CONTRACT', 'cublas'))
TILES = {('bf16', 256): dict(A=dict(v=14, BM=128, BN=128, BK=32, num_warps=4, num_stages=4), C=dict(v=9, BM=128, BN=128, BK=64, num_warps=8, num_stages=3), LN=dict(BM=64, num_warps=4), LNO=dict(BM=64, num_warps=4)), ('bf16', 128): dict(A=dict(v=9, BM=64, BN=64, BK=32, num_warps=4, num_stages=3), C=dict(v=9, BM=64, BN=128, BK=32, num_warps=4, num_stages=2), LN=dict(BM=64, num_warps=4), LNO=dict(BM=64, num_warps=4)), ('fp32', 384): dict(A=dict(v=9, BM=128, BN=128, BK=32, num_warps=8, num_stages=3), C=dict(v=9, BM=128, BN=128, BK=32, num_warps=8, num_stages=3), B=dict(BM=128, BN=128, BK=32, num_warps=8, num_stages=3, DMAJOR=True), LN=dict(BM=16, num_warps=4), LNO=dict(BM=8, num_warps=4))}
TILES_DEFAULT = {'bf16': TILES['bf16', 256], 'fp32': TILES['fp32', 384]}
ARCH_TABLE_USED = None
try:
    _AT = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'arch_tables.json')))
    if os.environ.get('FPF_TRIMUL_ARCH_TABLE', '1') != '0' and torch.cuda.is_available():
        (_mj, _mn) = torch.cuda.get_device_capability(0)
        _ak = 'sm_%d%d' % (_mj, _mn)
        for ((_cls, _C), _shipped) in list(TILES.items()):
            _ov = (_AT.get('tables', {}).get(_ak) or {}).get('%s_%d' % (_cls, _C))
            if _ov:
                TILES[_cls, _C] = dict(_shipped, A=dict(_ov['A']), C=dict(_ov['C']))
                if TILES_DEFAULT.get(_cls) is _shipped:
                    TILES_DEFAULT[_cls] = TILES[_cls, _C]
                ARCH_TABLE_USED = _ak
except Exception as _e:
    ARCH_TABLE_USED = 'error:' + repr(_e)[:80]
    print('[fpf_trimul] arch_tables.json unreadable (%s): the shipped H100 tiles serve every capability (arch_table=%s)' % (repr(_e)[:80], ARCH_TABLE_USED), file=sys.stderr, flush=True)
VERIFIED = {('bf16', 256): 'bf16 C=256 class: T9 rows of record (real dumps) + partner blind certificate', ('bf16', 128): 'bf16 C=128 class: Integration J6c (EXACT bitwise 32/32 in-engine) + cclass tiles', ('fp32', 384): 'fp32 C=384 class: a tile sweep on real dumps vs the tuned kit stock (EXACT bitwise 16/16 but x0.98 = no candidate; FAST x1.22 @705 TIER2)'}
VERIFIED_EXACT = {('fp32', 64): 'fp32 C=64 template-module TriMul: L3L4 per-call proof — FPF_VERIFY on every call of the identity panel b200/b400/b600 under --det 1: 3 x 4992 calls per op, all bitwise, max|d| 0 (three boxes; record archived)'}
MEASURED_OFF = {('bf16', 64): 'template-stack TriMul under bf16 autocast (c=64): every certified engine composition runs the stock TriMul there', ('fp32', 64): 'fp32 c=64 template-module TriMul outside EXACT mode: certified only through the exact per-call proof (VERIFIED_EXACT); FAST rows never measured', ('fp32', 128): 'fp32 c_z=128 TriMul (fp32 trunks): the certified template-track compositions run the stock TriMul; no tile row measured', ('fp32', 256): 'fp32 c_z=256 TriMul: the certified compositions run the stock TriMul; no tile row measured'}
STATS = {'calls': 0, 'fallback': 0, 'fallback_by': {}, 'unverified': {}}

def dtype_class(dtype):
    return 'bf16' if dtype == torch.bfloat16 else 'fp32' if dtype == torch.float32 else str(dtype).replace('torch.', '')

def cell_verdict(dtype, C):
    from opt_core.kernels.cell_words import with_off, unverified_word
    (cls, C) = (dtype_class(dtype), int(C))
    rec = VERIFIED.get((cls, C)) or (VERIFIED_EXACT.get((cls, C)) if _MODE == 'exact' else None)
    if rec is not None:
        return ('verified', rec)
    if cls not in ('bf16', 'fp32'):
        return ('unsupported', 'dtype:%s' % cls)
    if C % 64:
        return ('unsupported', 'c:%d_not_multiple_of_64' % C)
    if (cls, C) in MEASURED_OFF:
        return ('off', with_off('cell:%s_C%d' % (cls, C)))
    return ('unverified', unverified_word('%s_C%d' % (cls, C)))

def is_verified(dtype, C):
    return cell_verdict(dtype, C)[0] == 'verified'

def _count_stock(word):
    STATS['fallback'] += 1
    STATS['fallback_by'][word] = STATS['fallback_by'].get(word, 0) + 1

def _note_unverified(word):
    n = STATS['unverified'][word] = STATS['unverified'].get(word, 0) + 1
    if n == 1:
        print('[fpf_trimul] cells=%s: no certification record for this (dtype, C) class — served on the default tiles (%s mode), named, not refused' % (word, _MODE), file=sys.stderr, flush=True)

def verified_cells():
    cells = list(VERIFIED) + (list(VERIFIED_EXACT) if _MODE == 'exact' else [])
    return ', '.join(('%s C=%s' % (cls, '/'.join((str(c) for (cl, c) in cells if cl == cls))) for cls in dict.fromkeys((cl for (cl, _c) in cells))))
MODES = {'exact': dict(pad=1, ln_mode='stock', contract='cublas'), 'fast': dict(pad=int(os.environ.get('FPF_TRIMUL_PAD', '16')), contract=os.environ.get('FPF_TRIMUL_CONTRACT', 'cublas'))}
V9_CFG = dict(V6_CFG, **TILES['bf16', 256], **MODES['fast'])
EXACT_CFG = dict(V6_CFG, **TILES['bf16', 256], **MODES['exact'])
_MODE = os.environ.get('FPF_TRIMUL_MODE', 'exact')
assert _MODE in MODES, _MODE
_DEF = EXACT_CFG if _MODE == 'exact' else V9_CFG
CONTRACT = os.environ.get('FPF_TRIMUL_CONTRACT', 'cublas')

def _build_config_table(mode):
    tab = {'bf16': {}, 'fp32': {}}
    for (key, tiles) in TILES.items():
        (cls, C) = (key[0], key[1])
        bucket = key[2] if len(key) > 2 else '*'
        tiles = dict(tiles)
        modes_ok = tiles.pop('modes', ('exact', 'fast'))
        if mode not in modes_ok:
            continue
        tab[cls].setdefault('C%d' % C, {})[bucket] = dict(V6_CFG, **tiles, **MODES[mode])
    tab['bf16']['*'] = {'*': dict(V6_CFG, **TILES['bf16', 256], **MODES[mode])}
    tab['fp32']['*'] = {'*': dict(V6_CFG, **TILES['fp32', 384], **MODES[mode])}
    return tab
CONFIG_TABLE = _build_config_table(_MODE)

def smem_bytes(stage, elem, dual_x):
    xt = stage['BM'] * stage['BK'] * (2 if dual_x else 1)
    wt = 2 * stage['BK'] * stage['BN']
    return (xt + wt) * elem * stage['num_stages']

def _probe_smem_cap():
    if not torch.cuda.is_available():
        return 227 * 1024
    v = getattr(torch.cuda.get_device_properties(torch.cuda.current_device()), 'shared_memory_per_block_optin', None)
    if v:
        return int(v)
    try:
        from triton.runtime import driver as _drv
        return int(_drv.active.utils.get_device_properties(torch.cuda.current_device())['max_shared_mem'])
    except (ImportError, AttributeError, KeyError, RuntimeError):
        return 227 * 1024
SMEM_CAP = _probe_smem_cap()
GRID_SCHEDULE = ((64, {}), (128, {}), (256, {'num_warps': 8}), (512, {'num_warps': 8}))
BN_FLOOR = 32

def _scheduled_tile(tile, BM, settings, elem, dual_x):
    floor = BN_FLOOR * (2 if tile.get('v', 2) == 14 else 1)
    wide = dict(tile, BM=BM, BN=min(tile['BN'], max(tile['BN'] * tile['BM'] // BM, floor)), **settings)
    wide['num_warps'] = max(tile['num_warps'], wide['num_warps'])
    while wide['num_stages'] > 1 and smem_bytes(wide, elem, dual_x) > SMEM_CAP:
        wide['num_stages'] -= 1
    return wide

def _schedule_grid(cfg, N, elem):
    for (stage, dual_x) in (('A', False), ('C', True)):
        tile = cfg[stage]
        if K.stage_grid_y(stage, N, tile) <= K.CUDA_GRID_Y_MAX:
            continue
        for (BM, settings) in GRID_SCHEDULE:
            if BM <= tile['BM']:
                continue
            wide = _scheduled_tile(tile, BM, settings, elem, dual_x)
            if K.stage_grid_y(stage, N, wide) <= K.CUDA_GRID_Y_MAX:
                cfg[stage] = wide
                break
    return cfg

def _select_cfg(dtype, N, C=256):
    cls = 'bf16' if dtype in (torch.bfloat16, torch.float16) else 'fp32'
    tab = CONFIG_TABLE[cls]
    sub = tab.get('C%d' % C, tab['*'])
    cfg = None
    for (k, v) in sub.items():
        if k == '*':
            cfg = cfg or v
        else:
            (lo, hi) = [int(x) for x in k.split('-')]
            if lo <= N <= hi:
                cfg = v
    cfg = dict(cfg)
    elem = 2 if cls == 'bf16' else 4
    if smem_bytes(cfg['A'], elem, False) > SMEM_CAP:
        cfg['A'] = dict(v=9, BM=64, BN=64, BK=32, num_warps=4, num_stages=2)
    if smem_bytes(cfg['C'], elem, True) > SMEM_CAP:
        cfg['C'] = dict(v=9, BM=64, BN=64, BK=32, num_warps=4, num_stages=2)
    return _schedule_grid(cfg, N, elem)

def _meta(mode):
    exact = mode == 'exact'
    return {'mode': mode, 'ln_mode': 'stock-call' if exact else 'in-kernel', 'ln_class': ('the stock cuEq layer_norm_transpose kernels are called as-is (bitwise)' if exact else "own two-pass fp32 LN passes (_k_ln_rows / _k_ln_cols_T): 1 bf16 ulp vs cuEq's LN tree in ~1e-3 of elements (TIER2)") + " — not the model's fast_layernorm (the stock cuEq path never calls it)", 'stages': "S_in:cuEq-layer_norm_transpose|A':fpf_trimul._k_proj9|B:cuBLAS-bmm-XS=N-planes|S_out:cuEq-layer_norm_transpose|C':fpf_trimul._k_out9" if exact else "S_in:fpf_trimul._k_ln_rows|A':fpf_trimul._k_proj9|B:%s|S_out:fpf_trimul._k_ln_cols_T|C':fpf_trimul._k_out9" % ('fpf_trimul._k_contract-pad64-planes' if CONTRACT == 'triton' else 'cuBLAS-bmm-pad8-planes'), 'contraction_exact_vs_stock': 'yes (cuBLAS on the unaligned lda=N problem = the stock einsum call; bitwise T7/T9 16/16)' if exact else "no (aligned planes change cuBLAS's accumulation order; Triton K_B is k-sequential fp32: 1/2 ulp on x; pad-INVARIANT with the Triton K_B)", 'z_passes_removed': 4, 'launches_removed': 2, 'z_passes_note': "byte-weighted, N*N*C*2B = 1 unit: stock 18 units / 7 launches -> 14 / 5 (z.clone read+write and the residual read+write are fused into C's epilogue)", 'tf32_operand_rounding': 'rna (cvt.rna.tf32.f32 on both GEMM operands before every tl.dot when PREC=1, = cuBLAS/cuDNN TF32 class; program finding D78)', 'tf32_note': "fp32 engines: A'/C' operands are the fp32 LN outputs pre-rounded RNA to TF32 in-kernel; the cuBLAS contraction rounds RNA itself; bf16 engines: not applicable", 'label': 'EXACT' if exact else 'TIER2_SAME_CLASS'}
FPF_META = {'trimul_out': _meta(_MODE)}
FPF_META['trimul_in'] = dict(FPF_META['trimul_out'])

def config_table_sha():
    return hashlib.sha256(json.dumps(CONFIG_TABLE, sort_keys=True).encode()).hexdigest()[:16]

def _weights(module, wdt):
    cache = getattr(module, '_fpf_cache', None)
    if cache is None:
        cache = module._fpf_cache = {}
    key = ('w', wdt)
    if key not in cache:

        def c(t):
            return t.detach().to(wdt).contiguous()

        def n(t):
            return t.detach().contiguous()
        cache[key] = K.pack_weights(n(module.layer_norm_in.weight), n(module.layer_norm_in.bias), c(torch.cat([module.linear_a_p.weight, module.linear_b_p.weight], 0)), c(torch.cat([module.linear_a_g.weight, module.linear_b_g.weight], 0)), n(module.layer_norm_out.weight), n(module.layer_norm_out.bias), c(module.linear_z.weight), c(module.linear_g.weight))
    return cache[key]

def fn(module, z, mask=None, inplace_safe=False, _add_with_inplace=False, _inplace_chunk_size=256, triangle_multiplicative='torch'):
    import fpf
    stock = fpf.original('trimul_out' if module._outgoing else 'trimul_in')
    if not (triangle_multiplicative == 'cuequivariance' and module.c_z == module.c_hidden):
        _count_stock('not-cueq')
        return stock(module, z, mask, inplace_safe, _add_with_inplace, _inplace_chunk_size, triangle_multiplicative)
    if z.dim() not in (3, 4):
        _count_stock('rank:%d' % z.dim())
        return stock(module, z, mask, inplace_safe, _add_with_inplace, _inplace_chunk_size, triangle_multiplicative)
    (kind, word) = cell_verdict(torch.get_autocast_dtype('cuda') if torch.is_autocast_enabled() else module.linear_a_p.weight.dtype, module.c_hidden)
    if kind in ('off', 'unsupported'):
        _count_stock(word)
        return stock(module, z, mask, inplace_safe, _add_with_inplace, _inplace_chunk_size, triangle_multiplicative)
    if kind == 'unverified':
        _note_unverified(word)
    STATS['calls'] += 1
    direction = 'outgoing' if module._outgoing else 'incoming'
    if torch.is_autocast_enabled():
        cdt = torch.get_autocast_dtype('cuda')
    else:
        cdt = module.linear_a_p.weight.dtype
    w = _weights(module, cdt)
    add = bool(inplace_safe is True and _add_with_inplace)
    zs = z if z.dim() == 4 else z[None]
    ms = None if mask is None else mask if mask.dim() == 3 else mask[None]
    outs = []
    for b in range(zs.shape[0]):
        zb = zs[b].contiguous()
        N = zb.shape[0]
        if N <= 100:
            STATS['calls'] -= 1
            _count_stock('n<=100')
            return stock(module, z, mask, inplace_safe, _add_with_inplace, _inplace_chunk_size, triangle_multiplicative)
        mb = None if ms is None else ms[b]
        cfg = _select_cfg(cdt, N, zb.shape[-1])
        outs.append(K.trimul_forward(zb, direction, mb, w, eps=1e-05, residual=add, cfg=cfg, contract=CONTRACT, cdt=cdt))
    out = torch.stack(outs, 0) if z.dim() == 4 else outs[0]
    return out
