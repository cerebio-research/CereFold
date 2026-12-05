from __future__ import annotations
import hashlib, json, os
import torch
import torch.nn.functional as F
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
if _HAS_TRITON and _ld is None:
    import sys as _sys
    print('[fpf_transition] triton libdevice not importable: the fused SiLU uses tl.exp (libdevice_exp=False; tolerance-class rounding, not the ATen expf bits)', file=_sys.stderr, flush=True)
__version__ = '0.2.1'
PINNED_CONFIGS = {(256, 1024, 'sm90'): {'BM': 128, 'BH': 32, 'num_warps': 8, 'num_stages': 3, 'IL': 0}, (128, 512, 'sm90'): {'BM': 128, 'BH': 64, 'num_warps': 8, 'num_stages': 2, 'IL': 0}, (384, 1536, 'sm90'): {'BM': 16, 'BH': 64, 'num_warps': 4, 'num_stages': 2, 'IL': 0}, (128, 512, 'sm80'): {'BM': 64, 'BH': 32, 'num_warps': 4, 'num_stages': 2, 'IL': 1}}
CANDIDATE_CONFIGS_UNVERIFIED = {(64, 128, 'sm90'): {'BM': 128, 'BH': 128, 'num_warps': 8, 'num_stages': 1, 'IL': 0}, (64, 256, 'sm90'): {'BM': 128, 'BH': 128, 'num_warps': 8, 'num_stages': 1, 'IL': 0}, (128, 256, 'sm90'): {'BM': 128, 'BH': 64, 'num_warps': 8, 'num_stages': 2, 'IL': 0}, (256, 1024, 'sm80'): {'BM': 64, 'BH': 32, 'num_warps': 4, 'num_stages': 1, 'IL': 1}, (384, 1536, 'sm80'): {'BM': 16, 'BH': 32, 'num_warps': 4, 'num_stages': 2, 'IL': 0}}
MEASURED_OFF = set(CANDIDATE_CONFIGS_UNVERIFIED) | {(128, 512, 'sm100'), (128, 512, 'sm103'), (384, 1536, 'sm100'), (384, 1536, 'sm103')}
SAFE_LEVER = 'pair_fused:transition'
from opt_core.kernels import safe_settings as _safe, cell_words as _cw
_NET = _safe.SafeNet('fpf_transition')
FUSED_C_IN = {128: True, 256: True, 384: os.environ.get('FPF_TRANSITION_C384', '1') == '1'}

def config_table_json() -> str:
    return json.dumps({f'{k[0]},{k[1]},{k[2]}': v for (k, v) in sorted(PINNED_CONFIGS.items())}, sort_keys=True)

def config_table_sha256() -> str:
    return hashlib.sha256(config_table_json().encode()).hexdigest()

def gpu_class(device) -> str:
    (major, _minor) = torch.cuda.get_device_capability(device)
    if (major, _minor) == (9, 0):
        return 'sm90'
    if major == 8:
        return 'sm80'
    return f'sm{major}{_minor}'

def _cc(device) -> str:
    return '%d.%d' % tuple(torch.cuda.get_device_capability(device))

def cell_verdict(c_in: int, hidden: int, device=None, *, gpu: str=None, cc: str=None):
    gpu = gpu if gpu is not None else gpu_class(device)
    cc = cc if cc is not None else _cc(device)
    key = (int(c_in), int(hidden), gpu)
    return _cw.decide(pinned=PINNED_CONFIGS.get(key), measured_off=key in MEASURED_OFF, miss_word=f'no-config-{int(c_in)}-{int(hidden)}', safe_lever=SAFE_LEVER, cc=cc, dims={'c_z': int(c_in), 'n_hidden': int(hidden)}, shape_word='%d-%d-%s' % key)

def pick_config(c_in: int, hidden: int, device, **kw):
    ov = os.environ.get('FPF_TRANSITION_CFG', '').strip()
    if ov:
        vals = [int(v) for v in ov.split(',')]
        (BM, BH, W, S) = vals[:4]
        IL = vals[4] if len(vals) > 4 else 0
        return {'BM': BM, 'BH': BH, 'num_warps': W, 'num_stages': S, 'IL': IL, 'override': True}
    (kind, cfg, word) = cell_verdict(c_in, hidden, device, **kw)
    if kind == 'safe':
        _NET.engage(word, _safe.where_word(kw.get('cc') or _cc(device), _safe.triton_mm()))
    return cfg
STATS = {'fused_calls': 0, 'fallback_calls': 0, 'fallback_reasons': {}}

def _note_fallback(why: str):
    STATS['fallback_calls'] += 1
    STATS['fallback_reasons'][why] = STATS['fallback_reasons'].get(why, 0) + 1
if _HAS_TRITON:
    _USE_LD = tl.constexpr(_ld is not None)

    @triton.jit
    def _silu_mul_bf16(a16, b16):
        af = a16.to(tl.float32)
        if _USE_LD:
            e = _ld.exp(-af)
        else:
            e = tl.exp(-af)
        sv = (af / (1.0 + e)).to(tl.bfloat16).to(tl.float32)
        return (b16.to(tl.float32) * sv).to(tl.bfloat16)

    @triton.jit
    def _silu_mul_liger(a16, b16):
        af = a16.to(tl.float32)
        return (af * tl.sigmoid(af) * b16.to(tl.float32)).to(tl.bfloat16)

    @triton.jit
    def _fused_transition_kernel(Y, WAB, WO, OUT, RES, LNW, LNB, M, s_ym, s_wab, s_wo, s_om, s_rm, eps, C: tl.constexpr, CP: tl.constexpr, NH: tl.constexpr, BM: tl.constexpr, BH: tl.constexpr, IL: tl.constexpr, HAS_RES: tl.constexpr, LN_MODE: tl.constexpr, SILU: tl.constexpr=0):
        PADK: tl.constexpr = CP != C
        pid = tl.program_id(0)
        rm = pid * BM + tl.arange(0, BM)
        mrow = rm < M
        rc = tl.arange(0, CP)
        mcol = rc < C
        rm64 = rm.to(tl.int64)
        if PADK:
            ymask = mrow[:, None] & mcol[None, :]
        else:
            ymask = mrow[:, None]
        y = tl.load(Y + rm64[:, None] * s_ym + rc[None, :], mask=ymask, other=0.0)
        if LN_MODE == 1:
            xf = y.to(tl.float32)
            mean = tl.sum(xf, axis=1) / C
            d = xf - mean[:, None]
            if PADK:
                d = tl.where(mcol[None, :], d, 0.0)
            var = tl.sum(d * d, axis=1) / C
            inv = 1.0 / tl.sqrt_rn(var + eps)
            w = tl.load(LNW + rc, mask=mcol, other=0.0).to(tl.float32)
            bb = tl.load(LNB + rc, mask=mcol, other=0.0).to(tl.float32)
            y = (d * inv[:, None] * w[None, :] + bb[None, :]).to(tl.bfloat16)
            if PADK:
                y = tl.where(mcol[None, :], y, 0.0).to(tl.bfloat16)
        acc = tl.zeros((BM, CP), dtype=tl.float32)
        for j in range(0, NH, BH):
            rh = j + tl.arange(0, BH)
            if IL == 1:
                r2 = 2 * j + tl.arange(0, 2 * BH)
                if PADK:
                    wT = tl.load(WAB + r2[None, :] * s_wab + rc[:, None], mask=mcol[:, None], other=0.0)
                else:
                    wT = tl.load(WAB + r2[None, :] * s_wab + rc[:, None])
                ab = tl.dot(y, wT)
                (a32, b32) = tl.split(tl.reshape(ab, (BM, BH, 2)))
                a16 = a32.to(tl.bfloat16)
                b16 = b32.to(tl.bfloat16)
            else:
                if PADK:
                    waT = tl.load(WAB + rh[None, :] * s_wab + rc[:, None], mask=mcol[:, None], other=0.0)
                    wbT = tl.load(WAB + (rh + NH)[None, :] * s_wab + rc[:, None], mask=mcol[:, None], other=0.0)
                else:
                    waT = tl.load(WAB + rh[None, :] * s_wab + rc[:, None])
                    wbT = tl.load(WAB + (rh + NH)[None, :] * s_wab + rc[:, None])
                a16 = tl.dot(y, waT).to(tl.bfloat16)
                b16 = tl.dot(y, wbT).to(tl.bfloat16)
            if SILU == 1:
                h = _silu_mul_liger(a16, b16)
            else:
                h = _silu_mul_bf16(a16, b16)
            if PADK:
                woT = tl.load(WO + rc[None, :] * s_wo + rh[:, None], mask=mcol[None, :], other=0.0)
            else:
                woT = tl.load(WO + rc[None, :] * s_wo + rh[:, None])
            acc = tl.dot(h, woT, acc)
        o16 = acc.to(tl.bfloat16)
        if PADK:
            omask = mrow[:, None] & mcol[None, :]
        else:
            omask = mrow[:, None]
        if HAS_RES:
            r = tl.load(RES + rm64[:, None] * s_rm + rc[None, :], mask=omask, other=0.0)
            o16 = (r.to(tl.float32) + o16.to(tl.float32)).to(tl.bfloat16)
        tl.store(OUT + rm64[:, None] * s_om + rc[None, :], o16, mask=omask)

def _weights(module, device):
    (wa, wb, wo) = (module.linear_no_bias_a.weight, module.linear_no_bias_b.weight, module.linear_no_bias.weight)
    key = (wa.data_ptr(), wb.data_ptr(), wo.data_ptr(), wa._version, wb._version, wo._version, str(device))
    cache = getattr(module, '_fpf_cache', None)
    if not isinstance(cache, dict) or cache.get('transition_key') != key:
        with torch.no_grad():
            wa16 = wa.detach().to(device=device, dtype=torch.bfloat16)
            wb16 = wb.detach().to(device=device, dtype=torch.bfloat16)
            wab16 = torch.cat([wa16, wb16], 0).contiguous()
            wabI16 = torch.stack([wa16, wb16], 1).reshape(2 * wa16.shape[0], wa16.shape[1]).contiguous()
            wo16 = wo.detach().to(device=device, dtype=torch.bfloat16).contiguous()
            ln = module.layernorm1
            lnw = (ln.weight.detach() if getattr(ln, 'weight', None) is not None else torch.ones(module.c_in, device=device)).to(device=device, dtype=torch.bfloat16).contiguous()
            lnb = (ln.bias.detach() if getattr(ln, 'bias', None) is not None else torch.zeros(module.c_in, device=device)).to(device=device, dtype=torch.bfloat16).contiguous()
        new = dict(cache) if isinstance(cache, dict) else {}
        new.update({'transition_key': key, 'wab16': wab16, 'wabI16': wabI16, 'wo16': wo16, 'lnw16': lnw, 'lnb16': lnb, 'eps': float(getattr(module.layernorm1, 'eps', 1e-05))})
        cache = new
        try:
            module._fpf_cache = cache
        except Exception:
            pass
    return cache

def _launch(y2d, cache, out2d, res2d=None, ln_mode=0):
    (M, C) = y2d.shape
    wo16 = cache['wo16']
    NH = wo16.shape[1]
    cfg = pick_config(C, NH, y2d.device)
    if cfg is None:
        raise KeyError(f'no pinned config for (c_in={C}, hidden={NH}, {gpu_class(y2d.device)})')
    (BM, BH, IL) = (cfg['BM'], cfg['BH'], cfg.get('IL', 0))
    assert NH % BH == 0, (NH, BH)
    assert y2d.stride(1) == 1 and out2d.stride(1) == 1 and (res2d is None or res2d.stride(1) == 1)
    wab = cache['wabI16'] if IL == 1 else cache['wab16']
    CP = triton.next_power_of_2(C)
    if M == 0:
        return out2d
    grid = (triton.cdiv(M, BM),)
    res = res2d if res2d is not None else out2d
    _fused_transition_kernel[grid](y2d, wab, wo16, out2d, res, cache['lnw16'], cache['lnb16'], M, y2d.stride(0), wab.stride(0), wo16.stride(0), out2d.stride(0), res.stride(0), cache['eps'], C=C, CP=CP, NH=NH, BM=BM, BH=BH, IL=IL, HAS_RES=res2d is not None, LN_MODE=ln_mode, num_warps=cfg['num_warps'], num_stages=cfg['num_stages'])
    return out2d

def _eligible(module, x):
    if not _HAS_TRITON:
        return (False, 'no-triton')
    if not (torch.is_tensor(x) and x.is_cuda):
        return (False, 'not-cuda')
    if x.dtype != torch.bfloat16:
        return (False, f'dtype-{x.dtype}')
    if module.training:
        return (False, 'training')
    if x.dim() < 2 or x.numel() == 0:
        return (False, 'shape')
    c = module.c_in
    if x.shape[-1] != c or not FUSED_C_IN.get(c, False):
        return (False, f'c_in-{c}')
    NH = module.linear_no_bias.weight.shape[1]
    (kind, _cfg, word) = cell_verdict(c, NH, x.device)
    if kind in ('off', 'none') and (not os.environ.get('FPF_TRANSITION_CFG', '').strip()):
        return (False, word)
    for lin in (module.linear_no_bias_a, module.linear_no_bias_b, module.linear_no_bias):
        if getattr(lin, 'precision', None) is not None or getattr(lin, 'bias', None) is not None:
            return (False, 'linear-variant')
    return (True, '')

def fn_stockbody(module, x):
    other_dims = x.shape[:-1]
    dim_size = x.shape[-1]
    size = x.shape[-2]
    x = x.reshape(-1, dim_size)
    chunk_num = 1 if size < 3200 else 8
    chunks = torch.chunk(x, chunk_num, dim=-2)
    outputs = torch.empty((x.shape[0], module.c_in), dtype=x.dtype, device=x.device)
    start = 0
    for chunk in chunks:
        y = module.layernorm1(chunk)
        a = module.linear_no_bias_a(y)
        a = F.silu(a, True)
        b = module.linear_no_bias_b(y)
        del y
        b *= a
        del a
        b = module.linear_no_bias(b)
        outputs[start:start + b.shape[0]] = b
        start += b.shape[0]
        del b
    return outputs.reshape(*other_dims, module.c_in)

def _forward(module, x, residual: bool, ln_mode: int):
    (ok, why) = _eligible(module, x)
    if not ok:
        _note_fallback(why)
        out = fn_stockbody(module, x)
        if residual:
            xr = x.clone()
            xr += out
            return xr
        return out
    other_dims = x.shape[:-1]
    c = x.shape[-1]
    size = x.shape[-2]
    x2 = x.reshape(-1, c)
    if x2.stride(-1) != 1 or (x2.shape[0] > 1 and x2.stride(0) != c):
        x2 = x2.contiguous()
    cache = _weights(module, x2.device)
    chunk_num = 1 if size < 3200 else 8
    chunks = torch.chunk(x2, chunk_num, dim=-2)
    outputs = torch.empty((x2.shape[0], module.c_in), dtype=x2.dtype, device=x2.device)
    start = 0
    for chunk in chunks:
        n = chunk.shape[0]
        out_view = outputs[start:start + n]
        if ln_mode == 0:
            y = module.layernorm1(chunk)
            if y.dtype != torch.bfloat16:
                y = y.to(torch.bfloat16)
            if y.stride(-1) != 1:
                y = y.contiguous()
            _launch(y, cache, out_view, res2d=chunk if residual else None, ln_mode=0)
            del y
        else:
            _launch(chunk, cache, out_view, res2d=chunk if residual else None, ln_mode=1)
        STATS['fused_calls'] += 1
        start += n
    return outputs.reshape(*other_dims, module.c_in)

def fn(module, x):
    return _forward(module, x, residual=False, ln_mode=0)

def fn_residual(module, x):
    return _forward(module, x, residual=True, ln_mode=0)

def fn_lnfused(module, x):
    return _forward(module, x, residual=False, ln_mode=1)

def fn_lnfused_residual(module, x):
    return _forward(module, x, residual=True, ln_mode=1)

def post_ln(module, y2d, residual_src=None, il=None):
    cache = _weights(module, y2d.device)
    out = torch.empty_like(y2d)
    return _launch(y2d, cache, out, res2d=residual_src, ln_mode=0)

def describe() -> dict:
    return {'version': __version__, 'pinned_configs': json.loads(config_table_json()), 'config_table_sha256': config_table_sha256(), 'fused_c_in': {str(k): v for (k, v) in FUSED_C_IN.items()}, 'stats': json.loads(json.dumps(STATS, default=str)), 'env_override': os.environ.get('FPF_TRANSITION_CFG', ''), 'libdevice_exp': _ld is not None, 'settings': _NET.word()}
