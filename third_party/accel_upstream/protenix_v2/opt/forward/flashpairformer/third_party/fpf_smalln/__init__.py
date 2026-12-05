import os, sys, atexit, json
__version__ = '0.1.1'
ENABLED = os.environ.get('FPF_SMALLN', '0') not in ('', '0')
TRIMUL_EXACT_BELOW = int(os.environ.get('FPF_SMALLN_TRIMUL_EXACT_BELOW', '100000'))
_TRIMUL_THR_CACHE = {}

def _trimul_exact_below(device):
    key = str(device)
    if key in _TRIMUL_THR_CACHE:
        return _TRIMUL_THR_CACHE[key]
    (thr, src, arch) = (TRIMUL_EXACT_BELOW, 'FPF_SMALLN_TRIMUL_EXACT_BELOW', '?')
    try:
        import ptx_trunk2_levers as LEV
        arch = LEV.gpu_arch(device)
        env_k = 'FPF_SMALLN_TRIMUL_EXACT_BELOW_' + arch.upper()
        cells = (getattr(LEV, '_CELLS', None) or {}).get('smalln_trimul_exact_below') or {}
        if os.environ.get(env_k, ''):
            (thr, src) = (int(os.environ[env_k]), env_k)
        elif arch in cells:
            (thr, src) = (int(cells[arch]), 'CELLS.json smalln_trimul_exact_below[%s]' % arch)
    except Exception as e:
        src += ' (arch lookup failed: %r)' % (e,)
    _TRIMUL_THR_CACHE[key] = thr
    COUNTS['trimul_exact_below_effective'] = {'arch': arch, 'thr': thr, 'source': src}
    _log('TriMul crossover on %s (gpu_arch=%s): EXACT provider below %d tok, FAST triton at/above  [%s]' % (key, arch, thr, src))
    return thr
K2B_MIN_TOKENS = int(os.environ.get('FPF_SMALLN_K2B_MIN_TOKENS', '0'))
EXACT_FN_SPEC = os.environ.get('FPF_SMALLN_TRIMUL_EXACT_FN', 'fpf_smalln._tmx.trimul:fn')
FAST_FN_SPEC = os.environ.get('FPF_SMALLN_TRIMUL_FAST_FN', 'ptx_trunk2_levers:trimul_partner_c256')
COUNTS = {'version': __version__, 'enabled': ENABLED, 'trimul_exact_below': TRIMUL_EXACT_BELOW, 'k2b_min_tokens': K2B_MIN_TOKENS, 'exact_fn': EXACT_FN_SPEC, 'fast_fn': FAST_FN_SPEC, 'trimul_exact_calls': 0, 'trimul_fast_calls': 0, 'trimul_stock_calls': 0, 'att_cueq_calls': 0, 'att_k2b_calls': 0, 'probe': None, 'probes': 0, 'probe_fail': 0, 'gate_installed': False, 'cell_refusals': 0}
_PROBED = {}
_INSTALLED = False

def _log(msg):
    sys.stderr.write(f'[fpf_smalln] {msg}\n')
    sys.stderr.flush()
_FN_CACHE = {}

def _resolve(spec):
    if spec not in _FN_CACHE:
        import importlib
        (modpath, attr) = spec.split(':')
        _FN_CACHE[spec] = getattr(importlib.import_module(modpath.strip()), attr.strip())
    return _FN_CACHE[spec]

def _cell_ok(module, z):
    import torch
    try:
        if not z.is_cuda or z.dtype != torch.bfloat16 or z.dim() != 3 or (z.shape[-1] != 256):
            return False
        if int(getattr(module, 'c_z', 0)) != 256 or int(getattr(module, 'c_hidden', 0)) != 256:
            return False
        if torch.cuda.get_device_capability(z.device)[0] != 9:
            return False
        if not torch.is_autocast_enabled() or torch.get_autocast_dtype('cuda') != torch.bfloat16:
            return False
        return True
    except Exception:
        return False

def _probe_trimul(module, z, mask, inplace_safe, _add_with_inplace, _inplace_chunk_size, triangle_multiplicative):
    import torch, fpf
    _exact_fn = _resolve(EXACT_FN_SPEC)
    stock = fpf.original('trimul_out' if module._outgoing else 'trimul_in')
    with torch.no_grad():
        ref = stock(module, z.clone(), mask, inplace_safe, _add_with_inplace, _inplace_chunk_size, triangle_multiplicative)
        out = _exact_fn(module, z.clone(), mask=mask, inplace_safe=inplace_safe, _add_with_inplace=_add_with_inplace, _inplace_chunk_size=_inplace_chunk_size, triangle_multiplicative=triangle_multiplicative)
    ok = bool(torch.equal(out, ref))
    rec = {'op': 'trimul_out' if module._outgoing else 'trimul_in', 'N': int(z.shape[-2]), 'bitwise': ok, 'max_abs_diff': float((out.float() - ref.float()).abs().max()), 'device': torch.cuda.get_device_name(z.device)}
    COUNTS['probes'] += 1
    COUNTS['probe_fail'] += not ok
    if COUNTS['probe'] is None or not ok:
        COUNTS['probe'] = rec
    if COUNTS['probes'] <= 2 or not ok or os.environ.get('FPF_SMALLN_VERBOSE'):
        _log(f'PROBE exact-trimul vs stock on live call: {rec}')
    return (ok, ref)

def trimul_c256(module, z, mask=None, inplace_safe=False, _add_with_inplace=False, _inplace_chunk_size=256, triangle_multiplicative='torch'):
    import fpf
    N = int(z.shape[-2]) if z.dim() >= 3 else 0
    if not ENABLED or triangle_multiplicative != 'cuequivariance' or N >= (_trimul_exact_below(z.device) if z.is_cuda else TRIMUL_EXACT_BELOW):
        COUNTS['trimul_fast_calls'] += 1
        return _resolve(FAST_FN_SPEC)(module, z, mask=mask, inplace_safe=inplace_safe, _add_with_inplace=_add_with_inplace, _inplace_chunk_size=_inplace_chunk_size, triangle_multiplicative=triangle_multiplicative)
    if not _cell_ok(module, z) or N <= 100:
        COUNTS['cell_refusals'] += 1
        COUNTS['trimul_stock_calls'] += 1
        return fpf.original('trimul_out' if module._outgoing else 'trimul_in')(module, z, mask, inplace_safe, _add_with_inplace, _inplace_chunk_size, triangle_multiplicative)
    pk = (bool(module._outgoing), N)
    if pk not in _PROBED:
        (ok, ref) = _probe_trimul(module, z, mask, inplace_safe, _add_with_inplace, _inplace_chunk_size, triangle_multiplicative)
        _PROBED[pk] = ok
        COUNTS['trimul_exact_calls' if ok else 'trimul_stock_calls'] += 1
        return ref
    if not _PROBED[pk]:
        COUNTS['trimul_stock_calls'] += 1
        return fpf.original('trimul_out' if module._outgoing else 'trimul_in')(module, z, mask, inplace_safe, _add_with_inplace, _inplace_chunk_size, triangle_multiplicative)
    COUNTS['trimul_exact_calls'] += 1
    return _resolve(EXACT_FN_SPEC)(module, z, mask=mask, inplace_safe=inplace_safe, _add_with_inplace=_add_with_inplace, _inplace_chunk_size=_inplace_chunk_size, triangle_multiplicative=triangle_multiplicative)

def _gate_attention():
    try:
        import ptx_trunk2_levers as LEV
        import protenix.model.triangular.layers as TL
    except Exception as e:
        _log(f'attention gate NOT installed ({e!r})')
        return False
    inner = LEV._BLK_ATT.get('fn')
    if inner is None:
        _log('attention gate: PTX_BLK_ATT not active (cuEq already) -> nothing to gate')
        return True
    if getattr(inner, '_fpf_smalln_gate', False):
        return True
    thr = K2B_MIN_TOKENS

    def gated(q5, k5, v5, bias, mask=None, scale=None):
        n_tok = int(q5.shape[-2])
        if n_tok < thr:
            COUNTS['att_cueq_calls'] += 1
            (q, k, v) = (t[0] if t.dim() == 5 and t.shape[0] == 1 else t for t in (q5, k5, v5))
            b = bias[0] if bias.dim() == 5 and bias.shape[0] == 1 else bias
            _msk = None
            try:
                import ptx_trunk2_levers as _LEVg
                if _LEVg._cueq_sm100f_exposed(k.shape[-2]):
                    _msk = _LEVg._stock_true_mask(q, q.shape[-4], k.shape[-2])
            except Exception:
                _msk = None
            return TL.cuequivariance_triangular_attn(q, k, v, b if b.dim() == 4 else b.unsqueeze(0), _msk, scale)
        COUNTS['att_k2b_calls'] += 1
        return inner(q5, k5, v5, bias, mask=mask, scale=scale)
    gated._fpf_smalln_gate = True
    LEV._BLK_ATT['fn'] = gated
    COUNTS['gate_installed'] = True
    _log(f"attention gate installed: cuEq (exact) below {thr} tokens, {getattr(inner, '__module__', '?')}.{getattr(inner, '__name__', '?')} at/above")
    return True

def install():
    global _INSTALLED
    if _INSTALLED:
        return COUNTS
    _INSTALLED = True
    if not ENABLED:
        _log('FPF_SMALLN not set -> inactive (trimul_c256 forwards to the bundle FAST wrapper; no attention gate)')
        return COUNTS
    if K2B_MIN_TOKENS > 0:
        _gate_attention()
    _log(f'ACTIVE v{__version__}: TriMul EXACT below {TRIMUL_EXACT_BELOW} tok (FAST triton at/above); K2B gated to cuEq below {K2B_MIN_TOKENS} tok')

    def _report():
        try:
            import ptx_trunk2_levers as LEV
            LEV._STATS['fpf_smalln'] = dict(COUNTS)
            m = sys.modules.get('fpf_smalln._tmx.trimul')
            if m is not None:
                COUNTS['tmx_stats'] = dict(getattr(m, 'STATS', {}))
        except Exception:
            pass
        _log('COUNTS ' + json.dumps(COUNTS, default=str))
    atexit.register(_report)
    return COUNTS
install()
