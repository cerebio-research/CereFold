import os
import sys
WORDS = ('fast', 'big')
ENV = 'PTX_LN_TIER'
MARK = 'LNCORE'
_STATE = {'installed': False, 'word': None, 'reason': None, 'opt_core': None, 'stack': None, 'cc': None}
_STATS = {'calls': 0, 'core': 0, 'byname': 0, 'byname_form': 0, 'byname_stock': 0, 'byname_uncovered': 0, 'byname_refused': 0, 'classes': 0}
_ROWS = {}
_BYNAME = {}
_UNCOVERED = {}
_MEMO = {}
_ORIG = {}

class Unavailable(Exception):
    pass

def word():
    return (os.environ.get(ENV) or '').strip()

def enabled():
    return bool(word())

def _decide(FACE, cc, x, C, rows, has_w, has_b):
    import torch
    n = int(round(rows ** 0.5))
    cw = FACE.cell_for_rows(rows, n, C)
    if cw is None:
        return ('byname', 'uncovered')
    try:
        import triton
        has_triton = True
    except ImportError:
        has_triton = False
    try:
        sel = FACE.select(cc, torch.bfloat16, cw, n, word=_STATE['word'], widen=True, out='bf16', capture=False, C=C, rows=rows, has_triton=has_triton, aligned=bool(FACE._rows_aligned(x, C)) if hasattr(FACE, '_rows_aligned') else True)
    except FACE.Refusal as e:
        return ('byname', 'refused:%s' % (getattr(e, 'kind', None) or str(e))[:48].replace(' ', '_'))
    row = getattr(sel, 'row', None)
    if row in getattr(FACE, 'STOCK_ROWS', ()) or row is None:
        return ('byname', 'stock:%s' % row)
    return ('core', sel)

def _make_forward(FACE, LNM, cc):
    import torch
    orig = LNM.FusedLayerNorm.forward

    def forward(self, input):
        _STATS['calls'] += 1
        (w, b) = (self.weight, self.bias)
        if input.dtype != torch.bfloat16 or w is None or w.dtype != torch.float32 or (not input.is_cuda):
            _STATS['byname'] += 1
            _STATS['byname_form'] += 1
            return orig(self, input)
        C = int(self.normalized_shape[-1])
        if len(self.normalized_shape) != 1 or input.shape[-1] != C:
            _STATS['byname'] += 1
            _STATS['byname_form'] += 1
            return orig(self, input)
        rows = input.numel() // C if C else 0
        key = (C, rows, True, b is not None)
        dec = _MEMO.get(key)
        if dec is None:
            _STATS['classes'] += 1
            try:
                dec = _decide(FACE, cc, input, C, rows, True, b is not None)
            except Exception as e:
                dec = ('byname', 'error:%s' % type(e).__name__)
            _MEMO[key] = dec
            if dec[0] == 'byname' and dec[1] == 'uncovered':
                _UNCOVERED['bf16o|C%d|rows%d' % (C, rows)] = 0
        if dec[0] == 'core':
            sel = dec[1]
            try:
                (y, _) = FACE.layer_norm(input, (C,), w, b, self.eps, selection=sel, out_dtype=torch.bfloat16, capture=False)
            except FACE.Refusal as e:
                _MEMO[key] = ('byname', 'refused:%s' % (getattr(e, 'kind', None) or str(e))[:48].replace(' ', '_'))
                print(f"[FPF] LNCORE: row {getattr(sel, 'row', '?')} refused C={C} rows={rows} ({e}); the module's fast_layernorm serves this class by name", file=sys.stderr, flush=True)
                _STATS['byname'] += 1
                _STATS['byname_refused'] += 1
                return orig(self, input)
            _STATS['core'] += 1
            arm = '%s%s' % (sel.row, ':' + sel.variant if getattr(sel, 'variant', None) else '')
            _ROWS[arm] = _ROWS.get(arm, 0) + 1
            return y
        why = dec[1]
        _STATS['byname'] += 1
        if why == 'uncovered':
            _STATS['byname_uncovered'] += 1
            _UNCOVERED['bf16o|C%d|rows%d' % (C, rows)] = _UNCOVERED.get('bf16o|C%d|rows%d' % (C, rows), 0) + 1
        elif why.startswith('stock:'):
            _STATS['byname_stock'] += 1
        else:
            _STATS['byname_refused'] += 1
        _BYNAME[why] = _BYNAME.get(why, 0) + 1
        return orig(self, input)
    return (orig, forward)

def install():
    if _STATE['installed']:
        return dict(_STATE)
    w = word()
    if w not in WORDS:
        raise Unavailable(f"{ENV}={w!r} is not a tier word this unit binds ({'|'.join(WORDS)}; exact = the library op fast_layernorm by name, not installed)")
    if os.environ.get('LAYERNORM_TYPE', 'fast_layernorm') != 'fast_layernorm':
        raise Unavailable(f"LAYERNORM_TYPE={os.environ.get('LAYERNORM_TYPE')!r}: the model's LayerNorm is torch.nn.LayerNorm, not the fast_layernorm module this unit binds")
    import torch
    if not torch.cuda.is_available():
        raise Unavailable('no CUDA device')
    try:
        import opt_core
        from opt_core.kernels import ln as FACE
    except Exception as e:
        raise Unavailable(f'opt_core.kernels.ln not importable: {e!r}'[:160])
    for name in ('select', 'layer_norm', 'cell_for_rows', 'Refusal', 'STOCK_ROWS'):
        if not hasattr(FACE, name):
            raise Unavailable(f"opt_core {getattr(opt_core, '__version__', '?')} kernels.ln has no {name} (provider surface older than this binding)")
    try:
        import protenix.model.layer_norm.layer_norm as LNM
    except Exception as e:
        raise Unavailable(f'protenix.model.layer_norm.layer_norm not importable: {e!r}'[:160])
    dev = torch.cuda.current_device()
    cc = tuple(torch.cuda.get_device_capability(dev))
    (orig, fwd) = _make_forward(FACE, LNM, cc)
    _ORIG['forward'] = orig
    LNM.FusedLayerNorm.forward = fwd
    try:
        stack = FACE.stack_word(dev)
    except Exception:
        stack = '?'
    _STATE.update(installed=True, word=w, reason=None, opt_core=getattr(opt_core, '__version__', '?'), stack=stack, cc='%d.%d' % cc)
    print(f"[FPF] LNCORE:on word={w} — FusedLayerNorm.forward bound to opt_core {_STATE['opt_core']} kernels.ln by tier word (bf16o calls: a carried row the word resolves to is executed by the provider; the stock row fast_layernorm, uncovered widths, refusals and every non-bf16o call run the module's stream-correct fast_layernorm BY NAME); cc {_STATE['cc']}, stack {stack}", file=sys.stderr, flush=True)
    return dict(_STATE)

def uninstall():
    if _STATE['installed'] and 'forward' in _ORIG:
        import protenix.model.layer_norm.layer_norm as LNM
        LNM.FusedLayerNorm.forward = _ORIG.pop('forward')
        _STATE['installed'] = False

def report():
    return {'installed': bool(_STATE['installed']), 'word': _STATE['word'], 'opt_core': _STATE['opt_core'], 'stack': _STATE['stack'], 'cc': _STATE['cc'], **{k: int(v) for (k, v) in _STATS.items()}, 'rows': dict(_ROWS), 'byname_reasons': dict(_BYNAME), 'uncovered': dict(_UNCOVERED)}

def summary_line():
    r = report()
    rows = ','.join((f'{k}:{v}' for (k, v) in sorted(r['rows'].items()))) or 'none'
    unc = ','.join(sorted(r['uncovered'])) or 'none'
    return f"[FPF] LNCORE summary: word={r['word']} calls={r['calls']} core={r['core']} rows={rows} byname={r['byname']} (form={r['byname_form']} stock={r['byname_stock']} uncovered={r['byname_uncovered']} refused={r['byname_refused']}) classes={r['classes']} uncovered_cells={unc}"
