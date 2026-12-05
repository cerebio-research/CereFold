from __future__ import annotations
import os
import sys
import threading
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Tuple
from .oom import is_oom
from .gates import Gate
from . import report as _report
STRATEGY = 'F2.trimul'
MODES = ('stock', 'exact', 'fast')
GRID_REFUSED = 'launch_grid_y>65535'
KERNEL_OF_PROVIDER = {'fpf_v4': 'fpf_trimul_v4', 'tmk3': 'fpf_trimul'}
from .trimul_weights import WEIGHT_KEYS, BIAS_KEYS
DIRECTIONS = ('outgoing', 'incoming')
_CACHE_ATTR = '_opt_core_trimul'
_PRINT_FIRST_ERRORS = 2

class Refused(Exception):

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = str(reason)

class CannotRun(RuntimeError):
    cannot_run = True

    def __init__(self, reason: str, provider: str='', detail: str=''):
        (self.reason, self.provider) = (str(reason), str(provider))
        super().__init__("TriMul provider %s cannot run in this process (%s)%s — the mode that routes it refuses by name; run a mode without this lever (e.g. the kit's stock TriMul mode)" % (provider or '?', reason, ': ' + detail if detail else ''))

def cannot_run(exc: BaseException) -> bool:
    return bool(getattr(exc, 'cannot_run', False))

class Call:
    __slots__ = ('module', 'z', 'mask', 'direction', 'residual', 'orig', 'extra')

    def __init__(self, module: Any, z: Any, mask: Any, direction: str, residual: bool, orig: Callable[[], Any], **extra: Any):
        if direction not in DIRECTIONS:
            raise ValueError(f'direction must be one of {DIRECTIONS}, not {direction!r}')
        (self.module, self.z, self.mask, self.direction, self.residual, self.orig, self.extra) = (module, z, mask, direction, bool(residual), orig, extra)

    @property
    def n_tokens(self) -> int:
        return int(self.z.shape[-2])

    @property
    def channels(self) -> int:
        return int(self.z.shape[-1])

class Provider:

    def __init__(self, name: str, fn: Callable[[Call], Any], eligible: Optional[Callable[[Call], None]]=None, kernel: Optional[str]=None, version: Optional[str]=None):
        (self.name, self.fn, self.eligible, self.kernel, self.version) = (name, fn, eligible or (lambda call: None), kernel, version)
        self.resolved_from = None
        self.cells: Dict[str, int] = {}
        self._lock = threading.Lock()

    def note_cell(self, word: str) -> int:
        with self._lock:
            self.cells[word] = self.cells.get(word, 0) + 1
            return self.cells[word]

    def describe(self) -> str:
        if self.kernel is None:
            return f"{self.name}@{self.version or 'local'}"
        return f"{self.kernel}@{self.version or '?'}"

def _import(name: str):
    import importlib
    try:
        return importlib.import_module(name)
    except ImportError as e:
        raise Refused('import:%s(%s)' % (name, str(e).split('\n')[0][:60].replace(' ', '_')))

def _resolved_from(top_name: str) -> str:
    try:
        from . import kernels as _k
        mod = sys.modules.get(top_name)
        where = os.path.abspath(getattr(mod, '__file__', '') or '')
        core = os.path.abspath(_k.carried_path(top_name))
        if os.path.isdir(core):
            return 'core' if where.startswith(core + os.sep) else 'kit'
        return 'core' if where == core else 'kit'
    except Exception:
        return 'kit'

def _weights(call: Call, weights_of: Callable[[Any], Mapping[str, Any]]) -> Dict[str, Any]:
    w = dict(weights_of(call.module))
    missing = [k for k in WEIGHT_KEYS if k not in w or w[k] is None]
    if missing:
        raise Refused('weights_missing:' + '+'.join(missing))
    unknown = [k for k in w if k not in WEIGHT_KEYS and k not in BIAS_KEYS]
    if unknown:
        raise Refused('weights_unknown:' + '+'.join(sorted(unknown)))
    return w

def _cache(module: Any) -> dict:
    c = getattr(module, _CACHE_ATTR, None)
    if c is None:
        c = {}
        try:
            setattr(module, _CACHE_ATTR, c)
        except Exception:
            pass
    return c

def _compute_input(call: Call, autocast_input: bool):
    import torch
    z = call.z
    if autocast_input and torch.is_autocast_enabled():
        dt = torch.get_autocast_dtype(z.device.type) if hasattr(torch, 'get_autocast_dtype') else torch.get_autocast_gpu_dtype()
        if z.dtype != dt:
            z = z.to(dt)
    return z

def fpf_v4(weights_of: Callable[[Any], Mapping[str, Any]], *, pad: int=16, autocast_input: bool=True, cache_key: str='F2.fpf_v4') -> Provider:

    def _packed(call: Call, G):
        z = call.extra.get('_z_in')
        if z is None:
            z = _compute_input(call, autocast_input)
            call.extra['_z_in'] = z
        c = _cache(call.module)
        key = ('fpf_v4', cache_key, str(z.dtype))
        w = c.get(key)
        if w is None:
            t = _weights(call, weights_of)
            w = G.pack_weights(cache_owner=None, cache_key=cache_key, **{k: v.detach() if hasattr(v, 'detach') else v for (k, v) in t.items()})
            c[key] = w
        return (z, w)

    def eligible(call: Call) -> None:
        G = _import('fpf_trimul_v4.generic')
        if prov.version is None:
            prov.version = str(getattr(G, 'COUNTS', {}).get('version') or getattr(sys.modules.get('fpf_trimul_v4'), '__version__', None) or '?')
            prov.resolved_from = _resolved_from('fpf_trimul_v4')
        if not getattr(call.z, 'is_cuda', False):
            raise Refused('device:%s' % getattr(getattr(call.z, 'device', None), 'type', 'unknown'))
        if call.z.dim() not in (3, 4):
            raise Refused('rank:%d' % call.z.dim())
        (z, w) = _packed(call, G)
        (ok, why) = G.supported(z, call.mask, weights=w)
        if not ok:
            if _v4_cannot_run(G, reason=why):
                raise CannotRun(str(why), prov.name)
            raise Refused(str(why).replace(' ', '_')[:80])

    def fn(call: Call):
        G = sys.modules.get('fpf_trimul_v4.generic') or _import('fpf_trimul_v4.generic')
        (z, w) = _packed(call, G)
        try:
            return G.trimul(z, call.mask, direction=call.direction, weights=w, residual=call.residual, pad=pad)
        except G.TrimulUnsupported as e:
            if _v4_cannot_run(G, exc=e):
                if cannot_run(e):
                    raise
                raise CannotRun(str(getattr(e, 'reason', '')), prov.name, str(e)[:200]) from e
            raise Refused(str(getattr(e, 'reason', e)).replace(' ', '_')[:80]) from None
    prov = Provider('fpf_v4', fn, eligible, kernel='fpf_trimul_v4')
    return prov
_V4_CANNOT_RUN = ('none', 'probe-failed')

def _v4_cannot_run(G, *, exc: Optional[BaseException]=None, reason: Any=None) -> bool:
    if exc is not None and getattr(exc, 'cannot_run', None) is not None:
        return bool(exc.cannot_run)
    r = reason if reason is not None else getattr(exc, 'reason', '')
    f = getattr(G, 'cannot_run', None)
    if callable(f):
        try:
            return bool(f(r))
        except (TypeError, ValueError):
            pass
    head = str(r).split(':', 1)[0].strip()
    return head in _V4_CANNOT_RUN

def tmk3(weights_of: Callable[[Any], Mapping[str, Any]], *, mode: str='exact', contract: Optional[str]=None, eps: float=1e-05, autocast_input: bool=True, key: Optional[str]=None, n_min: int=101, cache_key: str='F2.tmk3') -> Provider:
    if mode not in ('exact', 'fast'):
        raise ValueError("tmk3 mode must be 'exact' or 'fast'")

    def _mods():
        K = _import('fpf_trimul.kernels')
        Tm = _import('fpf_trimul.trimul')
        return (K, Tm)

    def _packed(call: Call, K, cdt):
        import torch
        c = _cache(call.module)
        ck = ('tmk3', cache_key, str(cdt))
        w = c.get(ck)
        if w is None:
            t = _weights(call, weights_of)
            if any((t.get(b) is not None for b in BIAS_KEYS)):
                raise Refused('biases_unsupported_by_tmk3')

            def cc(x):
                return x.detach().to(cdt).contiguous()

            def n(x):
                return x.detach().contiguous()
            w = K.pack_weights(n(t['ln_in_w']), n(t['ln_in_b']), cc(torch.cat([t['w_ap'], t['w_bp']], 0)), cc(torch.cat([t['w_ag'], t['w_bg']], 0)), n(t['ln_out_w']), n(t['ln_out_b']), cc(t['w_o']), cc(t['w_og']))
            c[ck] = w
        return w

    def _cdt(call: Call):
        import torch
        if autocast_input and torch.is_autocast_enabled():
            return torch.get_autocast_dtype(call.z.device.type) if hasattr(torch, 'get_autocast_dtype') else torch.get_autocast_gpu_dtype()
        return _weights(call, weights_of)['w_ap'].dtype

    def eligible(call: Call) -> None:
        (K, Tm) = _mods()
        if prov.version is None:
            top = sys.modules.get('fpf_trimul')
            prov.version = '%s/%s' % (getattr(top, '__version__', None) or getattr(Tm, 'VERSION', None) or '3.x', mode)
            prov.resolved_from = _resolved_from('fpf_trimul')
        pm = getattr(Tm, '_MODE', None) or getattr(Tm, 'MODE', None)
        if pm is not None and str(pm) != mode:
            raise Refused('package_mode:%s' % pm)
        if not getattr(call.z, 'is_cuda', False):
            raise Refused('device:%s' % getattr(getattr(call.z, 'device', None), 'type', 'unknown'))
        if call.z.dim() not in (3, 4):
            raise Refused('rank:%d' % call.z.dim())
        (N, C) = (call.n_tokens, call.channels)
        if N < n_min:
            raise Refused('n<%d' % n_min)
        cdt = _cdt(call)
        cls = {'torch.bfloat16': 'bf16', 'torch.float32': 'fp32', 'torch.float16': 'fp16'}.get(str(cdt), str(cdt))
        verdict = getattr(Tm, 'cell_verdict', None)
        if verdict is not None:
            (kind, word) = verdict(cdt, C)
            if kind in ('off', 'unsupported'):
                raise Refused(word)
            if kind == 'unverified':
                call.extra['cell_word'] = word
        else:
            isv = getattr(Tm, 'is_verified', None)
            if isv is not None and (not isv(cdt, C)):
                raise Refused('cell:%s_C%d' % (cls, C))
        grid_y = getattr(K, 'launch_grid_y', None)
        if grid_y is not None and grid_y(N, C, Tm._select_cfg(cdt, N, C)) > K.CUDA_GRID_Y_MAX:
            raise Refused(GRID_REFUSED)
        if call.mask is not None and call.mask.dim() not in (2, 3):
            raise Refused('mask_rank:%d' % call.mask.dim())

    def fn(call: Call):
        import torch
        (K, Tm) = _mods()
        cdt = _cdt(call)
        w = _packed(call, K, cdt)
        z = call.z
        zs = z if z.dim() == 4 else z[None]
        m = call.mask
        ms = None if m is None else m if m.dim() == 3 else m[None]
        N = call.n_tokens
        ctr = contract if contract is not None else getattr(Tm, 'CONTRACT', 'cublas')
        outs = []
        for b in range(zs.shape[0]):
            zb = zs[b].contiguous()
            mb = None if ms is None else ms[min(b, ms.shape[0] - 1)]
            outs.append(K.trimul_forward(zb, call.direction, mb, w, eps=eps, residual=call.residual, cfg=Tm._select_cfg(cdt, N, zb.shape[-1]), contract=ctr, key=key, cdt=cdt))
        return torch.stack(outs, 0) if z.dim() == 4 else outs[0]
    prov = Provider('tmk3.%s' % mode, fn, eligible, kernel='fpf_trimul')
    return prov

def custom(name: str, fn: Callable[[Call], Any], eligible: Optional[Callable[[Call], None]]=None, version: Optional[str]=None) -> Provider:
    return Provider(name, fn, eligible, kernel=None, version=version or 'local')

def by_word(weights_of: Callable[[Any], Mapping[str, Any]], word: str, *, prefer: Optional[Tuple[str, ...]]=None, residency: Optional[str]=None, stock: Optional[Callable[..., Any]]=None, name: Optional[str]=None, pad: int=16, contract: str='bf16', cache_key: str='F2.by_word') -> Provider:
    from .kernels import trimul as KT

    def _facts(call: Call):
        import torch
        z = call.z
        zs = z if z.dim() == 4 else z[None]
        (prec, _cdt) = KT.call_precision(zs)
        c = _cache(call.module)
        st = c.get(('by_word', 'stack'))
        if st is None:
            st = c['by_word', 'stack'] = KT.stack_word(zs)
        bwd = bool(torch.is_grad_enabled() and z.requires_grad)
        res = 'fp32' if prec.startswith('f32z_') else residency
        dt = prec.split('_')[-1] if prec.startswith('f32z_') else 'fp32' if prec == 'tf32' else prec
        return (zs, KT._device_cc(zs), dt, res, prec == 'tf32', bwd, st)

    def eligible(call: Call) -> None:
        if not getattr(call.z, 'is_cuda', False):
            raise Refused('device:%s' % getattr(getattr(call.z, 'device', None), 'type', 'unknown'))
        if call.z.dim() not in (3, 4):
            raise Refused('rank:%d' % call.z.dim())
        (zs, cc, dt, res, tf32, bwd, st) = _facts(call)
        t = _weights(call, weights_of)
        D = int(t['w_ap'].shape[0])
        try:
            sel = KT.select(cc, dt, call.channels, D, call.n_tokens, call.direction, word=word, residency=res, backward=bwd, prefer=prefer, stack=st, tf32=tf32, has_cueq=True if stock is not None else None, batch=int(zs.shape[0]))
            KT.admits(sel.row, cc, dt, call.channels, D, call.n_tokens, residency=res, backward=bwd, residual=call.residual, batch=int(zs.shape[0]), abi=KT.tx_abi_tag() if sel.row.startswith('tx_sm90a') else None)
        except KT.Refusal as e:
            raise Refused(('%s:%s' % (e.row, e.kind) if e.row else e.kind).replace(' ', '_')[:120]) from None
        call.extra['trimul_selection'] = sel
        if prov.version is None or prov.kernel != 'trimul:%s' % sel.row:
            (prov.kernel, prov.version) = ('trimul:%s' % sel.row, '%s/%s' % (word, sel.cell or 'no-cell'))
            prov.resolved_from = 'core'

    def fn(call: Call):
        sel = call.extra.get('trimul_selection')
        c = _cache(call.module).setdefault(('by_word', cache_key), {})
        try:
            return KT.triangle_multiplication(call.z, call.mask, direction=call.direction, weights=_weights(call, weights_of), word=word, selection=sel, residual=call.residual, prefer=prefer, residency=residency, stock=stock, cache=c, pad=pad, contract=contract)
        except KT.Refusal as e:
            raise Refused(('%s:%s' % (e.row, e.kind) if e.row else e.kind).replace(' ', '_')[:120]) from None
    prov = Provider(name or 'trimul:%s' % word, fn, eligible, kernel='trimul')
    return prov

class Lever:

    def __init__(self, tag: str, mode: str, *, provider: Optional[Provider]=None, small: Optional[Provider]=None, min_tokens: int=0, expected: Iterable[str]=('mode_stock', 'below_min_tokens'), strict: Optional[bool]=None, stream=None):
        if mode not in MODES:
            raise ValueError(f'mode must be one of {MODES}, not {mode!r}')
        if mode != 'stock' and provider is None:
            raise ValueError(f'mode {mode!r} routes a kernel: pass provider=')
        (self.tag, self.mode, self.provider, self.small, self.min_tokens) = (tag, mode, provider, small, int(min_tokens))
        self.expected = tuple(expected)
        self.strict = os.environ.get('OPT_CORE_TRIMUL_STRICT', '0') == '1' if strict is None else bool(strict)
        self.stream = stream
        self._lock = threading.Lock()
        self.counts = {d: {} for d in DIRECTIONS}
        self.first = None
        self._printed_errors = 0

    def _count(self, direction: str, event: str) -> int:
        with self._lock:
            d = self.counts[direction]
            d[event] = d.get(event, 0) + 1
            return d[event]

    def census(self) -> dict:
        with self._lock:
            (served, fb, err) = (0, {}, {})
            for d in DIRECTIONS:
                for (ev, n) in self.counts[d].items():
                    (kind, _, rest) = ev.partition(':')
                    if kind == 'served':
                        served += n
                    elif kind == 'fallback':
                        fb[rest] = fb.get(rest, 0) + n
                    elif kind == 'error':
                        err[rest] = err.get(rest, 0) + n
            p = self.provider
            cells = {}
            for q in (self.provider, self.small):
                for (wd, n) in (getattr(q, 'cells', None) or {}).items():
                    cells[wd] = cells.get(wd, 0) + n
            return {'strategy': STRATEGY, 'mode': self.mode, 'provider': None if p is None else p.name, 'kernel': None if p is None else p.describe(), 'origin': None if p is None else p.resolved_from or 'none', 'served': served, 'fallback': fb, 'errors': err, 'cells': cells, 'by_direction': {d: dict(v) for (d, v) in self.counts.items()}, 'first': self.first, 'expected': list(self.expected), 'min_tokens': self.min_tokens}

    def _expected(self, reason: str) -> bool:
        return any((reason == e or reason.startswith(e + ':') or reason.startswith(e) for e in self.expected))

    def gate(self) -> Gate:
        c = self.census()
        if c['errors']:
            return Gate(name=STRATEGY, ok=False, reason='kernel errors: ' + _report.kv(errors=dict(sorted(c['errors'].items()))), details=c)
        unexpected = {r: n for (r, n) in c['fallback'].items() if not self._expected(r)}
        if unexpected:
            return Gate(name=STRATEGY, ok=False, reason='unexpected fallback: ' + _report.kv(fallback=dict(sorted(unexpected.items()))), details=c)
        n_calls = c['served'] + sum(c['fallback'].values())
        if self.mode != 'stock' and n_calls > 0 and (c['served'] == 0):
            from .counters import stock_by_cell_aside
            aside = stock_by_cell_aside(c['fallback'], c['served'], c['errors'])
            if aside:
                return Gate(name=STRATEGY, ok=True, details=dict(c, aside=aside), words=('aside:' + aside,))
            return Gate(name=STRATEGY, ok=False, reason='mode %s routed %s but served 0 of %d calls' % (self.mode, c['kernel'], n_calls), details=c)
        return Gate(name=STRATEGY, ok=True, details=c)

    def line(self, state: Optional[str]=None, reason: Optional[str]=None) -> str:
        c = self.census()
        g = self.gate()
        st = state or ('off' if self.mode == 'stock' else 'on')
        if st not in ('on', 'off', 'skipped'):
            raise ValueError('state must be on|off|skipped')
        if st == 'skipped' and (not reason):
            raise ValueError('state=skipped needs reason=')
        first = 'none' if not c['first'] else '%dx%d/%s/%s' % (c['first']['N'], c['first']['C'], c['first']['dtype'], c['first']['direction'])
        pairs = [('name', STRATEGY), ('state', st)]
        if reason or st != 'on':
            pairs.append(('reason', reason or ('mode_stock' if st == 'off' else None)))
        pairs += [('impl', c['kernel'] or 'none'), ('origin', c['origin'] or 'none'), ('served', c['served']), ('fallback', sum(c['fallback'].values())), ('fallback_by', dict(sorted(c['fallback'].items()))), ('min_tokens', self.min_tokens), ('shapes', first), ('mode', self.mode), ('errors', dict(sorted(c['errors'].items())))]
        if c['cells']:
            pairs.append(('cells', ','.join(('%s:%d' % kv for kv in sorted(c['cells'].items())))))
        if g.ok and (g.details or {}).get('aside'):
            pairs.append(('aside', g.details['aside']))
        pairs.append(('gate', 'ok' if g.ok else 'refused'))
        return _report.prefix(self.tag) + ' LEVER ' + _report.kv(*pairs)

    def register_exit_line(self) -> bool:
        return _report.register_exit_tally(self.tag + '/' + STRATEGY, self.line)

    def _log(self, msg: str) -> None:
        print(_report.prefix(self.tag) + ' ' + STRATEGY + ' ' + msg, file=self.stream or sys.stderr, flush=True)

    def serve(self, call: Call):
        d = call.direction
        if self.mode == 'stock' or self.provider is None:
            self._count(d, 'fallback:mode_stock')
            return call.orig()
        prov = self.provider
        if call.n_tokens < self.min_tokens:
            if self.small is None:
                self._count(d, 'fallback:below_min_tokens')
                return call.orig()
            prov = self.small
        try:
            prov.eligible(call)
        except Refused as r:
            self._count(d, 'fallback:' + r.reason)
            return call.orig()
        try:
            out = prov.fn(call)
        except Refused as r:
            self._count(d, 'fallback:' + r.reason)
            return call.orig()
        except Exception as e:
            if is_oom(e):
                raise
            if cannot_run(e):
                raise
            n = self._count(d, 'error:' + type(e).__name__)
            if self.strict:
                raise
            with self._lock:
                self._printed_errors += 1
                say = self._printed_errors <= _PRINT_FIRST_ERRORS
            if say:
                self._log('KERNEL ERROR provider=%s direction=%s n=%d -> engine forward for this call: %r' % (prov.name, d, n, e))
            return call.orig()
        if self._count(d, 'served:' + prov.name) == 1 and self.first is None:
            with self._lock:
                if self.first is None:
                    self.first = {'N': call.n_tokens, 'C': call.channels, 'dtype': str(getattr(call.z, 'dtype', '?')).replace('torch.', ''), 'direction': d, 'provider': prov.name}
        word = call.extra.get('cell_word')
        if word and prov.note_cell(word) == 1:
            self._log('cells=%s: provider %s serves a (dtype, C) class with no certification record on its default tiles — named, not refused' % (word, prov.name))
        return out

def _selftest() -> int:

    class Z:

        def __init__(self, n, c):
            self.shape = (n, n, c)
            (self.is_cuda, self.dtype) = (True, 'bfloat16')

        def dim(self):
            return 3
    served = []

    def fn(call):
        served.append(call.n_tokens)
        return 'kernel'

    def elig(call):
        if call.channels != 128:
            raise Refused('c=%d' % call.channels)

    def boom(call):
        raise RuntimeError('boom')
    lv = Lever('acme-opt', 'fast', provider=custom('fake', fn, elig, '0'), min_tokens=101, expected=('mode_stock', 'below_min_tokens', 'c=64'))
    orig = lambda : 'stock'
    assert lv.serve(Call(None, Z(300, 128), None, 'outgoing', False, orig)) == 'kernel'
    assert lv.serve(Call(None, Z(50, 128), None, 'incoming', False, orig)) == 'stock'
    assert lv.serve(Call(None, Z(300, 64), None, 'incoming', False, orig)) == 'stock'
    assert lv.gate().ok, lv.gate().reason
    assert lv.serve(Call(None, Z(300, 256), None, 'outgoing', False, orig)) == 'stock'
    g = lv.gate()
    assert not g.ok and 'c=256' in (g.reason or '') and ('c=64' not in (g.reason or '')), g.reason
    ln = lv.line()
    assert ln == '[acme-opt] LEVER name=F2.trimul state=on impl=fake@0 origin=none served=1 fallback=3 fallback_by=below_min_tokens:1,c=256:1,c=64:1 min_tokens=101 shapes=300x128/bfloat16/outgoing mode=fast errors=none gate=refused', ln
    assert lv.line(state='skipped', reason='route_check').startswith('[acme-opt] LEVER name=F2.trimul state=skipped reason=route_check impl=fake@0'), lv.line(state='skipped', reason='route_check')
    lv2 = Lever('acme-opt', 'exact', provider=custom('bad', boom), strict=False, stream=open(os.devnull, 'w'))
    assert lv2.serve(Call(None, Z(300, 128), None, 'outgoing', True, orig)) == 'stock'
    assert not lv2.gate().ok and 'RuntimeError' in lv2.gate().reason
    lv3 = Lever('acme-opt', 'stock')
    assert lv3.serve(Call(None, Z(300, 128), None, 'outgoing', False, orig)) == 'stock' and lv3.gate().ok
    assert lv3.census()['fallback'] == {'mode_stock': 1}
    assert lv3.line().startswith('[acme-opt] LEVER name=F2.trimul state=off reason=mode_stock impl=none'), lv3.line()
    try:
        Call(None, Z(3, 3), None, 'sideways', False, orig)
        raise AssertionError('direction not validated')
    except ValueError:
        pass
    print('opt_core.trimul selftest ok:', ln)
    return 0
if __name__ == '__main__':
    sys.exit(_selftest())
