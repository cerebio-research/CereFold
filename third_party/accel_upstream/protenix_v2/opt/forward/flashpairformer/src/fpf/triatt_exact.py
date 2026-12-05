from __future__ import annotations
import atexit
import functools
import importlib
import os
import re
import sys
from typing import Any, Callable, Dict, Optional, Tuple
NAME = 'triatt_exact'
SWITCH = 'PTX_TRIATT_EXACT'
WORD = 'exact'
FACE = 'opt_core.kernels.triattn'
MARK = 'TRIATT_EXACT:'
FLOOR = (0, 5, 225, 0)
ROW = 'triattn_exact'
HEAD_DIM = 32
PROBE_HEADS = 8
PROBE_SIZES = (256, 512, 1536)
(TL_MODULE, TL_NAME) = ('protenix.model.triangular.layers', 'cuequivariance_triangular_attn')
(PAD8_MODULE, PAD8_NAME) = ('fpf_cueq_pad8exact', '_cue_tri')

def _fresh() -> Dict[str, Any]:
    return {'installed': False, 'marker': None, 'word': WORD, 'bind': f'tier:{WORD}', 'opt_core': None, 'cc': None, 'exact_stack': None, 'select': {}, 'exact_rows': [], 'describe': None, 'sites': [], 'site_calls': {}, 'calls': 0, 'provider': 0, 'refused': {}, 'passthrough': {}}
STATE: Dict[str, Any] = _fresh()
_BOUND: Dict[str, Dict[str, Any]] = {}
_EXIT = {'registered': False}

def enabled(environ=None) -> bool:
    v = (os.environ if environ is None else environ).get(SWITCH, '')
    if v in ('', '0'):
        return False
    if v != '1':
        raise ValueError(f"{SWITCH}={v!r}: 1 (the pair stacks' triangle attention through {FACE} by the word {WORD}) or unset/0")
    return True

def _version_tuple(text) -> Tuple[int, ...]:
    return tuple((int(x) for x in re.findall('\\d+', str(text))[:4]))

def core_version() -> str:
    import opt_core
    return str(getattr(opt_core, '__version__', '0'))

def _face():
    v = core_version()
    if _version_tuple(v) < FLOOR:
        raise RuntimeError(f"{NAME}: opt_core {v} is older than {'.'.join((str(x) for x in FLOOR))} (the first core whose kernels.triattn carries row {ROW})")
    from opt_core.kernels import triattn as T
    from opt_core.kernels.triattn import exact_member as EM
    if ROW not in tuple(getattr(T, 'ROW_NAMES', ())):
        raise RuntimeError(f'{NAME}: {FACE} of opt_core {v} carries no row {ROW}')
    return (T, EM)

def _count(d: Dict[str, int], key: str, n: int=1) -> None:
    d[key] = d.get(key, 0) + n

def _kind(exc) -> str:
    k = str(getattr(exc, 'kind', None) or type(exc).__name__).split(':', 1)[0]
    return re.sub('[\\s()]+', '_', k) or 'refusal'

def _five(q, k, v, bias, mask):
    dim = getattr(q, 'dim', None)
    if dim is None or not hasattr(k, 'dim') or (not hasattr(v, 'dim')):
        return (None, 'operands')
    r = q.dim()
    if r not in (4, 5) or k.dim() != r or v.dim() != r:
        return (None, 'rank')
    if bias is None or not hasattr(bias, 'dim') or (not 3 <= bias.dim() <= 5):
        return (None, 'bias_rank')
    if mask is not None and (not hasattr(mask, 'dim') or not 4 <= mask.dim() <= 5):
        return (None, 'mask_rank')
    lead = 5 - r
    (q5, k5, v5) = (t if lead == 0 else t.unsqueeze(0) for t in (q, k, v))
    b5 = bias
    while b5.dim() < 5:
        b5 = b5.unsqueeze(0)
    (B, N, H, S, D) = q5.shape
    if b5.shape[0] != B or b5.shape[1] != 1 or b5.shape[2] != H or (b5.shape[3] != S) or (b5.shape[4] != k5.shape[3]):
        return (None, 'bias_layout')
    m5 = None
    if mask is not None:
        m5 = mask if mask.dim() == 5 else mask.unsqueeze(0)
        if m5.shape[0] != B or m5.shape[1] != N or m5.shape[2] != 1 or (m5.shape[3] != 1) or (m5.shape[4] != k5.shape[3]):
            return (None, 'mask_layout')
    return ((q5, k5, v5, b5, m5), None)

def _bind(site: str, owner, attr: str, keyword: bool, T) -> None:
    orig = getattr(owner, attr, None)
    if not callable(orig):
        raise RuntimeError(f"{NAME}: site {site}: {getattr(owner, '__name__', owner)}.{attr} is not a callable")
    if getattr(orig, '_ptx_triatt_exact', False):
        return
    if keyword:

        def stock(Q, K, V, Bi, mask=None, scale=None, _o=orig):
            return _o(Q, K, V, Bi, mask=mask, scale=scale)
    else:

        def stock(Q, K, V, Bi, mask=None, scale=None, _o=orig):
            return _o(Q, K, V, Bi, mask, scale)
    Refusal = T.Refusal
    serve = T.triangle_attention

    @functools.wraps(orig)
    def bound(q, k, v, bias, mask=None, scale=None, *rest, **kw):
        STATE['calls'] += 1
        _count(STATE['site_calls'], site)
        if rest or kw:
            _count(STATE['passthrough'], 'arguments')
            return orig(q, k, v, bias, mask, scale, *rest, **kw)
        (five, why) = _five(q, k, v, bias, mask)
        if five is None:
            _count(STATE['passthrough'], why)
            return stock(q, k, v, bias, mask=mask, scale=scale)
        (q5, k5, v5, b5, m5) = five
        STATE['provider'] += 1
        try:
            out = serve(q5, k5, v5, b5, m5, scale, word=WORD, stock=stock)
        except Refusal as e:
            _count(STATE['refused'], _kind(e))
            out = stock(q5, k5, v5, b5, mask=m5, scale=scale)
        return out
    bound._ptx_triatt_exact = True
    bound._ptx_triatt_exact_site = site
    setattr(owner, attr, bound)
    _BOUND[site] = {'owner': owner, 'attr': attr, 'orig': orig, 'wrapper': bound}

def _unbind(site: str) -> bool:
    b = _BOUND.pop(site, None)
    if b is None:
        return False
    if getattr(b['owner'], b['attr'], None) is b['wrapper']:
        setattr(b['owner'], b['attr'], b['orig'])
        return True
    return False

def _probe(T) -> None:
    torch = sys.modules.get('torch')
    try:
        has_cuda = bool(torch is not None and torch.cuda.is_available())
    except Exception:
        has_cuda = False
    if not has_cuda:
        STATE.update(cc=None, exact_stack=None, select={}, exact_rows=[], describe=None)
        return
    cc = tuple(torch.cuda.get_device_capability())
    try:
        xs = T.exact_stack_key(cc)
    except Exception as e:
        xs = f'unkeyed[{_kind(e)}]'
    (select, describe) = ({}, None)
    for S in PROBE_SIZES:
        try:
            sel = T.select(cc, 'bf16', HEAD_DIM, PROBE_HEADS, S, 'fwd', word=WORD, exact_stack=xs)
            select[S] = str(sel.row)
            if describe is None:
                describe = str(T.describe(sel))
        except T.Refusal as e:
            select[S] = f"{e.fallback or 'stock'}[{_kind(e)}]"
    try:
        classes = {name: str(rec.get('class')) for (name, rec) in T.rows().items()}
    except Exception:
        classes = {}
    exact_rows = sorted({r for r in select.values() if classes.get(r) == 'exact'})
    STATE.update(cc=f'{cc[0]}.{cc[1]}', exact_stack=xs, select=select, exact_rows=exact_rows, describe=describe)

def _select_token(select: Dict[Any, str]) -> str:
    return ','.join((f'S{s}:{r}' for (s, r) in select.items())) or 'none'

def _marker() -> str:
    if STATE['exact_rows']:
        sizes = sorted((int(s) for (s, r) in STATE['select'].items() if r in STATE['exact_rows']))
        note = f"exact-class row {','.join(STATE['exact_rows'])} at S{'/S'.join((str(s) for s in sizes))} of the probe sizes on {STATE['exact_stack']} (bit-identical to the library op; a per-call refusal by name takes the library op)"
    elif STATE['cc'] is None:
        note = 'no cuda device in this process: the provider decides per call'
    else:
        note = f"no cell vouches an exact-class row on {STATE['exact_stack']}: every call takes the library op BY NAME through the provider"
    return f"{MARK}on({FACE} {STATE['opt_core']} word={WORD} bind=tier:{WORD} sites={'+'.join(STATE['sites'])} cc={STATE['cc'] or 'none'} select={_select_token(STATE['select'])}; {note}; EXACT-BITWISE vs the library triangle_attention D={HEAD_DIM})"

def apply(environ=None) -> Optional[str]:
    if not enabled(environ):
        return None
    if STATE['installed']:
        return STATE['marker']
    (T, _EM) = _face()
    TL = importlib.import_module(TL_MODULE)
    sites = ['tl']
    _bind('tl', TL, TL_NAME, keyword=False, T=T)
    P8 = sys.modules.get(PAD8_MODULE)
    if P8 is not None and callable(getattr(P8, PAD8_NAME, None)):
        try:
            _bind('pad8', P8, PAD8_NAME, keyword=True, T=T)
        except Exception:
            _unbind('tl')
            raise
        sites.append('pad8')
    STATE.update(installed=True, sites=sites, opt_core=core_version())
    _probe(T)
    STATE['marker'] = _marker()
    if not _EXIT['registered']:
        _EXIT['registered'] = True
        atexit.register(_print_exit_line)
    return STATE['marker']

def unapply() -> bool:
    restored = False
    for site in list(_BOUND):
        restored = _unbind(site) or restored
    STATE.clear()
    STATE.update(_fresh())
    return restored

def member_counts() -> Optional[Dict[str, Any]]:
    try:
        from opt_core.kernels.triattn import exact_member as EM
        c = EM.counts()
    except Exception:
        return None
    return {'served': int(c.get('served') or 0), 'calls': int(c.get('calls') or 0), 'refused': dict(c.get('refused') or {}), 'installed': bool(c.get('installed')), 'line': EM.evidence_line()}

def report() -> Dict[str, Any]:
    out: Dict[str, Any] = {'unit': NAME}
    for (k, v) in STATE.items():
        out[k] = dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v
    out['select'] = {str(s): r for (s, r) in STATE['select'].items()}
    m = member_counts() if STATE['installed'] else None
    out['member'] = {k: m[k] for k in ('served', 'calls', 'refused', 'installed')} if m else None
    out['member_line'] = m['line'] if m else None
    return out

def _pairs_token(d: Optional[Dict[str, int]]) -> str:
    return ','.join((f'{k}:{n}' for (k, n) in sorted((d or {}).items()))) or 'none'

def exit_line() -> str:
    r = report()
    return f"[FPF] {NAME}: {r.get('member_line') or ROW + ': no member record'} sites={'+'.join(r.get('sites') or []) or 'none'} calls={r.get('calls', 0)} provider={r.get('provider', 0)} refused={_pairs_token(r.get('refused'))} passthrough={_pairs_token(r.get('passthrough'))} select={_select_token(r.get('select') or {})} exact_stack={r.get('exact_stack') or 'none'} opt_core={r.get('opt_core')}"

def _print_exit_line() -> None:
    if STATE.get('installed'):
        try:
            print(exit_line(), file=sys.stderr, flush=True)
        except Exception:
            pass
