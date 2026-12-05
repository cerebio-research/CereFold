from __future__ import annotations
import atexit
import json
import os
import re
import sys
import threading
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple
__all__ = ['ENV_FILE', 'ENV_PRINT', 'OUTCOMES', 'ALERT_OUTCOMES', 'TOKEN_WORDS', 'KEY_FIELDS', 'TOKEN_RE', 'EXIT_TAG', 'record', 'set_context', 'context', 'table', 'tokens', 'alerts', 'dump', 'reset', 'write', 'summarize', 'cell_census_dump', 'clean', 'bucket_word', 'nearest', 'Nearest', 'exit_lines', 'EXIT_MAX_TOKENS', 'INHERITED_SPLIT', 'SIBLING_NOTE', 'SIBLING_COUNT', 'EXACT_VOUCH_WORD', 'GAP_KINDS', 'sibling_note', 'normalize_entry', 'gap_kind', 'true_gaps', 'parse_token', 'parse_log', 'main']
ENV_FILE = 'OPT_CORE_CELL_CENSUS'
ENV_PRINT = 'OPT_CORE_CELL_CENSUS_PRINT'
OUTCOMES = ('cell_hit', 'inherited', 'named_fallback', 'stock', 'opt_in')
ALERT_OUTCOMES = ('inherited', 'named_fallback')
TOKEN_WORDS = {'inherited': 'UNCOVERED_CELL', 'named_fallback': 'NAMED_FALLBACK', 'cell_hit': 'CELL_HIT', 'stock': 'STOCK_CELL', 'opt_in': 'OPT_IN'}
KEY_FIELDS = ('provider', 'cc', 'stack', 'dtype', 'shape', 'bucket', 'form', 'word')
CONTEXT_AXES = ('engine', 'mode', 'card', 'size')
INHERITED_SPLIT = ('inherited_size', 'inherited_guard', 'inherited_family')
SIBLING_NOTE = 'inherited_stack(measured_on=%s)'
SIBLING_COUNT = 'sibling_stack'
EXACT_VOUCH_WORD = 'exact_vouch_not_recorded'
GAP_KINDS = ('size', 'guard', 'family', 'exact_vouch')
TOKEN_RE = re.compile('^(UNCOVERED_CELL|NAMED_FALLBACK|CELL_HIT|STOCK_CELL|OPT_IN):([a-z0-9_]+)\\|cc([^| ]+)\\|([^| ]+)\\|([^| ]+)\\|([^| ]+)\\|([^| ]+)\\|([^| ]+) word=(\\S+)(?: refused=(\\S+))? served=(\\S+)(?: (?:nearest|cell)=(\\S+))?(?: note=(\\S+))?$')
SCHEMA = 'opt_core.cell_census/1'
EXIT_TAG = 'opt_core/cells'
EXIT_VERB = 'CELLS'
EXACT_CLASSES = ('exact', 'bitwise', 'stock')
_LOCK = threading.Lock()
_ENTRIES: Dict[tuple, Dict[str, Any]] = {}
_CONTEXT: Dict[str, Any] = {}
_STATE: Dict[str, Any] = {'t0': None, 'atexit': False, 'seq': 0, 'errors': 0, 'written': None}

def clean(value: Any, limit: int=96, keep_bar: bool=False) -> str:
    if value is None:
        return '-'
    s = str(value).strip()
    if not s:
        return '-'
    s = re.sub('\\s+', '_', s)
    if not keep_bar:
        s = s.replace('|', '/')
    return s[:limit]

def bucket_word(n: Any, cell_id: Optional[str]=None, inside: bool=True) -> str:
    if inside and cell_id:
        for part in str(cell_id).split('|'):
            if part.startswith('N<='):
                return part.split('+')[0]
    return 'N=%s' % ('-' if n is None else clean(n, 24))

def _key_of(provider: str, key: Mapping[str, Any]) -> Dict[str, str]:
    out = {'provider': clean(provider, 32).lower()}
    for f in KEY_FIELDS[1:]:
        out[f] = clean(key.get(f) if isinstance(key, Mapping) else None, 96)
    if out['cc'].startswith('cc'):
        out['cc'] = out['cc'][2:] or '-'
    return out

def _token(e: Mapping[str, Any]) -> str:
    head = '%s:%s|cc%s|%s|%s|%s|%s|%s word=%s' % (TOKEN_WORDS[e['outcome']], e['provider'], e['cc'], e['stack'], e['dtype'], e['shape'], e['bucket'], e['form'], e['word'])
    if e['outcome'] == 'named_fallback':
        line = '%s refused=%s served=%s' % (head, e['refused'] or '-:-', e['served'])
    elif e['outcome'] == 'inherited':
        line = '%s served=%s nearest=%s' % (head, e['served'], e['cell'] or 'none')
    else:
        line = '%s served=%s cell=%s' % (head, e['served'], e['cell'] or 'none')
    if e.get('note') and e['note'] != '-':
        line += ' note=%s' % e['note']
    return line

def set_context(**kw: Any) -> Dict[str, Any]:
    with _LOCK:
        for (k, v) in kw.items():
            if v is None:
                _CONTEXT.pop(k, None)
            else:
                _CONTEXT[str(k)] = v if isinstance(v, (int, float, bool)) else str(v)
        return dict(_CONTEXT)

def context() -> Dict[str, Any]:
    with _LOCK:
        return dict(_CONTEXT)

def _print_level() -> int:
    v = os.environ.get(ENV_PRINT, '')
    return 2 if v == '2' else 1 if v == '1' else -1 if v == '0' else 0

def _arm_atexit() -> None:
    if _STATE['atexit']:
        return
    _STATE['atexit'] = True
    if _print_level() < 0:
        if os.environ.get(ENV_FILE):
            atexit.register(write)
        return
    try:
        from . import report as _report
        _report.register_exit_tally(EXIT_TAG, _exit_text)
    except Exception:
        atexit.register(_atexit_print)

def record(provider: str, key: Mapping[str, Any], outcome: str, served_row: Any, cell_id: Optional[str]=None, note: str='', refused: Optional[str]=None) -> Optional[Dict[str, Any]]:
    try:
        if outcome not in OUTCOMES:
            outcome = 'opt_in' if outcome is None else clean(outcome, 24)
            if outcome not in OUTCOMES:
                _STATE['errors'] += 1
                return None
        k = _key_of(provider, key)
        kt = tuple((k[f] for f in KEY_FIELDS))
        served = clean(served_row, 64)
        cell = None if cell_id is None else clean(cell_id, 128, keep_bar=True)
        ref = None if refused is None else clean(refused, 128)
        nt = clean(note, 160) if note else ''
        with _LOCK:
            e = _ENTRIES.get(kt)
            if e is not None and e['outcome'] == outcome and (e['served'] == served) and (e['cell'] == cell) and (e['refused'] == ref):
                e['n'] += 1
                return dict(e)
            now = time.time()
            if _STATE['t0'] is None:
                _STATE['t0'] = now
            _STATE['seq'] += 1
            if e is None:
                e = dict(k)
                e.update(outcome=outcome, served=served, cell=cell, refused=ref, note=nt, n=1, revised=0, seq=_STATE['seq'], t=round(now - _STATE['t0'], 3), context=dict(_CONTEXT))
                _ENTRIES[kt] = e
            else:
                e.update(outcome=outcome, served=served, cell=cell, refused=ref, note=nt, n=e['n'] + 1, revised=e['revised'] + 1, seq=_STATE['seq'], context=dict(_CONTEXT))
            e['token'] = _token(e)
            out = dict(e)
            _arm_atexit()
        lvl = _print_level()
        if lvl >= 2 or (lvl == 1 and outcome in ALERT_OUTCOMES):
            print(out['token'], file=sys.stderr, flush=True)
        return out
    except Exception:
        _STATE['errors'] = int(_STATE.get('errors', 0) or 0) + 1
        return None

class Nearest(tuple):
    __slots__ = ()

    def __new__(cls, cell_id, relation, why):
        return tuple.__new__(cls, (cell_id, relation, why))
    cell_id = property(lambda self: self[0])
    relation = property(lambda self: self[1])
    why = property(lambda self: self[2])

def _is_exact_class(cls: Any) -> bool:
    return str(cls or '').lower().startswith(EXACT_CLASSES)

def _cls_ok(query_cls: Any, cand_cls: Any) -> bool:
    if not _is_exact_class(query_cls):
        return True
    c = str(cand_cls or '').lower()
    return bool(c) and c.startswith(EXACT_CLASSES)

def _vouched_on(c: Mapping[str, Any]) -> List[Any]:
    v = c.get('vouched_on')
    if v is None:
        v = c.get('stack')
    if v is None:
        return []
    return list(v) if isinstance(v, (list, tuple, set, frozenset)) else [v]

def nearest(query: Mapping[str, Any], candidates: Iterable[Mapping[str, Any]]) -> Nearest:
    try:
        n = int(query.get('n'))
    except (TypeError, ValueError):
        return Nearest(None, None, 'n:unparsable')
    pool = [c for c in candidates if isinstance(c, Mapping) and c.get('id') is not None]
    if not pool:
        return Nearest(None, None, 'family:empty')
    for guard in ('cc', 'dtype', 'cls', 'vouch', 'form', 'shape'):
        if guard == 'cls':
            kept = [c for c in pool if _cls_ok(query.get('cls'), c.get('cls'))]
        elif guard == 'vouch':
            if not _is_exact_class(query.get('cls')):
                continue
            st = query.get('stack')
            want = clean(st, 96, keep_bar=True) if st not in (None, '') else None
            kept = [] if want is None else [c for c in pool if want in {clean(v, 96, keep_bar=True) for v in _vouched_on(c)}]
            if not kept:
                return Nearest(None, None, 'vouch:%s' % (clean(st, 48) if want is not None else 'stack_unknown'))
        else:
            want = clean(query.get(guard), 96, keep_bar=True)
            kept = [c for c in pool if clean(c.get(guard), 96, keep_bar=True) == want]
        if not kept:
            return Nearest(None, None, '%s:%s' % (guard, clean(query.get(guard), 48)))
        pool = kept
    sized = []
    for c in pool:
        try:
            sized.append((int(c.get('size')), c))
        except (TypeError, ValueError):
            continue
    if not sized:
        return Nearest(None, None, 'size:none_measured')
    at_or_above = sorted(((sz, str(c['id'])) for (sz, c) in sized if sz >= n))
    if at_or_above:
        return Nearest(at_or_above[0][1], 'covered', 'bucket:N<=%d' % at_or_above[0][0])
    best = sorted(((abs(sz - n), -sz, str(c['id'])) for (sz, c) in sized))[0]
    return Nearest(best[2], 'nearest_size', 'nearest:N<=%d' % -best[1])

def table() -> List[Dict[str, Any]]:
    with _LOCK:
        return [dict(e) for e in _ENTRIES.values()]

def tokens(outcomes: Optional[Iterable[str]]=None) -> List[str]:
    keep = None if outcomes is None else set(outcomes)
    return [e['token'] for e in table() if keep is None or e['outcome'] in keep]

def alerts() -> List[str]:
    return tokens(ALERT_OUTCOMES)

def reset() -> None:
    with _LOCK:
        _ENTRIES.clear()
        _CONTEXT.clear()
        _STATE.update(t0=None, seq=0, written=None)

def _counts(entries: Iterable[Mapping[str, Any]]) -> Dict[str, int]:
    c = {o: 0 for o in OUTCOMES}
    for e in entries:
        c[e['outcome']] = c.get(e['outcome'], 0) + 1
    return c

def dump(fmt: str='json') -> str:
    rows = table()
    if fmt == 'tsv':
        cols = list(KEY_FIELDS) + ['outcome', 'served', 'cell', 'refused', 'note', 'n', 'revised'] + list(CONTEXT_AXES) + ['token']
        lines = ['\t'.join(cols)]
        for e in rows:
            ctx = e.get('context') or {}
            vals = [str(e.get(c, '')) if c not in CONTEXT_AXES else str(ctx.get(c, '')) for c in cols]
            lines.append('\t'.join(('' if v == 'None' else v for v in vals)))
        return '\n'.join(lines) + '\n'
    if fmt != 'json':
        raise ValueError("fmt must be 'json' or 'tsv' (got %r)" % (fmt,))
    doc = {'schema': SCHEMA, 'pid': os.getpid(), 'context': context(), 'counts': _counts(rows), 'errors': int(_STATE.get('errors', 0) or 0), 'tokens': [e['token'] for e in rows], 'alerts': [e['token'] for e in rows if e['outcome'] in ALERT_OUTCOMES], 'entries': rows}
    return json.dumps(doc, indent=1, sort_keys=False, default=str) + '\n'

def cell_census_dump(fmt: str='json') -> str:
    return dump(fmt)

def _target_path(value: str) -> str:
    if value.endswith(('/', os.sep)) or os.path.isdir(value):
        return os.path.join(value, 'cell_census.%d.json' % os.getpid())
    return value

def write(path: Optional[str]=None) -> Optional[str]:
    value = path or os.environ.get(ENV_FILE)
    if not value:
        return None
    try:
        target = _target_path(str(value))
        d = os.path.dirname(os.path.abspath(target))
        if d and (not os.path.isdir(d)):
            os.makedirs(d, exist_ok=True)
        tmp = target + '.tmp%d' % os.getpid()
        with open(tmp, 'w', encoding='utf-8') as fh:
            fh.write(dump('json'))
        os.replace(tmp, target)
        _STATE['written'] = target
        return target
    except Exception as e:
        print('opt_core.cell_census: could not write %r: %s: %s' % (value, type(e).__name__, e), file=sys.stderr)
        return None
EXIT_MAX_TOKENS = 400

def exit_lines(max_tokens: Optional[int]=EXIT_MAX_TOKENS) -> List[str]:
    rows = table()
    c = _counts(rows)
    ctx = context()
    al = [e['token'] for e in rows if e['outcome'] in ALERT_OUTCOMES]
    head = '[opt_core] %s pid=%d keys=%d %s alerts=%d dump=%s' % (EXIT_VERB, os.getpid(), len(rows), ' '.join(('%s=%d' % (o, c[o]) for o in OUTCOMES)), len(al), _STATE.get('written') or 'none')
    if ctx:
        head += ' context=' + ','.join(('%s:%s' % (k, clean(v, 32)) for (k, v) in ctx.items()))
    if max_tokens is not None and len(al) > int(max_tokens):
        rest = len(al) - int(max_tokens)
        al = al[:int(max_tokens)] + ['[opt_core] %s pid=%d more=%d (every token: the dump / opt_core.cell_census.alerts())' % (EXIT_VERB, os.getpid(), rest)]
    return [head] + al

def _exit_text() -> str:
    write()
    return '\n'.join(exit_lines())

def _atexit_print() -> None:
    try:
        text = _exit_text()
        if text:
            sys.stderr.write(text + '\n')
            sys.stderr.flush()
    except Exception:
        pass

def sibling_note(measured_on: Any, extra: str='') -> str:
    return SIBLING_NOTE % clean(measured_on, 96) + (';' + extra if extra else '')
_LEGACY_STACK_RE = re.compile('^stack\\(([^)]*)\\)(.*)$')

def normalize_entry(e: Mapping[str, Any]) -> Dict[str, Any]:
    d = dict(e)
    if d.get('outcome') == 'inherited' and d.get('cell'):
        m = _LEGACY_STACK_RE.match(str(d.get('note') or ''))
        if m:
            d['outcome'] = 'cell_hit'
            d['note'] = sibling_note(m.group(1), m.group(2).lstrip(';'))
            d['legacy_reclassified'] = 'inherited_stack'
            d['token'] = _token(dict({f: d.get(f, '-') for f in KEY_FIELDS}, outcome='cell_hit', served=d.get('served'), cell=d.get('cell'), refused=None, note=d['note']))
    return d

def gap_kind(e: Mapping[str, Any]) -> Optional[str]:
    (o, note) = (e.get('outcome'), str(e.get('note') or ''))
    if o == 'inherited':
        if not e.get('cell') or note.startswith('family:'):
            return 'family'
        if note.startswith('guard:'):
            return 'guard'
        if _LEGACY_STACK_RE.match(note):
            return None
        return 'size'
    if o == 'named_fallback' and EXACT_VOUCH_WORD in str(e.get('refused') or ''):
        return 'exact_vouch'
    return None
_OUTCOME_OF_WORD = {v: k for (k, v) in TOKEN_WORDS.items()}
_TOKEN_ANYWHERE = re.compile('(UNCOVERED_CELL|NAMED_FALLBACK|CELL_HIT|STOCK_CELL|OPT_IN):[a-z0-9_]+\\|cc')
_CONTEXT_IN_HEAD = re.compile('\\[opt_core\\] %s .*?context=(\\S+)' % EXIT_VERB)

def parse_token(line: str) -> Optional[Dict[str, Any]]:
    m0 = _TOKEN_ANYWHERE.search(line or '')
    if m0 is None:
        return None
    m = TOKEN_RE.match(line[m0.start():].rstrip())
    if m is None:
        return None
    (tw, provider, cc, stack, dtype, shape, bucket, form, word, refused, served, cell, note) = m.groups()
    outcome = _OUTCOME_OF_WORD[tw]
    return dict(provider=provider, cc=cc, stack=stack, dtype=dtype, shape=shape, bucket=bucket, form=form, word=word, outcome=outcome, served=served, cell=None if cell in (None, 'none') else cell, refused=refused, note=note or '', token=line[m0.start():].rstrip(), n=1, revised=0, context={})

def parse_log(text: str) -> Dict[str, Any]:
    entries: Dict[str, Dict[str, Any]] = {}
    ctx: Dict[str, Any] = {}
    first_ctx: Dict[str, Any] = {}
    for line in (text or '').splitlines():
        h = _CONTEXT_IN_HEAD.search(line)
        if h is not None:
            ctx = {}
            for kv in h.group(1).split(','):
                (k, _, v) = kv.partition(':')
                if k in CONTEXT_AXES and v:
                    ctx[k] = v
            first_ctx = first_ctx or dict(ctx)
            continue
        e = parse_token(line)
        if e is None:
            continue
        e['context'] = dict(ctx)
        prior = entries.get(e['token'])
        if prior is not None:
            prior['n'] += 1
        else:
            entries[e['token']] = e
    return {'schema': SCHEMA, 'source': 'log', 'context': first_ctx, 'entries': list(entries.values())}

def _path_item(item: Any) -> Tuple[str, Dict[str, Any]]:
    if isinstance(item, (tuple, list)) and len(item) == 2 and isinstance(item[1], Mapping):
        return (str(item[0]), {k: v for (k, v) in item[1].items() if k in CONTEXT_AXES and v is not None})
    return (str(item), {})

def _load(path: str) -> Dict[str, Any]:
    with open(path, encoding='utf-8', errors='replace') as fh:
        text = fh.read()
    try:
        doc = json.loads(text)
    except ValueError:
        doc = parse_log(text)
    if isinstance(doc, list):
        doc = {'entries': doc, 'context': {}}
    doc['entries'] = [normalize_entry(e) for e in doc.get('entries') or [] if isinstance(e, Mapping)]
    return doc

def summarize(paths: Iterable[str], engine: Optional[str]=None, overrides: Optional[Mapping[str, Any]]=None) -> List[Dict[str, Any]]:
    ov = dict(overrides or {})
    if engine is not None:
        ov['engine'] = engine
    acc: Dict[tuple, Dict[str, Any]] = {}
    for item in paths:
        (p, pctx) = _path_item(item)
        doc = _load(p)
        dctx = dict(pctx)
        dctx.update(doc.get('context') or {})
        for e in doc.get('entries') or []:
            ectx = dict(dctx)
            ectx.update(e.get('context') or {})
            axes = tuple((clean(ectx.get(a) if ectx.get(a) is not None else ov.get(a), 48) for a in CONTEXT_AXES))
            k = axes + (e.get('provider', '-'),)
            row = acc.get(k)
            if row is None:
                row = acc[k] = dict(zip(CONTEXT_AXES + ('provider',), k))
                row.update({o: 0 for o in OUTCOMES})
                row.update({o: 0 for o in INHERITED_SPLIT})
                row.update({SIBLING_COUNT: 0})
                row.update(keys=0, served=[], alerts=[], sources=[])
            o = e.get('outcome')
            if o in OUTCOMES:
                row[o] += 1
            if o == 'inherited':
                row['inherited_' + (gap_kind(e) or 'size')] += 1
            elif o in ('cell_hit', 'stock') and str(e.get('note') or '').startswith(SIBLING_NOTE.split('%')[0]):
                row[SIBLING_COUNT] += 1
            row['keys'] += 1
            s = e.get('served')
            if s and s not in row['served']:
                row['served'].append(s)
            if o in ALERT_OUTCOMES:
                tok = e.get('token') or _token(dict({f: e.get(f, '-') for f in KEY_FIELDS}, outcome=o, served=s, cell=e.get('cell'), refused=e.get('refused'), note=''))
                if tok not in row['alerts']:
                    row['alerts'].append(tok)
            if p not in row['sources']:
                row['sources'].append(p)
    out = [acc[k] for k in sorted(acc, key=lambda k: tuple((str(x) for x in k)))]
    for row in out:
        row['verdict'] = 'named_fallback' if row['named_fallback'] else 'inherited' if row['inherited'] else 'cell_hit' if row['cell_hit'] else 'stock' if row['stock'] else 'opt_in' if row['opt_in'] else '-'
    return out

def _summary_text(rows: List[Dict[str, Any]], fmt: str='tsv') -> str:
    if fmt == 'json':
        return json.dumps(rows, indent=1) + '\n'
    cols = list(CONTEXT_AXES) + ['provider', 'verdict'] + list(OUTCOMES) + list(INHERITED_SPLIT) + [SIBLING_COUNT, 'keys', 'served', 'alerts']
    lines = ['\t'.join(cols)]
    for r in rows:
        lines.append('\t'.join((str(r[c]) if c not in ('served', 'alerts') else ','.join(r[c]) if c == 'served' else ' ;; '.join(r[c]) for c in cols)))
    return '\n'.join(lines) + '\n'

def true_gaps(paths: Iterable[str], engine: Optional[str]=None, overrides: Optional[Mapping[str, Any]]=None, kinds: Iterable[str]=GAP_KINDS) -> List[Dict[str, Any]]:
    ov = dict(overrides or {})
    if engine is not None:
        ov['engine'] = engine
    want = set(kinds)
    acc: Dict[tuple, Dict[str, Any]] = {}
    for item in paths:
        (p, pctx) = _path_item(item)
        doc = _load(p)
        dctx = dict(pctx)
        dctx.update(doc.get('context') or {})
        for e in doc['entries']:
            kind = gap_kind(e)
            if kind is None or kind not in want:
                continue
            k = (kind, e.get('provider', '-')) + tuple((e.get(f, '-') for f in KEY_FIELDS[1:]))
            row = acc.get(k)
            if row is None:
                row = acc[k] = dict(kind=kind, provider=e.get('provider', '-'))
                row.update({f: e.get(f, '-') for f in KEY_FIELDS[1:]})
                row.update(served=e.get('served'), nearest=e.get('cell'), note=e.get('note') or '', refused=e.get('refused') or '', token=e.get('token') or '', n=0, dumps=[])
                row.update({a + 's': [] for a in CONTEXT_AXES})
            row['n'] += int(e.get('n') or 1)
            ectx = dict(dctx)
            ectx.update(e.get('context') or {})
            for a in CONTEXT_AXES:
                v = ectx.get(a) if ectx.get(a) is not None else ov.get(a)
                if v is not None and clean(v, 48) not in row[a + 's']:
                    row[a + 's'].append(clean(v, 48))
            if p not in row['dumps']:
                row['dumps'].append(p)
    order = {k: i for (i, k) in enumerate(GAP_KINDS)}
    return [acc[k] for k in sorted(acc, key=lambda k: (order.get(k[0], 99),) + tuple((str(x) for x in k[1:])))]

def _gaps_text(rows: List[Dict[str, Any]], fmt: str='tsv') -> str:
    if fmt == 'json':
        return json.dumps(rows, indent=1) + '\n'
    lines = ['# true no-cell keys: %d (%s)' % (len(rows), ', '.join(('%s=%d' % (k, sum((1 for r in rows if r['kind'] == k))) for k in GAP_KINDS)) or 'none')]
    cols = ['kind', 'provider'] + list(KEY_FIELDS[1:]) + ['served', 'nearest', 'note_or_refused', 'engines', 'modes', 'cards', 'sizes', 'n', 'dumps']
    lines.append('\t'.join(cols))
    for r in rows:
        vals = dict(r, note_or_refused=r['refused'] or r['note'] or '-', nearest=r['nearest'] or 'none', dumps=len(r['dumps']), engines=','.join(r['engines']) or '-', modes=','.join(r['modes']) or '-', cards=','.join(r['cards']) or '-', sizes=','.join(r['sizes']) or '-')
        lines.append('\t'.join((str(vals[c]) for c in cols)))
    return '\n'.join(lines) + '\n'

def main(argv: Optional[List[str]]=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog='python -m opt_core.cell_census', description='Merge cell-census dumps into the coverage table.')
    ap.add_argument('--summarize', nargs='+', metavar='DUMP.json', help='census dumps (OPT_CORE_CELL_CENSUS files) to merge')
    ap.add_argument('--tokens', nargs='+', metavar='DUMP.json', help='print the UNCOVERED_CELL / NAMED_FALLBACK tokens of these dumps')
    ap.add_argument('--true-gaps', nargs='+', metavar='DUMP', dest='true_gaps', help='list the TRUE no-cell keys by name (size / guard / family gaps + exact vouches owed; sibling-stack hits set aside); DUMP = a census JSON dump or a run transcript holding the token lines (every reader here accepts both)')
    ap.add_argument('--engine', default=None, help='the engine word for dumps whose context names none (mode / card / size likewise)')
    ap.add_argument('--mode', default=None)
    ap.add_argument('--card', default=None)
    ap.add_argument('--size', default=None)
    ap.add_argument('--fmt', default='tsv', choices=('tsv', 'json'))
    a = ap.parse_args(argv)
    if not a.summarize and (not a.tokens) and (not a.true_gaps):
        ap.error('give --summarize DUMP... | --tokens DUMP... | --true-gaps DUMP...')
    ov = {k: v for (k, v) in (('mode', a.mode), ('card', a.card), ('size', a.size)) if v is not None}
    if a.true_gaps:
        sys.stdout.write(_gaps_text(true_gaps(a.true_gaps, engine=a.engine, overrides=ov), a.fmt))
        if not a.summarize and (not a.tokens):
            return 0
    if a.tokens:
        seen = []
        for p in a.tokens:
            for t in _load(p).get('alerts') or [e.get('token') for e in _load(p).get('entries', []) if e.get('outcome') in ALERT_OUTCOMES]:
                if t and t not in seen:
                    seen.append(t)
        sys.stdout.write('\n'.join(seen) + ('\n' if seen else ''))
        if not a.summarize:
            return 0
    rows = summarize(a.summarize, engine=a.engine, overrides=ov)
    sys.stdout.write(_summary_text(rows, a.fmt))
    return 0
if __name__ == '__main__':
    sys.exit(main())
