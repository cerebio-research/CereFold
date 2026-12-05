import json
import os
import re
from typing import Any, Dict, Mapping, NamedTuple, Optional, Tuple
__version__ = '0.1.0'
TABLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'table_rows.json')
SCHEMA = 'fpf_trimul_rows/v1'
KERNELS_WORD = 'fpf_trimul_rows'
V4_WORD = 'fpf_trimul_v4'
ENV_UNMEASURED = 'ROWPAIR_TRIMUL_ROWS_UNMEASURED'
SAFE_LEVER = 'pair_fused:trimul_rows'
WIDTHS = (64, 128, 256, 384)
MAX_CHUNKS = 4
CELL_KEYS = ('BM', 'BN', 'num_warps', 'num_stages')
KEY_RE = re.compile('^(?P<cc>\\d+\\.\\d+)\\|C(?P<cz>\\d+)\\|H(?P<ch>\\d+)$')
PLACEHOLDER_PREFIX = 'PLACEHOLDER'
_CACHE: Dict[str, Tuple[float, dict]] = {}

class RowsUnsupported(ValueError):
    pass

def chunking(width: int) -> Tuple[int, int]:
    width = int(width)
    if width <= 0:
        raise RowsUnsupported('width:%d' % width)
    if width <= 256 and width & width - 1 == 0:
        ck = width
    elif width % 128 == 0:
        ck = 128
    elif width % 64 == 0:
        ck = 64
    else:
        raise RowsUnsupported('width:%d(not a multiple of 64)' % width)
    n = width // ck
    if n > MAX_CHUNKS or ck < 16:
        raise RowsUnsupported('width:%d(chunks %dx%d outside 1..%d x >=16)' % (width, n, ck, MAX_CHUNKS))
    return (ck, n)

class Selection(NamedTuple):
    served: bool
    reason: str
    key: Optional[str]
    cell: Optional[Mapping[str, Any]]

def cell_key(cc, C_z: int, C_h: int) -> str:
    if not isinstance(cc, str):
        cc = '%d.%d' % (int(cc[0]), int(cc[1]))
    return '%s|C%d|H%d' % (cc, int(C_z), int(C_h))

def load_table(path: Optional[str]=None) -> dict:
    p = os.path.abspath(path or os.environ.get('FPF_TRIMUL_ROWS_TABLE') or TABLE_PATH)
    try:
        mt = os.path.getmtime(p)
    except OSError:
        return {'schema': SCHEMA, 'cells': {}, 'safe': {}, '_path': p, '_missing': True}
    hit = _CACHE.get(p)
    if hit is not None and hit[0] == mt:
        return hit[1]
    with open(p, 'r', encoding='utf-8') as fh:
        t = json.load(fh)
    t = dict(t)
    t.setdefault('cells', {})
    t.setdefault('safe', {})
    t['_path'] = p
    _CACHE[p] = (mt, t)
    return t

def entry(table: Mapping, cc, C_z: int, C_h: int) -> Optional[Mapping[str, Any]]:
    e = (table.get('cells') or {}).get(cell_key(cc, C_z, C_h))
    return e if isinstance(e, Mapping) else None

def is_measured(e: Optional[Mapping]) -> bool:
    return bool(e) and bool(e.get('measured')) and (not str(e.get('status', '')).upper().startswith(PLACEHOLDER_PREFIX))

def allow_unmeasured_env() -> bool:
    return os.environ.get(ENV_UNMEASURED, '').strip().lower() in ('1', 'true', 'yes', 'on')

def select(table: Mapping, cc, C_z: int, C_h: int, *, allow_unmeasured: Optional[bool]=None) -> Selection:
    if int(C_z) not in WIDTHS or int(C_h) not in WIDTHS:
        return Selection(False, 'width', None, None)
    key = cell_key(cc, C_z, C_h)
    e = entry(table, cc, C_z, C_h)
    if e is None:
        return Selection(False, 'no_row', None, None)
    if str(e.get('kernels', KERNELS_WORD)) != KERNELS_WORD:
        return Selection(False, 'v4', key, e)
    if not (isinstance(e.get('k1'), Mapping) and isinstance(e.get('k3'), Mapping)):
        return Selection(False, 'no_row', key, e)
    if is_measured(e):
        return Selection(True, 'served', key, e)
    allow = allow_unmeasured_env() if allow_unmeasured is None else bool(allow_unmeasured)
    if allow:
        return Selection(True, 'served:unmeasured', key, e)
    return Selection(False, 'unmeasured', key, e)

def tiles(e: Mapping[str, Any]) -> Tuple[dict, dict, dict]:

    def norm(c):
        return {k: int(c[k]) for k in CELL_KEYS}
    k1 = norm(e['k1'])
    k1b = norm(e['k1b']) if isinstance(e.get('k1b'), Mapping) else dict(k1)
    return (k1, k1b, norm(e['k3']))

def b_direct(e: Optional[Mapping]) -> bool:
    return bool(e) and bool(e.get('b_direct', False))

def min_tokens(table: Mapping, cc, C_z: int, C_h: int, default: int) -> int:
    e = entry(table, cc, C_z, C_h)
    if e is not None and e.get('min_tokens') is not None:
        return int(e['min_tokens'])
    return int(default)

def safe_cells(table: Mapping, cc) -> Optional[Mapping[str, Any]]:
    safe = table.get('safe') or {}
    w = cc if isinstance(cc, str) else '%d.%d' % (int(cc[0]), int(cc[1]))
    for k in (w, '*'):
        row = safe.get(k)
        if isinstance(row, Mapping) and isinstance(row.get('k1'), Mapping) and isinstance(row.get('k3'), Mapping):
            return row
    return None

def keys(table: Mapping):
    return sorted((k for k in table.get('cells') or {} if not str(k).startswith('_')))

def validate(table: Mapping) -> list:
    out = []
    if table.get('schema') != SCHEMA:
        out.append('schema %r != %r' % (table.get('schema'), SCHEMA))
    for k in keys(table):
        e = table['cells'][k]
        m = KEY_RE.match(str(k))
        if not m:
            out.append('%s: key grammar (<cc>|C<c_z>|H<c_h>)' % k)
            continue
        word = str(e.get('kernels', KERNELS_WORD))
        if word not in (KERNELS_WORD, V4_WORD):
            out.append('%s: kernels word %r' % (k, word))
        if word == KERNELS_WORD:
            for name in ('k1', 'k3') + (('k1b',) if 'k1b' in e else ()):
                c = e.get(name)
                if not isinstance(c, Mapping) or any((not isinstance(c.get(x), int) for x in CELL_KEYS)):
                    out.append('%s: %s must carry integer %s' % (k, name, '/'.join(CELL_KEYS)))
                    continue
                for x in ('BM', 'BN'):
                    v = int(c[x])
                    if v < 16 or v & v - 1:
                        out.append('%s: %s.%s=%d (power of two >= 16)' % (k, name, x, v))
            if int(m.group('cz')) not in WIDTHS or int(m.group('ch')) not in WIDTHS:
                out.append('%s: widths outside %s' % (k, WIDTHS))
        if not isinstance(e.get('measured'), bool):
            out.append('%s: measured must be a bool' % k)
        elif e['measured'] == str(e.get('status', '')).upper().startswith(PLACEHOLDER_PREFIX):
            out.append('%s: measured=%s contradicts status %r' % (k, e['measured'], e.get('status')))
        if e.get('min_tokens') is not None and (not isinstance(e['min_tokens'], int) or e['min_tokens'] < 0):
            out.append('%s: min_tokens must be a non-negative int' % k)
    for (ccw, row) in (table.get('safe') or {}).items():
        if str(ccw).startswith('_'):
            continue
        for name in ('k1', 'k3'):
            c = row.get(name) if isinstance(row, Mapping) else None
            if not isinstance(c, Mapping) or any((not isinstance(c.get(x), int) for x in CELL_KEYS)):
                out.append('safe.%s: %s must carry integer %s' % (ccw, name, '/'.join(CELL_KEYS)))
    return out

def describe(table: Optional[Mapping]=None) -> dict:
    t = table if table is not None else load_table()
    return {'unit': KERNELS_WORD, 'version': __version__, 'table': t.get('_path'), 'schema': t.get('schema'), 'keys': {k: {'kernels': t['cells'][k].get('kernels', KERNELS_WORD), 'measured': bool(t['cells'][k].get('measured')), 'min_tokens': t['cells'][k].get('min_tokens'), 'b_direct': bool(t['cells'][k].get('b_direct', False))} for k in keys(t)}}
