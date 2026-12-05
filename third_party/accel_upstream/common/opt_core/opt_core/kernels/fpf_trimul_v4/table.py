import json, os
from typing import Any, Dict, Mapping, NamedTuple, Optional, Tuple
CORE_TABLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'table.json')
SERVED_STATUS_PREFIX = 'CERTIFIED'
KIT_TABLE_ENV = 'FPF_TRIMUL_V4_CELLS'
CFG_ENV = 'FPF_TRIMUL_V4_CFG'
ALLOW_DEFAULT_ENV = 'FPF_TRIMUL_V4_ALLOW_DEFAULT_CELLS'

class Selection(NamedTuple):
    key: Optional[str]
    kind: Optional[str]
    cfg: Optional[Dict[str, Any]]
    source: Optional[str]
    status: Optional[str]
    skipped: Tuple[str, ...]
    kit_row: Optional[str] = None

def load_table(path: Optional[str]=None) -> Dict[str, Any]:
    with open(path or CORE_TABLE_PATH) as fh:
        return json.load(fh)

def rows(table: Mapping) -> Dict[str, Mapping]:
    return {k: v for (k, v) in table.items() if isinstance(v, Mapping) and 'k1' in v and ('k3' in v)}

def candidate_keys(cc: str, triton_mm: str) -> Tuple[Tuple[str, str], ...]:
    return (('%s|%s' % (cc, triton_mm), 'exact'), ('%s|*' % cc, 'generic-triton'))

def status_word(row: Mapping) -> str:
    return str(row.get('status', 'DEFAULT'))

def admitted(row: Mapping, allow_default_cells: bool=False) -> bool:
    return bool(allow_default_cells) or status_word(row).upper().startswith(SERVED_STATUS_PREFIX)

def allow_default(environ: Optional[Mapping[str, str]]=None) -> bool:
    return (os.environ if environ is None else environ).get(ALLOW_DEFAULT_ENV, '0') == '1'

def kit_keys(table: Mapping) -> Tuple[str, ...]:
    return tuple((str(k) for k in table.get('kit_keys') or ()))

def row_cfg(row: Mapping) -> Dict[str, Any]:
    return {'k1': dict(row['k1']), 'k3': dict(row['k3']), 'overrides': {k: dict(v) for (k, v) in (row.get('overrides') or {}).items() if not str(k).startswith('_')}}

def resolve_cfg(cfg: Mapping, C: int, D: int, has_bias: bool) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    (k1, k3) = (dict(cfg['k1']), dict(cfg['k3']))
    ov = {k: v for (k, v) in (cfg.get('overrides') or {}).items() if not str(k).startswith('_')}
    sfx = '_bias' if has_bias else ''
    for kern in ('k1', 'k3'):
        for key in ('%s_C%d_D%d%s' % (kern, C, D, sfx), '%s_C%d_D%d' % (kern, C, D), '%s_C%d%s' % (kern, C, sfx), '%s_C%d' % (kern, C)):
            if key in ov:
                if kern == 'k1':
                    k1 = dict(ov[key])
                else:
                    k3 = dict(ov[key])
                break
    return (k1, k3)
INT32_MAX = 2 ** 31 - 1
DESC_IMPLS = ('tma', 'tma2')

def needs_desc(row: Mapping) -> bool:
    cells = [row.get('k1') or {}, row.get('k3') or {}] + [v for (k, v) in (row.get('overrides') or {}).items() if not str(k).startswith('_')]
    return any((dict(c).get('impl', 'ptr') in DESC_IMPLS for c in cells))

def _first(table: Mapping, cc: str, triton_mm: str, has_desc: bool, allow_default_cells: bool=False):
    skipped = []
    for (key, kind) in candidate_keys(str(cc), str(triton_mm)):
        row = table.get(key) if isinstance(table, Mapping) else None
        if not isinstance(row, Mapping) or 'k1' not in row:
            continue
        if not admitted(row, allow_default_cells):
            skipped.append('%s status=%s (not served)' % (key, status_word(row)[:40]))
            continue
        if needs_desc(row) and (not has_desc):
            skipped.append('%s needs the triton tensor-descriptor API' % key)
            continue
        return (key, kind, row, tuple(skipped))
    return (None, None, None, tuple(skipped))

def select(table: Mapping, cc: str, triton_mm: str, *, kit_table: Optional[Mapping]=None, has_desc: bool=True) -> Selection:
    (key, kind, row, skipped) = _first(table, cc, triton_mm, has_desc)
    kkey = kkind = krow = None
    if kit_table is not None:
        (kkey, kkind, krow, _) = _first(kit_table, cc, triton_mm, has_desc)
    if krow is not None and '%s|%s' % (cc, triton_mm) in kit_keys(table):
        return Selection(kkey, kkind, row_cfg(krow), 'kit-table', status_word(krow), skipped, kkey)
    if row is None:
        return Selection(None, None, None, None, None, skipped, kkey)
    return Selection(key, kind, row_cfg(row), 'core', status_word(row), skipped, kkey)

def cells_for(table: Mapping, cc: str, triton_mm: str, C: int, D: int, has_bias: bool, *, kit_table: Optional[Mapping]=None, has_desc: bool=True) -> Tuple[Selection, Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    sel = select(table, cc, triton_mm, kit_table=kit_table, has_desc=has_desc)
    if sel.cfg is None:
        return (sel, None, None)
    (k1, k3) = resolve_cfg(sel.cfg, int(C), int(D), bool(has_bias))
    return (sel, k1, k3)

def table_ccs(table: Mapping) -> Tuple[str, ...]:
    return tuple(sorted({k.split('|')[0] for k in rows(table)}, key=float))
