from __future__ import annotations
import json
import os
from .report import strategy_form
__all__ = ['FILE', 'table', 'check', 'strategies', 'check_strategy']
FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'STRATEGIES.json')
_TABLE = None

def table() -> dict:
    global _TABLE
    if _TABLE is None:
        with open(FILE, encoding='utf-8') as fh:
            doc = json.load(fh)
        _TABLE = {'canonical': {r['id']: r for r in doc.get('canonical', [])}, 'aliases': dict(doc.get('aliases', {}))}
    return _TABLE

def check(sid: str) -> str:
    sid = strategy_form(str(sid))
    if sid.startswith('LOCAL.') and len([p for p in sid.split('.') if p]) >= 3:
        return sid
    t = table()
    if sid in t['canonical']:
        return sid
    if sid in t['aliases']:
        raise ValueError(f"strategy {sid!r} is an alias; the canonical id is {t['aliases'][sid]!r}")
    raise ValueError(f'strategy {sid!r} is not in the catalogue (STRATEGIES.json canonical ids) and not a LOCAL.<kit>.<name> id')

def strategies() -> dict:
    return table()

def check_strategy(sid: str) -> str:
    return check(sid)
