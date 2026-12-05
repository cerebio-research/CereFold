from __future__ import annotations
import hashlib
import inspect
import textwrap
from typing import Iterable, Optional, Sequence

def source_sha256(fn) -> str:
    text = textwrap.dedent(inspect.getsource(fn))
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

def source_guard(fn, expected_sha256: Iterable[str]=(), contains: Sequence[str]=(), name: Optional[str]=None):
    from opt_core.gates import Gate
    qual = getattr(fn, '__qualname__', getattr(fn, '__name__', repr(fn)))
    gate_name = name or f'source_guard:{qual}'
    expected = [s.lower() for s in expected_sha256]
    if not expected and (not contains):
        return Gate(name=gate_name, ok=False, reason=f'{qual}: source guard has neither a digest nor a required text — refusing to patch')
    try:
        text = textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError) as e:
        return Gate(name=gate_name, ok=False, reason=f'{qual}: source not readable ({e.__class__.__name__}) — refusing to patch')
    digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
    details = {'sha256': digest, 'expected': expected, 'contains': list(contains)}
    if expected and digest not in expected:
        return Gate(name=gate_name, ok=False, details=details, reason=f'{qual}: upstream source changed (sha256 {digest[:12]}… matches none of {len(expected)} known) — refusing to patch')
    missing = [s for s in contains if s not in text]
    if missing:
        return Gate(name=gate_name, ok=False, details=dict(details, missing=missing), reason=f'{qual}: upstream source lacks {len(missing)} required text(s) ({missing[0]!r}…) — refusing to patch')
    return Gate(name=gate_name, ok=True, details=details)
