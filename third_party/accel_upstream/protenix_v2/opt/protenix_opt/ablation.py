from typing import Dict, List, Mapping, Optional, Tuple
import os
import sys
from .registry import LEVERS
ENV = 'MODEL_OPT_LEVERS_OFF'
REASON = 'ablated'
TOKEN = 'ablated'

class AblationError(ValueError):
    pass

def requested(environ: Optional[Mapping[str, str]]=None) -> List[str]:
    raw = (os.environ if environ is None else environ).get(ENV) or ''
    out: List[str] = []
    for w in raw.replace(' ', '').split(','):
        if w and w not in out:
            out.append(w)
    return out

def switches(name: str) -> Tuple[str, ...]:
    lv = LEVERS[name]
    return tuple(dict.fromkeys(lv.env_keys + lv.conditional))

def mode_levers(mode: str) -> List[str]:
    from .modes import MODES, big_levers
    return list(big_levers() if mode == 'big' else MODES.get(mode) or [])

def validate(mode: str, names: List[str], row=None, row_key: str=None) -> List[str]:
    if not names:
        return []
    if mode == 'off':
        raise AblationError(f"{ENV}={','.join(names)}: mode off applies no lever, there is nothing to ablate (unset {ENV} for the stock route)")
    members = mode_levers(mode)
    unknown = [n for n in names if n not in LEVERS]
    outside = [n for n in names if n in LEVERS and n not in members]
    switchless = [n for n in names if n in LEVERS and n in members and (not switches(n))]
    problems = []
    if unknown:
        problems.append(f"{','.join(unknown)}: not a lever of this kit (registry levers: {','.join(LEVERS)})")
    if outside:
        problems.append(f"{','.join(outside)}: not in mode {mode}'s lever set ({','.join(members)})")
    if switchless:
        problems.append(f"{','.join(switchless)}: applied by the big line without a switch of its own, not removable by {ENV}")
    from .registry import in_row
    if row is not None:
        for n in [x for x in names if x in members]:
            lv = LEVERS[n]
            repl = [r for r in lv.replaced_by if r in members and r not in names and (not LEVERS[r].row_dependent or in_row(LEVERS[r], row))]
            if repl:
                problems.append(f"{n}: not part of the arm on kernel key {row_key or '?'} (its slot is served by {','.join(repl)} there — ablate {','.join(repl)} instead)")
            elif lv.row_dependent and (not in_row(lv, row)):
                problems.append(f"{n}: not part of the arm on kernel key {row_key or '?'} (the compositions row does not list it)")
    for m in members:
        if m not in names:
            if row is not None and LEVERS[m].row_dependent and (not in_row(LEVERS[m], row)):
                continue
            need = [r for r in LEVERS[m].requires if r in names]
            if need:
                problems.append(f"{','.join(need)}: required by {m}, which stays on (ablate {m} with it)")
    if not problems and (not [n for n in members if n not in names]):
        problems.append(f'the request removes every lever of mode {mode}: that is --mode off, not an ablation')
    if problems:
        raise AblationError(f'{ENV} refused — ' + '; '.join(problems))
    return list(names)

def pre_switches(names: List[str], row) -> List[str]:
    pre = set((row or {}).get('pre', {}))
    out: List[str] = []
    for n in names:
        for k in LEVERS[n].env_keys:
            if k in pre and k not in out:
                out.append(k)
    return out

def restored_words(names: List[str], row) -> Dict[str, str]:
    pre = set((row or {}).get('pre', {}))
    out: Dict[str, str] = {}
    for n in names:
        mine = {k: w for (k, w) in LEVERS[n].words if k in pre}
        if not mine:
            continue
        for other in LEVERS.values():
            if n in other.replaced_by and other.name not in names:
                for (k, w) in other.words:
                    if k in mine and k not in out:
                        out[k] = w
    return out

def apply(res, names: List[str], resourced=(), restored=None) -> Dict[str, List[str]]:
    removed: Dict[str, List[str]] = {}
    resourced = set(resourced)
    restored = dict(restored or {})
    for n in names:
        keys = list(switches(n))
        if resourced & set(LEVERS[n].env_keys):
            keys = [k for k in keys if k in LEVERS[n].env_keys]
        for k in keys:
            if k in restored:
                continue
            res.exports.pop(k, None)
            res.extras.pop(k, None)
            res.pre_exports.pop(k, None)
            if k not in res.unsets:
                res.unsets.append(k)
        removed[n] = keys
    return removed

def leaks(names: List[str], applied: List[str], environ: Mapping[str, str]) -> Dict[str, str]:
    from .stack import MARKERS, BAD, MODULE_PROOF
    out: Dict[str, str] = {}
    for n in names:
        lv = LEVERS[n]
        if lv.probe == 'marker' and n in MARKERS:
            if lv.words and any((environ.get(k) != w for (k, w) in lv.words)):
                continue
            (family, good_marks) = MARKERS[n]
            hits = [a for a in applied if a.startswith(family) and any((m.casefold() in a.casefold() for m in good_marks)) and (not any((b in a for b in BAD)))]
            proof = MODULE_PROOF.get(n)
            if hits and (proof is None or proof in sys.modules):
                out[n] = hits[0]
        elif lv.env_keys and all((environ.get(k) for k in lv.env_keys)):
            if lv.words and any((environ.get(k) != w for (k, w) in lv.words)):
                continue
            out[n] = 'switch still set: ' + ','.join((f'{k}={environ.get(k)}' for k in lv.env_keys))
    return out

def token(names: List[str]) -> str:
    return f" {TOKEN}={','.join(names)}" if names else ''
