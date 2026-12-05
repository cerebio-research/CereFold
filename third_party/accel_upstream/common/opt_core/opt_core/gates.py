from __future__ import annotations
import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Optional, Sequence, Tuple

def word(key: str, value=None, *parts) -> str:
    from .report import word as _word
    return _word(key, value, *parts)

@dataclass
class Gate:
    name: str
    ok: bool
    reason: Optional[str] = None
    details: dict = field(default_factory=dict)
    forced: bool = False
    words: Tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return {'name': self.name, 'ok': self.ok, 'reason': self.reason, 'details': dict(self.details), 'forced': self.forced, 'words': list(self.words)}

def cannot_run(exc: BaseException) -> BaseException:
    try:
        exc.cannot_run = True
    except AttributeError:
        pass
    return exc

def is_cannot_run(exc: BaseException) -> bool:
    return bool(getattr(exc, 'cannot_run', False))

def run_gates(checks: Sequence[Callable[[], Gate]]) -> list:
    out = []
    for check in checks:
        try:
            g = check()
        except Exception as e:
            g = Gate(name=getattr(check, '__name__', 'gate'), ok=False, reason=f"{getattr(check, '__name__', 'gate')} raised {e!r}")
        out.append(g)
    return out

def first_refusal(gates: Iterable[Gate]) -> Optional[str]:
    for g in gates:
        if not g.ok and (not g.forced):
            return g.reason or f'{g.name} refused'
    return None

def apply_force(gate: Gate, forced: bool) -> Gate:
    if forced and (not gate.ok):
        gate.forced = True
    return gate

def dist_version(name: str) -> Optional[str]:
    try:
        from importlib import metadata
        return metadata.version(name)
    except Exception:
        return None

def load_pins(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as fh:
        return json.load(fh)

def version_gate(pins: Mapping[str, str], found: Mapping[str, Optional[str]], *, force: bool=False, name: str='versions', stock: Optional[Iterable[str]]=None) -> Gate:
    stock_names = tuple(stock or ())
    details = {k: {'pinned': pins[k], 'found': found.get(k), 'drift': found.get(k) != pins[k]} for k in pins}
    details = dict(details, stock=list(stock_names))
    bad_stock = [k for k in pins if k in stock_names and found.get(k) != pins[k]]
    drift = [k for k in pins if k not in stock_names and found.get(k) != pins[k]]
    words = (word('stack', 'drift', *[f'{k}:{found.get(k)}!={pins[k]}' for k in drift]),) if drift else ()
    if bad_stock:
        reason = '; '.join((f'{k}: pinned {pins[k]}, found {found.get(k)}' for k in bad_stock))
        return apply_force(Gate(name=name, ok=False, reason=f'version mismatch — {reason}', details=details, words=words), force)
    return Gate(name=name, ok=True, details=details, words=words)
PROBE_KEYS = ('name', 'cc', 'sm', 'memory_mib', 'probe')

def _project(gpu: dict, keys: Optional[Sequence[str]]) -> dict:
    return gpu if keys is None else {k: gpu.get(k) for k in keys}

def nvidia_smi_probe(timeout_s: float=20, index: int=0, *, keys: Optional[Sequence[str]]=None) -> dict:
    empty = {'name': None, 'cc': None, 'sm': None, 'memory_mib': None}
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=name,compute_cap,memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=timeout_s)
    except Exception as e:
        return _project(dict(empty, probe=f'nvidia-smi unavailable ({type(e).__name__})'), keys)
    lines = [ln for ln in out.stdout.strip().splitlines() if ln.strip()]
    if out.returncode != 0 or len(lines) <= index:
        return _project(dict(empty, probe=f'nvidia-smi rc={out.returncode}'), keys)
    parts = [x.strip() for x in lines[index].split(',')]
    name = parts[0]
    cc = parts[1] if len(parts) > 1 and parts[1] else None
    mem = None
    if len(parts) > 2:
        try:
            mem = int(float(parts[2]))
        except ValueError:
            mem = None
    return _project({'name': name, 'cc': cc, 'sm': 'sm' + cc.replace('.', '') if cc else None, 'memory_mib': mem, 'probe': 'nvidia-smi'}, keys)

def torch_gpu_probe(index: int=0, *, keys: Optional[Sequence[str]]=None) -> dict:
    import torch
    if not torch.cuda.is_available():
        return _project({'name': None, 'cc': None, 'sm': None, 'memory_mib': None, 'probe': 'torch: cuda not available'}, keys)
    p = torch.cuda.get_device_properties(index)
    cc = f'{p.major}.{p.minor}'
    return _project({'name': torch.cuda.get_device_name(index), 'cc': cc, 'sm': f'sm{p.major}{p.minor}', 'memory_mib': int(p.total_memory // (1024 * 1024)), 'probe': 'torch'}, keys)

def _mib(mem) -> str:
    return 'memory_unknown' if mem is None else f'{int(mem)}MiB'

def _unprobed(gpu: Mapping) -> str:
    return word('card', 'unprobed', gpu.get('probe') or 'no_probe')

def gpu_name_check(gpu: Optional[Mapping], contains: Optional[str], *, name: str='gpu', fold_case: bool=False) -> Gate:
    gpu = dict(gpu or {})
    details = {'name': gpu.get('name'), 'cc': gpu.get('cc'), 'probe': gpu.get('probe'), 'required': contains, 'fold_case': bool(fold_case), 'match': None}
    if not gpu.get('name'):
        return Gate(name=name, ok=True, details=details, words=(_unprobed(gpu),) if contains else ())
    if not contains:
        return Gate(name=name, ok=True, details=details)
    (found, want) = (gpu['name'].lower(), contains.lower()) if fold_case else (gpu['name'], contains)
    details['match'] = want in found
    words = () if details['match'] else (word('card', 'uncertified', gpu['name']),)
    return Gate(name=name, ok=True, details=details, words=words)

def gpu_cc_check(gpu: Optional[Mapping], cc: Optional[str], *, name: str='gpu_cc') -> Gate:
    gpu = dict(gpu or {})
    details = {'name': gpu.get('name'), 'cc': gpu.get('cc'), 'required': cc, 'match': None}
    if cc is None:
        return Gate(name=name, ok=True, details=details)
    details['match'] = gpu.get('cc') == cc
    words = () if details['match'] else (word('card', 'unlisted-cc', gpu.get('cc')),)
    return Gate(name=name, ok=True, details=details, words=words)
GPU_CLASSES = {'H100': {'name_contains': 'H100', 'memory_mib': 81559, 'cc': '9.0'}, 'A100': {'name_contains': 'A100', 'memory_mib': 81920, 'cc': '8.0', 'memory_mib_members': (81920, 40960)}, 'A100_80GB': {'name_contains': 'A100', 'memory_mib': 81920, 'cc': '8.0'}, 'A100_40GB': {'name_contains': 'A100', 'memory_mib': 40960, 'cc': '8.0'}, 'H200': {'name_contains': 'H200', 'memory_mib': 143771, 'cc': '9.0'}}
GPU_MEMORY_TOLERANCE_MIB = 1024

def class_memory_members(cls: Mapping) -> Tuple[int, ...]:
    members = cls.get('memory_mib_members')
    return tuple((int(m) for m in members)) if members else (int(cls['memory_mib']),)

def _memory_member(cls: Mapping, mem, tolerance_mib: int) -> Optional[int]:
    if mem is None:
        return None
    near = [m for m in class_memory_members(cls) if abs(int(mem) - m) <= tolerance_mib]
    return min(near, key=lambda m: abs(int(mem) - m)) if near else None

def gpu_memory_member(gpu: Optional[Mapping], target: str, *, tolerance_mib: int=GPU_MEMORY_TOLERANCE_MIB, classes: Mapping[str, Mapping]=GPU_CLASSES) -> Optional[int]:
    gpu = dict(gpu or {})
    cls = classes.get(target)
    if cls is None or not gpu.get('name') or cls['name_contains'] not in gpu['name']:
        return None
    return _memory_member(cls, gpu.get('memory_mib'), tolerance_mib)

def gpu_class_check(gpu: Optional[Mapping], target: Optional[str], *, tolerance_mib: int=GPU_MEMORY_TOLERANCE_MIB, classes: Mapping[str, Mapping]=GPU_CLASSES, name: str='gpu_class') -> Gate:
    gpu = dict(gpu or {})
    details = {'target': target, 'name': gpu.get('name'), 'memory_mib': gpu.get('memory_mib'), 'cc': gpu.get('cc'), 'probe': gpu.get('probe'), 'match': None, 'memory_member': None}
    if not target:
        return Gate(name=name, ok=True, details=details)
    cls = classes.get(target)
    if cls is None:
        return Gate(name=name, ok=True, details=dict(details, known=sorted(classes)), words=(word('target', 'unlisted', target),))
    if not gpu.get('name'):
        return Gate(name=name, ok=True, details=details, words=(_unprobed(gpu),))
    mem = gpu.get('memory_mib')
    member = _memory_member(cls, mem, tolerance_mib) if cls['name_contains'] in gpu['name'] else None
    details['match'] = member is not None
    details['memory_member'] = member
    if member is not None:
        return Gate(name=name, ok=True, details=details)
    return Gate(name=name, ok=True, details=details, words=(word('card', 'uncertified', gpu['name'], _mib(mem)),))
CARRY_MANIFEST = 'SHA256SUMS'

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda : fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def read_sums(path: str) -> dict:
    out: dict = {}
    with open(path, 'r', encoding='utf-8') as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln or ln.startswith('#'):
                continue
            parts = ln.split(None, 1)
            if len(parts) != 2 or len(parts[0]) != 64:
                raise ValueError(f"{path}: not a '<sha256>  <path>' line: {ln!r}")
            out[parts[1].strip()] = parts[0].lower()
    return out

def verify_sums(root: str, sums: Mapping[str, str], subset: Optional[Iterable[str]]=None, *, name: str='sums') -> Gate:
    paths = list(subset) if subset is not None else list(sums)
    (missing, mismatched, checked) = ([], {}, 0)
    for rel in paths:
        if rel not in sums:
            mismatched[rel] = {'expected': None, 'found': None}
            continue
        p = os.path.join(root, rel)
        if not os.path.isfile(p):
            missing.append(rel)
            continue
        found = sha256_file(p)
        checked += 1
        if found != sums[rel]:
            mismatched[rel] = {'expected': sums[rel], 'found': found}
    details = {'checked': checked, 'missing': missing, 'mismatched': mismatched, 'listed': len(sums)}
    if missing or mismatched:
        return Gate(name=name, ok=False, reason=f'{len(missing)} missing, {len(mismatched)} mismatched of {len(paths)} listed under {root}', details=details)
    return Gate(name=name, ok=True, details=details)

def carry_manifest_path(opt_dir: str) -> str:
    return os.path.join(opt_dir, CARRY_MANIFEST)

def carry_gate(opt_dir: str, subset: Optional[Iterable[str]]=None) -> Gate:
    path = carry_manifest_path(opt_dir)
    if not os.path.isfile(path):
        return Gate(name='carry', ok=False, reason=f'carry manifest missing: {path}', details={'path': path})
    g = verify_sums(opt_dir, read_sums(path), subset, name='carry')
    g.details['path'] = path
    return g
BINARY_SUMS = CARRY_MANIFEST
_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
_SUMS_READ: dict = {}
_BINARY_VERDICTS: dict = {}
BINARIES_HELD: list = []

def binary_sums_for(path: str) -> Optional[Tuple[str, Optional[str]]]:
    p = os.path.abspath(path)
    d = os.path.dirname(p)
    inside = (d + os.sep).startswith(_PACKAGE_DIR + os.sep)
    nearest = None
    while True:
        cand = os.path.join(d, BINARY_SUMS)
        if os.path.isfile(cand):
            key = os.path.relpath(p, d).replace(os.sep, '/')
            if key in _sums_read(cand):
                return (cand, key)
            nearest = nearest or cand
        parent = os.path.dirname(d)
        if not inside or d == _PACKAGE_DIR or parent == d:
            return (nearest, None) if nearest else None
        d = parent

def _sums_read(sums_path: str) -> dict:
    doc = _SUMS_READ.get(sums_path)
    if doc is None:
        try:
            doc = read_sums(sums_path)
        except (OSError, ValueError):
            doc = {}
        _SUMS_READ[sums_path] = doc
    return doc

def binary_refusal(path: str, data: Optional[bytes]=None) -> Optional[str]:
    p = os.path.abspath(path)
    if p in _BINARY_VERDICTS:
        return _BINARY_VERDICTS[p]
    inside = p.startswith(_PACKAGE_DIR + os.sep)
    rel = os.path.relpath(p, _PACKAGE_DIR).replace(os.sep, '/') if inside else p
    found = binary_sums_for(p)
    reason: Optional[str] = None
    digest = None
    if found is None:
        if inside:
            reason = f'no {BINARY_SUMS} in or above its directory lists it'
    else:
        (sums_path, key) = found
        want = _sums_read(sums_path).get(key) if key is not None else None
        srel = os.path.relpath(sums_path, _PACKAGE_DIR).replace(os.sep, '/') if inside else sums_path
        if want is None:
            reason = f'not listed in {srel}'
        else:
            try:
                digest = hashlib.sha256(data).hexdigest() if data is not None else sha256_file(p)
            except OSError as e:
                reason = f'unreadable ({type(e).__name__})'
            else:
                if digest != want:
                    reason = f'sha256 {digest[:16]} != {srel} {want[:16]}'
    _BINARY_VERDICTS[p] = reason
    if reason is None:
        if digest is not None:
            BINARIES_HELD.append((rel, digest[:16]))
    else:
        import sys
        print(f'[opt_core] {BINARY_SUMS}: refused {rel}: {reason}', file=sys.stderr, flush=True)
    return reason
PIN_TABLE = 'opt_core'
PIN_KEYS = ('path', 'version')
_PIN_LINE = re.compile('^\\s*(path|version)\\s*=\\s*"([^"]*)"')

def version_tuple(text) -> tuple:
    return tuple((int(p) if p.isdigit() else -1 for p in str(text or '').strip().split('.')))

def read_pin_table(pyproject_path: str) -> dict:
    try:
        import tomllib
    except ModuleNotFoundError:
        tomllib = None
    if tomllib is not None:
        with open(pyproject_path, 'rb') as fh:
            return dict(tomllib.load(fh).get('tool', {}).get(PIN_TABLE, {}))
    (out, inside) = ({}, False)
    with open(pyproject_path, 'r', encoding='utf-8') as fh:
        for ln in fh:
            s = ln.split('#', 1)[0].strip()
            if s.startswith('['):
                inside = s.replace(' ', '') == f'[tool.{PIN_TABLE}]'
                continue
            m = _PIN_LINE.match(ln) if inside else None
            if m:
                out[m.group(1)] = m.group(2)
    return out

def core_pin(pyproject_path: str) -> dict:
    pin = read_pin_table(pyproject_path)
    missing = [k for k in PIN_KEYS if not pin.get(k)]
    if missing:
        raise ValueError(f"{pyproject_path}: [tool.{PIN_TABLE}] lacks {', '.join(missing)}")
    pin['abs_path'] = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(pyproject_path)), pin['path']))
    return pin

def imported_core() -> dict:
    import opt_core
    pkg_dir = os.path.dirname(os.path.abspath(opt_core.__file__))
    return {'version': opt_core.__version__, 'package_dir': pkg_dir}

def core_pin_check(pyproject_path: str, *, force: bool=False) -> Gate:
    core = imported_core()
    try:
        pin = core_pin(pyproject_path)
    except Exception as e:
        return Gate(name='opt_core_pin', ok=True, details={'pinned': None, 'imported': core, 'unreadable': str(e)}, words=(word('core_pin', 'unreadable'),))
    details = {'pinned': {k: pin[k] for k in PIN_KEYS}, 'pinned_abs_path': pin['abs_path'], 'imported': core}
    if version_tuple(core['version']) < version_tuple(pin['version']):
        g = Gate(name='opt_core_pin', ok=False, details=details, reason=f"opt_core pinned >= v{pin['version']} at {pin['path']}, imported v{core['version']} from {core['package_dir']}")
        return apply_force(g, force)
    return Gate(name='opt_core_pin', ok=True, details=details)
