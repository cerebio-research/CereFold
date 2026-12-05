from __future__ import annotations
import atexit
import signal
import importlib.util
import os
import shutil
import tempfile
from typing import Dict, List, Optional, Tuple
from . import _core
from . import stack
from opt_core import det as _core_det
LEVELS = (0, 1)
DEFAULT = 0
DET_ENV: Dict[str, str] = {'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'PTX_DET': '1'}
RECIPE = _core_det.Recipe(level=1, env=DET_ENV)
DETREF_RELDIR = os.path.join('src', 'detref')
DETREF_FILES: Tuple[str, ...] = ('scatter_utils.py', 'det_segment_reduce.py')
TARGET_RELDIR = 'utils'
REPLACED_FILE = 'scatter_utils.py'
STOCK_PYTHONPATH_REL = 'src'
BACKUP_SUFFIX = '.protenix_opt_det.orig'
DET_SWITCH = 'PTX_DET'

def is_det(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    return environ.get(DET_SWITCH, '0') == '1'

def detref_dir(fpf_home: Optional[str]=None) -> str:
    return os.path.join(fpf_home or stack.kit_home(), DETREF_RELDIR)

def stock_pythonpath(fpf_home: Optional[str]=None) -> str:
    return os.path.join(fpf_home or stack.kit_home(), STOCK_PYTHONPATH_REL)

def protenix_package_dir() -> Optional[str]:
    try:
        spec = importlib.util.find_spec('protenix')
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.origin:
        return None
    return os.path.dirname(os.path.abspath(spec.origin))

def dir_writable(path: str) -> bool:
    try:
        (fd, tmp) = tempfile.mkstemp(prefix='.protenix_opt_det_probe_', dir=path)
    except OSError:
        return False
    os.close(fd)
    os.unlink(tmp)
    return True

def plan(fpf_home: Optional[str]=None, package_dir: Optional[str]=None) -> dict:
    h = fpf_home or stack.kit_home()
    out = {'level': 1, 'env': dict(DET_ENV), 'patch': [], 'stock_pythonpath': stock_pythonpath(h), 'package_dir': None, 'problems': []}
    from . import kits
    rels = [kits.kit_rel('flashpairformer', f'{DETREF_RELDIR}/{f}') for f in DETREF_FILES]
    problems = kits.missing_kit_files(rels)
    out['problems'] += [f'detref {p}' for p in problems]
    pkg = package_dir if package_dir is not None else protenix_package_dir()
    out['package_dir'] = pkg
    if pkg is None:
        out['problems'].append('protenix package not installed: no target for the detref copy (<protenix package>/utils/)')
    target_dir = os.path.join(pkg, TARGET_RELDIR) if pkg else None
    if target_dir and (not os.path.isdir(target_dir)):
        out['problems'].append(f'protenix package has no {TARGET_RELDIR}/ directory at {pkg}: not the pinned protenix layout')
        target_dir = None
    if target_dir and (not dir_writable(target_dir)):
        out['problems'].append(f'{target_dir} is not writable by this process: the detref copy cannot be placed (and restored)')
    for f in DETREF_FILES:
        src = os.path.join(detref_dir(h), f)
        tgt = os.path.join(target_dir, f) if target_dir else None
        entry = {'source': src, 'target': tgt, 'backup': tgt + BACKUP_SUFFIX if tgt and f == REPLACED_FILE else None, 'sha256_source': stack.sha256_file(src) if os.path.isfile(src) else None, 'sha256_target_before': None, 'replaces': f == REPLACED_FILE}
        if tgt and os.path.exists(tgt):
            entry['sha256_target_before'] = stack.sha256_file(tgt)
        if tgt and f == REPLACED_FILE:
            if not os.path.isfile(tgt):
                out['problems'].append(f'{tgt}: the stock file the copy replaces is missing: not the pinned protenix layout')
            elif entry['sha256_target_before'] == entry['sha256_source']:
                out['problems'].append(f"{tgt}: already carries the detref bytes (an earlier run did not restore it): restore the stock file by hand ({entry['backup']} if present) before --det 1 runs again")
            if os.path.exists(entry['backup']):
                out['problems'].append(f"{entry['backup']}: a backup from an earlier run is present (never overwritten): restore it by hand (move it back over {tgt}) before --det 1 runs again")
        elif tgt and os.path.exists(tgt):
            out['problems'].append(f'{tgt}: present before the copy (a stale det file from an earlier run): remove it by hand before --det 1 runs again')
        out['patch'].append(entry)
    return out

class DetError(RuntimeError):
    pass

class Patch:

    def __init__(self, plan_: dict):
        if plan_['problems']:
            raise DetError('--det 1 refused: ' + '; '.join(plan_['problems']))
        self.plan = plan_
        self.applied = False
        self.restored = False
        self.entries: List[dict] = []
        self.restore_problems: List[str] = []

    def apply(self) -> 'Patch':
        for e in self.plan['patch']:
            rec = dict(e, sha256_after=None, restored=False)
            if e['replaces']:
                if os.path.exists(e['backup']):
                    raise DetError(f"--det 1 refused: {e['backup']} appeared before the copy (another run in progress?)")
                shutil.copy2(e['target'], e['backup'])
            shutil.copy2(e['source'], e['target'])
            rec['sha256_after'] = stack.sha256_file(e['target'])
            if rec['sha256_after'] != e['sha256_source']:
                self.entries.append(rec)
                self.applied = True
                self.restore()
                raise DetError(f"--det 1: {e['target']} is not the detref bytes after the copy ({rec['sha256_after'][:16]}… != {e['sha256_source'][:16]}…)")
            self.entries.append(rec)
        self.applied = True
        atexit.register(self.restore)
        return self

    def restore(self) -> None:
        if not self.applied or self.restored:
            return
        for rec in self.entries:
            try:
                if rec['replaces']:
                    shutil.copy2(rec['backup'], rec['target'])
                    got = stack.sha256_file(rec['target'])
                    if got != rec['sha256_target_before']:
                        self.restore_problems.append(f"{rec['target']}: restored bytes {got[:16]}… are not the original {str(rec['sha256_target_before'])[:16]}… (backup kept at {rec['backup']})")
                        continue
                    os.unlink(rec['backup'])
                elif os.path.exists(rec['target']):
                    os.unlink(rec['target'])
                rec['restored'] = True
            except OSError as e:
                self.restore_problems.append(f"{rec['target']}: restore failed: {e!r}")
        self.restored = True

    def record(self, stock_exception: Optional[dict]=None) -> dict:
        return {'level': 1, 'env': dict(self.plan['env']), 'package_dir': self.plan['package_dir'], 'patch': [{k: rec[k] for k in ('source', 'target', 'backup', 'sha256_before', 'sha256_after', 'restored')} for rec in ({**r, 'sha256_before': r['sha256_target_before']} for r in self.entries)], 'restore_problems': list(self.restore_problems), 'stock_exception': stock_exception}

def apply_env(environ=None) -> Dict[str, Optional[str]]:
    return _core_det.apply_env(RECIPE, environ)

def stock_exception(fpf_home: Optional[str]=None) -> dict:
    h = fpf_home or stack.kit_home()
    src = stock_pythonpath(h)
    return dict(_core_det.stock_exception(_core_det.Recipe(level=1, env=DET_ENV, pythonpath=(src,))), sitecustomize=os.path.join(src, 'sitecustomize.py'), modules=['sitecustomize'])

def lines(plan_: dict, prefix: str) -> List[str]:
    out = [f"{prefix} DET env {' '.join((f'{k}={v}' for (k, v) in plan_['env'].items()))}; stock arm PYTHONPATH={plan_['stock_pythonpath']}"]
    for e in plan_['patch']:
        src_sha = (e['sha256_source'] or 'absent')[:16]
        out.append(f"{prefix} DET copy {e['source']} ({src_sha}…) -> {e['target'] or '<no protenix package>'}" + (f" (backup {e['backup']})" if e['backup'] else ' (removed at the end)'))
    out.append(f"{prefix} DET protenix package {plan_['package_dir'] or 'NOT INSTALLED'}")
    if plan_['problems']:
        out.append(f"{prefix} DET PROBLEMS {len(plan_['problems'])}")
        out += [f'{prefix} DET   {p}' for p in plan_['problems']]
    else:
        out.append(f'{prefix} DET ok: detref present, target writable, no backup or stale copy present')
    return out
GUARDED_SIGNALS = ('SIGTERM', 'SIGHUP', 'SIGINT')

class Terminated(SystemExit):
    pass

def guard_signals(patch: Optional['Patch']) -> dict:
    prev: dict = {}
    if patch is None:
        return prev
    for name in GUARDED_SIGNALS:
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            prev[sig] = signal.signal(sig, _raise_terminated)
        except (ValueError, OSError):
            pass
    return prev

def unguard_signals(prev: dict) -> None:
    for (sig, h) in (prev or {}).items():
        try:
            signal.signal(sig, h if h is not None else signal.SIG_DFL)
        except (ValueError, OSError):
            pass

def _raise_terminated(signo, _frame):
    raise Terminated(128 + int(signo))
