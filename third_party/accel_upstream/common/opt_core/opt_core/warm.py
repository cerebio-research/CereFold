import os
import sys
import time
DEFAULT_LIBRARIES = ('torch', 'cuequivariance_ops_torch', 'cuequivariance_torch')
TORCH = 'torch'
ENV_OFF = ('OPT_CORE_NO_WARM_IMPORTS', 'OPT_CORE_NO_STOCK_PRELOAD')
REPORT = {}
ORIGINS = []
_DONE = set()

def _present(name):
    if name in sys.modules:
        return True
    import importlib.util
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False
_SAID = set()
LOADER_RETRY_FAMILY = {'cuequivariance_ops_torch': ('cuequivariance_ops', 'cuequivariance_ops_torch'), 'cuequivariance_torch': ('cuequivariance_ops', 'cuequivariance_ops_torch', 'cuequivariance_torch')}

def _purge(prefixes):
    gone = [k for k in list(sys.modules) if any((k == p or k.startswith(p + '.') for p in prefixes))]
    for k in gone:
        sys.modules.pop(k, None)
    return gone

def _unavailable(name, exc):
    word = 'unavailable:%s: %s' % (type(exc).__name__, str(exc).strip().split('\n')[0][:80])
    REPORT[name] = word
    if name not in _SAID:
        _SAID.add(name)
        try:
            sys.stderr.write('[opt_core.warm] warm_imports:%s=%s\n' % (name, word))
        except Exception:
            pass
    return word

def warm_imports(libraries=None, rows=None, *, origin='kit'):
    ORIGINS.append(str(origin))
    names = tuple(DEFAULT_LIBRARIES if libraries is None else libraries)
    names = (TORCH,) + tuple((n for n in names if n != TORCH))
    off = any((os.environ.get(k) for k in ENV_OFF))
    try:
        from opt_core._pystack import guarded_import
    except Exception as e:
        REPORT['warm_imports'] = 'unavailable:%s' % type(e).__name__
        return REPORT
    torch_loaded = TORCH in sys.modules
    for name in names:
        if name in _DONE:
            if name == TORCH:
                torch_loaded = TORCH in sys.modules
            continue
        if name in sys.modules:
            REPORT[name] = 'present'
            _DONE.add(name)
        elif off:
            REPORT[name] = 'skipped:env'
            _DONE.add(name)
        elif not _present(name):
            REPORT[name] = 'absent'
            _DONE.add(name)
            if name == TORCH:
                REPORT['warm_imports'] = 'torch_not_loaded'
        elif name != TORCH and (not torch_loaded):
            REPORT[name] = 'declined:torch_not_loaded'
        else:
            t0 = time.perf_counter()
            try:
                guarded_import(name)
                REPORT[name] = round(time.perf_counter() - t0, 3)
                _DONE.add(name)
                REPORT.pop('warm_imports', None) if name == TORCH else None
            except BaseException as e:
                err = e
                if name in LOADER_RETRY_FAMILY and TORCH in sys.modules and isinstance(e, (ImportError, OSError)):
                    purged = _purge(LOADER_RETRY_FAMILY[name])
                    try:
                        import importlib
                        importlib.invalidate_caches()
                        guarded_import(name)
                        REPORT[name] = round(time.perf_counter() - t0, 3)
                        _DONE.add(name)
                        REPORT[name + ':recovered'] = 'purged %d half-loaded module(s), retried once' % len(purged)
                        err = None
                    except BaseException as e2:
                        err = e2
                if err is not None:
                    _unavailable(name, err)
                    if name == TORCH:
                        REPORT['warm_imports'] = 'torch_not_loaded'
        if name == TORCH:
            torch_loaded = TORCH in sys.modules
    if rows and torch_loaded:
        try:
            from opt_core.kernels import trimul as _T
            for (m, v) in _T.preload(rows=tuple(rows)).items():
                REPORT.setdefault(m, v)
        except Exception as e:
            REPORT.setdefault('kernels.trimul.preload', 'error:%s' % type(e).__name__)
    return REPORT

def auto_warm(origin):
    if _DONE.issuperset(DEFAULT_LIBRARIES):
        return REPORT
    try:
        return warm_imports(origin=origin)
    except BaseException as e:
        REPORT['warm_imports'] = 'unavailable:%s' % type(e).__name__
        return REPORT
