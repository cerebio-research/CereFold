import sys
import time
PAD_SLOTS = 35000
_TRAMPOLINE = {}

def _trampoline(nslots=PAD_SLOTS):
    f = _TRAMPOLINE.get(nslots)
    if f is None:
        src = 'def _padded(fn, args, kwargs):\n    if 0:\n' + ''.join(('        _p%d = 0\n' % i for i in range(int(nslots)))) + '    return fn(*args, **kwargs)\n'
        ns = {}
        exec(compile(src, '<opt_core._pystack:trampoline>', 'exec'), ns)
        f = _TRAMPOLINE[nslots] = ns['_padded']
    return f

def padded_call(fn, *args, **kwargs):
    if sys.version_info < (3, 11):
        return fn(*args, **kwargs)
    try:
        t = _trampoline()
    except Exception:
        return fn(*args, **kwargs)
    return t(fn, args, kwargs)

def call_cost_here(n=2000):

    def leaf():
        return None
    best = []
    for _ in range(3):
        t0 = time.perf_counter()
        for _i in range(n):
            leaf()
        best.append((time.perf_counter() - t0) / n * 1000000.0)
    best.sort()
    return best[1]

def import_padded(name):
    m = sys.modules.get(name)
    if m is not None:
        return m
    import importlib
    if name.split('.')[0] != 'torch' and 'torch' not in sys.modules:
        import importlib.util
        try:
            has_torch = importlib.util.find_spec('torch') is not None
        except (ImportError, ValueError):
            has_torch = False
        if has_torch:
            guarded_import('torch')
    return guarded_import(name)

def sweep_orphans(name):
    if name in sys.modules:
        return []
    orphans = [k for k in list(sys.modules) if k.startswith(name + '.')]
    for k in orphans:
        sys.modules.pop(k, None)
    return orphans

def guarded_import(name):
    import importlib
    m = sys.modules.get(name)
    if m is not None:
        return m
    sweep_orphans(name)
    before = set(sys.modules)
    try:
        return padded_call(importlib.import_module, name)
    except BaseException:
        for k in [k for k in list(sys.modules) if k not in before]:
            sys.modules.pop(k, None)
        importlib.invalidate_caches()
        raise
