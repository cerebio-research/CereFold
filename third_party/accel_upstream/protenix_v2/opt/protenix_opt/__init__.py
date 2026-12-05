__version__ = '0.3.63'
__all__ = ['enable', 'status', 'MODES', 'ActivationError', 'registry', 'modes', 'stack', 'manifest', 'kits', 'det']

class ActivationError(RuntimeError):
    pass

def _refuse_without_core() -> None:
    import sys
    from . import _core
    _core.gate()
    why = _core.producer_refusal()
    if why:
        sys.stderr.write(f'[protenix-opt] NOT ACTIVE: {why}\n')
        sys.stderr.flush()
        raise SystemExit(3)

def enable(mode: str, *, strict: bool=False, trigger: str=None) -> dict:
    _refuse_without_core()
    from . import stack
    return stack.activate(mode, strict=strict, trigger=trigger)

def status() -> dict:
    _refuse_without_core()
    from . import stack
    return stack.status()

def __getattr__(name):
    if name == 'MODES':
        _refuse_without_core()
        from .modes import MODES
        return MODES
    if name in ('registry', 'modes', 'stack', 'manifest', 'kits', 'det', '_autoload'):
        import importlib
        if name != '_autoload':
            _refuse_without_core()
        return importlib.import_module('.' + name, __name__)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
