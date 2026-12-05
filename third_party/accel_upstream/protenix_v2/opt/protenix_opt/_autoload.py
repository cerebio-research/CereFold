import os
import sys
ENV = 'PROTENIX_OPT'
TAG = 'protenix-opt'
TRIGGERS = ('runner', 'protenix.model')
MODES = ('exact', 'fast', 'big', 'off')
ENV_NGPU = ENV + '_N_GPU'
EXIT_NOT_ACTIVE = 3
ENV_TP_ROUTE = ENV + '_TP_ROUTE'
ENV_CACHE_DIR = ENV + '_CACHE_DIR'
DECLARED = (ENV, ENV + '_FORCE', ENV + '_HOME', ENV + '_OUTB', ENV + '_OUTA', ENV + '_ARM', ENV + '_ENVSH', ENV + '_KITSPEC', ENV_NGPU, ENV_TP_ROUTE, ENV_CACHE_DIR)
from ._frozen import SWITCH as ENV_FROZEN, check as _frozen_check
NO_SWITCH_PREFIXES = ('PROTENIX_V2_BIG_',)

def undeclared(environ) -> list:
    return sorted((k for k in environ if k.startswith(ENV) and k not in DECLARED or k.startswith(NO_SWITCH_PREFIXES)))

def _at_interpreter_start() -> bool:
    f = sys._getframe()
    while f is not None:
        if f.f_code.co_name == 'addpackage' and f.f_globals.get('__name__') == 'site':
            return True
        f = f.f_back
    return False

def exit_not_active(code: int=EXIT_NOT_ACTIVE) -> None:
    sys.stderr.flush()
    sys.stdout.flush()
    if _at_interpreter_start():
        os._exit(code)
    sys.exit(code)

def refuse_undeclared(environ) -> None:
    bad = undeclared(environ)
    if bad:
        sys.stderr.write(f"[{TAG}] NOT ACTIVE: undeclared {', '.join(bad)} (the kit reads {', '.join(DECLARED)})\n")
        exit_not_active()

def refuse_frozen_root_incomplete(environ, argv=None) -> None:
    why = _frozen_check(environ, sys.argv[1:] if argv is None else argv)
    if why:
        sys.stderr.write(f'[{TAG}] NOT ACTIVE: {why}\n')
        exit_not_active()
REQUIRED_CORE = '0.4.0'
REQUIRED_PRODUCERS = ('opt_core.mem.ngpu', 'opt_core.mem.rowpair', 'opt_core.mem.registry', 'opt_core.mem.allocator', 'opt_core.mem.chunk')

def missing_producers(core_root):
    out = []
    for name in REQUIRED_PRODUCERS:
        rel = os.path.join(core_root, *name.split('.')[1:])
        if not (os.path.isfile(rel + '.py') or os.path.isfile(os.path.join(rel, '__init__.py'))):
            out.append(name)
    return out

def producer_refusal(core_root, version='?'):
    missing = missing_producers(core_root)
    if not missing:
        return None
    return f"reason=producer_missing:{','.join(missing)} — this package imports opt_core >= {REQUIRED_CORE} (the importable opt_core is {version} at {core_root})"

def _core_version(core_root):
    try:
        with open(os.path.join(core_root, '__init__.py'), encoding='utf-8') as fh:
            for line in fh:
                if line.startswith('__version__'):
                    return line.split('=', 1)[1].strip().strip('\'"')
    except OSError:
        pass
    return '?'

def _find_top_level(name):
    for finder in sys.meta_path:
        find_spec = getattr(finder, 'find_spec', None)
        if find_spec is None:
            continue
        try:
            found = find_spec(name, None, None)
        except Exception:
            continue
        if found is not None:
            return found
    return None

def selects(environ) -> bool:
    return bool((environ.get(ENV) or '').strip().lower() not in ('', 'off') or (environ.get(ENV_NGPU) or '').strip() or (environ.get(ENV_TP_ROUTE) or '').strip())

def refuse_wrong_core(environ) -> None:
    if not selects(environ):
        return
    try:
        from . import _core
        _core.gate()
    except SystemExit:
        exit_not_active()

def refuse_missing_producers(environ) -> None:
    if not selects(environ):
        return
    found = _find_top_level('opt_core')
    if found is None or not found.submodule_search_locations:
        return
    root = list(found.submodule_search_locations)[0]
    why = producer_refusal(root, _core_version(root))
    if why:
        sys.stderr.write(f'[{TAG}] NOT ACTIVE: {why}\n')
        exit_not_active()

def refuse_n_gpu_without_line(environ) -> None:
    raw = environ.get(ENV_NGPU)
    mode = (environ.get(ENV) or '').strip().lower()
    if raw in (None, '') or mode == 'big':
        return
    from . import _core
    from opt_core.mem import ngpu
    try:
        ngpu.refuse_unless_big(ngpu.check_n_gpu(raw), mode)
    except ValueError as e:
        sys.stderr.write(f'[{TAG}] NOT ACTIVE: {ENV_NGPU}={raw}: {e}\n')
        exit_not_active()
    except ngpu.NGpuRefused as e:
        sys.stderr.write(f"[{TAG}] NOT ACTIVE: {ENV_NGPU}={raw} set with {ENV}={environ.get(ENV) or '<unset>'}: {e.reason} (the multi-GPU line runs through `run.sh pred --mode big --n_gpu P`)\n")
        exit_not_active()

def accept(fullname, spec) -> bool:
    if fullname != 'runner':
        return True
    origin = getattr(spec, 'origin', None) or ''
    return os.path.isfile(os.path.join(os.path.dirname(os.path.dirname(origin)), 'protenix', '__init__.py'))

def _core_autoload():
    from . import _core
    from opt_core import autoload
    return autoload

def spec():
    return _core_autoload().AutoloadSpec(env=ENV, package=__package__, tag=TAG, triggers=TRIGGERS, modes=MODES, accept=accept, exit_not_active=EXIT_NOT_ACTIVE, on_unknown='exit_now', fold_mode=True)

def route_tp_unit(environ) -> None:
    raw = (environ.get(ENV_TP_ROUTE) or '').strip()
    if not raw:
        return
    from . import tp_route
    if raw != tp_route.WORD:
        sys.stderr.write(f'[{TAG}] NOT ACTIVE: {ENV_TP_ROUTE}={raw!r} is not a declared value (the kit reads {tp_route.WORD!r})\n')
        exit_not_active()
    try:
        tp_route.install(environ)
    except ImportError as e:
        sys.stderr.write(f"[{TAG}] NOT ACTIVE: core_missing:{getattr(e, 'name', None) or 'opt_core'} — {ENV_TP_ROUTE} needs opt_core.mem.rowpair ({e})\n")
        exit_not_active()

def install(environ=None):
    environ = os.environ if environ is None else environ
    refuse_undeclared(environ)
    refuse_wrong_core(environ)
    refuse_missing_producers(environ)
    refuse_n_gpu_without_line(environ)
    refuse_frozen_root_incomplete(environ)
    route_tp_unit(environ)
    if (environ.get(ENV) or '').strip().lower() in ('', 'off'):
        return None
    return _core_autoload().install(spec(), environ)

def disarm() -> bool:
    core = sys.modules.get('opt_core.autoload')
    return core is not None and core.disarm(spec())
FINDER = install()
