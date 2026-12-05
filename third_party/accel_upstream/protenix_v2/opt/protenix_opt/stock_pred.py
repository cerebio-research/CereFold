from __future__ import annotations
import os
import sys
from typing import Iterable, List, Optional
from . import _core
from . import phase_timing
from opt_core import stock_proof as _proof
PREFIX = '[protenix-opt stock]'
EXIT_NOT_STOCK = 3
KIT_MODULE_PREFIXES = ('infopt_graphs', 'fpf', 'fpf_clisampler', 'fpf_cueq_pad8exact', 'fpf_pad8exact', 'fpf_smalln', 'fpf_stackgraph', 'fpf_trimul', 'fpf_trimul_exact', 'fpf_trunkgraph', 'ptx_addon_levers', 'ptx_drop_bond_mask', 'ptx_fpf_v02', 'ptx_lazy_init', 'ptx_msa_adapt', 'ptx_tp', 'ptx_trunk2_levers')
STOCK_ENTRY = ('runner.batch_inference', 'protenix_cli')

def kit_modules_loaded(kit_dirs: Iterable[str], modules=None) -> List[str]:
    return _proof.kit_modules_loaded(kit_dirs, KIT_MODULE_PREFIXES, modules)

def env_proof(env_absent: Iterable[str], kit_dirs: Iterable[str], environ=None, modules=None, path=None, meta_path=None, det_exception: Optional[dict]=None) -> dict:
    return _proof.env_proof(env_absent=env_absent, kit_dirs=kit_dirs, module_prefixes=KIT_MODULE_PREFIXES, environ=environ, modules=modules, path=path, meta_path=meta_path, det_exception=det_exception)
LEVER_MODULE = 'ptx_trunk2_levers'
CUEQ_CACHE_ENV = 'CUEQ_TRITON_CACHE_DIR'
CUEQ_CACHE_APP = 'cuequivariance-triton'

def cueq_user_cache_census(environ=None) -> dict:
    env = os.environ if environ is None else environ
    d = (env.get(CUEQ_CACHE_ENV) or '').strip()
    if d:
        source = 'env'
    else:
        xdg = (env.get('XDG_CACHE_HOME') or '').strip()
        if xdg and os.path.isabs(xdg):
            (d, source) = (os.path.join(xdg, CUEQ_CACHE_APP), 'xdg')
        else:
            home = (env.get('HOME') or '').strip() or os.path.expanduser('~')
            (d, source) = (os.path.join(home, '.cache', CUEQ_CACHE_APP), 'home')
    exists = os.path.isdir(d)
    n = 0
    if exists:
        try:
            n = sum((1 for f in os.listdir(d) if f.endswith('.json')))
        except OSError:
            n = -1
    return {'dir': d, 'source': source, 'exists': exists, 'json': n}

def cueq_cache_line(census: dict) -> str:
    return f"{PREFIX} CUEQ-CACHE cueq_user_cache={census['dir'].replace(' ', '%20')} source={census['source']} exists={int(bool(census['exists']))} json={census['json']}"

def after_call_check(kit_dirs: Iterable[str], det_exception: Optional[dict]=None, modules=None) -> dict:
    r = _proof.after_call_check(kit_dirs, KIT_MODULE_PREFIXES, lever_modules=(LEVER_MODULE,), det_exception=det_exception, modules=modules)
    return {'kit_modules_loaded_after': r['kit_modules_loaded_after'], 'lever_module_imported': LEVER_MODULE in r['lever_modules_imported'], 'after_ok': r['after_ok']}

def run(argv: Optional[List[str]]=None) -> int:
    (a, stock) = _proof.parse_stock_argv(list(sys.argv[1:] if argv is None else argv), prog='python -s -m protenix_opt.stock_pred')
    (env_absent, kit_dirs, det_exception) = (a.env_absent, a.kit_dirs, a.det_exception)
    proof = env_proof(env_absent, kit_dirs, det_exception=det_exception)
    proof['stock_argv'] = list(stock)

    def write_proof() -> None:
        _proof.write_proof(a.proof_json, proof)
    write_proof()
    if not proof['ok']:
        if det_exception:
            print(f'{PREFIX} NOT STOCK (det exception not met): ' + '; '.join(proof['det_exception']['deviations']), file=sys.stderr, flush=True)
        else:
            print(f"{PREFIX} NOT STOCK: forbidden env {proof['forbidden_present']}, kit modules {proof['kit_modules_loaded']}, kit dirs {proof['kit_dirs_on_path']}, autoload {proof['autoload_armed']}, kit sitecustomize {proof['kit_sitecustomize']}, torch loaded {proof['torch_loaded_before_proof']}", file=sys.stderr, flush=True)
        return EXIT_NOT_STOCK
    if det_exception:
        print(f"{PREFIX} ENV-CLEAN ok under the det exception: {' '.join((f'{k}={v}' for (k, v) in det_exception['env'].items()))} PYTHONPATH={os.pathsep.join(det_exception['pythonpath'])} sitecustomize={proof['kit_sitecustomize']} kit_modules=sitecustomize autoload=none no_user_site={proof['no_user_site']}", file=sys.stderr, flush=True)
    else:
        print(f"{PREFIX} ENV-CLEAN ok: absent={','.join(env_absent)} kit_modules=none kit_dirs=none autoload=none no_user_site={proof['no_user_site']}", file=sys.stderr, flush=True)
    proof['cueq_user_cache'] = cueq_user_cache_census()
    print(cueq_cache_line(proof['cueq_user_cache']), file=sys.stderr, flush=True)
    import importlib
    try:
        entry = getattr(importlib.import_module(STOCK_ENTRY[0]), STOCK_ENTRY[1])
    except Exception as e:
        print(f'{PREFIX} the stock protenix CLI is not importable ({STOCK_ENTRY[0]}.{STOCK_ENTRY[1]}: {type(e).__name__}: {e})', file=sys.stderr, flush=True)
        return EXIT_NOT_STOCK
    rc = 0
    phase_timing.install()
    try:
        entry.main(args=list(stock), prog_name='protenix', standalone_mode=True)
    except SystemExit as e:
        code = e.code
        rc = 0 if code is None else code if isinstance(code, int) else 1
    finally:
        proof.update(after_call_check(kit_dirs, det_exception))
        write_proof()
        if not proof['after_ok']:
            print(f"{PREFIX} KIT MODULES LOADED during the stock call: {proof['kit_modules_loaded_after']}" + (f' (lever module {LEVER_MODULE} imported)' if proof['lever_module_imported'] else ''), file=sys.stderr, flush=True)
    return rc

def main(argv: Optional[List[str]]=None) -> int:
    return run(argv)
if __name__ == '__main__':
    sys.exit(main())
