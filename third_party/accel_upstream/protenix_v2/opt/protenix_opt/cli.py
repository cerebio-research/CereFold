from __future__ import annotations
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from . import _core
from . import _frozen, det, manifest, outputs, report, tp
from opt_core import stock_proof as _proof
from opt_core.report import EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_ACTIVE
PROG = 'python -m protenix_opt'
DEFAULT_MODES = ('exact', 'fast', 'big', 'off')
DEFAULT_MODE = 'fast'
LEVER_REPORT_NAME = 'opt_lever_report.jsonl'

def records_dir() -> str:
    import tempfile
    d = tempfile.mkdtemp(prefix='protenix_opt_records_')
    print(f'{report.PREFIX} records: {d} ({LEVER_REPORT_NAME}, {tp.PHASE_LOG_DIR}/)', file=sys.stderr, flush=True)
    return d
STOCK_PROOF_NAME = 'stock_env_proof.json'
USAGE = f"usage: {PROG} <command> [--mode exact|fast|big|off] ...\n\ncommands\n  pred    [--mode exact|fast|big|off] [--det 0|1] <stock `protenix pred` arguments>\n                                                             drop-in: levers on, then the stock CLI in-process (off: in a clean, proven subprocess); the output directory holds exactly stock's files;\n                                                             every stock option (--seeds/--cycle/--step/--sample/--dtype ...: the stock parser's names and defaults) passes through verbatim;\n                                                             --det 0 applies nothing (the default); --det 1 applies the kit's deterministic recipe on both arms\n                                                             ({' '.join((f'{k}={v}' for (k, v) in det.DET_ENV.items()))} + the detref scatter copy into the installed protenix package, restored at the end);\n                                                             a PARTIAL activation (a lever of the mode's set on this card cannot run, at activation or in the kit's end-of-run\n                                                             records) exits 3 by name: a mode is all of its levers, never a subset under its name (an untested environment is named, not refused)\n  check   [--mode exact|fast|big|off] [--det 0|1] [--json]\n                                                             the pin / version / GPU gates and the activation line (what would be active), with --det 1 the\n                                                             recipe's preconditions (DET lines); runs nothing;\n                                                             exit 3 when the dry run is not active or partial; the console-script test guards\n                                                             the env route only: CHECK FAIL (exit 1) when the package is installed here and the stock `protenix`\n                                                             script's interpreter does not import it, an advisory line when the package is not installed (PYTHONPATH)\n  warm    [--mode exact|fast|big|off] [--det 0|1] [--out_dir DIR]\n                                                             the JIT warm-up: one small pred on the shipped example input (warm_input.json: one 76-residue chain, no MSA;\n                                                             --cycle 1 --step 2 --sample 1) so the mode's kernels are compiled before the first real call;\n                                                             --out_dir defaults to a fresh temporary directory; takes no stock knob; exit codes are pred's\nexit codes: 0 ok | 1 the verb's own check failed (DET, console script) | 2 usage | 3 levers not active — refused by name,\n            or partial (pred, check, warm) | pred and warm otherwise pass the stock exit code through\n"

class CliError(Exception):

    def __init__(self, msg: str, code: int=EXIT_USAGE):
        super().__init__(msg)
        self.code = code

def valid_modes(core=None) -> tuple[str, ...]:
    modes = getattr(core, 'MODES', None) if core is not None else None
    return tuple(modes) if isinstance(modes, dict) and modes else DEFAULT_MODES

def check_mode(core, mode: str) -> str:
    modes = valid_modes(core)
    if mode not in modes:
        raise CliError(f"unknown --mode {mode!r} (choose from {', '.join(modes)})")
    return mode

def activate(core, mode: str, dry_run: bool=False, det_level: int | None=None) -> dict:
    from . import stack
    try:
        if dry_run:
            rep = stack.activate(mode, dry_run=True, det=True if det_level else None)
        else:
            rep = core.enable(mode)
    except Exception as e:
        return {'active': False, 'mode': mode, 'reason': f'protenix_opt.enable({mode!r}) raised {e!r}'}
    if not isinstance(rep, dict):
        return {'active': False, 'mode': mode, 'reason': f'protenix_opt.enable({mode!r}) returned {type(rep).__name__}, not the activation report dict'}
    rep.setdefault('mode', mode)
    return rep

def split_option(argv: list[str], option: str, values: str) -> tuple[str | None, list[str]]:
    value = None
    rest: list[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == option:
            if i + 1 >= len(argv):
                raise CliError(f'{option} needs a value ({values})')
            value = argv[i + 1]
            i += 2
            continue
        if a.startswith(option + '='):
            value = a.split('=', 1)[1]
            i += 1
            continue
        rest.append(a)
        i += 1
    return (value, rest)

def split_mode(argv: list[str], default: str | None=DEFAULT_MODE) -> tuple[str | None, list[str]]:
    (mode, rest) = split_option(argv, '--mode', 'exact|fast|big|off')
    return (mode if mode is not None else default, rest)

def split_det(argv: list[str], default: int=det.DEFAULT) -> tuple[int, list[str]]:
    (raw, rest) = split_option(argv, '--det', '|'.join((str(l) for l in det.LEVELS)))
    if raw is None:
        return (default, rest)
    try:
        level = int(raw)
    except ValueError:
        raise CliError(f"--det {raw!r}: expected {'|'.join((str(l) for l in det.LEVELS))}") from None
    if level not in det.LEVELS:
        raise CliError(f"--det {level}: expected {'|'.join((str(l) for l in det.LEVELS))}")
    return (level, rest)
EXIT_GATE_CLI = 'cli'

def outputs_gate(out_dir: str | None, params: dict | None, rc: int, failures: list | None=None) -> tuple[dict, int]:
    cen = outputs.census(out_dir, params)
    if failures:
        cen['failures'] = list(failures)
    print(outputs.line(cen, report.PREFIX), file=sys.stderr, flush=True)
    if rc == 0 and cen['status'] != 'complete':
        return (cen, EXIT_FAIL)
    return (cen, rc)

def partial_gate(rep: dict, when: str) -> bool:
    if not rep.get('partial'):
        return True
    print(report.partial_refusal_line(rep, when), file=sys.stderr, flush=True)
    return False

def det_patch(level: int) -> det.Patch | None:
    if not level:
        return None
    p = det.plan()
    if p['problems']:
        raise CliError('--det 1 refused: ' + '; '.join(p['problems']), EXIT_FAIL)
    det.apply_env()
    try:
        return det.Patch(p).apply()
    except det.DetError as e:
        raise CliError(str(e), EXIT_FAIL)

def stock_cli():
    try:
        from runner.batch_inference import protenix_cli
    except ImportError as e:
        raise CliError(f'the stock protenix CLI is not importable (runner.batch_inference): {e!r}', EXIT_NOT_ACTIVE) from e
    return protenix_cli

def stock_pred_params(rest: list[str]) -> tuple[dict | None, str | None]:
    try:
        cmd = stock_cli().commands['pred']
        ctx = cmd.make_context('pred', list(rest), resilient_parsing=True)
        return (dict(ctx.params), None)
    except CliError:
        raise
    except Exception as e:
        return (None, f'stock pred argument parsing failed: {e!r}')

def run_stock_cli(args: list[str]) -> int:
    cli = stock_cli()
    from . import phase_timing
    phase_timing.install()
    try:
        cli.main(args=list(args), prog_name='protenix', standalone_mode=True)
    except SystemExit as e:
        code = e.code
        if code is None:
            return 0
        return code if isinstance(code, int) else 1
    return 0

def stock_env_names(environ, keep: tuple[str, ...]=()) -> list[str]:
    from . import stack
    return [k for k in _proof.forbidden(environ, stack.stock_env_absent()) if k not in keep]

def strip_stock_env(environ, keep: tuple[str, ...]=()) -> list[str]:
    names = stock_env_names(environ, keep)
    for k in names:
        environ.pop(k, None)
    return names

def stock_command(rest: list[str], proof_path: str, environ: dict | None=None, det_exception: dict | None=None) -> tuple[list[str], dict, dict]:
    from . import stack
    environ = os.environ if environ is None else environ
    absent = stack.stock_env_absent()
    kit_dirs = stack.kit_class_dirs()
    (env, stripped_names) = _proof.strip_env(environ, absent)
    (kept, stripped_entries) = _proof.strip_pythonpath(environ.get('PYTHONPATH'), kit_dirs)
    keep = [p for p in kept.split(os.pathsep) if p] if kept else []
    if det_exception:
        env.update(det_exception['env'])
        keep = list(det_exception['pythonpath']) + [p for p in keep if p not in det_exception['pythonpath']]
    cmd = _proof.stock_command(sys.executable, 'protenix_opt.stock_pred', proof_json=proof_path, env_absent=absent, kit_dirs=kit_dirs, args=['pred', *rest], det=det_exception)
    stripped = {'env': sorted((k for k in stripped_names if k not in env)), 'pythonpath': [p for p in stripped_entries if p not in keep]}
    if keep:
        env['PYTHONPATH'] = os.pathsep.join(keep)
    else:
        env.pop('PYTHONPATH', None)
    return (cmd, env, stripped)

def stock_pred_route(core, rest: list[str], record: dict | None=None, patch: det.Patch | None=None) -> int:
    rep = activate(core, 'off')
    report.log_activation(rep)
    if rep.get('refused'):
        return EXIT_NOT_ACTIVE
    (params, perr) = stock_pred_params(rest)
    out_dir = (params or {}).get('out_dir')
    proof_path = os.path.join(tempfile.mkdtemp(prefix='protenix_opt_stock_'), STOCK_PROOF_NAME)
    exception = det.stock_exception() if patch is not None else None
    (cmd, env, stripped) = stock_command(rest, proof_path, det_exception=exception)
    print(f"{report.PREFIX} stock subprocess: {' '.join(cmd[:4])} ... (env stripped of {','.join(stripped['env']) or 'nothing'}; PYTHONPATH stripped of {','.join(stripped['pythonpath']) or 'nothing'}" + (f"; det exception: {' '.join((f'{k}={v}' for (k, v) in exception['env'].items()))} PYTHONPATH+={':'.join(exception['pythonpath'])}" if exception else '') + ')', file=sys.stderr, flush=True)
    try:
        rc = subprocess.call(cmd, env=env)
    finally:
        if patch is not None:
            patch.restore()
    (cen, rc) = outputs_gate(out_dir, params, rc)
    return rc

def tp_pred_route(core, n: int, rest: list[str], record: dict, patch: det.Patch | None, level: int) -> int:
    from . import stack
    stack._disarm_autoload()
    pf = tp.preflight(n)
    if not pf['ok']:
        print(f"{report.PREFIX} NOT ACTIVE: {pf['reason']} (mode={tp.LINE_MODE} line={tp.LINE})", file=sys.stderr, flush=True)
        return EXIT_NOT_ACTIVE
    rep = activate(core, tp.BASE_MODE, dry_run=True, det_level=level)
    if rep.get('env') is None:
        report.log_activation(rep)
        return EXIT_NOT_ACTIVE
    if not partial_gate(rep, f'dry run of the base mode {tp.BASE_MODE}'):
        return EXIT_NOT_ACTIVE
    (params, perr) = stock_pred_params(rest)
    out_dir = (params or {}).get('out_dir')
    if not out_dir:
        raise CliError(f"the multi-GPU line needs --out_dir (stock's outputs live under it): {perr or 'no out_dir in the stock parameters'}")
    why = tp.gate_refusal()
    if why:
        print(f'{report.PREFIX} NOT ACTIVE: {why} (mode={tp.LINE_MODE} line={tp.LINE} {tp.active_fields(n)})', file=sys.stderr, flush=True)
        return EXIT_NOT_ACTIVE
    rec_dir = records_dir()
    (env, seed_word, seed_fields) = tp.launch_env(n, rec_dir, exports=rep.get('env'), det_level=level)
    rep = dict(rep, mode=tp.LINE_MODE, line=tp.LINE, base_mode=tp.BASE_MODE, n_gpu=n, sharding=tp.SCHEME, active=True, dry_run=False, gates=dict(tp.TP_GATES), census={k: list(v) for (k, v) in tp.CENSUS.items()}, **seed_fields)
    print(tp.active_line(report.PREFIX, n, rep, det_level=level, hashseed=seed_word), file=sys.stderr, flush=True)
    inp = tp.input_path(rest)
    if inp and os.path.isfile(inp):
        toks = tp.item_tokens(inp)
        (block, why) = tp.block_for(toks, n)
        if block is None:
            print(f'{report.PREFIX} NOT ACTIVE: {why} (mode={tp.LINE_MODE} line={tp.LINE} {tp.active_fields(n)})', file=sys.stderr, flush=True)
            return EXIT_NOT_ACTIVE
        env[tp.ENV_BLOCK] = str(block)
        print(f'{report.PREFIX} TP-LAYOUT items={len(toks)} tokens_min={min(toks)} tokens_max={max(toks)} n_gpu={n} block={block} {tp.rows_line(toks, n, block)} ({why})', file=sys.stderr, flush=True)
    if patch is not None:
        env.update(det.DET_ENV)
    (rc, log_path) = tp.run(n, rest, rec_dir, env=env)
    ev = tp.events(rec_dir, n, block=int(env[tp.ENV_BLOCK]) if env.get(tp.ENV_BLOCK) else None)
    (cen, rc) = outputs_gate(out_dir, params, rc)
    if rc == 0 and (not ev['ok']):
        rc = EXIT_FAIL
    rep = tp.reconcile_ranks(rep, env['PTX_LEVER_REPORT'], n)
    print(tp.execution_line(report.PREFIX, rep), file=sys.stderr, flush=True)
    print(tp.final_line(report.PREFIX, rep, ev, n), file=sys.stderr, flush=True)
    if not partial_gate(rep, "after the run: the ranks' end-of-run records"):
        rc = EXIT_NOT_ACTIVE if rc == 0 else rc
    if patch is not None:
        patch.restore()
    return rc

def weights_note(refresh: bool=False) -> dict:
    from . import stack
    ws = manifest.weights_status((stack.pins().get('checkpoint') or {}).get('sha256'), refresh=refresh)
    print(f"{report.PREFIX} {ws['line']}", file=sys.stderr, flush=True)
    return ws

def cmd_pred(argv: list[str]) -> int:
    (mode, rest) = split_mode(argv)
    (level, rest) = split_det(rest)
    try:
        (n_gpu_flag, rest) = tp.split_n_gpu(rest)
        (n_gpu, _selector) = tp.selection(n_gpu_flag)
    except tp.TpError as e:
        raise CliError(str(e))
    if any((a in ('-h', '--help') for a in rest)):
        from . import stack
        stack._disarm_autoload()
        print(f'{PROG} pred [--mode exact|fast|big|off] [{tp.FLAG_NGPU} P] [--det 0|1] <stock `protenix pred` arguments>; the stock arguments are:', file=sys.stderr)
        return run_stock_cli(['pred', '--help'])
    record = {}
    import protenix_opt as core
    check_mode(core, mode)
    why = tp.refusal(mode, n_gpu)
    if why:
        raise CliError(why)
    why = _frozen.check(os.environ, rest)
    if why:
        print(f'{report.PREFIX} NOT ACTIVE: {why}', file=sys.stderr, flush=True)
        return EXIT_NOT_ACTIVE
    weights_note()
    patch = det_patch(level)
    guard = det.guard_signals(patch)
    try:
        return _pred_routes(core, mode, n_gpu, rest, record, patch, level)
    finally:
        if patch is not None:
            patch.restore()
        det.unguard_signals(guard)

def _pred_routes(core, mode: str, n_gpu: int, rest: list[str], record: dict, patch: det.Patch | None, level: int) -> int:
    if tp.line_selected(mode, n_gpu):
        return tp_pred_route(core, n_gpu, rest, record, patch, level)
    if mode == 'off':
        return stock_pred_route(core, rest, record, patch)
    from . import stack
    user_lever_report = os.environ.get('PTX_LEVER_REPORT')
    report.register_exit_tally()
    report.set_exit_gate(EXIT_GATE_CLI)
    rc = None
    out_dir = None
    perr = None
    params = None
    cen = None
    try:
        rep = activate(core, mode)
        os.environ['PROTENIX_OPT'] = mode
        report.log_activation(rep)
        if not rep.get('active'):
            return EXIT_NOT_ACTIVE
        (params, perr) = stock_pred_params(rest)
        out_dir = (params or {}).get('out_dir')
        rec_dir = records_dir()
        if not partial_gate(rep, 'at activation'):
            rc = EXIT_NOT_ACTIVE
        else:
            if not user_lever_report:
                os.environ['PTX_LEVER_REPORT'] = os.path.join(rec_dir, LEVER_REPORT_NAME)
            from . import runner_hooks
            runner_hooks.install_failure_record()
            rc = run_stock_cli(['pred', *rest])
            (cen, rc) = outputs_gate(out_dir, params, rc, runner_hooks.failures())
            rep = stack.reconcile(rep, stack.late_records(os.environ.get('PTX_LEVER_REPORT'), os.getpid()))
            print(report.final_line(rep), file=sys.stderr, flush=True)
            report.log_lever_lines(rep)
            if not partial_gate(rep, "after the run: the kit's end-of-run records"):
                rc = EXIT_NOT_ACTIVE if rc == 0 else rc
    finally:
        if patch is not None:
            patch.restore()
    return rc
STOCK_CONSOLE_SCRIPT = 'protenix'

def tp_check(core, n: int, a) -> int:
    pf = tp.preflight(n)
    rep = activate(core, tp.BASE_MODE, dry_run=True, det_level=a.det)
    report.log_activation(rep)
    ok = pf['ok'] and rep.get('env') is not None and partial_gate(rep, f'dry run of the base mode {tp.BASE_MODE}')
    print(f"{report.PREFIX} {('DRY-RUN' if ok else 'NOT ACTIVE:')} mode={tp.LINE_MODE} line={tp.LINE} {tp.active_fields(n)} impl={tp.IMPL} base={tp.BASE_MODE} visible_gpus={pf.get('visible_gpus', 'unknown')} unit_files={pf.get('unit_files', 0)} nccl={pf.get('nccl', 'unknown')} line_args={','.join(tp.LINE_ARGS)} strategy={tp.STRATEGY}" + ('' if pf['ok'] else f" reason={pf['reason']}"), file=sys.stderr, flush=True)
    if a.json:
        print(json.dumps({'tp_preflight': pf, 'base': rep}, indent=1, default=str))
    return EXIT_OK if ok else EXIT_NOT_ACTIVE

def console_script_interpreter(script: str) -> str | None:
    try:
        with open(script, 'rb') as fh:
            first = fh.readline(200)
    except OSError:
        return None
    if not first.startswith(b'#!'):
        return None
    line = first[2:].decode('utf-8', 'replace').strip().split()
    if not line:
        return None
    if os.path.basename(line[0]) == 'env' and len(line) > 1:
        return shutil.which(line[1]) or line[1]
    return line[0]
PACKAGE_DIST = 'protenix_opt'
NOT_INSTALLED_REASON = 'protenix_opt not installed (PYTHONPATH route; the CLI route runs in-process)'

def package_installed(name: str=PACKAGE_DIST) -> dict:
    import importlib.metadata
    try:
        return {'installed': True, 'version': importlib.metadata.distribution(name).version}
    except importlib.metadata.PackageNotFoundError:
        return {'installed': False, 'version': None}

def check_console_script(core, script_name: str=STOCK_CONSOLE_SCRIPT) -> dict:
    ours = os.path.abspath(core.__file__)
    script = shutil.which(script_name)
    dist = package_installed()
    out = {'status': None, 'script': script, 'interpreter': None, 'ours': sys.executable, 'package': ours, 'installed': dist['installed'], 'version': dist['version'], 'imports_this_package': None, 'ok': None, 'reason': None}
    if script is None:
        out['status'] = 'advisory'
        out['reason'] = f'no `{script_name}` command on PATH: the env route (PROTENIX_OPT=<mode> {script_name} pred) is unavailable here; the CLI route runs in-process'
        return out
    interp = console_script_interpreter(script)
    out['interpreter'] = interp
    if interp is None:
        out['status'] = 'advisory'
        out['reason'] = f'{script} is not a `#!` console script; its interpreter could not be read'
        return out
    try:
        r = subprocess.run([interp, '-I', '-c', 'import protenix_opt, os; print(os.path.abspath(protenix_opt.__file__))'], capture_output=True, text=True, timeout=60)
        theirs = r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired) as e:
        theirs = None
        r = None
        out['reason'] = f'could not run {interp}: {e!r}'
    out['imports_this_package'] = theirs is not None and os.path.realpath(theirs) == os.path.realpath(ours)
    if out['imports_this_package']:
        (out['status'], out['ok']) = ('ok', True)
        return out
    if not dist['installed']:
        (out['status'], out['ok']) = ('advisory', None)
        out['reason'] = NOT_INSTALLED_REASON + (f"; {out['reason']}" if out['reason'] else '')
        return out
    (out['status'], out['ok']) = ('fail', False)
    if out['reason'] is None:
        if theirs is None:
            out['reason'] = f'the `{script_name}` command on PATH ({script}) runs {interp}, which cannot import protenix_opt (installed into {sys.executable}): PROTENIX_OPT=<mode> {script_name} pred would run STOCK silently. Install protenix_opt into the interpreter that owns the {script_name} command: {interp} -m pip install -e {os.path.dirname(os.path.dirname(ours))}'
        else:
            out['reason'] = f'{interp} imports a different protenix_opt ({theirs}) than this one ({ours}); one install per interpreter'
    return out

def console_script_line(cs: dict) -> str | None:
    if cs['status'] == 'fail':
        return f"{report.PREFIX} CHECK FAIL: {cs['reason']}"
    if cs['status'] == 'advisory':
        return f"{report.PREFIX} CHECK console script: env route unavailable — {cs['reason']}"
    return None

def cmd_check(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog=f'{PROG} check', allow_abbrev=False)
    p.add_argument('--mode', default=DEFAULT_MODE)
    p.add_argument('--det', type=int, default=det.DEFAULT, choices=det.LEVELS, help="1: also dry-run the deterministic recipe's preconditions (DET lines)")
    p.add_argument('--json', action='store_true', help='also print the full activation report as JSON')
    p.add_argument(tp.FLAG_NGPU, type=int, default=None, help=f"the GPU count P (default 1; P > 1 with --mode {tp.LINE_MODE} = the multi-GPU line: preflight + the base mode's dry run)")
    a = p.parse_args(argv)
    import protenix_opt as core
    mode = check_mode(core, a.mode)
    try:
        (n_gpu, _selector) = tp.selection(a.n_gpu)
    except tp.TpError as e:
        raise CliError(str(e))
    why = tp.refusal(mode, n_gpu)
    if why:
        raise CliError(why)
    if tp.line_selected(mode, n_gpu):
        return tp_check(core, n_gpu, a)
    det_plan = det.plan() if a.det else None
    if det_plan is not None:
        for line in det.lines(det_plan, report.PREFIX):
            print(line, file=sys.stderr, flush=True)
    rep = activate(core, mode, dry_run=True, det_level=a.det)
    weights_note(refresh=True)
    report.log_activation(rep)
    would_activate = mode == 'off' and (not rep.get('refused')) or rep.get('env') is not None
    would_run = would_activate and partial_gate(rep, 'dry run')
    rep['det'] = det_plan
    cs = check_console_script(core)
    rep['console_script'] = cs
    line = console_script_line(cs)
    if line:
        print(line, file=sys.stderr, flush=True)
    if a.json:
        print(json.dumps(rep, indent=1, default=str), flush=True)
    if cs['ok'] is False or (det_plan is not None and det_plan['problems']):
        return EXIT_FAIL
    return EXIT_OK if would_run else EXIT_NOT_ACTIVE
WARM_INPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'warm_input.json')
WARM_STOCK_ARGS = ('--seeds', '101', '--cycle', '1', '--step', '2', '--sample', '1', '--use_msa', 'false')
WARM_PORT_FLAGS = ('--mode', '--det')

def warm_argv(argv: list[str]) -> tuple[list[str], str]:
    (port, out_dir, i) = ([], None, 0)
    while i < len(argv):
        a = argv[i]
        name = a.split('=', 1)[0]
        if name in WARM_PORT_FLAGS or name == '--out_dir':
            if '=' in a:
                val = a.split('=', 1)[1]
                i += 1
            elif i + 1 < len(argv):
                val = argv[i + 1]
                i += 2
            else:
                raise CliError(f'warm: {name} needs a value')
            if name == '--out_dir':
                out_dir = val
            else:
                port += [name, val]
        else:
            raise CliError(f"warm takes [--mode M] [--det 0|1] [--out_dir DIR] only, not {a!r}: it runs one fixed small pred ({' '.join(WARM_STOCK_ARGS)})")
    out_dir = out_dir or tempfile.mkdtemp(prefix='protenix_opt_warm_')
    return (port + ['--input', WARM_INPUT, '--out_dir', out_dir, *WARM_STOCK_ARGS], out_dir)

def cmd_warm(argv: list[str]) -> int:
    (pargv, out_dir) = warm_argv(argv)
    print(f"{report.PREFIX} WARM: pred on {os.path.basename(WARM_INPUT)} (one 76-residue chain; {' '.join(WARM_STOCK_ARGS)}) -> {out_dir}", file=sys.stderr, flush=True)
    return cmd_pred(pargv)
COMMANDS = {'pred': cmd_pred, 'check': cmd_check, 'warm': cmd_warm}

def main(argv: list[str] | None=None) -> int:
    from . import _autoload
    _autoload.refuse_undeclared(os.environ)
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ('-h', '--help', 'help'):
        print(USAGE, end='')
        return EXIT_OK if argv else EXIT_USAGE
    cmd = argv[0]
    fn = COMMANDS.get(cmd)
    if fn is None:
        print(f'{report.PREFIX} unknown command {cmd!r}\n{USAGE}', end='', file=sys.stderr)
        return EXIT_USAGE
    try:
        return fn(argv[1:])
    except CliError as e:
        print(f'{report.PREFIX} ERROR: {e}', file=sys.stderr, flush=True)
        return e.code
