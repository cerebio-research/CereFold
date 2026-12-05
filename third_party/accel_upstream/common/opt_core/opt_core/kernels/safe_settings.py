from __future__ import annotations
import sys
from typing import Any, Callable, Dict, Mapping, Optional, Tuple, Union
CcLike = Union[None, str, Tuple[int, int]]

def cc_word(cc: CcLike) -> Optional[str]:
    if cc is None:
        return None
    if isinstance(cc, str):
        return cc
    return '%d.%d' % (int(cc[0]), int(cc[1]))

def where_word(cc: CcLike, triton_mm: Optional[str]) -> str:
    return 'cc %s, triton %s' % (cc_word(cc) or '?', triton_mm or '?')

def resolve_key(table: Mapping[str, Any], cc: CcLike, triton_mm: Optional[str]) -> Optional[str]:
    w = cc_word(cc)
    if w is None:
        return None
    for key in (w + '|' + (triton_mm or ''), w + '|*'):
        if key in table:
            return key
    return None

def resolve_row(table: Mapping[str, Any], cc: CcLike, triton_mm: Optional[str], default: Any=None) -> Any:
    key = resolve_key(table, cc, triton_mm)
    return table[key] if key is not None else default

def resolve_cell(table: Mapping[str, Mapping], cc: CcLike, triton_mm: Optional[str], cell) -> Tuple[Optional[str], Any]:
    w = cc_word(cc)
    if w is None:
        return (None, None)
    for key in (w + '|' + (triton_mm or ''), w + '|*'):
        row = table.get(key)
        if row is not None and cell in row:
            return (key, row[cell])
    return (None, None)

def table_ccs(table: Mapping[str, Any]) -> list:
    return sorted({str(k).split('|')[0] for k in table if str(k) and str(k)[0].isdigit()}, key=lambda w: tuple((int(x) for x in w.split('.') if x.isdigit())))

def triton_mm() -> str:
    try:
        import triton
    except ImportError:
        return ''
    return '.'.join(str(getattr(triton, '__version__', '')).split('+')[0].split('.')[:2])

def device_cc(device: Any=None) -> Optional[Tuple[int, int]]:
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    if device is None:
        return tuple(torch.cuda.get_device_capability())
    dev = torch.device('cuda', device) if isinstance(device, int) else torch.device(device)
    if dev.type != 'cuda':
        return None
    return tuple(torch.cuda.get_device_capability(dev))

def _device_slot(device: Any=None) -> tuple:
    try:
        import torch
    except ImportError:
        return ('none',)
    if not torch.cuda.is_available():
        return ('none',)
    if device is None:
        return ('cuda', torch.cuda.current_device())
    dev = torch.device('cuda', device) if isinstance(device, int) else torch.device(device)
    if dev.type != 'cuda':
        return (dev.type,)
    return ('cuda', dev.index if dev.index is not None else torch.cuda.current_device())

def row_for_device(table: Mapping[str, Any], device: Any=None, default: Any=None, cache: Optional[Dict[tuple, Any]]=None) -> Any:
    if cache is None:
        return resolve_row(table, device_cc(device), triton_mm(), default=default)
    slot = _device_slot(device)
    if slot not in cache:
        cache[slot] = resolve_row(table, device_cc(device), triton_mm(), default=default)
    return cache[slot]

def key_for_device(table: Mapping[str, Any], device: Any=None) -> Optional[str]:
    return resolve_key(table, device_cc(device), triton_mm())

def pick_by_block(pairs, block: int):
    for (max_block, value) in pairs:
        if block <= max_block:
            return value
    return pairs[-1][1]
SAFE_ROWS: Dict[str, Dict[str, Dict[str, Any]]] = {'pair_fused:transition': {'8.0': dict(settings={'BM': 16, 'BH': 32, 'num_warps': 4, 'num_stages': 1, 'IL': 0}, status='SAFE', evidence='A100 (cc 8.0), torch 2.10 / triton 3.6: the most conservative of the 14 configurations valid (compiles, fits, fp64 ratio 1.000) at EVERY swept (C, NH) 128x256 128x512 256x512 256x1024 384x1536; smem 20 KB @C128 .. 82 KB @C384; slow at wide shapes (79 ms vs torch 32 ms @384x1536)'), '9.0': dict(settings={'BM': 16, 'BH': 32, 'num_warps': 4, 'num_stages': 1, 'IL': 0}, status='SAFE:inferred', evidence="the same cell as one cross-card default (fits both cards); NOT run on H100 (h100-cal-1 covers the tuned rows) — H100's shapes always hit tuned rows, so it never serves there"), '10.0': dict(settings={'BM': 16, 'BH': 32, 'num_warps': 4, 'num_stages': 1, 'IL': 0}, status='SAFE', evidence='B200 (cc 10.0), torch 2.10 / triton 3.6 (ptxas-blackwell 12.9): the same conservative cell, measured in the 72-cfg sweep at (128, 512) — compiles, smem 20 KB, fp64 ratio 1.000 (bitwise == the torch statements under ln=stock), 13.9 ms vs torch 14.2 ms @N 2048 (the tuned row 3.4 ms)'), '10.3': dict(settings={'BM': 16, 'BH': 32, 'num_warps': 4, 'num_stages': 1, 'IL': 0}, status='SAFE', evidence='B300 (cc 10.3), the same stack and sweep at (128, 512): compiles, smem 20 KB, fp64 ratio 1.000, 13.5 ms vs torch 13.7 ms @N 2048'), '*': dict(settings={'BM': 16, 'BH': 32, 'num_warps': 4, 'num_stages': 1, 'IL': 0}, status='SAFE:inferred', evidence='every other capability (sm_86 / sm_89 / sm_120 ...): the one cross-card cell of the four certified capabilities — single stage, shared memory 20 KB @C128 .. 82 KB @C384, under the 99 KB of the consumer parts; not measured there (a build failure names itself and the lever refuses by name)')}, 'pair_fused:trimul': {'8.0': dict(settings={'k1': {'BM': 128, 'BN': 64, 'num_warps': 8, 'num_stages': 2}, 'k3': {'BM': 64, 'BN': 64, 'num_warps': 4, 'num_stages': 1}}, status='SAFE', evidence='A100: the cc 8.0 cell — valid at all four (C, D): 92/92 battery on triton 3.7.1 (a100_trimul_v4_evidence.md), 24/24 on triton 3.6.0 (tcell-36-B-1)'), '9.0': dict(settings={'k1': {'BM': 128, 'BN': 128, 'num_warps': 8, 'num_stages': 1}, 'k3': {'BM': 64, 'BN': 64, 'num_warps': 4, 'num_stages': 1}}, status='SAFE', evidence="the cells table's `9.0|*` pointer-load cell (not the sm_90-only `9.0|3.6` TMA k1); runs on H100 and, measured, on A100"), '10.0': dict(settings={'k1': {'BM': 128, 'BN': 64, 'num_warps': 4, 'num_stages': 1}, 'k3': {'BM': 64, 'BN': 64, 'num_warps': 8, 'num_stages': 1}}, status='SAFE', evidence="the cells tables' `10.0|*` = `10.3|*` single-stage pointer-load cell: B200 (cc 10.0) torch 2.10 / triton 3.6, valid at all four (C, D) — 24/24 battery (tests/test_generic.py B,C: TIER2_SAME_CLASS, r2r bitwise, graph replay); it is also the tuned cell there, so a build failure of it nets to the same refusal"), '10.3': dict(settings={'k1': {'BM': 128, 'BN': 64, 'num_warps': 4, 'num_stages': 1}, 'k3': {'BM': 64, 'BN': 64, 'num_warps': 8, 'num_stages': 1}}, status='SAFE', evidence='B300 (cc 10.3), same stack: the same cell, 24/24 battery at all four (C, D)'), '*': dict(settings={'k1': {'BM': 64, 'BN': 32, 'num_warps': 4, 'num_stages': 1}, 'k3': {'BM': 64, 'BN': 64, 'num_warps': 4, 'num_stages': 1}}, status='SAFE:inferred', evidence="every other capability (sm_86 / sm_89 / sm_120 ...): the smallest pointer-K1 tile a certified row uses (BM 64 x BN 32, 4 warps: the H100 (128,128) cell of the cells table's 9.0 pointer rows) at ONE stage — z tile 32 KB + gate|proj weight tiles 32 KB at c_z 256, under the 99 KB shared memory of the consumer parts where the BM 128 K1 does not fit; K3 64x64 w4 s1 = the certified K3 of cc 8.0 / 9.0; not measured on those cards: fpf_trimul_v4's warm numerics probe holds it to the certified class before it serves, and a build failure names itself and the lever refuses by name")}, 'pair_fused:prologue': {'8.0': dict(settings={'BI': 8, 'BJ': 8, 'num_warps': 4, 'num_stages': 2}, status='SAFE', evidence='A100 (cc 8.0): valid (the equality class of the 9.0 rows: fp64-error ratio 1.08-1.10, q/k/v/bias bit-exact) at every swept shape — (128,4,32) and (64,4,16) full grids, (256,8,32) (256,4,64) (128,8,32) (64,2,32) reduced grids — never on a cliff, faster than the torch statements everywhere (x1.1 at c_z 256); NOT safe on sm_80: BI 8/BJ 16/w 4, BI 8/BJ 8/w 8 at c_z 256, BI 16/BJ 32/w 4 (run-to-run determinism broken)'), '9.0': dict(settings={'BI': 8, 'BJ': 8, 'num_warps': 4, 'num_stages': 2}, status='SAFE:inferred beyond (128,4,32)', evidence="H100: measured valid at (128,4,32), other shapes inferred; H100's shapes hit tuned rows, so it does not serve there"), '10.0': dict(settings={'BI': 8, 'BJ': 8, 'num_warps': 4, 'num_stages': 2}, status='SAFE:inferred beyond (128,4,32) and (64,4,16)', evidence="B200 (cc 10.0), torch 2.10 / triton 3.6: measured valid at (128,4,32) and (64,4,16) in the 54-cfg sweeps (the 9.0 rows' equality class: block fp64 ratio 1.100 / 1.086, q/k/v/bias bit-exact under ln=stock), faster than the torch statements; other shapes inferred; NOT buildable on sm_100/sm_103: BI 16 x BJ 32 (tensor memory 768 > 512)"), '10.3': dict(settings={'BI': 8, 'BJ': 8, 'num_warps': 4, 'num_stages': 2}, status='SAFE:inferred beyond (128,4,32) and (64,4,16)', evidence='B300 (cc 10.3), same stack and sweeps: measured valid at (128,4,32) and (64,4,16), faster than the torch statements; other shapes inferred'), '*': dict(settings={'BI': 8, 'BJ': 8, 'num_warps': 4, 'num_stages': 2}, status='SAFE:inferred', evidence='every other capability (sm_86 / sm_89 / sm_120 ...): the one cell of all four certified capabilities (the smallest tile of the swept space, never on a cliff on any measured card); not measured there (a build failure names itself and the lever refuses by name)')}, 'pair_fused:epilogue': {'8.0': dict(settings={'KVER': 2, 'BI': 8, 'BJ': 4, 'num_warps': 4, 'num_stages': 1, 'EXP': 'libdevice'}, when={'c_z_max': 128, 'H_max': 4}, status='SAFE', evidence='A100: valid and faster than the torch statements at (128,4,32) and (64,4,16); the v2 epilogue has an sm_80 slowdown growing with c_z x H', alternatives=[dict(settings={'KVER': 2, 'BI': 8, 'BJ': 8, 'num_warps': 8, 'num_stages': 1, 'EXP': 'libdevice'}, when={'c_z_max': 128, 'H_max': 8}, status='SAFE', evidence='A100 (128,8,32): the one measured configuration that stays fast there')], refusal='c_z_above_128_slower_than_stock_on_cc8.0'), '9.0': dict(settings={'KVER': 2, 'BI': 16, 'BJ': 8, 'num_warps': 4, 'num_stages': 1, 'EXP': 'libdevice'}, status='SAFE', evidence='H100: valid and fast at (128,4,32) and (64,2,32); its num_warps 8 twin at (256,8,32) — no sm_90 slowdown'), '10.0': dict(settings={'KVER': 2, 'BI': 16, 'BJ': 8, 'num_warps': 4, 'num_stages': 1, 'EXP': 'libdevice'}, status='SAFE:inferred beyond (128,4,32) and (64,4,16)', evidence='B200 (cc 10.0), torch 2.10 / triton 3.6: the 9.0 safe cell measured valid and faster than the torch statements at (128,4,32) and (64,4,16) in the 36-cfg sweeps; other shapes inferred'), '10.3': dict(settings={'KVER': 2, 'BI': 16, 'BJ': 8, 'num_warps': 4, 'num_stages': 1, 'EXP': 'libdevice'}, status='SAFE:inferred beyond (128,4,32) and (64,4,16)', evidence='B300 (cc 10.3), same stack and sweeps: valid and faster than the torch statements at (128,4,32) and (64,4,16); other shapes inferred'), '*': dict(settings={'KVER': 2, 'BI': 8, 'BJ': 4, 'num_warps': 4, 'num_stages': 1, 'EXP': 'libdevice'}, status='SAFE:inferred', evidence='every other capability (sm_86 / sm_89 / sm_120 ...): the smallest measured-valid tile of the v2 epilogue (the cc 8.0 cell, valid at (128,4,32) and (64,4,16) there), single stage, libdevice exp; no shape bound and no refusal above c_z 128 (that slowdown is measured on sm_80 only: unmeasured elsewhere, so engaged and named); a build failure names itself and the lever refuses by name')}, 'lnl:transition': {'*': dict(settings={'BM': 64, 'BH': 64, 'num_warps': 4, 'num_stages': 1}, status='SAFE:inferred', evidence="the smallest tile of the kernel's own configuration space with ONE stage: its (64, 64, 4 warps, 2 stages) member compiled and ran for all 24 keys of the A100 autotune battery (a100_lnl_fused_evidence.md, torch 2.13 / triton 3.7.1) and is in the space the cc 9.0 row was tuned from; one stage needs strictly less shared memory — the single-stage form itself is not measured")}, 'lnl:ln_linear': {'*': dict(settings={'BM': 64, 'num_warps': 4, 'num_stages': 1}, status='SAFE:inferred', evidence="the smallest tile of the kernel's own configuration space with ONE stage: its (64, 4 warps, 2 stages) member compiled and ran for all 18 keys of the A100 autotune battery and is in the cc 9.0 space; the single-stage form itself is not measured")}, 'k2b': {'8.0': dict(settings={'BLOCK_M': 64, 'BLOCK_N': 32, 'ROWS': 1, 'num_warps': 4, 'num_stages': 1, 'ORDER': 0, 'MAXNREG': None}, status='SAFE', evidence='A100-SXM4-80GB, torch 2.13 / triton 3.7.1: compiled, ran, finite in the 380-configuration sweep (k2b_sweep.json M64_N32_R1_w4_s1_o0_rNone, x0.70 of the tuned cell at S=768; a100_k2b_evidence.md)'), '*': dict(settings={'BLOCK_M': 64, 'BLOCK_N': 32, 'ROWS': 1, 'num_warps': 4, 'num_stages': 1, 'ORDER': 0, 'MAXNREG': None}, status='SAFE:inferred', evidence="the same cell for every other capability (single stage, no register cap, the tuned cell's tile shape); measured on cc 8.0 only")}}

def _applies(when: Optional[Mapping[str, Any]], dims: Optional[Mapping[str, int]]) -> bool:
    if not when:
        return True
    if dims is None:
        return False
    for (k, v) in when.items():
        (name, _, kind) = str(k).rpartition('_')
        if name not in dims:
            return False
        if kind == 'max' and (not int(dims[name]) <= int(v)):
            return False
        if kind == 'min' and (not int(dims[name]) >= int(v)):
            return False
    return True

def safe_settings_for(lever: str, cc: CcLike, dims: Optional[Mapping[str, int]]=None) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    row = safe_row(lever, cc)
    if row is None:
        return (None, None)
    for cand in [row] + list(row.get('alternatives') or []):
        if _applies(cand.get('when'), dims):
            return (cand, None)
    return (None, str(row.get('refusal') or 'no_safe_settings_for_this_shape'))

def safe_row(lever: str, cc: CcLike) -> Optional[Dict[str, Any]]:
    rows = SAFE_ROWS.get(str(lever), {})
    w = cc_word(cc)
    for key in ((w,) if w is not None else ()) + ('*',):
        if key in rows:
            return rows[key]
    return None

def safe_settings_of(lever: str, cc: CcLike) -> Callable[[], Any]:

    def provider():
        row = safe_row(lever, cc)
        if row is None:
            raise LookupError('%s: no safe settings for %s' % (lever, where_word(cc, None).split(',')[0]))
        return row['settings']
    return provider
_BUILD_MESSAGES = ('PassManager::run failed', 'failed to legalize operation', 'ptxas', 'Internal Triton PTX codegen error')

def build_error_types() -> tuple:
    out = []
    for (modname, names) in (('triton.compiler.errors', ('CompilationError', 'PTXASError')), ('triton.compiler', ('CompilationError',)), ('triton.runtime.errors', ('OutOfResources', 'PTXASError')), ('triton.runtime.autotuner', ('OutOfResources',)), ('triton', ('CompilationError', 'OutOfResources'))):
        try:
            mod = __import__(modname, fromlist=list(names))
        except ImportError:
            continue
        for n in names:
            t = getattr(mod, n, None)
            if isinstance(t, type) and issubclass(t, BaseException) and (t not in out):
                out.append(t)
    return tuple(out)

def catchable() -> tuple:
    return build_error_types() + (RuntimeError,)

def is_build_failure(e: BaseException) -> bool:
    from ..oom import is_oom
    oom = is_oom(e)
    if oom:
        return False
    types_ = build_error_types()
    if types_ and isinstance(e, types_):
        return True
    return isinstance(e, RuntimeError) and any((m in str(e) for m in _BUILD_MESSAGES))

class SafeNet:

    def __init__(self, lever: str, refused: Callable[[str], BaseException]=RuntimeError):
        self.lever = str(lever)
        self.refused = refused
        self.state: Dict[str, Any] = {'on': False, 'reason': None, 'where': None, 'note': None, 'wide': False, 'cells': {}}

    @property
    def on(self) -> bool:
        return bool(self.state['on'])

    @property
    def wide(self) -> bool:
        return bool(self.state['wide'])

    @property
    def cells(self) -> Dict[str, str]:
        return dict(self.state['cells'])

    def serves_safe(self, cell: Any=None) -> bool:
        return bool(self.state['wide']) or (cell is not None and str(cell) in self.state['cells'])

    def snapshot(self) -> Dict[str, Any]:
        snap = dict(self.state)
        snap['cells'] = dict(self.state['cells'])
        return snap

    def word(self) -> Optional[str]:
        return 'safe:%s' % self.state['reason'] if self.state['on'] else None

    def note(self) -> Optional[str]:
        return self.state['note']

    def reset(self) -> None:
        self.state.update(on=False, reason=None, where=None, note=None, wide=False, cells={})

    def inform(self, what: str, where: str, tuned=()) -> None:
        if self.state['note'] is not None:
            return
        self.state['note'] = 'default:no_row'
        tail = '; tuned rows exist for cc ' + ', '.join((str(t) for t in tuned)) if tuned else ''
        print('[opt_core/%s] default settings (%s, %s)%s' % (self.lever, what, where, tail), file=sys.stderr, flush=True)

    def engage(self, reason: str, where: str, cell: Any=None, *, wide: Optional[bool]=None) -> None:
        reason = str(reason)
        if wide is None:
            wide = cell is None and (not reason.startswith('no_cell:'))
        if not wide and cell is None:
            cell = reason[len('no_cell:'):] if reason.startswith('no_cell:') else reason
        if wide:
            new = not self.state['wide']
            self.state['wide'] = True
        else:
            new = str(cell) not in self.state['cells']
            if new:
                self.state['cells'][str(cell)] = reason
        if not self.state['on']:
            self.state.update(on=True, reason=reason, where=str(where))
        if new:
            print('[opt_core/%s] safe settings served (%s, %s)' % (self.lever, reason, where), file=sys.stderr, flush=True)

    @staticmethod
    def _settings(safe_settings: Any) -> Any:
        return safe_settings() if callable(safe_settings) else safe_settings

    def _refuse(self, reason: str, where: str, e: BaseException) -> BaseException:
        return self.refused('%s: the safe settings cannot build/run either (%s, %s): %s: %s — this lever cannot run in this process; run the kit with `--mode off` or its explicit opt-out for this lever' % (self.lever, reason, where, type(e).__name__, str(e)[:200]))

    def run(self, build: Callable[[Any], Any], settings: Any, safe_settings: Any, *, where: str, explicit: bool=False, classify: Callable[[BaseException], bool]=is_build_failure, cell: Any=None) -> Any:
        catch = catchable()
        if not (self.serves_safe(cell) and (not explicit)):
            try:
                return build(settings)
            except catch as e:
                if explicit or not classify(e):
                    raise
                self.engage('build_failed:%s' % type(e).__name__, where, wide=True)
        try:
            return build(self._settings(safe_settings))
        except catch as e2:
            if not classify(e2):
                raise
            raise self._refuse(self.state['reason'] or 'build_failed:%s' % type(e2).__name__, where, e2) from e2

    def no_cell(self, shape_word: str, build: Callable[[Any], Any], safe_settings: Any, *, where: str, classify: Callable[[BaseException], bool]=is_build_failure) -> Any:
        self.engage('no_cell:%s' % shape_word, where, cell=str(shape_word))
        try:
            return build(self._settings(safe_settings))
        except catchable() as e:
            if not classify(e):
                raise
            raise self._refuse('no_cell:%s' % shape_word, where, e) from e

def serve(net: SafeNet, table: Mapping[str, Mapping], cc: CcLike, triton_mm_: Optional[str], cell, build: Callable[[Any], Any], safe_settings: Any, *, shape_word: Optional[str]=None, explicit_settings: Any=None, default_settings: Any=None) -> Tuple[str, Any]:
    where = where_word(cc, triton_mm_)
    if explicit_settings is not None:
        return ('explicit', net.run(build, explicit_settings, safe_settings, where=where, explicit=True))
    if net.wide:
        return ('safe', net.run(build, None, safe_settings, where=where))
    (key, settings) = resolve_cell(table, cc, triton_mm_, cell)
    if key is None and default_settings is not None:
        if cc is not None and table:
            net.inform('no row for cc %s' % cc_word(cc), where, tuned=table_ccs(table))
        (key, settings) = ('default', default_settings)
    if key is None:
        return ('safe', net.no_cell(str(shape_word if shape_word is not None else cell), build, safe_settings, where=where))
    result = net.run(build, settings, safe_settings, where=where)
    return ('safe' if net.wide else key, result)
