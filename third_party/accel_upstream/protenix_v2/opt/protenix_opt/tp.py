from __future__ import annotations
import glob
import json
import os
import re
import subprocess
import sys
from typing import Dict, List, Optional, Tuple
from opt_core.mem import ngpu as _ngpu
from opt_core.mem.rowpair import RowpairRefused
from opt_core.mem.rowpair import rankdata as _rankdata
from . import kits
from . import tp_route
LINE_MODE = 'big'
BASE_MODE = 'fast'
LINE = 'tp'
SINGLE_LINE = 'single'
ENV_NGPU = 'PROTENIX_OPT_N_GPU'
FLAG_NGPU = '--n_gpu'
DEFAULT_NGPU = 1
SCHEME = 'rowpair'
IMPL = 'ptx_tp'
LAUNCHER = 'torchrun_loopback'
DET_GUARDS = 'PTX_DET'
STRATEGY = 'F7.tensor_parallel'
UNIT = 'PTX_TP'
UNIT_PKG_DIR = 'PTX_TP_ADDON'
LINE_ARGS: Tuple[str, ...] = ('--lazy-relp', '--lift-guard')
LAUNCHER_MODULE = 'ptx_tp.launch'
STOCK_ARG_DELTA: Tuple[str, ...] = ('--trimul_kernel', 'torch')
PHASE_LOG_DIR = 'tp'
TP_DROPPED: Tuple[str, ...] = ('stackgraph', 'sampler_graph', 'sampler_graph_cache_policy', 'sampler_prep', 'sampler_reach', 'sampler_admit', 'cond_dedupe', 'dit_fused', 'dit_lowp', 'atom_fused')
TP_PRE: Dict[str, str] = {'PTX_BLK_GRAPH': '0', 'PTX_SAMPLER_GRAPH': '0', 'PTX_COND_DEDUPE': '0', 'PTX_DIT_FAST': '0', 'PTX_DIT_LOWP': 'off', 'PTX_ATOM_FAST': '0'}
TP_GATES: Dict[str, str] = {'PTX_TP_DIFF_REPLICATE_BELOW': '0', 'PTX_TP_F2_GATHER_BELOW': '0', 'PTX_TP_DROPOUT_FULL_MAX': '0', 'PTX_TP_DIFF_ATTN': 'rowsplit', 'PTX_TP_APB_SHARD_ABOVE': '0', 'PTX_TP_DROP_BOND_MASK': '1'}
NOT_GATES: Tuple[str, ...] = ('PTX_TP_HOST_FEATS_ABOVE', 'PTX_TP_GC_ABOVE_N', 'PTX_TP_TEMPL_PARK_ABOVE_GB', 'PTX_TP_ZINIT_RECOMPUTE_ABOVE_GB')
P1_LEVERS_UNDER_TP: Dict[str, str] = {'drop_bond_mask': 'per_rank', 'cond_chunk': 'replaced_by_rowpair:z_cond_rows', 'apb_bias_chunk': 'replaced_by_rowpair:bias_rows', 'cache_release': 'unit_release_points', 'relp_lazy': 'replaced_by_rowpair:relp_rows', 'msa_zfree': 'replaced_by_rowpair:msa_rows', 'diffcache_free': 'replaced_by_rowpair:z_cond_rows'}
BIND_ENV: Dict[str, str] = {'ROWPAIR_DIFF_BIAS_CACHE_GB': '8'}
RANK_ENV_DEFAULTS: Dict[str, str] = {'ROWPAIR_RANK_THREADS': 'auto'}
NOISE_SYNC_BY_DET: Dict[int, str] = {0: 'bcast', 1: 'guard'}
NOISE_SYNC_ENV = 'ROWPAIR_DIFF_NOISE_SYNC'

def noise_sync(det_level: Optional[int]) -> str:
    return NOISE_SYNC_BY_DET[1 if det_level else 0]
ACROSS_P = 'tier2(gemm_m=rows_per_rank)'
INPLACE_CHUNK = 256
CENSUS: Dict[str, Tuple[str, ...]] = {'sharded_rows': ('z_init', 'relpos_onehot(lazy rows)', 'z(trunk, 48 pairformer blocks)', 'z_template(pair stack)', 'z_msa(outer product mean rows, pair-weighted averaging rows, pair stack)', 'm(msa rep: token-sharded)', 'distogram logits(row blocks, reduced)', 'z_confidence(4 pairformer blocks)', 'pae/pde logits(row blocks, reduced on the fly)', 'z_cond(diffusion pair conditioning rows, once per rollout)', 'diffusion pair bias(rows-only cache / per block)', 'atom-encoder pair band(from pair rows)'), 'replicated_by_design': ('input features', 's_inputs [N, 449]', 's [N, 384] (single rep; attention-pair-bias queries = local rows, s rows gathered per block)', 'msa raw features (host)', 'atom features / coordinates [N_atom, ...]', 'diffusion noise (rank-identical RNG, PTX_TP_RNG_SYNC=1)', 'token single conditioning', 'plddt / resolved logits [N, ...]'), 'gathers_inside_trunk': ('triangle-attention starting-node bias [N, N, 4 heads] all-gathered in row blocks (the small bias, never z)', 's rows after attention-pair-bias per block')}
TALLY: Dict[str, Tuple[str, Tuple[Tuple[str, ...], ...]]] = {'trimul_core': ('trimul_routes', (('lever_calls',),)), 'trimul_core_exact': ('trimul_routes', (('lever_calls',),)), 'k2b_flash_triattention': ('blk_att_served', (('k2b',),)), 'blk2_block_path': ('blk_calls', ()), 'blk2_chunked_k2b': ('blk_calls_chunked', ()), 'mk_pf': ('mkpf', (('f1_start',), ('f1_end',), ('f1_padded',), ('f3',))), 'glue_v2': ('glue_v2', (('prologue_v4',), ('prologue_v4_padded',), ('epilogue_v3',), ('transition_ws',))), 't1_fused_transition': ('t1_fused_calls', ()), 'deadskip': ('deadskip', (('n',),)), 'stackgraph': ('stackgraph', (('captures',), ('replays',), ('eager',))), 'sampler_graph': ('clisampler', (('sampler', 'captures'), ('sampler', 'replays'))), 'triattn_native': ('protenix_opt', (('triattn_native', 'counts', 'native'), ('triattn_native', 'counts', 'other_row'))), 'transition_core_exact': ('fpf', (('transition_core', 'served'),)), 'transition_core': ('fpf', (('transition_core', 'served'),)), 'triatt_prologue_cuda': ('fpf', (('procuda', 'cuda'),)), 'pf_attn': ('protenix_opt', (('apb_levers', 'pf_attn', 'calls'),)), 'atom_attn_exact': ('apb_atom_exact', (('calls', 'kernel'),)), 'opm_fused': ('protenix_opt', (('apb_levers', 'opm_fused', 'calls'),)), 'pwa_fused': ('protenix_opt', (('apb_levers', 'pwa_fused', 'calls'),)), 'dit_attn_exact': ('fpf', (('dit_attn_exact', 'calls'),)), 'triatt_exact': ('fpf', (('triatt_exact', 'calls'),)), 'dit_attn': ('protenix_opt', (('apb_levers', 'dit_attn', 'calls'),)), 'dit_attn_fp16': ('protenix_opt', (('apb_levers', 'dit_attn', 'calls'),)), 'atom_attn': ('protenix_opt', (('apb_levers', 'atom_attn', 'calls'),)), 'sampler_fuse': ('protenix_opt', tuple((('sampler_fuse', 'calls', k) for k in ('ada', 'gate', 'res', 'swiglu'))) + tuple((('sampler_fuse', 'regime_stock_calls', k) for k in ('ada', 'gate', 'block'))) + tuple((('sampler_fuse', 'offsig_calls', k) for k in ('ada', 'gate', 'res', 'swiglu'))))}
SEAMS = ('pairformer', 'msa', 'diffusion', 'confidence', 'summary', 'trimul', 'triatt', 'rowlocal', 'trunk')
APPLIED_RE = re.compile('\\[ptx_tp r(\\d+)\\] APPLIED P=(\\d+) feat=(\\S+) relp=(\\S+) zinit_recompute=(\\S+) extras=(\\[[^\\]]*\\]) seams: ([^\\n]*)')
SEAM_RE = re.compile('\\b(' + '|'.join(SEAMS) + ')=(tp)')
REPLICATED_RE = re.compile('\\[ptx_tp r0\\] N_token=(\\d+) < P\\*B=(\\d+) \\(or labels given\\): replicated regime -> STOCK main loop on every rank')
ZERO_ROWS_RE = re.compile('\\[ptx_tp r0\\] WARNING layout B=(\\d+): ranks (\\[[^\\]]*\\]) own ZERO rows at N=(\\d+), P=(\\d+)')
EFFECTIVE_RE = re.compile('per-rank peak alloc GiB = (\\[[^\\]]*\\]).*?\\[N_token=(\\d+), P=(\\d+), seams: ([^;\\]]*?); tiling: ([^\\]]*)\\]')
NOT_APPLIED_RE = re.compile('\\[ptx_tp r(\\d+)\\] NOT applied \\((.*?)\\); stock behaviour')
BACKEND_RULE = "ptx_tp/dist.py init_from_env: backend = 'nccl' if CUDA is available else 'gloo'"
RANK_LOG_DIR = 'tp/torchrun'
PG_TIMEOUT_S = 1800
BLOCKS: Tuple[int, ...] = (128, 64, 32, 16)
BLOCKS_SUPPORTED: Tuple[int, ...] = (128, 64, 32)
ENV_BLOCK = 'PTX_TP_B'

def item_tokens(input_path: str) -> List[int]:
    d = json.load(open(input_path, encoding='utf-8'))
    out = []
    for e in d if isinstance(d, list) else [d]:
        n = 0
        for ent in e.get('sequences', []):
            for v in ent.values():
                if isinstance(v, dict):
                    n += len(v.get('sequence', '')) * int(v.get('count', 1))
        out.append(n)
    return out

def _layout(n_tokens: int, n: int, block: int):
    if unit_dir() not in sys.path:
        sys.path.insert(0, unit_dir())
    from opt_core.mem.rowpair.dist import Layout
    return Layout.checked(int(n_tokens), int(n), 0, B=int(block), lever='protenix_v2.tp')

def block_for(tokens: List[int], n: int) -> Tuple[Optional[int], str]:
    if not tokens:
        return (None, 'no item in the input')
    (lo, hi) = (min(tokens), max(tokens))
    for B in BLOCKS:
        bad = None
        for N in sorted(set(tokens)):
            try:
                _layout(N, n, B)
            except RowpairRefused as e:
                bad = f'{N} tokens on {n} ranks at B={B}: {e}'
                break
        if bad is None:
            if B not in BLOCKS_SUPPORTED:
                return (None, f"n_gpu={n} at {lo}..{hi} tokens needs the unit's B={B} layout grid (at {lo} tokens the 128/64/32 grids replicate or leave a rank with no rows), which is not supported (P>1 runs on the B=128/64/32 grids): refused — n_gpu={n} requires every item to have at least {n * 32} tokens with no empty rank at B=32; use fewer GPUs for this input")
            return (B, f'B={B}: every item ({lo}..{hi} tokens) row-sharded with every rank owning rows on {n} ranks')
    return (None, f"no layout block of {'/'.join(map(str, BLOCKS))} serves every item ({lo}..{hi} tokens) on {n} ranks without the unit's replicated regime (the stock main loop on every rank) or a zero-row rank ({bad}) — run it on the mode's single-GPU line or another N")

def rows_line(tokens: List[int], n: int, block: int) -> str:
    out = []
    for N in sorted({min(tokens), max(tokens)}):
        L = _layout(N, n, block)
        out.append(f'rows[{N}]=' + ','.join((f'{a}-{b}' for (a, b) in L.bounds)))
    return ' '.join(out)

def input_path(rest: List[str]) -> Optional[str]:
    p = None
    for (i, t) in enumerate(rest):
        if t in ('-i', '--input') and i + 1 < len(rest):
            p = rest[i + 1]
        elif t.startswith('--input='):
            p = t.split('=', 1)[1]
    return p
LAUNCH_LOG = 'launch.log'
FINAL_PHASE = 'confidence_end'
RANK_RE = re.compile('\\[launch_core\\] rank (\\d+)/(\\d+) device=(\\S+) name=(.+?) cc=(\\S+) mem=(\\S+) GiB driver=([^\\s\\[]+)')
WORLD_RE = re.compile('\\[launch_core\\] P=(\\d+) torch=(\\S+) cuda=(\\S+) nccl=(\\S+)')
LAYOUT_RE = re.compile('\\[launch\\] layout block B = (\\d+) for N~(\\d+), P=(\\d+)')
TILING_RE = re.compile('\\[launch\\] TRIMUL/TRIATT env \\(PairCore v3 recommended\\): (.+)$')

class TpError(Exception):
    pass

def split_n_gpu(argv: List[str]) -> Tuple[Optional[int], List[str]]:
    out: List[str] = []
    n: Optional[int] = None
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == FLAG_NGPU or a.startswith(FLAG_NGPU + '='):
            if a == FLAG_NGPU:
                if i + 1 >= len(argv):
                    raise TpError(f'{FLAG_NGPU} needs a value')
                raw = argv[i + 1]
                i += 2
            else:
                raw = a.split('=', 1)[1]
                i += 1
            n = _positive_int(raw, FLAG_NGPU)
            continue
        out.append(a)
        i += 1
    return (n, out)

def n_gpu_from_env(environ=None) -> Optional[int]:
    raw = (environ if environ is not None else os.environ).get(ENV_NGPU)
    return None if raw in (None, '') else _positive_int(raw, ENV_NGPU)

def _positive_int(raw, where: str) -> int:
    try:
        return _ngpu.check_n_gpu(raw)
    except ValueError as e:
        raise TpError(f'{where}: {e}')

def selection(flag: Optional[int], environ=None) -> Tuple[int, str]:
    e = n_gpu_from_env(environ)
    if flag is not None and e is not None and (flag != e):
        raise TpError(f'{FLAG_NGPU} {flag} disagrees with {ENV_NGPU}={e} — drop one of them')
    if flag is not None:
        return (_positive_int(flag, FLAG_NGPU), FLAG_NGPU)
    return (e, ENV_NGPU) if e is not None else (DEFAULT_NGPU, 'default')

def refusal(mode: str, n: int) -> Optional[str]:
    try:
        _ngpu.refuse_unless_big(n, mode)
    except _ngpu.NGpuRefused as e:
        return str(e.reason)
    return None

def active_fields(n: int) -> str:
    return _ngpu.active_fields(n, SCHEME)

def line_selected(mode: str, n: Optional[int]) -> bool:
    return mode == LINE_MODE and n is not None and (int(n) > 1)

def unit_dir() -> str:
    return os.path.join(kits.kit_dir(UNIT), UNIT_PKG_DIR)

def unit_rels() -> List[str]:
    return [kits.kit_rel(UNIT, p) for p in kits.tree_files(kits.kit_dir(UNIT))]
AUTOLOAD_PTH = 'protenix_opt_autoload.pth'

def autoload_installed(executable: Optional[str]=None) -> Optional[str]:
    import site
    dirs = list(site.getsitepackages()) + ([site.getusersitepackages()] if site.ENABLE_USER_SITE else [])
    if executable and executable != sys.executable:
        out = subprocess.run([executable, '-c', 'import site, json; print(json.dumps(site.getsitepackages() + ([site.getusersitepackages()] if site.ENABLE_USER_SITE else [])))'], capture_output=True, text=True)
        dirs = json.loads(out.stdout) if out.returncode == 0 and out.stdout.strip() else []
    for d in dirs:
        p = os.path.join(d, AUTOLOAD_PTH)
        if os.path.isfile(p):
            return p
    return None

def preflight(n: int) -> dict:
    rep: Dict[str, object] = {'ok': False, 'reason': '', 'n_gpu': n, 'unit': unit_dir()}
    if not os.path.isdir(unit_dir()):
        rep['reason'] = f'unit {UNIT} absent: {unit_dir()}'
        return rep
    rels = unit_rels()
    problems = kits.missing_kit_files(rels)
    rep['unit_files'] = len(rels)
    if problems:
        rep['reason'] = f'unit {UNIT}: ' + '; '.join(problems[:3])
        return rep
    if not os.path.isfile(os.path.join(unit_dir(), 'ptx_tp', 'launch.py')):
        rep['reason'] = f'unit {UNIT}: ptx_tp/launch.py missing under {unit_dir()}'
        return rep
    rep['autoload_pth'] = autoload_installed()
    if not rep['autoload_pth']:
        rep['reason'] = f'{AUTOLOAD_PTH} is not installed for {sys.executable}: the ranks activate the base mode through it (pip install -e <tree>/opt; a PYTHONPATH-only package cannot run the line)'
        return rep
    try:
        import torch
    except Exception as e:
        rep['reason'] = f'torch not importable: {e!r}'
        return rep
    rep['torch'] = torch.__version__
    visible = torch.cuda.device_count() if torch.cuda.is_available() else 0
    rep['visible_gpus'] = visible
    try:
        _ngpu.refuse_unless_visible(n, visible)
    except _ngpu.NGpuRefused as e:
        rep['reason'] = str(e.reason)
        rep['cuda_visible_devices'] = os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')
        return rep
    try:
        rep['nccl'] = '.'.join(map(str, torch.cuda.nccl.version()))
    except Exception as e:
        rep['reason'] = f'NCCL unavailable: {e!r}'
        return rep
    rep['ok'] = True
    return rep
PRE_CUDA_KEYS: Tuple[str, ...] = ('PYTORCH_CUDA_ALLOC_CONF',)
LEVER_REPORT = 'lever_report.jsonl'
HASHSEED_ENV = _rankdata.HASHSEED_ENV

def hashseed_token(n: int, environ=None) -> str:
    return _rankdata.hashseed_word(environ, n)

def launch_env(n: int, records: str, exports: Optional[Dict[str, str]]=None, base: Optional[dict]=None, det_level: Optional[int]=None) -> Tuple[Dict[str, str], str, Dict[str, str]]:
    parent = dict(os.environ if base is None else base)
    (env, word) = _rankdata.ranks_env(parent, n)
    fields = _rankdata.hashseed_fields(parent)
    env['PROTENIX_OPT'] = BASE_MODE
    env.pop(ENV_NGPU, None)
    pp = env.get('PYTHONPATH', '')
    env['PYTHONPATH'] = unit_dir() + (':' + pp if pp else '')
    env['PTX_TP_PHASE_LOG'] = os.path.join(records, PHASE_LOG_DIR)
    env['PET_LOG_DIR'] = os.path.join(records, RANK_LOG_DIR)
    env['PET_REDIRECTS'] = '3'
    env['PET_TEE'] = '3'
    env['PTX_LEVER_REPORT'] = os.path.join(records, PHASE_LOG_DIR, LEVER_REPORT)
    env['PYTHONUNBUFFERED'] = '1'
    for k in PRE_CUDA_KEYS:
        if exports and exports.get(k):
            env[k] = exports[k]
    env.update(TP_PRE)
    env[tp_route.ENV] = tp_route.WORD
    env.update(BIND_ENV)
    for (k, v) in RANK_ENV_DEFAULTS.items():
        if not (env.get(k) or '').strip():
            env[k] = v
    env[NOISE_SYNC_ENV] = noise_sync(det_level if det_level is not None else int(env.get('PTX_DET', '0') == '1'))
    why = gate_refusal(env)
    if why:
        raise TpError(why)
    env.update(TP_GATES)
    return (env, word, fields)

def rank_env(n: int, records: str, exports: Optional[Dict[str, str]]=None, base: Optional[dict]=None, det_level: Optional[int]=None) -> Dict[str, str]:
    return launch_env(n, records, exports=exports, base=base, det_level=det_level)[0]

def gate_refusal(environ=None) -> Optional[str]:
    env = os.environ if environ is None else environ
    for (k, v) in TP_GATES.items():
        have = (env.get(k) or '').strip()
        if have and have != v:
            return f'refused: gate {k}={have} under {LINE_MODE} {FLAG_NGPU} P: every Mode-S path is sharded at every N ({k}={v}); a size-gated tensor-parallel mode is not a setting of this line'
    return None

def p1_levers_token() -> str:
    return 'p1_levers=' + ','.join((f'{k}:{v}' for (k, v) in P1_LEVERS_UNDER_TP.items()))

def gates_token() -> str:
    return 'gates=' + ','.join((f'{k}={v}' for (k, v) in TP_GATES.items()))

def census_token() -> str:
    rep = ';'.join((x.split(' [')[0].split(' (')[0] for x in CENSUS['replicated_by_design']))
    return f"sharded_rows={len(CENSUS['sharded_rows'])}_pair_tensors replicated_by_design={rep.replace(' ', '_')}"

def command(n: int, rest: List[str], records: str, label: str=LINE) -> List[str]:
    return [sys.executable, '-m', LAUNCHER_MODULE, '--nproc', str(n), *LINE_ARGS, '--label', label, '--out', os.path.join(records, PHASE_LOG_DIR), '--', 'pred', *rest]

def run(n: int, rest: List[str], records: str, label: str=LINE, env: Optional[Dict[str, str]]=None) -> Tuple[int, str]:
    tp_dir = os.path.join(records, PHASE_LOG_DIR)
    os.makedirs(tp_dir, exist_ok=True)
    log_path = os.path.join(tp_dir, LAUNCH_LOG)
    cmd = command(n, rest, records, label)
    with open(log_path, 'w', encoding='utf-8') as log:
        log.write('$ ' + ' '.join(cmd) + '\n')
        log.flush()
        proc = subprocess.Popen(cmd, env=env if env is not None else rank_env(n, records), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stderr.write(line)
            sys.stderr.flush()
            log.write(line)
        rc = proc.wait()
    return (rc, log_path)

def _seams(text: str) -> Dict[str, str]:
    return {k: v for (k, v) in SEAM_RE.findall(text)}

def rank_log_files(records: str) -> Dict[int, List[str]]:
    out: Dict[int, List[str]] = {}
    newest: Dict[int, float] = {}
    for p in glob.glob(os.path.join(records, RANK_LOG_DIR, '*', 'attempt_*', '*', 'std*.log')):
        try:
            r = int(os.path.basename(os.path.dirname(p)))
        except ValueError:
            continue
        attempt_dir = os.path.dirname(os.path.dirname(p))
        t = os.path.getmtime(attempt_dir)
        if r not in out or t > newest[r]:
            out[r] = [p]
            newest[r] = t
        elif t == newest[r]:
            out[r].append(p)
    return {r: sorted(ps) for (r, ps) in out.items()}

def events(records: str, n: int, block: Optional[int]=None) -> dict:
    tp_dir = os.path.join(records, PHASE_LOG_DIR)
    ev: Dict[str, object] = {'line': LINE, 'n_gpu': n, 'sharding': SCHEME, 'base_mode': BASE_MODE, 'line_args': list(LINE_ARGS), 'stock_arg_delta': list(STOCK_ARG_DELTA), 'strategy': STRATEGY, 'impl': IMPL, 'dropped_levers': list(TP_DROPPED), 'world_size': None, 'ranks': {}, 'backend': None, 'pg_timeout_s': PG_TIMEOUT_S, 'layout': None, 'tiling': None, 'shard_map': None, 'seams_applied': {}, 'seams_effective': None, 'parse_failures': {}, 'regime': None, 'replicated': [], 'empty_ranks': [], 'not_applied': {}, 'runmeta': None, 'phases': {}, 'bound': {}, 'bound_expected': list(tp_route.BIND), 'routed': {}, 'routed_expected': list(tp_route.ROUTES), 'launcher': LAUNCHER, 'ok': False, 'reason': ''}
    log_path = os.path.join(tp_dir, LAUNCH_LOG)
    if os.path.isfile(log_path):
        text = open(log_path, encoding='utf-8', errors='replace').read()
        pipe = text
        rank_files = rank_log_files(records)
        if rank_files and set(rank_files) == set(range(n)):
            text = '\n'.join((open(p, encoding='utf-8', errors='replace').read() for (_, ps) in sorted(rank_files.items()) for p in ps))
            ev['ledger_source'] = {'form': 'per_rank_files', 'files': {str(r): ps for (r, ps) in sorted(rank_files.items())}, 'shared_pipe': log_path}
        else:
            ev['ledger_source'] = {'form': 'shared_pipe', 'files': {str(r): ps for (r, ps) in sorted(rank_files.items())}, 'shared_pipe': log_path, 'note': f"per-rank log files present for ranks {sorted(rank_files)} of {n}: the ranks' ledger read from the shared pipe"}
        for m in WORLD_RE.finditer(text):
            ev['world_size'] = int(m.group(1))
            ev['backend'] = {'collective': 'nccl', 'rule': BACKEND_RULE, 'nccl': m.group(4), 'torch': m.group(2), 'cuda': m.group(3)}
        for m in RANK_RE.finditer(text):
            ev['ranks'][int(m.group(1))] = {'world': int(m.group(2)), 'device': m.group(3), 'name': m.group(4), 'cc': m.group(5), 'mem_gib': m.group(6)}
        for m in LAYOUT_RE.finditer(pipe):
            ev['layout'] = {'block': int(m.group(1)), 'n_tokens_estimate': int(m.group(2)), 'world': int(m.group(3))}
        for m in TILING_RE.finditer(pipe):
            ev['tiling'] = m.group(1).strip()
        for m in REPLICATED_RE.finditer(text):
            ev['replicated'].append({'n_tokens': int(m.group(1)), 'p_times_b': int(m.group(2))})
        for m in ZERO_ROWS_RE.finditer(text):
            ev['empty_ranks'].append({'block': int(m.group(1)), 'ranks': json.loads(m.group(2)), 'n_tokens': int(m.group(3)), 'world': int(m.group(4))})
        for m in APPLIED_RE.finditer(text):
            r = int(m.group(1))
            seams = _seams(m.group(7))
            ev['seams_applied'][r] = {'P': int(m.group(2)), 'feat': m.group(3), 'relp': m.group(4), 'zinit_recompute': m.group(5), 'extras': m.group(6), 'seams': seams}
            for k in SEAMS:
                if k not in seams:
                    ev['parse_failures'][f'rank{r}:{k}'] = f"seam {k}=tp not readable on rank {r}'s APPLIED line (shared stderr pipe: {m.group(7)[:80]!r})"
        for m in EFFECTIVE_RE.finditer(text):
            ev['seams_effective'] = _seams(m.group(4))
            ev['runmeta'] = dict(ev['runmeta'] or {}, per_rank_peak_alloc_gib_line=m.group(1), n_token=int(m.group(2)))
        for m in NOT_APPLIED_RE.finditer(text):
            ev['not_applied'][int(m.group(1))] = m.group(2)
        if rank_files and set(rank_files) == set(range(n)):
            for (r, ps) in sorted(rank_files.items()):
                ev['routed'][r] = sorted(set(sum((tp_route.route_lines(open(p, encoding='utf-8', errors='replace').read()) for p in ps), [])))
                ev['bound'][r] = sorted(set(sum((tp_route.bind_lines(open(p, encoding='utf-8', errors='replace').read()) for p in ps), [])))
        else:
            ev['routed'] = {'pipe': sorted(set(tp_route.route_lines(text)))}
            ev['bound'] = {'pipe': sorted(set(tp_route.bind_lines(text)))}
    for path in sorted(glob.glob(os.path.join(tp_dir, 'runmeta_*.json'))):
        try:
            rm = json.load(open(path, encoding='utf-8'))
            ev['runmeta'] = dict(ev['runmeta'] or {}, **{k: rm.get(k) for k in ('per_rank_peak_alloc_GiB', 'single_card_peak_GiB', 'tiling', 'wall_model_forward_s', 't_trunk_s', 't_diffusion_s', 't_confidence_s') if k in rm})
        except (OSError, ValueError) as e:
            ev['runmeta'] = dict(ev['runmeta'] or {}, error=repr(e))
    n_eff = (ev['runmeta'] or {}).get('n_token')
    b_eff = block or (ev['layout'] or {}).get('block')
    if n_eff and b_eff:
        try:
            ev['shard_map'] = shard_map(n_eff, n, b_eff)
        except Exception as e:
            ev['shard_map'] = {'error': repr(e)}
    for path in sorted(glob.glob(os.path.join(tp_dir, 'phases_rank*.jsonl'))):
        r = int(re.search('phases_rank(\\d+)', path).group(1))
        last = None
        done = 0
        peak = 0.0
        count = 0
        for line in open(path, encoding='utf-8', errors='replace'):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            count += 1
            last = rec.get('phase')
            done += 1 if last == FINAL_PHASE else 0
            peak = max(peak, float((rec.get('cuda') or {}).get('max_alloc_GiB') or 0.0))
        ev['phases'][r] = {'records': count, 'last': last, 'samples_finished': done, 'max_alloc_GiB': round(peak, 3)}
    missing_banner = [r for r in range(n) if r not in ev['ranks']]
    missing_applied = [r for r in range(n) if r not in ev['seams_applied']]
    missing_log = [r for r in range(n) if r not in ev['phases']]
    unfinished = [r for (r, p) in ev['phases'].items() if p['last'] != FINAL_PHASE]
    if ev['world_size'] != n:
        ev['reason'] = f"reason=n_gpu_mismatch requested={n} active={(ev['world_size'] if ev['world_size'] is not None else 'unread')} (the ranks' banners)"
    elif missing_banner:
        ev['reason'] = f'ranks without a banner: {missing_banner}'
    elif ev['not_applied']:
        ev['reason'] = 'the unit refused to apply in rank(s) ' + ', '.join((f'{r}: {why}' for (r, why) in sorted(ev['not_applied'].items())))
    elif missing_applied:
        ev['reason'] = f"ranks without the unit's APPLIED line: {missing_applied}"
    elif ev['shard_map'] is None:
        ev['reason'] = "the unit's effective N_token line is absent: no shard map recorded"
    elif 'pipe' not in ev['routed'] and any((set(v) != set(tp_route.ROUTES) for v in ev['routed'].values())):
        ev['reason'] = 'ranks whose carried-unit layers did not route to the core: ' + '; '.join((f"rank{r}: routed {v or 'none'} of {list(tp_route.ROUTES)}" for (r, v) in sorted(ev['routed'].items()) if set(v) != set(tp_route.ROUTES)))
    elif 'pipe' in ev['routed'] and set(ev['routed']['pipe']) != set(tp_route.ROUTES):
        ev['reason'] = f"the carried unit's layers did not route to the core (shared pipe read): routed {ev['routed']['pipe'] or 'none'} of {list(tp_route.ROUTES)}"
    elif 'pipe' not in ev['bound'] and any((set(v) != set(tp_route.BIND) for v in ev['bound'].values())):
        ev['reason'] = "ranks whose engine seams were not bound to the kit's bindings on the core: " + '; '.join((f"rank{r}: bound {v or 'none'} of {list(tp_route.BIND)}" for (r, v) in sorted(ev['bound'].items()) if set(v) != set(tp_route.BIND)))
    elif 'pipe' in ev['bound'] and set(ev['bound']['pipe']) != set(tp_route.BIND):
        ev['reason'] = f"the engine seams were not bound to the kit's bindings (shared pipe read): bound {ev['bound']['pipe'] or 'none'} of {list(tp_route.BIND)}"
    elif ev['parse_failures']:
        ev['reason'] = 'ledger lines not readable (a parse failure, named — not a fallback): ' + '; '.join((f'{k} {v}' for (k, v) in sorted(ev['parse_failures'].items())))
    elif ev['replicated']:
        ev['regime'] = 'replicated'
        ev['reason'] = "the unit ran its REPLICATED regime (the stock main loop on every rank, not the line's statements) for " + ', '.join((f"N={x['n_tokens']} < P*B={x['p_times_b']}" for x in ev['replicated']))
    elif ev['empty_ranks']:
        ev['reason'] = 'zero-row ranks (the unit names its diffusion/confidence tails as not R==0-safe): ' + ', '.join((f"B={x['block']} N={x['n_tokens']} P={x['world']} ranks {x['ranks']}" for x in ev['empty_ranks']))
    elif missing_log:
        ev['reason'] = f'ranks without a phase log: {missing_log}'
    elif unfinished:
        ev['reason'] = f'ranks that did not reach {FINAL_PHASE}: {sorted(unfinished)}'
    else:
        ev['ok'] = True
    ev['ranks'] = {str(k): v for (k, v) in ev['ranks'].items()}
    ev['phases'] = {str(k): v for (k, v) in ev['phases'].items()}
    if ev['regime'] is None:
        ev['regime'] = 'tp' if ev['ok'] else None
    ev['seams_applied'] = {str(k): v for (k, v) in ev['seams_applied'].items()}
    ev['not_applied'] = {str(k): v for (k, v) in ev['not_applied'].items()}
    return ev

def bound_count(ev: dict) -> int:
    r = ev.get('bound') or {}
    if 'pipe' in r:
        return 1 if set(r['pipe']) == set(tp_route.BIND) else 0
    return sum((1 for v in r.values() if set(v) == set(tp_route.BIND)))

def routed_count(ev: dict) -> int:
    r = ev.get('routed') or {}
    if 'pipe' in r:
        return 1 if set(r['pipe']) == set(tp_route.ROUTES) else 0
    return sum((1 for v in r.values() if set(v) == set(tp_route.ROUTES)))

def final_line(prefix: str, rep: dict, ev: dict, n: int) -> str:
    from . import report as _report
    base = _report.final_line(dict(rep, n_gpu=n, sharding=SCHEME))
    head = f'{prefix} FINAL mode={LINE_MODE} '
    assert base.startswith(head), base
    return f'{head}line={LINE} ' + base[len(head):] + f" world_size={ev['world_size']} ranks={len(ev['ranks'])} finished={sum((1 for p in ev['phases'].values() if p['last'] == FINAL_PHASE))} backend={(ev['backend'] or {}).get('collective')} seams={','.join((f'{k}={v}' for (k, v) in (ev['seams_effective'] or {}).items())) or 'unread'} routed={routed_count(ev)}/{n} bound={bound_count(ev)}/{n} diffusion_regime={(rep.get('diffusion_regime') or {}).get('mode', 'unread')},{(rep.get('diffusion_regime') or {}).get('precision', 'unread')} ledger={(ev.get('ledger_source') or {}).get('form', 'unread')} ok={str(ev['ok']).lower()}" + (f" reason={ev['reason']}" if ev['reason'] else '')

def rank_records(path: str) -> Dict[int, dict]:
    from . import report as _report
    out: Dict[int, dict] = {}
    if not os.path.isfile(path):
        return out
    pids: List[int] = []
    for raw in open(path, encoding='utf-8', errors='replace'):
        raw = raw.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except ValueError:
            continue
        if isinstance(rec, dict) and rec.get('pid') is not None and (int(rec['pid']) not in pids):
            pids.append(int(rec['pid']))
    for pid in pids:
        merged = _report.read_lever_report(path, pid)
        if merged:
            out[pid] = merged
    return out

def _count(rec: dict, key: str, paths: Tuple[Tuple[str, ...], ...]) -> Optional[int]:
    v = rec.get(key)
    if v is None:
        return None
    if not paths:
        return int(v) if isinstance(v, (int, float)) else None
    total = 0
    seen = False
    for p in paths:
        x = v
        for k in p:
            x = x.get(k) if isinstance(x, dict) else None
        if isinstance(x, (int, float)):
            total += int(x)
            seen = True
    return total if seen else None

def execution(records: Dict[int, dict], levers: List[str]) -> dict:
    out = {'executed': {}, 'inert_under_tp': {}, 'env_only': [], 'no_record': []}
    for name in levers:
        if name not in TALLY:
            out['env_only'].append(name)
            continue
        (key, paths) = TALLY[name]
        counts = {str(pid): _count(rec, key, paths) for (pid, rec) in sorted(records.items())}
        if all((c is None for c in counts.values())):
            out['no_record'].append(name)
            continue
        if all((c for c in counts.values() if c is not None)) and any((c for c in counts.values())):
            out['executed'][name] = counts
        else:
            out['inert_under_tp'][name] = counts
    return out

def reconcile_ranks(rep: dict, path: str, n: int) -> dict:
    recs = rank_records(path)
    r = dict(rep)
    r['levers_dropped_by_line'] = [x for x in rep.get('levers_applied') or [] if x in TP_DROPPED]
    r['dropped_reasons'] = {x: f'not part of the {LINE} line: {TP_PRE} on every rank' for x in r['levers_dropped_by_line']}
    if not recs:
        r.update(levers_fallback=list(r.get('levers_fallback') or []) + ['rank_record_missing'], partial=True, fallback_reasons={**(r.get('fallback_reasons') or {}), 'rank_record_missing': f'no rank wrote its activation record to {path}'}, execution=None, reconciled={'records': [], 'ranks_reported': 0, 'ranks': n, 'moves': {}})
        return r
    applied = None
    fallback: Dict[str, str] = {}
    for (pid, rec) in sorted(recs.items()):
        po = rec.get('protenix_opt')
        if not isinstance(po, dict):
            fallback['rank_record_missing'] = f'rank pid {pid}: no activation record (the rank died before its exit tally)'
            continue
        on = set(po.get('levers_applied') or [])
        applied = on if applied is None else applied & on
        for name in po.get('levers_fallback') or []:
            if name in TP_DROPPED:
                continue
            fallback[name] = f'rank pid {pid}: ' + str((po.get('fallback_reasons') or {}).get(name) or 'no reason recorded')
        if not po.get('active'):
            fallback['rank_not_active'] = f"rank pid {pid}: {po.get('reason') or 'not active'}"
    if len(recs) < n:
        fallback['rank_record_missing'] = f'{len(recs)} of {n} ranks wrote a record to {path}'
    for name in set(r.get('levers_applied') or []) - set(TP_DROPPED) - (applied or set()):
        fallback.setdefault(name, 'not applied in every rank')
    r['levers_applied'] = sorted((applied or set()) - set(TP_DROPPED))
    r['levers_fallback'] = sorted(fallback)
    r['fallback_reasons'] = {**(r.get('fallback_reasons') or {}), **fallback}
    r['partial'] = bool(fallback)
    ex = execution(recs, r['levers_applied'])
    r['execution'] = ex
    r['levers_executed'] = sorted(ex['executed'])
    r['levers_inert_under_tp'] = sorted(ex['inert_under_tp'])
    r['levers_env_only'] = sorted(ex['env_only'] + ex['no_record'])
    r['diffusion_regime'] = diffusion_regime(recs)
    r['gates'] = dict(TP_GATES)
    r['p1_levers'] = dict(P1_LEVERS_UNDER_TP)
    r['census'] = {k: list(v) for (k, v) in CENSUS.items()}
    if r['diffusion_regime']['mode'] in REGIME_FALLBACK_MODES:
        fallback[f"diffusion_regime_{r['diffusion_regime']['mode']}"] = f"the unit's diffusion regime is {r['diffusion_regime']['mode']} across the ranks' records (the line forces PTX_TP_DIFF_REPLICATE_BELOW={TP_GATES['PTX_TP_DIFF_REPLICATE_BELOW']}: tp at every N): " + json.dumps(r['diffusion_regime']['ranks'], sort_keys=True)[:200]
        r['levers_fallback'] = sorted(set(r['levers_fallback']) | {f"diffusion_regime_{r['diffusion_regime']['mode']}"})
        r['fallback_reasons'] = {**r['fallback_reasons'], **fallback}
        r['partial'] = True
    if r['diffusion_regime'].get('precision') == 'bf16':
        fallback['diffusion_regime_bf16'] = "the unit's diffusion sampler ran under bf16 autocast across the ranks' records (the line's guard lift keeps skip_amp.sample_diffusion True at every N: fp32): " + json.dumps(r['diffusion_regime']['ranks'], sort_keys=True)[:200]
        r['levers_fallback'] = sorted(set(r['levers_fallback']) | {'diffusion_regime_bf16'})
        r['fallback_reasons'] = {**r['fallback_reasons'], **fallback}
        r['partial'] = True
    r['reconciled'] = {'records': [rank_label(pid, rec) for (pid, rec) in sorted(recs.items())], 'ranks_reported': len(recs), 'ranks': n, 'moves': {**{name: 'applied -> fallback' for name in fallback if name in (rep.get('levers_applied') or [])}, **{name: 'applied -> dropped_by_line' for name in r['levers_dropped_by_line']}}}
    return r

def rank_label(pid: int, rec: dict) -> str:
    r = (rec.get('ptx_tp') or {}).get('rank') if isinstance(rec.get('ptx_tp'), dict) else None
    return f"rank{(r if r not in (None, '') else '?')}:pid{pid}"
REGIME_FALLBACK_MODES: Tuple[str, ...] = ('unread', 'disagree', 'replicated')

def diffusion_regime(recs: Dict[int, dict]) -> dict:
    per: Dict[str, dict] = {}
    for (pid, rec) in sorted(recs.items()):
        u = rec.get('ptx_tp') if isinstance(rec.get('ptx_tp'), dict) else None
        d = (u or {}).get('diffusion')
        if isinstance(d, dict):
            per[rank_label(pid, rec)] = {k: d.get(k) for k in ('mode', 'precision', 'N', 'P')}
    if not per:
        return {'mode': 'unread', 'precision': 'unread', 'N': None, 'P': None, 'ranks': {}}
    stmts = {json.dumps(v, sort_keys=True) for v in per.values()}
    if len(stmts) == 1:
        one = next(iter(per.values()))
        return {**one, 'ranks': per}
    return {'mode': 'disagree', 'precision': 'disagree', 'N': None, 'P': None, 'ranks': per}

def execution_line(prefix: str, rep: dict) -> str:
    ex = rep.get('execution') or {}

    def one(k, v):
        return f"{k}:{(list(v.values())[0] if v else 'n/a')}"

    def fmt(d):
        return ','.join((one(k, v) for (k, v) in sorted(d.items()))) or 'none'
    return f"{prefix} EXECUTION line={LINE} levers_executed={fmt(ex.get('executed') or {})} levers_inert_under_tp={fmt(ex.get('inert_under_tp') or {})} env_only={','.join(rep.get('levers_env_only') or []) or 'none'} dropped_by_line={','.join(rep.get('levers_dropped_by_line') or []) or 'none'}"

def shard_map(n_tokens: int, n: int, block: int=128) -> dict:
    if unit_dir() not in sys.path:
        sys.path.insert(0, unit_dir())
    from opt_core.mem.rowpair.dist import Layout
    try:
        L = Layout.checked(int(n_tokens), int(n), 0, B=int(block), lever='protenix_v2.tp')
    except RowpairRefused as e:
        return {'n_tokens': int(n_tokens), 'world': int(n), 'block': int(block), 'replicated': True, 'rows_per_rank': [], 'refused': str(e)}
    return {'n_tokens': L.N, 'world': L.P, 'block': L.B, 'replicated': bool(L.replicated), 'rows_per_rank': [[int(a), int(b)] for (a, b) in L.bounds]}

def active_line(prefix: str, n: int, base_rep: dict, det_level: Optional[int]=None, hashseed: Optional[str]=None) -> str:
    installed = [x for x in base_rep.get('levers_applied') or [] if x not in TP_DROPPED]
    return f"{prefix} ACTIVE mode={LINE_MODE} line={LINE} {active_fields(n)} impl={IMPL} routed={','.join(tp_route.ROUTED)}->{tp_route.CORE_PKG} bound={','.join(tp_route.BOUND)}->{tp_route.BIND_PKG} across_P={ACROSS_P} inplace_chunk={INPLACE_CHUNK} noise_sync={noise_sync(det_level)} launcher={LAUNCHER} {(hashseed if hashseed is not None else hashseed_token(n))} base={BASE_MODE} protenix={base_rep.get('protenix_version')} levers_installed={','.join(installed) or 'none'} dropped_by_line={','.join(TP_DROPPED)} line_args={','.join(LINE_ARGS)} strategy={STRATEGY} {gates_token()} {p1_levers_token()} {census_token()} (what executed: the EXECUTION line after the run)"
