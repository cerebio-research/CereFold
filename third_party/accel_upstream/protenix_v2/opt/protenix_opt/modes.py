import importlib.metadata
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple
from . import _core
from opt_core import jit_cache as _jit_cache
MODES: Dict[str, List[str]] = {'exact': ['layernorm_fast', 'cueq_tuned_tiles', 'template_dedupe', 't1_fused_transition', 'nomask', 'blk2_block_path', 'pwa_zcache', 'blk2_chunked_exact', 'deadskip', 'lever_report', 'trimul_core_exact', 'stackgraph', 'sampler_graph', 'sampler_graph_cache_policy', 'sampler_prep', 'sampler_reach', 'sampler_fuse', 'fastln_prebuilt', 'xl_policy', 'pad8', 'glue_v2', 'mk_pf', 'lazy_init', 'keep_pool', 'summary_hostidx', 'dit_attn_exact', 'triatt_exact', 'atom_attn_exact', 'transition_core_exact', 'triatt_prologue_cuda', 'sampler_admit', 'pred_release', 'templ_trimul_tmk3'], 'fast': ['layernorm_fast', 'cueq_tuned_tiles', 'template_dedupe', 't1_fused_transition', 'nomask', 'blk2_block_path', 'pwa_zcache', 'blk2_chunked_k2b', 'k2b_flash_triattention', 'trimul_core', 'smalln_size_gate', 'deadskip', 'lever_report', 'stackgraph', 'sampler_graph', 'sampler_graph_cache_policy', 'sampler_prep', 'sampler_reach', 'sampler_fuse', 'fastln_prebuilt', 'xl_policy', 'glue_v2', 'mk_pf', 'lazy_init', 'keep_pool', 'summary_hostidx', 'dit_attn', 'dit_attn_fp16', 'atom_attn', 'pf_attn', 'opm_fused', 'pwa_fused', 'cond_dedupe', 'dit_fused', 'dit_lowp', 'atom_fused', 'atom_attn_exact', 'dit_attn_exact', 'transition_core', 'triatt_prologue_cuda', 'triattn_native', 'sampler_admit', 'pred_release', 'templ_trimul_esm', 'templ_triatt_core', 'ln_core'], 'big': ['layernorm_fast', 'cueq_tuned_tiles', 'template_dedupe', 't1_fused_transition', 'nomask', 'blk2_block_path', 'pwa_zcache', 'blk2_chunked_k2b', 'k2b_flash_triattention', 'trimul_core', 'smalln_size_gate', 'deadskip', 'lever_report', 'sampler_graph', 'sampler_graph_cache_policy', 'sampler_prep', 'sampler_reach', 'sampler_fuse', 'fastln_prebuilt', 'xl_policy', 'glue_v2', 'mk_pf', 'lazy_init', 'summary_hostidx', 'dit_attn', 'dit_attn_fp16', 'atom_attn', 'pf_attn', 'opm_fused', 'pwa_fused', 'cond_dedupe', 'dit_fused', 'dit_lowp', 'atom_fused', 'atom_attn_exact', 'dit_attn_exact', 'transition_core', 'triatt_prologue_cuda', 'triattn_native', 'sampler_admit', 'pred_release', 'templ_trimul_esm', 'templ_triatt_core', 'ln_core', 'guard_lift', 'drop_bond_mask', 'cond_chunk', 'apb_bias_chunk', 'cache_release', 'relp_lazy', 'msa_zfree', 'diffcache_free'], 'off': []}
MODE_NAMES: Tuple[str, ...] = ('off', 'exact', 'fast', 'big')
BIG_PRE: Dict[str, str] = {'PTX_TRANSITION': 'big', 'PTX_FPF_CHUNK_TOK': 'auto', 'PTX_BLK_GRAPH': '0', 'PTX_SAMPLER_GRAPH_MAXTOK': '1'}
BIG_DROPPED: Tuple[str, ...] = ('pad8', 'stackgraph', 'keep_pool')
BIG_POST_DROPPED: Tuple[str, ...] = ('PTX_E_PAD8', 'PTX_E_PAD8_MIN_TOKENS')
BIG_POST: Dict[str, str] = {'PTX_GUARD_LIFT': '1', 'PTX_KEEP_POOL': '0'}
BIG_BASE = 'fast'
MEM_LEVERS: Tuple[str, ...] = ('drop_bond_mask', 'cond_chunk', 'apb_bias_chunk', 'cache_release', 'relp_lazy', 'msa_zfree', 'diffcache_free')
RUNNER_LEVERS: Tuple[str, ...] = ('guard_lift',)

def big_levers() -> List[str]:
    return [n for n in MODES[BIG_BASE] if n not in BIG_DROPPED] + list(RUNNER_LEVERS) + list(MEM_LEVERS)
ARM: Dict[str, Optional[str]] = {'exact': 'E', 'fast': 'T', 'big': 'T', 'off': None}
README_ROWS: Dict[str, Dict[str, Dict[str, Dict[str, str]]]] = {'9.0|3.3': {'exact': {'pre': {}, 'post': {'PTX_E_PAD8': '1', 'PTX_GLUE_V2': '1', 'PTX_E_PAD8_MIN_TOKENS': '512', 'PTX_DIT_ATTN_EXACT': '1', 'PTX_TRIATT_EXACT': '1', 'PTX_ATOM_ATTN_EXACT': '1', 'PTX_TRIATT_PROCUDA': '1'}}, 'fast': {'pre': {'PTX_T_ATT': 'fast'}, 'post': {'PTX_GLUE_V2': '1', 'PTX_DIT_ATTN': '1', 'PTX_DIT_ATTN_FP16': '1', 'PTX_ATOM_ATTN': '1', 'PTX_PF_ATTN': '1', 'PTX_OPM_FUSED': '1', 'PTX_PWA_FUSED': '1', 'PTX_COND_DEDUPE': '1', 'PTX_DIT_FAST': '1', 'PTX_DIT_LOWP': 'fp16', 'PTX_ATOM_FAST': '1', 'PTX_TRIATT_PROCUDA': '1'}}}, '9.0|3.7': {'exact': {'pre': {}, 'post': {'PTX_E_PAD8': '1', 'PTX_GLUE_V2': '1', 'PTX_E_PAD8_MIN_TOKENS': '512', 'PTX_MK_PF': 'F1', 'PTX_DIT_ATTN_EXACT': '1', 'PTX_TRIATT_EXACT': '1', 'PTX_ATOM_ATTN_EXACT': '1', 'PTX_TRIATT_PROCUDA': '1'}}, 'fast': {'pre': {'PTX_T_ATT': 'fast'}, 'post': {'PTX_GLUE_V2': '1', 'PTX_MK_PF': 'F1', 'PTX_DIT_ATTN': '1', 'PTX_DIT_ATTN_FP16': '1', 'PTX_ATOM_ATTN': '1', 'PTX_PF_ATTN': '1', 'PTX_OPM_FUSED': '1', 'PTX_PWA_FUSED': '1', 'PTX_COND_DEDUPE': '1', 'PTX_DIT_FAST': '1', 'PTX_DIT_LOWP': 'fp16', 'PTX_ATOM_FAST': '1', 'PTX_TRIATT_PROCUDA': '1'}}}, '8.0|3.7': {'exact': {'pre': {}, 'post': {'PTX_GLUE_V2': '1', 'PTX_MK_PF': 'F1', 'PTX_TRIATT_EXACT': '1'}}, 'fast': {'pre': {'PTX_T_ATT': 'fast'}, 'post': {'PTX_GLUE_V2': '1', 'PTX_MK_PF': 'F1', 'PTX_DIT_ATTN': '1', 'PTX_DIT_ATTN_FP16': '1', 'PTX_ATOM_ATTN': '1'}}}, '10.0|3.7': {'exact': {'pre': {}, 'post': {'PTX_GLUE_V2': '1', 'PTX_MK_PF': 'F1,F3'}}, 'fast': {'pre': {}, 'post': {'PTX_GLUE_V2': '1', 'PTX_MK_PF': 'F1,F3'}}}, '10.3|3.7': {'exact': {'pre': {}, 'post': {}}, 'fast': {'pre': {}, 'post': {}}}, '9.0|*': {'exact': {'pre': {}, 'post': {'PTX_E_PAD8': '1', 'PTX_GLUE_V2': '1', 'PTX_E_PAD8_MIN_TOKENS': '512', 'PTX_MK_PF': 'F1', 'PTX_DIT_ATTN_EXACT': '1', 'PTX_TRIATT_EXACT': '1', 'PTX_ATOM_ATTN_EXACT': '1', 'PTX_TRIATT_PROCUDA': '1'}}, 'fast': {'pre': {'PTX_T_ATT': 'fast'}, 'post': {'PTX_GLUE_V2': '1', 'PTX_MK_PF': 'F1', 'PTX_DIT_ATTN': '1', 'PTX_DIT_ATTN_FP16': '1', 'PTX_ATOM_ATTN': '1', 'PTX_PF_ATTN': '1', 'PTX_OPM_FUSED': '1', 'PTX_PWA_FUSED': '1', 'PTX_COND_DEDUPE': '1', 'PTX_DIT_FAST': '1', 'PTX_DIT_LOWP': 'fp16', 'PTX_ATOM_FAST': '1', 'PTX_TRIATT_PROCUDA': '1'}}}, '8.0|*': {'exact': {'pre': {}, 'post': {'PTX_GLUE_V2': '1', 'PTX_MK_PF': 'F1', 'PTX_TRIATT_EXACT': '1'}}, 'fast': {'pre': {'PTX_T_ATT': 'fast'}, 'post': {'PTX_GLUE_V2': '1', 'PTX_MK_PF': 'F1', 'PTX_DIT_ATTN': '1', 'PTX_DIT_ATTN_FP16': '1', 'PTX_ATOM_ATTN': '1'}}}, '10.0|*': {'exact': {'pre': {}, 'post': {'PTX_GLUE_V2': '1', 'PTX_MK_PF': 'F1,F3'}}, 'fast': {'pre': {}, 'post': {'PTX_GLUE_V2': '1', 'PTX_MK_PF': 'F1,F3'}}}, '10.3|*': {'exact': {'pre': {}, 'post': {}}, 'fast': {'pre': {}, 'post': {}}}}
OTHER_ROW: Dict[str, Dict[str, Dict[str, str]]] = {'exact': {'pre': {}, 'post': {}}, 'fast': {'pre': {}, 'post': {}}}
OTHER_KEY = 'other'

def row_key(key: Optional[str]) -> str:
    if key in README_ROWS:
        return key
    broad = f"{key.split('|')[0]}|*" if key and '|' in key else None
    return broad if broad in README_ROWS else OTHER_KEY

def readme_row(key: Optional[str], mode: str, base: Optional[str]=None) -> Dict[str, Dict[str, str]]:
    if mode == 'off':
        return {'pre': {}, 'post': {}}
    if mode == 'big':
        row = README_ROWS.get(row_key(key), OTHER_ROW)[base or BIG_BASE]
        tier = {'PTX_T_ATT': 'big'} if row['pre'].get('PTX_T_ATT') == 'fast' else {}
        return {'pre': {**row['pre'], **BIG_PRE, **tier}, 'post': {**{k: v for (k, v) in row['post'].items() if k not in BIG_POST_DROPPED}, **BIG_POST}}
    return README_ROWS.get(row_key(key), OTHER_ROW)[mode]
LAZY_INIT_DEFAULT = '1'
SAMPLER_GRAPH_MAXTOK = '1536'
SAMPLER_GRAPH_MAXTOK_SMALL = '995'
SAMPLER_GRAPH_MEM_MIB = 64 * 1024

def sampler_graph_maxtok(memory_mib: Optional[int]) -> str:
    return SAMPLER_GRAPH_MAXTOK if memory_mib is None or memory_mib >= SAMPLER_GRAPH_MEM_MIB else SAMPLER_GRAPH_MAXTOK_SMALL
CUDA_GRID_Y_MAX = 65535
TRIMUL_EXACT_TILE_BM = 128

def grid_y_edge(bm: int, grid_y_max: int=CUDA_GRID_Y_MAX) -> int:
    n = int((grid_y_max * bm) ** 0.5) + bm
    while n * -(-n // bm) > grid_y_max:
        n -= 1
    return n
TRIMUL_EXACT_NMAX = str(grid_y_edge(TRIMUL_EXACT_TILE_BM))
PACKAGE_PRE: Dict[str, Dict[str, str]] = {'exact': {'PTX_SAMPLER_GRAPH_MAXTOK': SAMPLER_GRAPH_MAXTOK}, 'fast': {'PTX_SAMPLER_GRAPH_MAXTOK': SAMPLER_GRAPH_MAXTOK}}
PACKAGE_POST: Dict[str, Dict[str, str]] = {'exact': {'PTX_SAMPLER_FUSE': '1', 'PTX_PRED_RELEASE': '1', 'PTX_SAMPLER_ADMIT': 'memory', 'PTX_SAMPLER_RELEASE': 'reach', 'PTX_SAMPLER_HOIST_EAGER': '1'}, 'fast': {'PTX_SAMPLER_FUSE': '1', 'PTX_PRED_RELEASE': '1', 'PTX_SAMPLER_ADMIT': 'memory', 'PTX_SAMPLER_RELEASE': 'reach', 'PTX_SAMPLER_HOIST_EAGER': '1', 'PTX_LN_TIER': 'fast'}, 'big': {'PTX_SAMPLER_FUSE': '1', 'PTX_PRED_RELEASE': '1', 'PTX_SAMPLER_ADMIT': 'item', 'PTX_SAMPLER_RELEASE': 'item', 'PTX_SAMPLER_HOIST_EAGER': '1', 'PTX_LN_TIER': 'big'}}
LAZY_INIT_VALUES = ('0', '1')
BOOKKEEPING = ('PWD', 'OLDPWD', 'SHLVL', '_', 'PYTHONPATH')

@dataclass
class Resolution:
    mode: str
    exports: Dict[str, str]
    unsets: List[str]
    pythonpath: List[str] = field(default_factory=list)
    pythonpath_caller: List[str] = field(default_factory=list)
    extras: Dict[str, str] = field(default_factory=dict)
    pre_exports: Dict[str, str] = field(default_factory=dict)
    kernel_key: Optional[str] = None
    row_key: str = OTHER_KEY
    row: Dict[str, Dict[str, str]] = field(default_factory=lambda : {'pre': {}, 'post': {}})
    kit_spec: str = ''
    notes: List[str] = field(default_factory=list)
    base: Optional[str] = None

    def final(self, environ: Mapping[str, str]) -> Dict[str, str]:
        out = {k: v for (k, v) in environ.items() if k not in self.unsets}
        out.update(self.exports)
        return out

def jit_cache_key(version: Optional[str]=None, cuda: Optional[str]=None, cc: Optional[str]=None) -> str:
    return _jit_cache.key(version, cuda, cc if cc is not None else nvidia_smi_compute_cap())

def triton_version() -> Optional[str]:
    try:
        return importlib.metadata.version('triton')
    except importlib.metadata.PackageNotFoundError:
        return None

def nvidia_smi_compute_cap(path_env: Optional[str]=None) -> Optional[str]:
    exe = shutil.which('nvidia-smi', path=path_env)
    if not exe:
        return None
    try:
        r = subprocess.run([exe, '--query-gpu=compute_cap', '--format=csv,noheader'], capture_output=True, text=True, timeout=20)
    except Exception:
        return None
    line = (r.stdout or '').strip().splitlines()
    return line[0].strip() if r.returncode == 0 and line else None

def nvidia_smi_memory_mib(path_env: Optional[str]=None) -> Optional[int]:
    exe = shutil.which('nvidia-smi', path=path_env)
    if not exe:
        return None
    try:
        r = subprocess.run([exe, '--query-gpu=memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=20)
        line = (r.stdout or '').strip().splitlines()
        return int(line[0].strip()) if r.returncode == 0 and line else None
    except Exception:
        return None

def kernel_key(compute_cap: Optional[str], triton: Optional[str]) -> Optional[str]:
    if not compute_cap or not triton:
        return None
    return f"{compute_cap}|{'.'.join(triton.split('.')[:2])}"
_SCRIPT = 'env -0 > "$PROTENIX_OPT_OUTB"; ARM=$PROTENIX_OPT_ARM source "$PROTENIX_OPT_ENVSH" > "$PROTENIX_OPT_KITSPEC" 2>&1; env -0 > "$PROTENIX_OPT_OUTA"'
_OWN = ('PROTENIX_OPT_OUTB', 'PROTENIX_OPT_OUTA', 'PROTENIX_OPT_ARM', 'PROTENIX_OPT_ENVSH', 'PROTENIX_OPT_KITSPEC')

def source_env_sh(fpf_home: str, arm: str, environ: Mapping[str, str]) -> Tuple[Dict[str, str], Dict[str, str], str]:
    envsh = os.path.join(fpf_home, 'env.sh')
    if not os.path.isfile(envsh):
        raise FileNotFoundError(envsh)
    bash = shutil.which('bash', path=environ.get('PATH'))
    if not bash:
        raise RuntimeError('bash not found on PATH (env.sh must be sourced by bash)')
    with tempfile.TemporaryDirectory(prefix='protenix_opt_envsh_') as d:
        env = {k: v for (k, v) in environ.items() if k not in _OWN}
        env['FPF_HOME'] = fpf_home
        env.update({'PROTENIX_OPT_OUTB': os.path.join(d, 'b'), 'PROTENIX_OPT_OUTA': os.path.join(d, 'a'), 'PROTENIX_OPT_ARM': arm, 'PROTENIX_OPT_ENVSH': envsh, 'PROTENIX_OPT_KITSPEC': os.path.join(d, 'kit_spec')})
        r = subprocess.run([bash, '-c', _SCRIPT], env=env, capture_output=True, text=True)
        spec = open(env['PROTENIX_OPT_KITSPEC'], errors='replace').read() if os.path.exists(env['PROTENIX_OPT_KITSPEC']) else ''
        if r.returncode != 0 or not os.path.exists(env['PROTENIX_OPT_OUTA']):
            raise RuntimeError(f'sourcing {envsh} (ARM={arm}) failed rc={r.returncode}: {(r.stderr or spec)[-800:]}')
        parse = lambda f: dict((x.split('=', 1) for x in open(f, errors='replace').read().split('\x00') if '=' in x))
        (before, after) = (parse(env['PROTENIX_OPT_OUTB']), parse(env['PROTENIX_OPT_OUTA']))
    for k in _OWN:
        before.pop(k, None)
        after.pop(k, None)
    return (before, after, spec.strip())

def resolve(mode: str, environ: Optional[Mapping[str, str]], fpf_home: str, *, compute_cap: Optional[str]=None, triton: Optional[str]=None, memory_mib: Optional[int]=None, probe_gpu: bool=True, skip_pre=(), pre_override=None) -> Resolution:
    environ = dict(os.environ if environ is None else environ)
    res = Resolution(mode=mode, exports={}, unsets=[])
    if mode == 'off':
        return res
    base = BIG_BASE if mode == 'big' else None
    arm = ARM[base] if base else ARM[mode]
    res.base = base
    cc = compute_cap if compute_cap is not None else nvidia_smi_compute_cap(environ.get('PATH')) if probe_gpu else None
    mem = memory_mib if memory_mib is not None else nvidia_smi_memory_mib(environ.get('PATH')) if probe_gpu else None
    res.kernel_key = kernel_key(cc, triton if triton is not None else triton_version())
    res.row_key = row_key(res.kernel_key)
    res.row = readme_row(res.kernel_key, mode, base)
    if skip_pre or pre_override:
        res.row = {'pre': {**{k: v for (k, v) in res.row['pre'].items() if k not in set(skip_pre)}, **dict(pre_override or {})}, 'post': dict(res.row['post'])}
    pre = environ.copy()
    pkg = {k: sampler_graph_maxtok(mem) if k == 'PTX_SAMPLER_GRAPH_MAXTOK' else v for (k, v) in PACKAGE_PRE.get(base or mode, {}).items()}
    for (k, v) in {**pkg, **res.row['pre']}.items():
        if k not in environ and (k not in set(skip_pre) or k in (pre_override or {})):
            pre[k] = v
            res.pre_exports[k] = v
    (before, after, res.kit_spec) = source_env_sh(fpf_home, arm, pre)
    for (k, v) in after.items():
        if k in BOOKKEEPING:
            continue
        if before.get(k) != v:
            res.exports[k] = v
    res.unsets = [k for k in before if k not in after and k not in BOOKKEEPING]
    res.pythonpath_caller = [p for p in environ.get('PYTHONPATH', '').split(':') if p]
    res.pythonpath = []
    for p in after.get('PYTHONPATH', '').split(':'):
        if p and p not in res.pythonpath:
            res.pythonpath.append(p)
    for (k, v) in res.pre_exports.items():
        res.exports[k] = after.get(k, v)
    for (k, v) in {**res.row['post'], **PACKAGE_POST.get(mode, PACKAGE_POST.get(base or mode, {}))}.items():
        if k not in environ:
            res.extras[k] = v
    if res.row_key == OTHER_KEY:
        res.notes.append(f"kernel key {res.kernel_key or 'unknown'}: no kit README row (the compositions table's row 'other': ARM {arm} defaults, no extra switch)")
    lz = environ.get('PTX_LAZY_INIT')
    if lz is not None and lz not in LAZY_INIT_VALUES:
        raise ValueError(f"PTX_LAZY_INIT={lz!r} is not one of {'|'.join(LAZY_INIT_VALUES)}")
    res.extras['PTX_LAZY_INIT'] = lz if lz is not None else LAZY_INIT_DEFAULT
    for (k, v) in res.extras.items():
        if environ.get(k) != v:
            res.exports[k] = v
    return res
