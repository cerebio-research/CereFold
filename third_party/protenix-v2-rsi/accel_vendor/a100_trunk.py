import atexit
import importlib
import json
import os
from pathlib import Path
import sys
_STATE = {}

def report():
    result = dict(_STATE)
    for name in ('ptx_trunk2_levers', 'ptx_trimul_routes', 'ptx_transition_core', 'ptx_c64_routes', 'ptx_native_core', 'fpf'):
        module = sys.modules.get(name)
        if module is not None and hasattr(module, 'report'):
            result[name] = module.report()
    return result

def install(model):
    import torch
    if model.training:
        raise RuntimeError('A100 kernels are restricted to checkpoint-loaded eval models')
    if _STATE:
        raise RuntimeError('A100 trunk kernels must be installed once in a fresh process')
    if str(model.configs.dtype) != 'bf16':
        _STATE.update(installed=False, precision=str(model.configs.dtype), reason='A100 fast kernels include bf16 arithmetic; preserving requested precision')
        print('[cerefold-a100] SKIPPED ' + json.dumps(_STATE), flush=True)
        return
    device = next(model.parameters()).device
    if device.type != 'cuda' or torch.cuda.get_device_capability(device) != (8, 0):
        raise RuntimeError('This inference snapshot requires an sm80/A100 GPU')
    vendor = Path(__file__).resolve().parent
    bundle = vendor / 'upstream'
    if not bundle.is_dir():
        bundle = vendor.parents[1] / 'accel_upstream'
    core = bundle / 'common/opt_core'
    opt = bundle / 'protenix_v2/opt'
    kit = opt / 'forward/flashpairformer'
    entries = [core, vendor, kit / 'src', kit / 'third_party', opt, kit / 'third_party/blockfuse_addon']
    for path in reversed(entries):
        if str(path) in sys.path:
            sys.path.remove(str(path))
        sys.path.insert(0, str(path))
    prior = sys.modules.get('opt_core')
    if prior is not None and (not Path(prior.__file__).resolve().is_relative_to(core)):
        raise RuntimeError(f'Wrong opt_core already loaded: {prior.__file__}')
    settings = {'PTX_T1_TRANS': 'fused', 'PTX_TRANSITION': 'fast', 'PTX_NOMASK': '1', 'PTX_BLK': '2', 'PTX_BLK_CHUNKED': 'k2b', 'PTX_PWA_ZCACHE': '1', 'PTX_BLK_ATT': 'ptx_native_core:attn', 'PTX_T_ATT': 'fast', 'PTX_BLK_ATT_PROVIDER_MIN_TOKENS': '0', 'PTX_T_MIN_TOKENS': '300', 'PTX_TRIMUL': 'tier', 'PTX_TEMPL_TRIMUL': 'esm', 'PTX_TEMPL_TRIATT': 'core', 'PTX_GLUE_V2': '1', 'PTX_MK_PF': 'F1', 'PTX_KEEP_POOL': '0', 'PTX_SUMMARY_HOST': '0', 'PTX_DEADSKIP': '', 'PTX_SAMPLER_GRAPH': '0', 'PTX_SAMPLER_HOIST': '0', 'PTX_FPF_XL': '1', 'PTX_FPF_CHUNK_TOK': 'auto', 'PTX_BLOCKFUSE_XL': '0', 'PTX_BLK_GRAPH': '0', 'PTX_TRIATT_PROCUDA': '0', 'PTX_E_PAD8': '0', 'FPF_OPS': 'trimul_out=ptx_trimul_routes:trimul_out,trimul_in=ptx_trimul_routes:trimul_in,trimul_out=ptx_c64_routes:trimul_out,trimul_in=ptx_c64_routes:trimul_in'}
    config = vendor / 'a100_settings.json'
    if config.exists():
        overrides = json.loads(config.read_text())
        allowed = {'PTX_MK_PF', 'FPF_MKPF_LN', 'PTX_BLK_ATT', 'PTX_TRANSITION', 'PTX_TRIMUL', 'PTX_TEMPL_TRIMUL', 'PTX_TEMPL_TRIATT', 'PTX_GLUE_V2'}
        if set(overrides) - allowed:
            raise ValueError(f'Unknown A100 setting: {sorted(set(overrides) - allowed)}')
        settings.update({k: str(v) for (k, v) in overrides.items()})
    settings['FPF_HOME'] = str(kit)
    settings['PF_TRIATTN_TABLE'] = str(core / 'opt_core/kernels/fpf_triatt_k2b/K2B_CELLS.json')
    os.environ.update(settings)
    from opt_core import kernels
    routes = ('fpf_triatt_pro', 'fpf_triatt_epi', 'fpf_transition', 'fpf_glue_v2', 'fpf_mkpf', 'fpf_triatt_k2b')
    for name in routes:
        kernels.route(name)
        gate = kernels.route_check(name)
        if not gate.ok:
            raise RuntimeError(gate.reason)
    _STATE.update(settings=settings, device=torch.cuda.get_device_name(device), torch=torch.__version__, triton=importlib.import_module('triton').__version__, cuda=torch.version.cuda, installed=False)
    atexit.register(lambda : print('[cerefold-a100] REPORT ' + json.dumps(report(), default=str), flush=True))
    from protenix.model.modules.pairformer import PairformerBlock
    before = PairformerBlock.forward
    import ptx_trunk2_levers as trunk
    activated = trunk.apply_from_env()
    import fpf
    fpf.enable_from_env()
    import ptx_c64_routes
    ptx_c64_routes.apply()
    import ptx_trimul_routes
    messages = activated.get('applied', [])
    failures = [s for s in messages if any((word in str(s) for word in ('unavailable(', 'refused(', 'FAILED')))]
    if PairformerBlock.forward is before:
        failures.append('PairformerBlock.forward was not replaced')
    if not ptx_trimul_routes.report().get('census'):
        failures.append('triangle multiplication provider did not bind')
    if failures:
        raise RuntimeError('A100 trunk installation incomplete: ' + '; '.join(map(str, failures)))
    _STATE['installed'] = True
    print('[cerefold-a100] INSTALLED ' + json.dumps(_STATE, default=str), flush=True)
