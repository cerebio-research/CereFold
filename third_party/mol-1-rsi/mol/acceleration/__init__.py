import atexit
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
from pathlib import Path
import sys
import torch
VENDOR = Path(os.environ.get('MOL_ACCEL_VENDOR', Path(__file__).resolve().parents[2] / 'accel_vendor'))
UPSTREAM = VENDOR / 'upstream' if (VENDOR / 'upstream').is_dir() else VENDOR.parents[1] / 'accel_upstream'
ACTIVE = ContextVar('mol_accelerated_model', default=None)

def mode(configs):
    from mol.model.sampling_options import sampling_controls_enabled
    if sampling_controls_enabled(configs):
        return 'off'
    value = os.environ.get('MOL_ACCEL', getattr(configs, 'acceleration', 'off'))
    value = {'a100': 'fast'}.get(value, value)
    if value not in ('off', 'safe', 'tmk3', 'fast'):
        raise ValueError('MOL_ACCEL/acceleration must be off, safe, tmk3, or fast')
    return value

def vendor_path():
    if not (VENDOR / 'ptx_lazy_init.py').is_file():
        raise FileNotFoundError(f'Acceleration bundle missing: {VENDOR}; set MOL_ACCEL_VENDOR to the bundled accel_vendor directory')
    for path in (VENDOR, UPSTREAM / 'common/opt_core'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

@contextmanager
def strict_initialization(configs):
    if mode(configs) == 'off':
        yield
        return
    if not configs.load_strict:
        raise ValueError('Acceleration requires strict checkpoint loading')
    vendor_path()
    from ptx_lazy_init import skip_random_init
    with skip_random_init():
        yield

def _install_summary_and_pool():
    import mol.model.sample_confidence as sc
    import mol.model.modules.confidence as confidence
    if getattr(sc.compute_full_data_and_summary, '_mol_dispatch', False):
        return
    original = sc.compute_full_data_and_summary
    import protenix_ptx_summary_host as summary
    summary.install()
    accelerated = sc.compute_full_data_and_summary

    def dispatch(*args, **kwargs):
        return (accelerated if ACTIVE.get() is not None else original)(*args, **kwargs)
    dispatch._mol_dispatch = True
    sc.compute_full_data_and_summary = dispatch

    class CudaProxy:

        def __getattr__(self, key):
            return getattr(torch.cuda, key)

        def empty_cache(self):
            state = ACTIVE.get()
            if state is None:
                return torch.cuda.empty_cache()
            state['stats']['confidence_pool_retained'] += 1

    class TorchProxy:
        cuda = CudaProxy()

        def __getattr__(self, key):
            return getattr(torch, key)
    confidence.torch = TorchProxy()

def install(model):
    selected = mode(model.configs)
    if selected == 'off':
        return
    if hasattr(model, '_acceleration_state'):
        raise RuntimeError('Acceleration has already been installed on this model')
    if model.training:
        raise RuntimeError('Install acceleration after checkpoint loading and eval()')
    if selected in ('tmk3', 'fast') and str(model.configs.dtype) != 'bf16':
        raise ValueError('tmk3/fast require --dtype bf16; use safe to preserve FP32')
    vendor_path()
    knobs = ('LAYERNORM', 'FUSION', 'FP32_MATMUL', 'FP32_TRUNK', 'FP32_PRODUCT', 'FP32_CUBLAS', 'TRIATT_PRODUCT', 'APB', 'APB_PRODUCT', 'CUEQ_TILES', 'APB_TILES', 'OPM', 'BLOCK', 'GRAPH', 'GRAPH_RECLAIM', 'DEADSKIP')
    state = {'mode': selected, 'stats': Counter(), 'configuration': {name: os.getenv('MOL_ACCEL_' + name) for name in knobs}, 'global_tf32': bool(model.configs.enable_tf32)}
    model._acceleration_state = state
    from types import MethodType
    from mol.model.modules.pairformer import TemplateEmbedder
    import ptx_addon_levers as templates
    original = TemplateEmbedder.forward
    try:
        templates.install_template_dedupe('recheck' if os.getenv('MOL_ACCEL_VERIFY') == '1' else '1')
        model.template_embedder.forward = MethodType(TemplateEmbedder.forward, model.template_embedder)
    finally:
        TemplateEmbedder.forward = original
    _install_summary_and_pool()
    if os.getenv('MOL_ACCEL_LAYERNORM', '0') == '1':
        from .layernorm import install_layernorm
        install_layernorm(model, state['stats'])
    from .diffusion import install_diffusion_cache
    install_diffusion_cache(model, state['stats'])
    from .msa import install_msa_cache
    install_msa_cache(model, state['stats'])
    if selected in ('tmk3', 'fast'):
        os.environ.setdefault('OPT_CORE_DIR', str(UPSTREAM / 'common/opt_core'))
        model.configs.triangle_multiplicative = 'flashpairformer'
    if selected == 'fast':
        from .transition import install_transitions
        from .fusion import install_diffusion_fusion
        from .trunk import install_trunk
        install_transitions(model, state['stats'])
        install_diffusion_fusion(model, state['stats'])
        install_trunk(model, state['stats'])
    if os.getenv('MOL_ACCEL_FP32_MATMUL', '0') == '1':
        from .fp32 import install_fp32_matmul
        install_fp32_matmul(model, state['stats'])
    if os.getenv('MOL_ACCEL_FP32_TRUNK', '0') == '1':
        from .trunk_fp32 import install_trunk_fp32
        install_trunk_fp32(model, state['stats'])
    if os.getenv('MOL_ACCEL_OPM', '0') == '1':
        from .opm import install_outer_product
        install_outer_product(model, state['stats'])
    if os.getenv('MOL_ACCEL_BLOCK', '0') == '1':
        from .pair_fused_fp32 import install_block_path
        install_block_path(model, state['stats'])
    if os.getenv('MOL_ACCEL_APB', '0') == '1':
        from .attention import install_attention
        install_attention(model, state['stats'])
    if selected != 'fast' and os.getenv('MOL_ACCEL_FUSION', '0') == '1':
        from .fusion import install_diffusion_fusion
        install_diffusion_fusion(model, state['stats'])
    if os.getenv('MOL_ACCEL_DEADSKIP', '1') == '1':
        from .deadskip import install_deadskip
        install_deadskip(model, state['stats'], state)
    if os.getenv('MOL_ACCEL_GRAPH', '0') == '1':
        from .graph import install_denoiser_graph
        install_denoiser_graph(model, state['stats'])
    original_forward = model.forward

    def forward(*args, **kwargs):
        if model.training or torch.is_grad_enabled():
            raise RuntimeError('Accelerated model is inference-only; construct a fresh model for training')
        token = ACTIVE.set(state)
        try:
            return original_forward(*args, **kwargs)
        finally:
            ACTIVE.reset(token)
    model.forward = forward

    def report():
        from mol.model.triangular.flashpairformer import flashpairformer_stats
        import protenix_ptx_summary_host as summary
        result = {'mode': selected, 'stats': dict(state['stats']), 'configuration': state['configuration'], 'global_tf32': state['global_tf32'], 'deadskip_probes': state.get('deadskip_probes', []), 'trimul': flashpairformer_stats(model), 'templates': templates.LEVER_STATS, 'summary': summary.report()}
        print('[mol-accel] ' + json.dumps({k: v for (k, v) in result.items() if k != 'deadskip_probes'}, default=str), flush=True)
        path = os.getenv('MOL_ACCEL_REPORT')
        if path:
            Path(path).write_text(json.dumps(result, indent=2, default=str) + '\n')
        return result
    state['report'] = report
    atexit.register(report)
    print('[mol-accel] enabled ' + selected, flush=True)
