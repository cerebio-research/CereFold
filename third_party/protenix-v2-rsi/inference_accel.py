import atexit
import json
import os
import sys
from pathlib import Path

def install(model):
    import torch
    if model.training:
        raise RuntimeError('Acceleration requires eval mode; use original repository for training')
    if os.getenv('PROTENIX_ACCEL', 'accelerated').lower() == 'off':
        print('[cerefold-accel] disabled (PROTENIX_ACCEL=off)', flush=True)
        return
    sampler = model.configs.sample_diffusion.get('sampler', {})
    if sampler.get('fks_enable', False) or model.configs.sample_diffusion.get('sampler_mode', 'edm') == 'boltz_perturb':
        if model.enable_diffusion_shared_vars_cache:
            raise ValueError('Sampling controls require enable_diffusion_shared_vars_cache=false')
        print('Sampling controls enabled: using native inference without invariant caches')
        return
    if sampler.get('particle_msa_enable', False):
        raise RuntimeError('Invariant caching is not validated for FKS/particle MSA; use baseline')
    vendor = Path(__file__).parent / 'accel_vendor'
    sys.path.insert(0, str(vendor))
    import a100_trunk
    a100_trunk.install(model)
    os.environ['DIT_HOIST_RELEASE'] = '1'
    os.environ['DIT_HOIST_GLUE'] = '0'
    os.environ['PTX_TEMPL_DEDUPE'] = 'recheck' if os.getenv('CEREFOLD_ACCEL_VERIFY') == '1' else '1'
    import ptx_addon_levers
    import dit_hoist
    import protenix_ptx_summary_host as summary
    hoist = dit_hoist.install(model)
    summary.install()
    os.environ['PTX_BLK_GRAPH_MEM_GB'] = '8'
    os.environ['PTX_BLK_GRAPH_MAX'] = '2'
    import fpf_stackgraph
    if os.environ.get('PTX_BLK_GRAPH', '1').lower() in ('0', 'false', 'off'):
        print('[cerefold-accel] stackgraph=disabled(PTX_BLK_GRAPH=0; native workspace lifetime)', flush=True)
    else:
        print('[cerefold-accel] stackgraph=' + fpf_stackgraph.install(model), flush=True)
    import protenix.model.modules.confidence as confidence

    class CudaProxy:

        def __getattr__(self, key):
            return getattr(torch.cuda, key)

        def empty_cache(self):
            pass

    class TorchProxy:
        cuda = CudaProxy()

        def __getattr__(self, key):
            return getattr(torch, key)
    confidence.torch = TorchProxy()
    if os.getenv('CEREFOLD_ACCEL_VERIFY') == '1':
        original = hoist.set_mode
        hoist.set_mode = lambda mode: original('recheck' if mode == 'hit' else mode)
    original_forward = model.forward

    def inference_only(*args, **kwargs):
        if model.training or torch.is_grad_enabled():
            raise RuntimeError('Accelerated snapshot is inference-only; call under no_grad')
        return original_forward(*args, **kwargs)
    model.forward = inference_only
    print('[cerefold-accel] ACTIVE dit_hoist,template_dedupe,summary_hostidx,keep_pool', flush=True)

    def report():
        print('[cerefold-accel] REPORT ' + json.dumps({'hoist': dit_hoist.STATS, 'templates': ptx_addon_levers.LEVER_STATS, 'summary': summary.report(), 'stackgraph': fpf_stackgraph.report()}, default=str), flush=True)
    atexit.register(report)
