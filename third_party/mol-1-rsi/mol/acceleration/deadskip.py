import importlib.util
import os
import torch
from . import UPSTREAM

def _probe(module, kind, probe, dtype, amp_dtype):
    gen = torch.Generator(device='cuda').manual_seed(0)
    rows = []
    dispatch = None
    for size in (64, 160):
        try:
            (args, kwargs, base) = probe._probe_inputs(kind, module, size, 'cuda', dtype, gen)
            with torch.no_grad(), torch.autocast('cuda', dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
                enabled = torch.is_autocast_enabled('cuda')
                dispatch = (dtype, enabled, torch.get_autocast_dtype('cuda') if enabled else None)
                out = module(*args, **kwargs)
            zero = bool((out == 0).all())
            identity = base is not None and base.shape == out.shape and torch.equal(base + out.to(base.dtype), base)
            rows.append({'N': size, 'out_dtype': str(out.dtype), 'out_shape': list(out.shape), 'absmax': float(out.float().abs().max()), 'all_zero': zero, 'base_plus_out_bitwise_base': identity, 'pass': bool(zero and identity)})
        except (RuntimeError, ValueError, TypeError) as exc:
            rows.append({'N': size, 'pass': False, 'error': str(exc)})
    return (all((row['pass'] for row in rows)), rows, dispatch)

def install_deadskip(model, stats, state):
    source = UPSTREAM / 'protenix_v2/opt/forward/flashpairformer/src/deadskip.py'
    spec = importlib.util.spec_from_file_location('_mol_deadskip_probe', source)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    supported = set(probe.KINDS) - {'outer_product_mean_msa'}
    manifest = []
    before = stats.copy()
    enabled = 0

    def bind(module, name, rows):
        original = module.forward
        parameters = tuple(module.parameters())
        signature = tuple(((p.data_ptr(), p._version) for p in parameters))
        dtypes = {row['key']: row['output_dtype'] for row in rows}

        def forward(*args, **kwargs):
            base = kwargs.get('a') if name.endswith('attention_pair_bias') else None
            if base is None:
                base = args[0] if args else kwargs.get('x', kwargs.get('z', kwargs.get('m')))
            amp = torch.is_autocast_enabled('cuda')
            key = (base.dtype, amp, torch.get_autocast_dtype('cuda') if amp else None) if base is not None else None
            if module.training or torch.is_grad_enabled() or base is None or (not base.is_cuda) or (key not in dtypes) or kwargs.get('_add_with_inplace', False) or (signature != tuple(((p.data_ptr(), p._version) for p in parameters))):
                stats['deadskip_fallback'] += 1
                return original(*args, **kwargs)
            if os.getenv('MOL_ACCEL_VERIFY') == '1':
                reference = original(*args, **kwargs)
                if reference.shape != base.shape or torch.count_nonzero(reference):
                    raise RuntimeError(f'Zero-module verification failed: {name}')
                stats['deadskip_verified'] += 1
            stats['deadskip_calls'] += 1
            return torch.zeros_like(base, dtype=dtypes[key])
        module.forward = forward
    with torch.no_grad():
        for (name, (module, kind, maximum)) in probe.near_dead_instances(model).items():
            if kind not in supported:
                continue
            accepted = []
            record = {'path': name, 'parameter_absmax': maximum, 'cases': []}
            for (dtype, amp_dtype) in ((torch.float32, None), (torch.float32, torch.float32), (torch.float32, torch.bfloat16), (torch.bfloat16, torch.bfloat16)):
                (ok, rows, dispatch) = _probe(module, kind, probe, dtype, amp_dtype)
                record['cases'].append({'input_dtype': str(dtype), 'autocast_dtype': str(amp_dtype), 'dispatch': str(dispatch), 'pass': ok, 'probes': rows})
                if ok:
                    output_types = {r['out_dtype'] for r in rows}
                    if len(output_types) == 1:
                        output_dtype = getattr(torch, next(iter(output_types)).removeprefix('torch.'))
                        accepted.append({'key': dispatch, 'output_dtype': output_dtype})
            if accepted:
                bind(module, name, accepted)
                enabled += 1
            manifest.append(record)
    stats.clear()
    stats.update(before)
    stats['deadskip_modules'] = enabled
    state['deadskip_probes'] = manifest
    print(f"[mol-accel] deadskip: {stats['deadskip_modules']} locally probed modules", flush=True)
