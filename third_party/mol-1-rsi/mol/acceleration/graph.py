import os
import torch
from .diffusion import REQUEST

def _capture_has_space(device, stats):
    required = 8 * 2 ** 30
    (free, _) = torch.cuda.mem_get_info(device)
    if free >= required:
        return True
    if os.getenv('MOL_ACCEL_GRAPH_RECLAIM', '0') == '1':
        unused = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        if unused > 0 and free + unused >= required:
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
            stats['graph_allocator_reclaims'] += 1
            (free, _) = torch.cuda.mem_get_info(device)
    return free >= required

def install_denoiser_graph(model, stats):
    dm = model.diffusion_module
    original = dm.forward
    max_tokens = int(os.getenv('MOL_ACCEL_GRAPH_MAX_TOKENS', '1200'))

    def forward(*args, **kwargs):
        request = REQUEST.get()
        (x, t) = (kwargs.get('x_noisy'), kwargs.get('t_hat_noise_level'))
        if args or request is None or request.verify or (x is None) or (not x.is_cuda) or torch.is_grad_enabled() or dm.training or torch.are_deterministic_algorithms_enabled() or (kwargs['s_inputs'].shape[-2] > max_tokens):
            stats['graph_bypass'] += 1
            return original(*args, **kwargs)
        key = (tuple(x.shape), x.dtype, x.device, kwargs.get('chunk_size'), kwargs.get('inplace_safe'), kwargs.get('enable_efficient_fusion'), torch.is_autocast_enabled('cuda'), torch.get_autocast_dtype('cuda'))
        entry = request.graphs.setdefault(key, {'warmups': 0})
        if entry.get('disabled', False):
            stats['graph_memory_bypass'] += 1
            return original(**kwargs)
        if entry['warmups'] < 2:
            entry['warmups'] += 1
            return original(**kwargs)
        if 'graph' not in entry:
            if not _capture_has_space(x.device, stats):
                entry['disabled'] = True
                stats['graph_memory_bypass'] += 1
                return original(**kwargs)
            (entry['x'], entry['t']) = (x.clone(), t.clone())
            static = dict(kwargs, x_noisy=entry['x'], t_hat_noise_level=entry['t'])
            stream = torch.cuda.Stream(device=x.device)
            stream.wait_stream(torch.cuda.current_stream(x.device))
            with torch.cuda.stream(stream):
                original(**static)
            torch.cuda.current_stream(x.device).wait_stream(stream)
            torch.cuda.synchronize(x.device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                entry['out'] = original(**static)
            entry['graph'] = graph
            stats['graph_captures'] += 1
        entry['x'].copy_(x)
        entry['t'].copy_(t)
        entry['graph'].replay()
        stats['graph_replays'] += 1
        if os.getenv('MOL_ACCEL_GRAPH_VERIFY', '0') == '1':
            reference = original(**kwargs)
            delta = float((entry['out'] - reference).abs().max())
            stats['graph_verified_max_abs'] = max(stats['graph_verified_max_abs'], delta)
            torch.testing.assert_close(entry['out'], reference, rtol=0.001, atol=0.001)
            stats['graph_verified'] += 1
            if torch.equal(entry['out'], reference):
                stats['graph_verified_bitwise'] += 1
            elif os.getenv('MOL_ACCEL_GRAPH_VERIFY_EXACT', '0') == '1':
                raise RuntimeError('Denoiser graph replay differs from the eager FP32 result')
        return entry['out']
    dm.forward = forward
