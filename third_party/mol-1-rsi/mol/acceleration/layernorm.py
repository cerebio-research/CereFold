import torch

def install_layernorm(model, stats):
    from mol.model.triangular.layers import OpenFoldLayerNorm
    from opt_core.kernels.ln import exactln

    def bind(module):
        original = module.forward

        def forward(x):
            if module.training or torch.is_grad_enabled() or (not x.is_cuda) or (x.dtype != torch.float32) or (x.numel() == 0):
                stats['layernorm_fallback:regime'] += 1
                return original(x)
            try:
                y = exactln.layer_norm(x, module.c_in, module.weight, module.bias, module.eps)
            except exactln.Unsupported as e:
                stats['layernorm_fallback:' + e.reason] += 1
                return original(x)
            stats['layernorm_exactln'] += 1
            return y
        module.forward = forward
    for module in model.modules():
        if isinstance(module, OpenFoldLayerNorm):
            bind(module)
