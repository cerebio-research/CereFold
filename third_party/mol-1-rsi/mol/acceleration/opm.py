import torch
from .fp32 import mm, product

def install_outer_product(model, stats):
    from mol.model.triangular.layers import OuterProductMean

    def bind(module):
        original = module._opm

        def forward(a, b):
            if module.training or torch.is_grad_enabled() or (not a.is_cuda) or (a.dtype != torch.float32) or (b.dtype != torch.float32) or (a.ndim != 3) or (b.ndim != 3) or (a.shape[-2] != b.shape[-2]) or (a.shape[-1] != b.shape[-1]) or (torch.is_autocast_enabled('cuda') and torch.get_autocast_dtype('cuda') != torch.float32):
                stats['opm_fallback'] += 1
                return original(a, b)
            (nr, ns, c) = a.shape
            nc = b.shape[0]
            left = a.permute(0, 2, 1).reshape(nr * c, ns).contiguous()
            right = b.permute(1, 0, 2).reshape(ns, nc * c).contiguous()
            outer = mm(left, right)
            del left, right
            outer = outer.reshape(nr, c, nc, c).permute(0, 2, 1, 3).reshape(nr, nc, c * c)
            stats['opm_contraction_' + product()] += 1
            return module.linear_out(outer)
        module._opm = forward
    for module in model.modules():
        if isinstance(module, OuterProductMean):
            bind(module)
