from typing import Optional
import torch
import os as _os
try:
    if _os.environ.get('PROTENIX_DET_SCATTER', '1') == '1':
        from protenix.utils import det_segment_reduce as _det
        _DET_SCATTER = True
    else:
        _DET_SCATTER = False
except Exception:
    _DET_SCATTER = False

def broadcast(src: torch.Tensor, other: torch.Tensor, dim: int) -> torch.Tensor:
    if dim < 0:
        dim = other.dim() + dim
    if src.dim() == 1:
        for _ in range(0, dim):
            src = src.unsqueeze(0)
    for _ in range(src.dim(), other.dim()):
        src = src.unsqueeze(-1)
    src = src.expand(other.size())
    return src

def scatter_sum(src: torch.Tensor, index: torch.Tensor, dim: int=-1, out: Optional[torch.Tensor]=None, dim_size: Optional[int]=None) -> torch.Tensor:
    index = broadcast(index, src, dim)
    if out is None:
        size = list(src.size())
        if dim_size is not None:
            size[dim] = dim_size
        elif index.numel() == 0:
            size[dim] = 0
        else:
            size[dim] = int(index.max()) + 1
        out = torch.zeros(size, dtype=src.dtype, device=src.device)
        return out.scatter_add_(dim, index, src)
    else:
        return out.scatter_add_(dim, index, src)

def scatter_add(src: torch.Tensor, index: torch.Tensor, dim: int=-1, out: Optional[torch.Tensor]=None, dim_size: Optional[int]=None) -> torch.Tensor:
    return scatter_sum(src, index, dim, out, dim_size)

def scatter_mul(src: torch.Tensor, index: torch.Tensor, dim: int=-1, out: Optional[torch.Tensor]=None, dim_size: Optional[int]=None) -> torch.Tensor:
    return torch.ops.torch_scatter.scatter_mul(src, index, dim, out, dim_size)

def scatter_mean(src: torch.Tensor, index: torch.Tensor, dim: int=-1, out: Optional[torch.Tensor]=None, dim_size: Optional[int]=None) -> torch.Tensor:
    out = scatter_sum(src, index, dim, out, dim_size)
    dim_size = out.size(dim)
    index_dim = dim
    if index_dim < 0:
        index_dim = index_dim + src.dim()
    if index.dim() <= index_dim:
        index_dim = index.dim() - 1
    ones = torch.ones(index.size(), dtype=src.dtype, device=src.device)
    count = scatter_sum(ones, index, index_dim, None, dim_size)
    count[count < 1] = 1
    count = broadcast(count, out, dim)
    if out.is_floating_point():
        out.true_divide_(count)
    else:
        out.div_(count, rounding_mode='floor')
    return out

def scatter_min(src: torch.Tensor, index: torch.Tensor, dim: int=-1, out: Optional[torch.Tensor]=None, dim_size: Optional[int]=None) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.torch_scatter.scatter_min(src, index, dim, out, dim_size)

def scatter_max(src: torch.Tensor, index: torch.Tensor, dim: int=-1, out: Optional[torch.Tensor]=None, dim_size: Optional[int]=None) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.torch_scatter.scatter_max(src, index, dim, out, dim_size)

def scatter(src: torch.Tensor, index: torch.Tensor, dim: int=-1, out: Optional[torch.Tensor]=None, dim_size: Optional[int]=None, reduce: str='sum') -> torch.Tensor:
    if _DET_SCATTER and src.is_floating_point() and (reduce in ('sum', 'add', 'mean')) and (out is None):
        d = dim + src.dim() if dim < 0 else dim
        if d == src.dim() - 2 and index.shape[-1] == src.shape[-2]:
            return _det.protenix_scatter(src, index, dim, out, dim_size, reduce, _stock=_scatter_stock)
    return _scatter_stock(src, index, dim, out, dim_size, reduce)

def _scatter_stock(src: torch.Tensor, index: torch.Tensor, dim: int=-1, out: Optional[torch.Tensor]=None, dim_size: Optional[int]=None, reduce: str='sum') -> torch.Tensor:
    if reduce == 'sum' or reduce == 'add':
        return scatter_sum(src, index, dim, out, dim_size)
    if reduce == 'mul':
        return scatter_mul(src, index, dim, out, dim_size)
    elif reduce == 'mean':
        return scatter_mean(src, index, dim, out, dim_size)
    elif reduce == 'min':
        return scatter_min(src, index, dim, out, dim_size)[0]
    elif reduce == 'max':
        return scatter_max(src, index, dim, out, dim_size)[0]
    else:
        raise ValueError
