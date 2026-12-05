import functools
import importlib
import logging
import math
import os
from functools import partial, partialmethod
from typing import Callable, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import truncnorm
from mol.model.utils import chunk_layer, flatten_final_dims, is_fp16_enabled, permute_final_dims
logger = logging.getLogger(__name__)
fastln_is_installed = os.getenv('LAYERNORM_TYPE', 'fast_layernorm') == 'fast_layernorm'
if fastln_is_installed:
    from mol.model.layer_norm.layer_norm import FusedLayerNorm

@functools.lru_cache(maxsize=1)
def cuequivariance_is_available() -> bool:
    try:
        importlib.import_module('cuequivariance_torch.primitives.triangle')
        importlib.import_module('cuequivariance_ops_torch.triangle_multiplicative_update')
    except Exception:
        return False
    return True

def resolve_auto_kernel(setting: str, device: torch.device) -> str:
    if device.type == 'cuda':
        if cuequivariance_is_available():
            return 'cuequivariance'
        logger.info('%s=auto resolved to torch: cuEquivariance is not importable. Install the GPU extra for the fused kernels.', setting)
        return 'torch'
    if device.type not in ('cpu', 'mps'):
        raise ValueError(f'{setting}=auto cannot resolve a backend for device {device!r}. Choose a backend explicitly.')
    return 'torch'

def _prod(nums: Union[List[int], Tuple[int, ...], torch.Size]) -> int:
    out = 1
    for n in nums:
        out = out * n
    return out

def _calculate_fan(linear_weight_shape: Union[torch.Size, Tuple[int, ...]], fan: str='fan_in') -> Union[int, float]:
    (fan_out, fan_in) = linear_weight_shape
    if fan == 'fan_in':
        f = fan_in
    elif fan == 'fan_out':
        f = fan_out
    elif fan == 'fan_avg':
        f = (fan_in + fan_out) / 2
    else:
        raise ValueError('Invalid fan option')
    return f

def trunc_normal_init_(weights: torch.Tensor, scale: float=1.0, fan: str='fan_in') -> None:
    shape = weights.shape
    f = _calculate_fan(shape, fan)
    scale = scale / max(1, f)
    a = -2
    b = 2
    std = math.sqrt(scale) / truncnorm.std(a=a, b=b, loc=0, scale=1)
    size = _prod(shape)
    samples = truncnorm.rvs(a=a, b=b, loc=0, scale=std, size=size)
    samples = np.reshape(samples, shape)
    with torch.no_grad():
        weights.copy_(torch.tensor(samples, device=weights.device))

def lecun_normal_init_(weights: torch.Tensor) -> None:
    trunc_normal_init_(weights, scale=1.0)

def he_normal_init_(weights: torch.Tensor) -> None:
    trunc_normal_init_(weights, scale=2.0)

def glorot_uniform_init_(weights: torch.Tensor) -> None:
    nn.init.xavier_uniform_(weights, gain=1)

def final_init_(weights: torch.Tensor) -> None:
    with torch.no_grad():
        weights.fill_(0.0)

def gating_init_(weights: torch.Tensor) -> None:
    with torch.no_grad():
        weights.fill_(0.0)

def normal_init_(weights: torch.Tensor) -> None:
    torch.nn.init.kaiming_normal_(weights, nonlinearity='linear')

class OpenfoldLinear(nn.Linear):

    def __init__(self, in_dim: int, out_dim: int, bias: bool=True, init: str='default', init_fn: Optional[Callable[[torch.Tensor, Optional[torch.Tensor]], None]]=None, precision: Optional[torch.dtype]=None):
        super(OpenfoldLinear, self).__init__(in_dim, out_dim, bias=bias)
        if bias:
            with torch.no_grad():
                self.bias.fill_(0)
        with torch.no_grad():
            if init_fn is not None:
                init_fn(self.weight, self.bias)
            elif init == 'default':
                lecun_normal_init_(self.weight)
            elif init == 'relu':
                he_normal_init_(self.weight)
            elif init == 'glorot':
                glorot_uniform_init_(self.weight)
            elif init == 'gating':
                gating_init_(self.weight)
                if bias:
                    self.bias.fill_(1.0)
            elif init == 'normal':
                normal_init_(self.weight)
            elif init == 'final':
                final_init_(self.weight)
            else:
                raise ValueError('Invalid init string.')
        self.precision = precision

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        d = input.dtype
        if self.precision is not None:
            with torch.amp.autocast('cuda', enabled=False):
                bias = self.bias.to(dtype=self.precision) if self.bias is not None else None
                return nn.functional.linear(input.to(dtype=self.precision), self.weight.to(dtype=self.precision), bias).to(dtype=d)
        if d is torch.bfloat16:
            with torch.amp.autocast('cuda', enabled=False):
                bias = self.bias.to(dtype=d) if self.bias is not None else None
                return nn.functional.linear(input, self.weight.to(dtype=d), bias)
        return nn.functional.linear(input, self.weight, self.bias)

class OpenFoldLayerNorm(nn.Module):
    _MAX_NUMEL = 2 ** 31 - 1

    def __init__(self, c_in: int, create_scale: bool=True, create_offset: bool=True, eps: float=1e-05) -> None:
        super(OpenFoldLayerNorm, self).__init__()
        self.c_in = (c_in,)
        self.create_scale = create_scale
        self.create_offset = create_offset
        self.eps = eps
        if self.create_scale:
            self.weight = nn.Parameter(torch.ones(c_in))
        else:
            self.register_parameter('weight', None)
        if self.create_offset:
            self.bias = nn.Parameter(torch.zeros(c_in))
        else:
            self.register_parameter('bias', None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.numel() > self._MAX_NUMEL:
            rows = x.reshape(-1, self.c_in[0])
            chunk_rows = max(1, self._MAX_NUMEL // self.c_in[0])
            if torch.is_grad_enabled():
                return torch.cat([self._forward(chunk) for chunk in rows.split(chunk_rows)], dim=0).reshape(x.shape)
            output = torch.empty_like(rows)
            for start in range(0, rows.shape[0], chunk_rows):
                output[start:start + chunk_rows] = self._forward(rows[start:start + chunk_rows])
            return output.reshape(x.shape)
        return self._forward(x)

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        d = x.dtype
        if d is torch.bfloat16:
            with torch.amp.autocast('cuda', enabled=False):
                out = nn.functional.layer_norm(x, self.c_in, self.weight.to(dtype=d) if self.weight is not None else None, self.bias.to(dtype=d) if self.bias is not None else None, self.eps)
        else:
            out = nn.functional.layer_norm(x, self.c_in, self.weight, self.bias, self.eps)
        return out

def LayerNorm(c_in: int, create_scale: bool=True, create_offset: bool=True, eps: float=1e-05) -> nn.Module:
    if fastln_is_installed:
        return FusedLayerNorm(c_in, create_scale=create_scale, create_offset=create_offset, eps=eps)
    return OpenFoldLayerNorm(c_in, create_scale, create_offset, eps)

@torch.jit.ignore
def softmax_no_cast(t: torch.Tensor, dim: int=-1) -> torch.Tensor:
    d = t.dtype
    if d is torch.bfloat16:
        with torch.amp.autocast('cuda', enabled=False):
            s = torch.nn.functional.softmax(t, dim=dim)
    else:
        s = torch.nn.functional.softmax(t, dim=dim)
    return s

def _attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, biases: List[torch.Tensor]) -> torch.Tensor:
    key = permute_final_dims(key, (1, 0))
    a = torch.matmul(query, key)
    for b in biases:
        a += b
    a = softmax_no_cast(a, -1)
    a = torch.matmul(a, value)
    return a

class Attention(nn.Module):

    def __init__(self, c_q: int, c_k: int, c_v: int, c_hidden: int, no_heads: int, gating: bool=True) -> None:
        super(Attention, self).__init__()
        self.c_q = c_q
        self.c_k = c_k
        self.c_v = c_v
        self.c_hidden = c_hidden
        self.no_heads = no_heads
        self.gating = gating
        self.linear_q = OpenfoldLinear(self.c_q, self.c_hidden * self.no_heads, bias=False)
        self.linear_k = OpenfoldLinear(self.c_k, self.c_hidden * self.no_heads, bias=False)
        self.linear_v = OpenfoldLinear(self.c_v, self.c_hidden * self.no_heads, bias=False)
        self.linear_o = OpenfoldLinear(self.c_hidden * self.no_heads, self.c_q, bias=False, init='final')
        self.linear_g = None
        if self.gating:
            self.linear_g = OpenfoldLinear(self.c_q, self.c_hidden * self.no_heads, bias=False, init='gating')
        self.sigmoid = nn.Sigmoid()

    def _prep_qkv(self, q_x: torch.Tensor, kv_x: torch.Tensor, apply_scale: bool=True) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q = self.linear_q(q_x)
        k = self.linear_k(kv_x)
        v = self.linear_v(kv_x)
        q = q.view(q.shape[:-1] + (self.no_heads, -1))
        k = k.view(k.shape[:-1] + (self.no_heads, -1))
        v = v.view(v.shape[:-1] + (self.no_heads, -1))
        q = q.transpose(-2, -3)
        k = k.transpose(-2, -3)
        v = v.transpose(-2, -3)
        if apply_scale:
            q /= math.sqrt(self.c_hidden)
        return (q, k, v)

    def _wrap_up(self, o: torch.Tensor, q_x: torch.Tensor) -> torch.Tensor:
        if self.linear_g is not None:
            g = self.sigmoid(self.linear_g(q_x))
            g = g.view(g.shape[:-1] + (self.no_heads, -1))
            o = o * g
        o = flatten_final_dims(o, 2)
        o = self.linear_o(o)
        return o

    def forward(self, q_x: torch.Tensor, kv_x: torch.Tensor, biases: Optional[List[torch.Tensor]]=None, triangle_attention: str='torch') -> torch.Tensor:
        assert triangle_attention in ['torch', 'triattention', 'cuequivariance']
        if biases is None:
            biases = []
        (q, k, v) = self._prep_qkv(q_x, kv_x, apply_scale=triangle_attention in ['torch', 'triattention'])
        if q.shape[-2] <= 16:
            triangle_attention = 'torch'
        if triangle_attention == 'triattention':
            o = _tri_attention(q, k, v, biases)
        elif triangle_attention == 'cuequivariance':
            scale = 1.0 / math.sqrt(self.c_hidden)
            o = cuequivariance_triangular_attn(q, k, v, biases[1].float(), (biases[0] == 0).bool(), scale)
            o = o.transpose(-2, -3)
        else:
            o = _attention(q, k, v, biases)
            o = o.transpose(-2, -3)
        o = self._wrap_up(o, q_x)
        return o

@torch.jit.ignore
def _tri_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, biases: List[torch.Tensor]) -> torch.Tensor:
    from mol.model.tri_attention.op import TriAttentionFunction

    def reshape_dims(x: torch.Tensor) -> torch.Tensor:
        no_batch_dims = len(x.shape[:-3])
        if no_batch_dims < 2:
            return x.reshape(*(1,) * (2 - no_batch_dims) + x.shape)
        if no_batch_dims > 2:
            return x.reshape(*(x.shape[0], -1) + x.shape[-3:])
        return x
    q = q.transpose(-2, -3)
    k = k.transpose(-2, -3)
    v = v.transpose(-2, -3)
    orig_shape = q.shape
    if len(orig_shape[:-3]) != 2:
        q = reshape_dims(q)
        k = reshape_dims(k)
        v = reshape_dims(v)
        biases = [reshape_dims(b) for b in biases]
    o = TriAttentionFunction.apply(q, k, v, biases[0], biases[1])
    o = o.reshape(orig_shape)
    return o

def cuequivariance_triangular_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor, mask: torch.Tensor, scale: float) -> torch.Tensor:
    from cuequivariance_torch.primitives.triangle import triangle_attention
    output = triangle_attention(q, k, v, bias, mask=mask, scale=scale, return_aux=False)
    if not isinstance(output, torch.Tensor):
        raise TypeError(f'cuEquivariance triangle_attention(return_aux=False) returned {type(output).__name__}, expected Tensor')
    if output.shape == q.shape:
        return output
    if q.ndim == 4 and output.shape == (1, *q.shape):
        return output.squeeze(0)
    raise RuntimeError(f'cuEquivariance triangle_attention returned an unexpected shape: expected {tuple(q.shape)}, got {tuple(output.shape)}')

class Dropout(nn.Module):

    def __init__(self, r: float, batch_dim: Union[int, List[int]]):
        super(Dropout, self).__init__()
        self.r = r
        if type(batch_dim) == int:
            batch_dim = [batch_dim]
        self.batch_dim = batch_dim
        self.dropout = nn.Dropout(self.r)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = list(x.shape)
        if self.batch_dim is not None:
            for bd in self.batch_dim:
                shape[bd] = 1
        mask = x.new_ones(shape)
        mask = self.dropout(mask)
        x = x * mask
        return x

class DropoutRowwise(Dropout):
    __init__ = partialmethod(Dropout.__init__, batch_dim=-3)

class DropoutColumnwise(Dropout):
    __init__ = partialmethod(Dropout.__init__, batch_dim=-2)

class OuterProductMean(nn.Module):

    def __init__(self, c_m: int, c_z: int, c_hidden: int, eps: float=0.001) -> None:
        super(OuterProductMean, self).__init__()
        self.c_m = c_m
        self.c_z = c_z
        self.c_hidden = c_hidden
        self.eps = eps
        self.layer_norm = LayerNorm(c_m)
        self.linear_1 = OpenfoldLinear(c_m, c_hidden, bias=False)
        self.linear_2 = OpenfoldLinear(c_m, c_hidden, bias=False)
        self.linear_out = OpenfoldLinear(c_hidden ** 2, c_z, init='final')

    def _opm(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        outer = torch.einsum('...bac,...dae->...bdce', a, b)
        outer = outer.reshape(outer.shape[:-2] + (-1,))
        outer = self.linear_out(outer)
        return outer

    @torch.jit.ignore
    def _chunk(self, a: torch.Tensor, b: torch.Tensor, chunk_size: int) -> torch.Tensor:
        a_reshape = a.reshape((-1,) + a.shape[-3:])
        b_reshape = b.reshape((-1,) + b.shape[-3:])
        out = []
        for (a_prime, b_prime) in zip(a_reshape, b_reshape):
            outer = chunk_layer(partial(self._opm, b=b_prime), {'a': a_prime}, chunk_size=chunk_size, no_batch_dims=1)
            out.append(outer)
        if len(out) == 1:
            outer = out[0].unsqueeze(0)
        else:
            outer = torch.stack(out, dim=0)
        outer = outer.reshape(a.shape[:-3] + outer.shape[1:])
        return outer

    def _forward(self, m: torch.Tensor, mask: Optional[torch.Tensor]=None, chunk_size: Optional[int]=None, inplace_safe: bool=False) -> torch.Tensor:
        if mask is None:
            mask = m.new_ones(m.shape[:-1])
        ln = self.layer_norm(m)
        mask = mask.unsqueeze(-1)
        a = self.linear_1(ln)
        a = a * mask
        b = self.linear_2(ln)
        b = b * mask
        del ln
        a = a.transpose(-2, -3)
        b = b.transpose(-2, -3)
        if chunk_size is not None:
            outer = self._chunk(a, b, chunk_size)
        else:
            outer = self._opm(a, b)
        norm = torch.einsum('...abc,...adc->...bdc', mask, mask)
        norm = norm + self.eps
        if inplace_safe:
            outer /= norm
        else:
            outer = outer / norm
        return outer

    def forward(self, m: torch.Tensor, mask: Optional[torch.Tensor]=None, chunk_size: Optional[int]=None, inplace_safe: bool=False) -> torch.Tensor:
        if is_fp16_enabled():
            with torch.amp.autocast('cuda', enabled=False):
                return self._forward(m.float(), mask, chunk_size, inplace_safe)
        else:
            return self._forward(m, mask, chunk_size, inplace_safe)
