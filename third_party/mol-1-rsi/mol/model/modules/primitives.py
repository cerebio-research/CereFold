import math
from functools import partial
from typing import Any, Optional, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from mol.model.triangular.layers import LayerNorm, trunc_normal_init_
from mol.model.utils import chunk_layer, flatten_final_dims, move_final_dim_to_dim, pad_at_dim, reshape_at_dim

class Linear(nn.Linear):

    def __init__(self, in_features: int, out_features: int, bias: bool=True, device: Optional[torch.device]=None, dtype: Optional[torch.dtype]=None, precision: Optional[torch.dtype]=None, initializer: str='default') -> None:
        self.use_bias = bias
        self.precision = precision
        self.initializer = initializer
        super().__init__(in_features=in_features, out_features=out_features, bias=bias, device=device, dtype=dtype)
        self._init_params()

    @torch.no_grad()
    def _init_params(self):
        if self.use_bias:
            nn.init.zeros_(self.bias)
        if self.initializer == 'default':
            trunc_normal_init_(self.weight, scale=1.0)
        elif self.initializer == 'relu':
            trunc_normal_init_(self.weight, scale=2.0)
        elif self.initializer == 'zeros':
            nn.init.zeros_(self.weight)
        else:
            raise ValueError(f'Invalid initializer: {self.initializer}.')

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.precision is not None:
            input_dtype = input.dtype
            with torch.amp.autocast('cuda', enabled=False):
                bias = self.bias.to(dtype=self.precision) if self.bias is not None else None
                return F.linear(input.to(dtype=self.precision), self.weight.to(dtype=self.precision), bias).to(dtype=input_dtype)
        else:
            return F.linear(input, self.weight, self.bias)
LinearNoBias = partial(Linear, bias=False)

class AdaptiveLayerNorm(nn.Module):

    def __init__(self, c_a: int=768, c_s: int=384) -> None:
        super(AdaptiveLayerNorm, self).__init__()
        self.layernorm_a = LayerNorm(c_a, create_scale=False, create_offset=False)
        self.layernorm_s = LayerNorm(c_s, create_offset=False)
        self.linear_s = Linear(in_features=c_s, out_features=c_a, initializer='zeros')
        self.linear_nobias_s = LinearNoBias(in_features=c_s, out_features=c_a, initializer='zeros')

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        a = self.layernorm_a(a)
        s = self.layernorm_s(s)
        a = torch.sigmoid(self.linear_s(s)) * a + self.linear_nobias_s(s)
        return a

class BiasInitLinear(Linear):

    def __init__(self, in_features: int, out_features: int, bias: bool=True, biasinit: float=0.0, **kwargs: Any) -> None:
        super(BiasInitLinear, self).__init__(in_features=in_features, out_features=out_features, bias=bias, **kwargs)
        nn.init.zeros_(tensor=self.weight)
        if bias:
            nn.init.constant_(tensor=self.bias, val=biasinit)

class Transition(nn.Module):

    def __init__(self, c_in: int, n: int) -> None:
        super(Transition, self).__init__()
        self.n = n
        self.c_in = c_in
        self.layernorm1 = LayerNorm(c_in)
        self.linear_no_bias_a = LinearNoBias(in_features=c_in, out_features=n * c_in, initializer='relu')
        self.linear_no_bias_b = LinearNoBias(in_features=c_in, out_features=n * c_in, initializer='relu')
        self.linear_no_bias = LinearNoBias(in_features=n * c_in, out_features=c_in, initializer='zeros')

    def _eval_chunk(self, chunk: torch.Tensor) -> torch.Tensor:
        y = self.layernorm1(chunk)
        a = self.linear_no_bias_a(y)
        a = F.silu(a, True)
        b = self.linear_no_bias_b(y)
        del y
        b *= a
        del a
        return self.linear_no_bias(b)

    def forward(self, x: torch.Tensor, chunk_size: Optional[int]=None) -> torch.Tensor:
        if self.training:
            x = self.layernorm1(x)
            a = self.linear_no_bias_a(x)
            b = self.linear_no_bias_b(x)
            x = self.linear_no_bias(F.silu(a) * b)
            return x
        else:
            other_dims = x.shape[:-1]
            dim_size = x.shape[-1]
            size = x.shape[-2]
            if chunk_size is None:
                chunk_num = 1 if size < 3200 else 8
                x = x.reshape(-1, dim_size)
                chunks = torch.chunk(x, chunk_num, dim=-2)
                outputs = torch.empty((x.shape[0], self.c_in), dtype=x.dtype, device=x.device)
                start = 0
                for chunk in chunks:
                    b = self._eval_chunk(chunk)
                    outputs[start:start + b.shape[0]] = b
                    start += b.shape[0]
                    del b
                return outputs.reshape(*other_dims, self.c_in)
            try:
                normalized_chunk_size = int(chunk_size)
            except (TypeError, ValueError) as exc:
                raise ValueError('chunk_size must be a positive integer or None') from exc
            if isinstance(chunk_size, bool) or normalized_chunk_size != chunk_size or normalized_chunk_size <= 0:
                raise ValueError('chunk_size must be a positive integer or None')
            outputs = torch.empty_like(x)
            for start in range(0, size, normalized_chunk_size):
                end = min(start + normalized_chunk_size, size)
                chunk = x[..., start:end, :]
                b = self._eval_chunk(chunk)
                outputs[..., start:end, :] = b
                del b
            return outputs

def _attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_bias: Optional[torch.Tensor]=None, use_efficient_implementation: bool=True, inplace_safe: bool=False) -> torch.Tensor:
    assert k.shape == v.shape
    input_dtype = q.dtype
    q = q.to(dtype=torch.float32)
    k = k.to(dtype=torch.float32)
    if attn_bias is not None:
        attn_bias = attn_bias.to(dtype=torch.float32)
    if use_efficient_implementation:
        v = v.to(dtype=torch.float32)
        attn_output = F.scaled_dot_product_attention(query=q, key=k, value=v, attn_mask=attn_bias, scale=1.0)
        return attn_output.to(dtype=input_dtype)
    with torch.amp.autocast('cuda', enabled=False):
        k = k.transpose(-1, -2)
        attn_weights = q @ k
        if attn_bias is not None:
            if inplace_safe:
                attn_weights += attn_bias
            else:
                attn_weights = attn_weights + attn_bias
        attn_weights = F.softmax(attn_weights, dim=-1)
    attn_output = attn_weights.to(dtype=input_dtype) @ v
    return attn_output

def rearrange_qk_to_dense_trunk(q: Union[torch.Tensor, list[torch.Tensor]], k: Union[torch.Tensor, list[torch.Tensor]], dim_q: Union[int, list[int]], dim_k: Union[int, list[int]], n_queries: int=32, n_keys: int=128, compute_mask: bool=True) -> tuple[Union[torch.Tensor, list[torch.Tensor]], Union[torch.Tensor, list[torch.Tensor]], dict[str, Any]]:
    assert n_keys >= n_queries
    assert n_queries & 1 == 0
    assert n_keys & 1 == 0

    def basic_checks(x, dim_x):
        if isinstance(x, list):
            x_is_list = True
            assert isinstance(dim_x, list)
        else:
            x_is_list = False
            x = [x]
            dim_x = [dim_x]
        n_x = x[0].size(dim_x[0])
        for i in range(len(dim_x)):
            if dim_x[i] < 0:
                dim_x[i] = len(x[i].shape) + dim_x[i]
            assert x[i].size(dim_x[i]) == n_x
        return (x, dim_x, x_is_list, n_x, len(x))
    (q, dim_q, q_is_list, n, num_q) = basic_checks(q, dim_q)
    (k, dim_k, k_is_list, n_k, num_k) = basic_checks(k, dim_k)
    assert n == n_k
    n_trunks = int(math.ceil(n / n_queries))
    q_pad_length = n_trunks * n_queries - n
    q_new = [pad_at_dim(q[i], dim=dim_q[i], pad_length=(0, q_pad_length)) for i in range(num_q)]
    q_trunked = [reshape_at_dim(q_new[i], dim=dim_q[i], target_shape=(n_trunks, n_queries)) for i in range(num_q)]
    pad_left = (n_keys - n_queries) // 2
    pad_right = int((n_trunks - 1 / 2) * n_queries + n_keys / 2 - n + 1 / 2)
    k_new = [pad_at_dim(k[i], dim=dim_k[i], pad_length=(pad_left, pad_right)) for i in range(num_k)]
    k_trunked = [k_new[i].unfold(dim_k[i], size=n_keys, step=n_queries) for i in range(num_k)]
    k_trunked = [move_final_dim_to_dim(k_trunked[i], dim=dim_k[i] + 1) for i in range(num_k)]
    if compute_mask:
        pad_mask = q[0].new_ones(*(1,) * len(q[0].shape[:-2]), n + q_pad_length, n + pad_left + pad_right, requires_grad=False)
        pad_mask[..., :n, :pad_left] = 0
        pad_mask[..., :n, pad_left + n:] = 0
        pad_mask[..., n:, :] = 0
        concat_split_data = optimized_concat_split(pad_mask, n_queries)
        pad_mask_trunked = concat_split_data.unfold(-1, n_keys, pad_mask.size(-1) + n_queries).transpose(-2, -3).bool()
    else:
        pad_mask_trunked = None
    if not q_is_list:
        q_trunked = q_trunked[0]
    if not k_is_list:
        k_trunked = k_trunked[0]
    padding_info = {'mask_trunked': pad_mask_trunked, 'q_pad': q_pad_length, 'k_pad_left': pad_left, 'k_pad_right': pad_right}
    return (q_trunked, k_trunked, padding_info)

def optimized_concat_split(attn_bias: torch.Tensor, n_queries: int) -> torch.Tensor:
    D = attn_bias.size(-2)
    E = attn_bias.size(-1)
    assert D % n_queries == 0
    num_splits = D // n_queries
    reshaped = attn_bias.reshape(*attn_bias.shape[:-2], num_splits, n_queries, E)
    permuted = reshaped.permute(*range(reshaped.dim() - 3), -2, -3, -1)
    output = permuted.reshape(*attn_bias.shape[:-2], n_queries, num_splits * E)
    return output

def rearrange_to_dense_trunk(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, n_queries: int, n_keys: int, attn_bias: Optional[torch.Tensor]=None, inf: float=10000000000.0) -> tuple[Union[torch.Tensor, int]]:
    assert n_keys >= n_queries
    assert n_queries & 1 == 0
    assert n_keys & 1 == 0
    (n, d) = q.shape[-2:]
    (q_trunked, kv_trunked, padding_info) = rearrange_qk_to_dense_trunk(q=q, k=[k, v], dim_q=-2, dim_k=[-2, -2], n_queries=n_queries, n_keys=n_keys, compute_mask=False)
    (q_pad_length, pad_left, pad_right) = (padding_info['q_pad'], padding_info['k_pad_left'], padding_info['k_pad_right'])
    if attn_bias is None:
        attn_bias = q.new_zeros(*(1,) * len(q.shape[:-2]), n + q_pad_length, n + pad_left + pad_right)
        attn_bias[..., :n, 0:pad_left] = -inf
        attn_bias[..., :n, pad_left + n:] = -inf
        attn_bias[..., n:, :] = -inf
    else:
        attn_bias = F.pad(attn_bias, (pad_left, pad_right, 0, q_pad_length), value=-inf)
    concat_split_data = optimized_concat_split(attn_bias, n_queries)
    attn_bias_trunked = concat_split_data.unfold(-1, n_keys, attn_bias.shape[-1] + n_queries).transpose(-2, -3)
    return (q_trunked, kv_trunked[0], kv_trunked[1], attn_bias_trunked, q_pad_length)

def _local_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, n_queries: int, n_keys: int, attn_bias: Optional[torch.Tensor]=None, trunked_attn_bias: Optional[torch.Tensor]=None, inf: float=10000000000.0, use_efficient_implementation: bool=True, inplace_safe: bool=False, chunk_size: Optional[int]=None) -> torch.Tensor:
    assert q.shape == k.shape == v.shape
    (q_trunked, k_trunked, v_trunked, attn_bias_trunked, q_pad_length) = rearrange_to_dense_trunk(q=q, k=k, v=v, n_queries=n_queries, n_keys=n_keys, attn_bias=attn_bias, inf=inf)
    if trunked_attn_bias is not None:
        attn_bias_trunked = attn_bias_trunked + trunked_attn_bias
    if chunk_size is not None:
        attn_inputs = {'q': q_trunked, 'k': k_trunked, 'v': v_trunked, 'attn_bias': attn_bias_trunked}
        out = chunk_layer(partial(_attention, use_efficient_implementation=use_efficient_implementation, inplace_safe=inplace_safe), attn_inputs, chunk_size=chunk_size, no_batch_dims=len(attn_bias_trunked.shape[:-2]), _out=None)
    else:
        out = _attention(q=q_trunked, k=k_trunked, v=v_trunked, attn_bias=attn_bias_trunked, use_efficient_implementation=use_efficient_implementation, inplace_safe=inplace_safe)
    out = out.reshape(*out.shape[:-3], -1, out.shape[-1])
    if q_pad_length > 0:
        out = out[..., :-q_pad_length, :]
    return out

def create_local_attn_bias(n: int, n_queries: int, n_keys: int, inf: float=10000000000.0, device: torch.device=None) -> torch.Tensor:
    n_trunks = int(math.ceil(n / n_queries))
    padded_n = n_trunks * n_queries
    attn_mask = torch.zeros(padded_n, padded_n, device=device)
    for block_index in range(0, n_trunks):
        i = block_index * n_queries
        j1 = max(0, n_queries * block_index - (n_keys - n_queries) // 2)
        j2 = n_queries * block_index + (n_queries + n_keys) // 2
        attn_mask[i:i + n_queries, j1:j2] = 1.0
    attn_bias = (1 - attn_mask) * -inf
    return attn_bias.to(device=device)[:n, :n]

class Attention(nn.Module):

    def __init__(self, c_q: int, c_k: int, c_v: int, c_hidden: int, num_heads: int, gating: bool=True, q_linear_bias: bool=True, local_attention_method: str='global_attention_with_bias', use_efficient_implementation: bool=True, zero_init: bool=True) -> None:
        super(Attention, self).__init__()
        self.c_q = c_q
        self.c_k = c_k
        self.c_v = c_v
        self.c_hidden = c_hidden
        self.num_heads = num_heads
        self.gating = gating
        self.local_attention_method = local_attention_method
        self.use_efficient_implementation = use_efficient_implementation
        if q_linear_bias:
            self.linear_q = Linear(in_features=self.c_q, out_features=self.c_hidden * self.num_heads)
        else:
            self.linear_q = LinearNoBias(self.c_q, self.c_hidden * self.num_heads)
        self.linear_k = LinearNoBias(self.c_k, self.c_hidden * self.num_heads)
        self.linear_v = LinearNoBias(self.c_v, self.c_hidden * self.num_heads)
        self.linear_o = LinearNoBias(self.c_hidden * self.num_heads, self.c_q)
        self.linear_g = None
        if self.gating:
            self.linear_g = LinearNoBias(self.c_q, self.c_hidden * self.num_heads, initializer='zeros')
            self.sigmoid = nn.Sigmoid()
        self.zero_init = zero_init
        if self.zero_init:
            nn.init.zeros_(self.linear_o.weight)

    def _prep_qkv(self, q_x: torch.Tensor, kv_x: torch.Tensor, apply_scale: bool=True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q = self.linear_q(q_x)
        k = self.linear_k(kv_x)
        v = self.linear_v(kv_x)
        q = q.view(q.shape[:-1] + (self.num_heads, -1))
        k = k.view(k.shape[:-1] + (self.num_heads, -1))
        v = v.view(v.shape[:-1] + (self.num_heads, -1))
        q = q.transpose(-2, -3)
        k = k.transpose(-2, -3)
        v = v.transpose(-2, -3)
        if apply_scale:
            q = q / math.sqrt(self.c_hidden)
        return (q, k, v)

    def _wrap_up(self, o: torch.Tensor, q_x: torch.Tensor) -> torch.Tensor:
        if self.linear_g is not None:
            g = self.sigmoid(self.linear_g(q_x))
            g = g.view(g.shape[:-1] + (self.num_heads, -1))
            o = o * g
        o = flatten_final_dims(o, num_dims=2)
        o = self.linear_o(o)
        return o

    def forward(self, q_x: torch.Tensor, kv_x: torch.Tensor, attn_bias: Optional[torch.Tensor]=None, trunked_attn_bias: Optional[torch.Tensor]=None, n_queries: Optional[int]=None, n_keys: Optional[int]=None, inf: Optional[float]=10000000000.0, inplace_safe: bool=False, chunk_size: Optional[int]=None) -> torch.Tensor:
        (q, k, v) = self._prep_qkv(q_x=q_x, kv_x=kv_x, apply_scale=True)
        if attn_bias is not None:
            if len(attn_bias.shape) != len(q.shape):
                attn_bias = attn_bias.unsqueeze(dim=-3)
        if trunked_attn_bias is not None:
            if len(trunked_attn_bias.shape) != len(q.shape) + 1:
                trunked_attn_bias = trunked_attn_bias.unsqueeze(dim=-4)
        if n_queries and n_keys:
            if self.local_attention_method == 'global_attention_with_bias':
                local_attn_bias = create_local_attn_bias(q.shape[-2], n_queries, n_keys, inf=inf, device=q.device)
                local_attn_bias = local_attn_bias.reshape((1,) * len(q.shape[:-2]) + local_attn_bias.shape)
                if attn_bias is not None:
                    if inplace_safe:
                        local_attn_bias += attn_bias
                    else:
                        local_attn_bias = local_attn_bias + attn_bias
                o = _attention(q=q, k=k, v=v, attn_bias=local_attn_bias, use_efficient_implementation=self.use_efficient_implementation, inplace_safe=inplace_safe)
            elif self.local_attention_method == 'local_cross_attention':
                o = _local_attention(q=q, k=k, v=v, n_queries=n_queries, n_keys=n_keys, attn_bias=attn_bias, trunked_attn_bias=trunked_attn_bias, inf=inf, use_efficient_implementation=self.use_efficient_implementation, inplace_safe=inplace_safe, chunk_size=chunk_size)
            else:
                raise ValueError(f'Invalid local attention method: {self.local_attention_method}')
        else:
            o = _attention(q=q, k=k, v=v, attn_bias=attn_bias, use_efficient_implementation=self.use_efficient_implementation, inplace_safe=inplace_safe)
        o = o.transpose(-2, -3)
        o = self._wrap_up(o, q_x)
        return o

def gather_pair_embedding_in_dense_trunk(x: torch.Tensor, idx_q: torch.Tensor, idx_k: torch.Tensor) -> torch.Tensor:
    idx_q = idx_q.long()
    idx_k = idx_k.long()
    assert len(idx_q.shape) == len(idx_k.shape) == 2
    (N_b, N_q) = idx_q.shape
    N_k = idx_k.shape[1]
    idx_q_expanded = idx_q.unsqueeze(-1).expand(-1, -1, N_k)
    idx_k_expanded = idx_k.unsqueeze(1).expand(-1, N_q, -1)
    y = x[..., idx_q_expanded, idx_k_expanded, :]
    return y

def broadcast_token_to_local_atom_pair(z_token: torch.Tensor, atom_to_token_idx: torch.Tensor, n_queries: int, n_keys: int, compute_mask: bool=True) -> torch.Tensor:
    (atom_to_token_idx_q, atom_to_token_idx_k, pad_info) = rearrange_qk_to_dense_trunk(atom_to_token_idx, atom_to_token_idx, dim_q=-1, dim_k=-1, n_queries=n_queries, n_keys=n_keys, compute_mask=compute_mask)
    z_gathered_blocked = gather_pair_embedding_in_dense_trunk(z_token, idx_q=atom_to_token_idx_q, idx_k=atom_to_token_idx_k)
    return (z_gathered_blocked, pad_info)

def drop_path(x: torch.Tensor, drop_prob: float=0.0, training: bool=False, scale_by_keep: bool=True) -> torch.Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0 and scale_by_keep:
        random_tensor.div_(keep_prob)
    return x * random_tensor

class DropPath(nn.Module):

    def __init__(self, drop_prob: float=0.0, scale_by_keep: bool=True):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.drop_prob, self.training, self.scale_by_keep)

    def extra_repr(self):
        return f'drop_prob={round(self.drop_prob, 3):0.3f}'
