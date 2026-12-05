from functools import partial
from typing import Any, Callable, List, Optional, Sequence, Tuple, Union
import numpy as np
import optree
import torch
import torch.nn as nn
from scipy.spatial.transform import Rotation
from protenix.utils.scatter_utils import scatter

def centre_random_augmentation(x_input_coords: torch.Tensor, N_sample: int=1, s_trans: float=1.0, centre_only: bool=False, mask: Optional[torch.Tensor]=None, eps: float=1e-12) -> torch.Tensor:
    N_atom = x_input_coords.size(-2)
    device = x_input_coords.device
    if mask is None:
        x_input_coords = x_input_coords - torch.mean(input=x_input_coords, dim=-2, keepdim=True)
    else:
        center = (x_input_coords * mask.unsqueeze(dim=-1)).sum(dim=-2) / (mask.sum(dim=-1) + eps)
        x_input_coords = x_input_coords - center.unsqueeze(dim=-2)
    x_input_coords = expand_at_dim(x_input_coords, dim=-3, n=N_sample)
    if centre_only:
        return x_input_coords
    N_augment = torch.numel(x_input_coords[..., 0, 0])
    batch_size_shape = x_input_coords.shape[:-3]
    rot_matrix_random = uniform_random_rotation(N_sample=N_augment).to(device).reshape(*batch_size_shape, N_sample, 3, 3).detach()
    trans_random = s_trans * torch.randn(size=(*batch_size_shape, N_sample, 3), device=device)
    x_augment_coords = rot_vec_mul(r=expand_at_dim(rot_matrix_random, dim=-3, n=N_atom), t=x_input_coords) + trans_random[..., None, :]
    if mask is not None:
        x_augment_coords = x_augment_coords * mask[..., None, :, None]
    return x_augment_coords

def uniform_random_rotation(N_sample: int=1) -> torch.Tensor:
    rotation = Rotation.random(num=N_sample)
    rot_matrix = torch.from_numpy(rotation.as_matrix()).float()
    return rot_matrix

def rot_vec_mul(r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    if t.dtype != torch.float32:
        t = t.to(dtype=torch.float32)
    if r.dtype != torch.float32:
        r = r.to(dtype=torch.float32)
    (x, y, z) = torch.unbind(input=t, dim=-1)
    return torch.stack(tensors=[r[..., 0, 0] * x + r[..., 0, 1] * y + r[..., 0, 2] * z, r[..., 1, 0] * x + r[..., 1, 1] * y + r[..., 1, 2] * z, r[..., 2, 0] * x + r[..., 2, 1] * y + r[..., 2, 2] * z], dim=-1)

def permute_final_dims(tensor: torch.Tensor, inds: list[int]) -> torch.Tensor:
    zero_index = -1 * len(inds)
    first_inds = list(range(len(tensor.shape[:zero_index])))
    return tensor.permute(first_inds + [zero_index + i for i in inds])

def flatten_final_dims(t: torch.Tensor, num_dims: int) -> torch.Tensor:
    return t.reshape(shape=t.shape[:-num_dims] + (-1,))

def one_hot(x: torch.Tensor, lower_bins: torch.Tensor, upper_bins: torch.Tensor) -> torch.Tensor:
    dgram = (x[..., None] > lower_bins) * (x[..., None] < upper_bins).float()
    return dgram

def batched_gather(data: torch.Tensor, inds: torch.Tensor, dim: int=0, no_batch_dims: int=0) -> torch.Tensor:
    if len(inds.shape) == 1 and no_batch_dims == 0 and (dim == 0):
        return data[inds]
    ranges = []
    for (i, s) in enumerate(data.shape[:no_batch_dims]):
        r = torch.arange(s)
        r = r.view(*(*(1,) * i, -1, *(1,) * (len(inds.shape) - i - 1)))
        ranges.append(r)
    remaining_dims = [slice(None) for _ in range(len(data.shape) - no_batch_dims)]
    remaining_dims[dim - no_batch_dims if dim >= 0 else dim] = inds
    ranges.extend(remaining_dims)
    return data[ranges]

def broadcast_token_to_atom(x_token: torch.Tensor, atom_to_token_idx: torch.Tensor) -> torch.Tensor:
    if len(atom_to_token_idx.shape) == 1:
        return x_token[..., atom_to_token_idx, :]
    else:
        assert atom_to_token_idx.shape[:-1] == x_token.shape[:-2]
    return batched_gather(data=x_token, inds=atom_to_token_idx, dim=-2, no_batch_dims=len(x_token.shape[:-2]))

def aggregate_atom_to_token(x_atom: torch.Tensor, atom_to_token_idx: torch.Tensor, n_token: Optional[int]=None, reduce: str='mean') -> torch.Tensor:
    out = scatter(src=x_atom, index=atom_to_token_idx, dim=-2, dim_size=n_token, reduce=reduce)
    return out

def sample_indices(n: int, device: torch.device=torch.device('cpu'), lower_bound: int=1, strategy: str='random') -> torch.Tensor:
    assert strategy in ['random', 'topk']
    sample_size = torch.randint(low=min(lower_bound, n), high=n + 1, size=(1,)).item()
    if strategy == 'random':
        indices = torch.randperm(n=n, device=device)[:sample_size]
    if strategy == 'topk':
        indices = torch.arange(sample_size, device=device)
    return indices

def sample_msa_feature_dict_random_without_replacement(feat_dict: dict[str, torch.Tensor], dim_dict: dict[str, int], cutoff: int=512, lower_bound: int=1, strategy: str='random') -> dict[str, torch.Tensor]:
    msa_len = feat_dict['msa'].size(dim=dim_dict['msa'])
    indices = sample_indices(n=msa_len, device=feat_dict['msa'].device, lower_bound=lower_bound, strategy=strategy)
    if cutoff > 0:
        indices = indices[:cutoff]
    msa_feat_dict = {feat_name: torch.index_select(input=feat_dict[feat_name], dim=dim, index=indices) for (feat_name, dim) in dim_dict.items()}
    return msa_feat_dict

def expand_at_dim(x: torch.Tensor, dim: int, n: int) -> torch.Tensor:
    x = x.unsqueeze(dim=dim)
    if dim < 0:
        dim = x.dim() + dim
    before_shape = x.shape[:dim]
    after_shape = x.shape[dim + 1:]
    return x.expand(*before_shape, n, *after_shape)

def pad_at_dim(x: torch.Tensor, dim: int, pad_length: Union[tuple[int], list[int]], value: float=0) -> torch.Tensor:
    n_dim = len(x.shape)
    if dim < 0:
        dim = n_dim + dim
    pad = (pad_length[0], pad_length[1])
    if pad == (0, 0):
        return x
    k = n_dim - (dim + 1)
    if k > 0:
        pad_skip = (0, 0) * k
        pad = (*pad_skip, *pad)
    return nn.functional.pad(x, pad=pad, value=value)

def reshape_at_dim(x: torch.Tensor, dim: int, target_shape: Union[tuple[int], list[int]]) -> torch.Tensor:
    n_dim = len(x.shape)
    if dim < 0:
        dim = n_dim + dim
    target_shape = tuple(target_shape)
    target_shape = (*x.shape[:dim], *target_shape)
    if dim + 1 < n_dim:
        target_shape = (*target_shape, *x.shape[dim + 1:])
    return x.reshape(target_shape)

def move_final_dim_to_dim(x: torch.Tensor, dim: int) -> torch.Tensor:
    n_dim = len(x.shape)
    if dim < 0:
        dim = n_dim + dim
    if dim >= n_dim - 1:
        return x
    new_order = (n_dim - 1,)
    if dim > 0:
        new_order = tuple(range(dim)) + new_order
    if dim < n_dim - 1:
        new_order = new_order + tuple(range(dim, n_dim - 1))
    return x.permute(new_order)

def simple_merge_dict_list(dict_list: list[dict]) -> dict:
    merged_dict = {}

    def add(key, value):
        merged_dict.setdefault(key, [])
        if isinstance(value, (float, int)):
            value = np.array([value])
        elif isinstance(value, torch.Tensor):
            if value.dim() == 0:
                value = np.array([value.item()])
            else:
                value = value.detach().cpu().numpy()
        elif isinstance(value, np.ndarray):
            pass
        else:
            raise ValueError(f'Unsupported type for metric data: {type(value)}')
        merged_dict[key].append(value)
    for x in dict_list:
        for (k, v) in x.items():
            add(k, v)
    for (k, v) in merged_dict.items():
        merged_dict[k] = np.concatenate(v)
    return merged_dict

def dict_map(fn: Callable, dic: dict[str, Any], leaf_type: type) -> dict[str, Any]:
    new_dict = {}
    for (k, v) in dic.items():
        if type(v) is dict:
            new_dict[k] = dict_map(fn, v, leaf_type)
        else:
            new_dict[k] = tree_map(fn, v, leaf_type)
    return new_dict

def tree_map(fn: Callable, tree: Any, leaf_type: type) -> Any:
    if isinstance(tree, dict):
        return dict_map(fn, tree, leaf_type)
    elif isinstance(tree, list):
        return [tree_map(fn, x, leaf_type) for x in tree]
    elif isinstance(tree, tuple):
        return tuple([tree_map(fn, x, leaf_type) for x in tree])
    elif isinstance(tree, leaf_type):
        return fn(tree)
    else:
        print(type(tree))
        raise ValueError('Not supported')
tensor_tree_map = partial(tree_map, leaf_type=torch.Tensor)

def is_fp16_enabled() -> bool:
    if hasattr(torch, 'get_autocast_dtype'):
        fp16_enabled = torch.get_autocast_dtype('cuda') == torch.float16
    else:
        fp16_enabled = torch.get_autocast_gpu_dtype() == torch.float16
    fp16_enabled = fp16_enabled and torch.is_autocast_enabled()
    return fp16_enabled

def _fetch_dims(tree):
    return optree.tree_flatten(optree.tree_map(lambda x: x.shape, tree))[0]

@torch.jit.ignore
def _flat_idx_to_idx(flat_idx: int, dims: Tuple[int]) -> Tuple[int]:
    idx = []
    for d in reversed(dims):
        idx.append(flat_idx % d)
        flat_idx = flat_idx // d
    return tuple(reversed(idx))

@torch.jit.ignore
def _get_minimal_slice_set(start: Sequence[int], end: Sequence[int], dims: int, start_edges: Optional[Sequence[bool]]=None, end_edges: Optional[Sequence[bool]]=None) -> Sequence[Tuple[int]]:

    def reduce_edge_list(l):
        tally = 1
        for i in range(len(l)):
            reversed_idx = -1 * (i + 1)
            l[reversed_idx] *= tally
            tally = l[reversed_idx]
    if start_edges is None:
        start_edges = [s == 0 for s in start]
        reduce_edge_list(start_edges)
    if end_edges is None:
        end_edges = [e == d - 1 for (e, d) in zip(end, dims)]
        reduce_edge_list(end_edges)
    if len(start) == 0:
        return [tuple()]
    elif len(start) == 1:
        return [(slice(start[0], end[0] + 1),)]
    slices = []
    path = []
    for (s, e) in zip(start, end):
        if s == e:
            path.append(slice(s, s + 1))
        else:
            break
    path = tuple(path)
    divergence_idx = len(path)
    if divergence_idx == len(dims):
        return [tuple(path)]

    def upper():
        sdi = start[divergence_idx]
        return [path + (slice(sdi, sdi + 1),) + s for s in _get_minimal_slice_set(start[divergence_idx + 1:], [d - 1 for d in dims[divergence_idx + 1:]], dims[divergence_idx + 1:], start_edges=start_edges[divergence_idx + 1:], end_edges=[1 for _ in end_edges[divergence_idx + 1:]])]

    def lower():
        edi = end[divergence_idx]
        return [path + (slice(edi, edi + 1),) + s for s in _get_minimal_slice_set([0 for _ in start[divergence_idx + 1:]], end[divergence_idx + 1:], dims[divergence_idx + 1:], start_edges=[1 for _ in start_edges[divergence_idx + 1:]], end_edges=end_edges[divergence_idx + 1:])]
    if start_edges[divergence_idx] and end_edges[divergence_idx]:
        slices.append(path + (slice(start[divergence_idx], end[divergence_idx] + 1),))
    elif start_edges[divergence_idx]:
        slices.append(path + (slice(start[divergence_idx], end[divergence_idx]),))
        slices.extend(lower())
    elif end_edges[divergence_idx]:
        slices.extend(upper())
        slices.append(path + (slice(start[divergence_idx] + 1, end[divergence_idx] + 1),))
    else:
        slices.extend(upper())
        middle_ground = end[divergence_idx] - start[divergence_idx]
        if middle_ground > 1:
            slices.append(path + (slice(start[divergence_idx] + 1, end[divergence_idx]),))
        slices.extend(lower())
    return [tuple(s) for s in slices]

@torch.jit.ignore
def _chunk_slice(t: torch.Tensor, flat_start: int, flat_end: int, no_batch_dims: int) -> torch.Tensor:
    batch_dims = t.shape[:no_batch_dims]
    start_idx = list(_flat_idx_to_idx(flat_start, batch_dims))
    end_idx = list(_flat_idx_to_idx(flat_end - 1, batch_dims))
    slices = _get_minimal_slice_set(start_idx, end_idx, batch_dims)
    sliced_tensors = [t[s] for s in slices]
    return torch.cat([s.view((-1,) + t.shape[no_batch_dims:]) for s in sliced_tensors])

def chunk_layer(layer: Callable, inputs: dict[str, Any], chunk_size: int, no_batch_dims: int, low_mem: bool=False, _out: Any=None, _add_into_out: bool=False) -> Any:
    if not len(inputs) > 0:
        raise ValueError('Must provide at least one input')
    initial_dims = [shape[:no_batch_dims] for shape in _fetch_dims(inputs)]
    orig_batch_dims = tuple([max(s) for s in zip(*initial_dims)])

    def _prep_inputs(t):
        if not low_mem:
            if not sum(t.shape[:no_batch_dims]) == no_batch_dims:
                t = t.expand(orig_batch_dims + t.shape[no_batch_dims:])
            t = t.reshape(-1, *t.shape[no_batch_dims:])
        else:
            t = t.expand(orig_batch_dims + t.shape[no_batch_dims:])
        return t
    prepped_inputs = tensor_tree_map(_prep_inputs, inputs)
    prepped_outputs = None
    if _out is not None:
        reshape_fn = lambda t: t.view([-1] + list(t.shape[no_batch_dims:]))
        prepped_outputs = tensor_tree_map(reshape_fn, _out)
    flat_batch_dim = 1
    for d in orig_batch_dims:
        flat_batch_dim *= d
    no_chunks = flat_batch_dim // chunk_size + (flat_batch_dim % chunk_size != 0)
    i = 0
    out = prepped_outputs
    for _ in range(no_chunks):
        if not low_mem:
            select_chunk = lambda t: t[i:i + chunk_size] if t.shape[0] != 1 else t
        else:
            select_chunk = partial(_chunk_slice, flat_start=i, flat_end=min(flat_batch_dim, i + chunk_size), no_batch_dims=len(orig_batch_dims))
        chunks = tensor_tree_map(select_chunk, prepped_inputs)
        output_chunk = layer(**chunks)
        if out is None:
            allocate = lambda t: t.new_zeros((flat_batch_dim,) + t.shape[1:])
            out = tensor_tree_map(allocate, output_chunk)
        out_type = type(output_chunk)
        if out_type is dict:

            def assign(d1, d2):
                for (k, v) in d1.items():
                    if type(v) is dict:
                        assign(v, d2[k])
                    elif _add_into_out:
                        v[i:i + chunk_size] += d2[k]
                    else:
                        v[i:i + chunk_size] = d2[k]
            assign(out, output_chunk)
        elif out_type is tuple:
            for (x1, x2) in zip(out, output_chunk):
                if _add_into_out:
                    x1[i:i + chunk_size] += x2
                else:
                    x1[i:i + chunk_size] = x2
        elif out_type is torch.Tensor:
            if _add_into_out:
                out[i:i + chunk_size] += output_chunk
            else:
                out[i:i + chunk_size] = output_chunk
        else:
            raise ValueError('Not supported')
        i += chunk_size
    reshape = lambda t: t.view(orig_batch_dims + t.shape[1:])
    out = tensor_tree_map(reshape, out)
    return out

def get_checkpoint_fn():
    return partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)

@torch.jit.ignore
def checkpoint_blocks(blocks: List[Callable], args: List[Any], blocks_per_ckpt: Optional[int]) -> List[Any]:

    def wrap(a):
        return (a,) if type(a) is not tuple else a

    def exec(b, a):
        for block in b:
            a = wrap(block(*a))
        return a

    def chunker(s, e):

        def exec_sliced(*a):
            return exec(blocks[s:e], a)
        return exec_sliced
    args = wrap(args)
    if blocks_per_ckpt is None or not torch.is_grad_enabled():
        return exec(blocks, args)
    elif blocks_per_ckpt < 1 or blocks_per_ckpt > len(blocks):
        raise ValueError('blocks_per_ckpt must be between 1 and len(blocks)')
    checkpoint = get_checkpoint_fn()
    for s in range(0, len(blocks), blocks_per_ckpt):
        e = s + blocks_per_ckpt
        args = checkpoint(chunker(s, e), *args)
        args = wrap(args)
    return args
