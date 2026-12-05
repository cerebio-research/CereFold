from __future__ import annotations
from typing import Any, Dict, Optional
import torch
import torch.nn.functional as F
from protenix.data.constants import STD_RESIDUES_WITH_GAP
from protenix.model.utils import expand_at_dim
from ptx_tp.dist import Layout
from ptx_tp._h2util import zblocks, zrows
from ptx_tp.msa import tp_pair_stack_block, zadd_rows
__all__ = ['tp_template_embedder', 'template_embedder_is_active', 'compact_template_features', 'template_pair_rows', 'DENSE_TEMPLATE_KEYS']

def template_embedder_is_active(template_embedder, input_feature_dict: Dict[str, Any]) -> bool:
    return 'template_aatype' in input_feature_dict and template_embedder.n_blocks >= 1
DENSE_TEMPLATE_KEYS = ('template_distogram', 'template_pseudo_beta_mask', 'template_unit_vector', 'template_backbone_frame_mask')
DENSE_FREE_MARKER = 'template_pair_dense_free'
(PB1D, BB1D) = ('template_pseudo_beta_mask_1d', 'template_backbone_frame_mask_1d')

def compact_template_features(input_feature_dict: Dict[str, Any], *, recheck: bool=True) -> bool:
    d = input_feature_dict
    if 'template_aatype' not in d or any((k not in d for k in DENSE_TEMPLATE_KEYS)):
        return False
    pb2d = d['template_pseudo_beta_mask']
    bb2d = d['template_backbone_frame_mask']
    pb1d = torch.diagonal(pb2d, dim1=-2, dim2=-1).contiguous()
    bb1d = torch.diagonal(bb2d, dim1=-2, dim2=-1).contiguous()
    if recheck:
        ok = not bool(d['template_distogram'].any()) and (not bool(d['template_unit_vector'].any()))
        ok = ok and bool(torch.equal(pb2d, pb1d[..., :, None] * pb1d[..., None, :]))
        ok = ok and bool(torch.equal(bb2d, bb1d[..., :, None] * bb1d[..., None, :]))
        if not ok:
            return False
    (d[PB1D], d[BB1D]) = (pb1d, bb1d)
    d[DENSE_FREE_MARKER] = torch.ones((), dtype=torch.long, device=pb1d.device)
    for k in DENSE_TEMPLATE_KEYS:
        del d[k]
    return True

def template_pair_rows(d: Dict[str, Any], template_id: int, g0: int, g1: int):
    I = slice(g0, g1)
    if 'template_distogram' in d:
        return (d['template_distogram'][template_id][I], d['template_pseudo_beta_mask'][template_id][I], d['template_unit_vector'][template_id][I], d['template_backbone_frame_mask'][template_id][I])
    if DENSE_FREE_MARKER not in d:
        raise KeyError('template features are neither dense nor compacted (compact_template_features)')
    pb1d = d[PB1D][template_id]
    bb1d = d[BB1D][template_id]
    N = pb1d.shape[-1]
    n = g1 - g0
    (dev, dt) = (pb1d.device, torch.float32)
    pb2d = pb1d[I][:, None] * pb1d[None, :]
    bb2d = bb1d[I][:, None] * bb1d[None, :]
    dgram = torch.zeros((n, N, 39), dtype=dt, device=dev)
    uv = torch.zeros((n, N, 3), dtype=dt, device=dev)
    return (dgram, pb2d.to(dt), uv, bb2d.to(dt))

def tp_template_embedder(te, input_feature_dict: Dict[str, Any], z_shard, layout: Layout, *, pair_mask: Optional[torch.Tensor]=None, triangle_attention: str='torch', triangle_multiplicative: str='torch', inplace_safe: bool=False, chunk_size: Optional[int]=None, add_to_z: bool=False):
    if 'template_aatype' not in input_feature_dict or te.n_blocks < 1:
        return 0
    if layout.replicated:
        u = te(input_feature_dict, z_shard, pair_mask=pair_mask, triangle_attention=triangle_attention, triangle_multiplicative=triangle_multiplicative, inplace_safe=inplace_safe, chunk_size=chunk_size)
        if add_to_z:
            z_shard += u
            return z_shard
        return u
    assert pair_mask is None, 'the stock trunk calls TemplateEmbedder without pair_mask (-> all ones)'
    (R, N) = (layout.R, layout.N)
    num_templates = input_feature_dict['template_aatype'].shape[0]
    blocks = zblocks(R) if R > 0 else [(0, 0)]
    w = torch.cat([te.linear_no_bias_z(te.layernorm_z(zrows(z_shard, i0, i1))) for (i0, i1) in blocks], dim=0)
    z_dtype = zrows(z_shard, 0, min(R, 1)).dtype
    query_num_channels = zrows(z_shard, 0, min(R, 1)).shape[-1]
    u = 0
    for template_id in range(num_templates):
        u = u + _tp_single_template_forward(te, template_id, input_feature_dict, w, z_dtype, layout, triangle_attention=triangle_attention, triangle_multiplicative=triangle_multiplicative, inplace_safe=inplace_safe, chunk_size=chunk_size)
    u = u / (1e-07 + num_templates)
    u = te.linear_no_bias_u(te.relu(u))
    assert u.shape == (R, N, query_num_channels)
    if add_to_z:
        zadd_rows(z_shard, u, layout)
        return z_shard
    return u

def _template_pair_features_rows(te, template_id: int, d: Dict[str, Any], g0: int, g1: int, z_dtype, N: int) -> torch.Tensor:
    I = slice(g0, g1)
    n = g1 - g0
    asym_id = d['asym_id']
    multichain_mask = (asym_id[I][:, None] == asym_id[None, :]).to(z_dtype)
    pair_mask = torch.ones((n, N), dtype=z_dtype, device=asym_id.device)
    to_concat = []
    (dgram, pseudo_beta_mask_2d, unit_vector, backbone_mask_2d) = template_pair_rows(d, template_id, g0, g1)
    dgram = dgram * multichain_mask[..., None] * pair_mask[..., None]
    pseudo_beta_mask_2d = pseudo_beta_mask_2d * multichain_mask * pair_mask
    to_concat.append(dgram)
    to_concat.append(pseudo_beta_mask_2d.unsqueeze(-1))
    aatype = d['template_aatype'][template_id]
    aatype = F.one_hot(aatype, num_classes=len(STD_RESIDUES_WITH_GAP))
    to_concat.append(expand_at_dim(aatype, dim=-3, n=n))
    to_concat.append(expand_at_dim(aatype[I], dim=-2, n=N))
    unit_vector = unit_vector * multichain_mask[..., None] * pair_mask[..., None]
    to_concat.append(unit_vector)
    backbone_mask_2d = backbone_mask_2d * multichain_mask * pair_mask
    to_concat.append(backbone_mask_2d.unsqueeze(-1))
    return torch.concat(to_concat, dim=-1)

def _tp_single_template_forward(te, template_id: int, d: Dict[str, Any], w: torch.Tensor, z_dtype, layout: Layout, *, triangle_attention, triangle_multiplicative, inplace_safe, chunk_size) -> torch.Tensor:
    (R, N, r0) = (layout.R, layout.N, layout.r0)
    v = None
    for (i0, i1) in zblocks(R) if R > 0 else [(0, 0)]:
        at = _template_pair_features_rows(te, template_id, d, r0 + i0, r0 + i1, z_dtype, N)
        blk = w[i0:i1] + te.linear_no_bias_a(at)
        if v is None:
            v = blk.new_empty((R,) + tuple(blk.shape[1:]))
        v[i0:i1] = blk
        del at, blk
    for blk_mod in te.pairformer_stack.blocks:
        v = tp_pair_stack_block(blk_mod, v, layout, triangle_multiplicative=triangle_multiplicative, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size)
    v = te.layernorm_v(v)
    return v
