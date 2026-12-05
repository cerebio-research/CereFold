from dataclasses import dataclass
from functools import partial
from typing import Callable, Optional, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from mol.model.modules.primitives import AdaptiveLayerNorm, Attention, BiasInitLinear, broadcast_token_to_local_atom_pair, DropPath, LinearNoBias, rearrange_qk_to_dense_trunk
from mol.model.triangular.layers import LayerNorm
from mol.model.utils import aggregate_atom_to_token, broadcast_token_to_atom, checkpoint_blocks, permute_final_dims

@dataclass(frozen=True)
class ProjectedPairBiases:
    blocks: tuple[torch.Tensor, ...]

class AttentionPairBias(nn.Module):

    def __init__(self, has_s: bool=True, create_offset_ln_z: bool=False, n_heads: int=16, c_a: int=768, c_s: int=384, c_z: int=128, biasinit: float=-2.0, cross_attention_mode: bool=False) -> None:
        super(AttentionPairBias, self).__init__()
        assert c_a % n_heads == 0
        self.n_heads = n_heads
        self.has_s = has_s
        self.create_offset_ln_z = create_offset_ln_z
        self.cross_attention_mode = cross_attention_mode
        if has_s:
            self.layernorm_a = AdaptiveLayerNorm(c_a=c_a, c_s=c_s)
            if self.cross_attention_mode:
                self.layernorm_kv = AdaptiveLayerNorm(c_a=c_a, c_s=c_s)
        else:
            self.layernorm_a = LayerNorm(c_a)
            if self.cross_attention_mode:
                self.layernorm_kv = LayerNorm(c_a)
        self.local_attention_method = 'local_cross_attention'
        self.attention = Attention(c_q=c_a, c_k=c_a, c_v=c_a, c_hidden=c_a // n_heads, num_heads=n_heads, gating=True, q_linear_bias=True, local_attention_method=self.local_attention_method, zero_init=not self.has_s)
        self.layernorm_z = LayerNorm(c_z, create_offset=self.create_offset_ln_z)
        self.linear_nobias_z = LinearNoBias(in_features=c_z, out_features=n_heads)
        if self.has_s:
            self.linear_a_last = BiasInitLinear(in_features=c_s, out_features=c_a, bias=True, biasinit=biasinit)

    def project_pair_bias(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim < 3 or z.shape[-1] != self.linear_nobias_z.in_features:
            raise ValueError(f'z must be a raw channel-last pair tensor with shape [..., N_query, N_key, {self.linear_nobias_z.in_features}]')
        bias = self.linear_nobias_z(self.layernorm_z(z))
        return permute_final_dims(bias, [2, 0, 1])

    def _project_pair_bias_from_normalized(self, z: torch.Tensor) -> torch.Tensor:
        c_z = self.linear_nobias_z.in_features
        if z.ndim < 3 or z.shape[-3] != c_z:
            raise ValueError(f'z must be a shared-normalized channel-first pair tensor with shape [..., {c_z}, N_query, N_key]')
        projection_weight = self.linear_nobias_z.weight
        layernorm_weight = self.layernorm_z.weight
        if layernorm_weight is not None:
            projection_weight = projection_weight * layernorm_weight[None, :]
        projection_bias = None
        layernorm_bias = self.layernorm_z.bias
        if layernorm_bias is not None:
            projection_bias = F.linear(layernorm_bias, self.linear_nobias_z.weight)
        leading_shape = z.shape[:-3]
        (n_queries, n_keys) = z.shape[-2:]
        z_4d = z.reshape(-1, c_z, n_queries, n_keys)
        bias = F.conv2d(z_4d, projection_weight[:, :, None, None], bias=projection_bias)
        return bias.reshape(leading_shape + (self.n_heads, n_queries, n_keys))

    def local_multihead_attention(self, q: torch.Tensor, kv: torch.Tensor, z: torch.Tensor, n_queries: int=32, n_keys: int=128, inplace_safe: bool=False, chunk_size: Optional[int]=None) -> torch.Tensor:
        assert n_queries == z.size(-3)
        assert n_keys == z.size(-2)
        assert len(z.shape) == len(q.shape) + 2
        bias = self.linear_nobias_z(self.layernorm_z(z))
        bias = permute_final_dims(bias, [3, 0, 1, 2])
        q = self.attention(q_x=q, kv_x=kv, trunked_attn_bias=bias, n_queries=n_queries, n_keys=n_keys, inplace_safe=inplace_safe, chunk_size=chunk_size)
        return q

    def standard_multihead_attention(self, q: torch.Tensor, kv: torch.Tensor, z: torch.Tensor, inplace_safe: bool=False, enable_efficient_fusion: bool=False, pair_bias: Optional[torch.Tensor]=None) -> torch.Tensor:
        if pair_bias is not None:
            expected_pair_bias_shape = z.shape[:-3] + (self.n_heads, q.shape[-2], kv.shape[-2])
            if pair_bias.shape != expected_pair_bias_shape:
                raise ValueError(f'pair_bias has shape {tuple(pair_bias.shape)}, expected {tuple(expected_pair_bias_shape)}')
            if pair_bias.device != q.device or pair_bias.device != kv.device or pair_bias.device != z.device:
                raise ValueError('pair_bias must be on the same device as q, kv, and z')
        return self._torch_standard_multihead_attention(q=q, kv=kv, z=z, inplace_safe=inplace_safe, enable_efficient_fusion=enable_efficient_fusion, pair_bias=pair_bias)

    def _torch_standard_multihead_attention(self, q: torch.Tensor, kv: torch.Tensor, z: torch.Tensor, inplace_safe: bool, enable_efficient_fusion: bool, pair_bias: Optional[torch.Tensor]) -> torch.Tensor:
        if pair_bias is None:
            if enable_efficient_fusion:
                pair_bias = self._project_pair_bias_from_normalized(z)
            else:
                pair_bias = self.project_pair_bias(z)
        return self.attention(q_x=q, kv_x=kv, attn_bias=pair_bias, inplace_safe=inplace_safe)

    def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor, n_queries: Optional[int]=None, n_keys: Optional[int]=None, inplace_safe: bool=False, chunk_size: Optional[int]=None, enable_efficient_fusion: bool=False, pair_bias: Optional[torch.Tensor]=None) -> torch.Tensor:
        if self.has_s:
            a = self.layernorm_a(a=a, s=s)
        else:
            a = self.layernorm_a(a)
        if self.cross_attention_mode:
            if self.has_s:
                kv = self.layernorm_kv(a=a, s=s)
            else:
                kv = self.layernorm_kv(a)
        else:
            kv = None
        if n_queries and n_keys:
            a = self.local_multihead_attention(a, kv if self.cross_attention_mode else a, z, n_queries, n_keys, inplace_safe=inplace_safe, chunk_size=chunk_size)
        else:
            a = self.standard_multihead_attention(a, kv if self.cross_attention_mode else a, z, inplace_safe=inplace_safe, enable_efficient_fusion=enable_efficient_fusion, pair_bias=pair_bias)
        if self.has_s:
            if inplace_safe:
                a *= torch.sigmoid(self.linear_a_last(s))
            else:
                a = torch.sigmoid(self.linear_a_last(s)) * a
        return a

class DiffusionTransformerBlock(nn.Module):

    def __init__(self, c_a: int, c_s: int, c_z: int, n_heads: int, biasinit: float=-2.0, drop_path_rate: float=0.0, cross_attention_mode: bool=False) -> None:
        super(DiffusionTransformerBlock, self).__init__()
        self.n_heads = n_heads
        self.c_a = c_a
        self.c_s = c_s
        self.c_z = c_z
        self.attention_pair_bias = AttentionPairBias(has_s=True, create_offset_ln_z=False, n_heads=n_heads, c_a=c_a, c_s=c_s, c_z=c_z, biasinit=biasinit, cross_attention_mode=cross_attention_mode)
        self.conditioned_transition_block = ConditionedTransitionBlock(n=2, c_a=c_a, c_s=c_s, biasinit=biasinit)
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()

    def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor, n_queries: Optional[int]=None, n_keys: Optional[int]=None, inplace_safe: bool=False, chunk_size: Optional[int]=None, enable_efficient_fusion: bool=False, pair_bias: Optional[torch.Tensor]=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_out = self.drop_path(self.attention_pair_bias(a=a, s=s, z=z, n_queries=n_queries, n_keys=n_keys, inplace_safe=inplace_safe, chunk_size=chunk_size, enable_efficient_fusion=enable_efficient_fusion, pair_bias=pair_bias))
        if inplace_safe:
            attn_out += a
        else:
            attn_out = attn_out + a
        ff_out = self.drop_path(self.conditioned_transition_block(a=attn_out, s=s))
        out_a = ff_out + attn_out
        return (out_a, s, z)

class DiffusionTransformer(nn.Module):

    def __init__(self, c_a: int, c_s: int, c_z: int, n_blocks: int, n_heads: int, cross_attention_mode: bool=False, drop_path_rate: float=0.0, blocks_per_ckpt: Optional[int]=None) -> None:
        super(DiffusionTransformer, self).__init__()
        self.n_blocks = n_blocks
        self.n_heads = n_heads
        self.c_a = c_a
        self.c_s = c_s
        self.c_z = c_z
        self.blocks_per_ckpt = blocks_per_ckpt
        self.blocks = nn.ModuleList()
        drop_path_rates = [drop_path_value.item() for drop_path_value in torch.linspace(0, drop_path_rate, n_blocks)]
        for i in range(n_blocks):
            block = DiffusionTransformerBlock(n_heads=n_heads, c_a=c_a, c_s=c_s, c_z=c_z, cross_attention_mode=cross_attention_mode, drop_path_rate=drop_path_rates[i])
            self.blocks.append(block)

    def _prep_blocks(self, n_queries: Optional[int]=None, n_keys: Optional[int]=None, inplace_safe: bool=False, chunk_size: Optional[int]=None, enable_efficient_fusion: bool=False, projected_pair_biases: Optional[ProjectedPairBiases]=None) -> list[Callable]:
        blocks = [partial(b, n_queries=n_queries, n_keys=n_keys, inplace_safe=inplace_safe, chunk_size=chunk_size, enable_efficient_fusion=enable_efficient_fusion, pair_bias=None if projected_pair_biases is None else projected_pair_biases.blocks[i]) for (i, b) in enumerate(self.blocks)]
        return blocks

    @torch.no_grad()
    def prepare_pair_biases(self, z: torch.Tensor) -> ProjectedPairBiases:
        return self._prepare_pair_biases(z, shared_normalized=False)

    @torch.no_grad()
    def _prepare_pair_biases_from_normalized(self, z: torch.Tensor) -> ProjectedPairBiases:
        return self._prepare_pair_biases(z, shared_normalized=True)

    def _prepare_pair_biases(self, z: torch.Tensor, shared_normalized: bool) -> ProjectedPairBiases:
        pair_biases = []
        for block in self.blocks:
            attention_pair_bias = block.attention_pair_bias
            if shared_normalized:
                pair_bias = attention_pair_bias._project_pair_bias_from_normalized(z)
            else:
                pair_bias = attention_pair_bias.project_pair_bias(z)
            pair_biases.append(pair_bias.detach().contiguous())
        return ProjectedPairBiases(blocks=tuple(pair_biases))

    def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor, n_queries: Optional[int]=None, n_keys: Optional[int]=None, inplace_safe: bool=False, chunk_size: Optional[int]=None, enable_efficient_fusion: bool=False, projected_pair_biases: Optional[ProjectedPairBiases]=None) -> torch.Tensor:
        if projected_pair_biases is not None:
            if not isinstance(projected_pair_biases, ProjectedPairBiases):
                raise TypeError('projected_pair_biases must be a ProjectedPairBiases')
            if len(projected_pair_biases.blocks) != self.n_blocks:
                raise ValueError(f'projected_pair_biases must contain exactly one tensor per DiffusionTransformer block ({self.n_blocks})')
            if not all((isinstance(pair_bias, torch.Tensor) for pair_bias in projected_pair_biases.blocks)):
                raise TypeError('every ProjectedPairBiases.blocks entry must be a tensor')
        blocks_per_ckpt = self.blocks_per_ckpt
        if not torch.is_grad_enabled() or (projected_pair_biases is not None and (not self.training)):
            blocks_per_ckpt = None
        pair_biases_for_blocks = None if self.training else projected_pair_biases
        blocks = self._prep_blocks(n_queries=n_queries, n_keys=n_keys, inplace_safe=inplace_safe, chunk_size=chunk_size, enable_efficient_fusion=enable_efficient_fusion, projected_pair_biases=pair_biases_for_blocks)
        (a, s, z) = checkpoint_blocks(blocks, args=(a, s, z), blocks_per_ckpt=blocks_per_ckpt)
        del s, z
        return a

class AtomTransformer(nn.Module):

    def __init__(self, c_atom: int=128, c_atompair: int=16, n_blocks: int=3, n_heads: int=4, n_queries: int=32, n_keys: int=128, blocks_per_ckpt: Optional[int]=None) -> None:
        super(AtomTransformer, self).__init__()
        self.n_blocks = n_blocks
        self.n_heads = n_heads
        self.n_queries = n_queries
        self.n_keys = n_keys
        self.c_atom = c_atom
        self.c_atompair = c_atompair
        self.diffusion_transformer = DiffusionTransformer(n_blocks=n_blocks, n_heads=n_heads, c_a=c_atom, c_s=c_atom, c_z=c_atompair, cross_attention_mode=True, blocks_per_ckpt=blocks_per_ckpt)

    def forward(self, q: torch.Tensor, c: torch.Tensor, p: torch.Tensor, inplace_safe: bool=False, chunk_size: Optional[int]=None) -> torch.Tensor:
        (n_blocks, n_queries, n_keys) = p.shape[-4:-1]
        assert n_queries == self.n_queries
        assert n_keys == self.n_keys
        return self.diffusion_transformer(a=q, s=c, z=p, n_queries=self.n_queries, n_keys=self.n_keys, inplace_safe=inplace_safe, chunk_size=chunk_size)

class ConditionedTransitionBlock(nn.Module):

    def __init__(self, c_a: int, c_s: int, n: int=2, biasinit: float=-2.0) -> None:
        super(ConditionedTransitionBlock, self).__init__()
        self.c_a = c_a
        self.c_s = c_s
        self.n = n
        self.adaln = AdaptiveLayerNorm(c_a=c_a, c_s=c_s)
        self.linear_nobias_a1 = LinearNoBias(in_features=c_a, out_features=n * c_a, initializer='relu')
        self.linear_nobias_a2 = LinearNoBias(in_features=c_a, out_features=n * c_a, initializer='relu')
        self.linear_nobias_b = LinearNoBias(in_features=n * c_a, out_features=c_a)
        self.linear_s = BiasInitLinear(in_features=c_s, out_features=c_a, bias=True, biasinit=biasinit)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        a = self.adaln(a, s)
        b = F.silu(self.linear_nobias_a1(a)) * self.linear_nobias_a2(a)
        a = torch.sigmoid(self.linear_s(s)) * self.linear_nobias_b(b)
        return a

class AtomAttentionEncoder(nn.Module):

    def __init__(self, has_coords: bool, c_token: int, c_atom: int=128, c_atompair: int=16, c_s: int=384, c_z: int=128, n_blocks: int=3, n_heads: int=4, n_queries: int=32, n_keys: int=128, blocks_per_ckpt: Optional[int]=None) -> None:
        super(AtomAttentionEncoder, self).__init__()
        self.has_coords = has_coords
        self.c_atom = c_atom
        self.c_atompair = c_atompair
        self.c_token = c_token
        self.c_s = c_s
        self.c_z = c_z
        self.n_queries = n_queries
        self.n_keys = n_keys
        self.local_attention_method = 'local_cross_attention'
        self.input_feature = {'ref_mask': 1, 'ref_element': 128, 'ref_atom_name_chars': 4 * 64}
        self.linear_no_bias_ref_pos = LinearNoBias(in_features=3, out_features=self.c_atom, precision=torch.float32)
        self.linear_no_bias_ref_charge = LinearNoBias(in_features=1, out_features=self.c_atom)
        self.linear_no_bias_f = LinearNoBias(in_features=sum(self.input_feature.values()), out_features=self.c_atom)
        self.linear_no_bias_d = LinearNoBias(in_features=3, out_features=self.c_atompair, precision=torch.float32)
        self.linear_no_bias_invd = LinearNoBias(in_features=1, out_features=self.c_atompair)
        self.linear_no_bias_v = LinearNoBias(in_features=1, out_features=self.c_atompair)
        if self.has_coords:
            self.layernorm_s = LayerNorm(self.c_s, create_offset=False)
            self.linear_no_bias_s = LinearNoBias(in_features=self.c_s, out_features=self.c_atom, initializer='zeros', precision=torch.float32)
            self.layernorm_z = LayerNorm(self.c_z, create_offset=False)
            self.linear_no_bias_z = LinearNoBias(in_features=self.c_z, out_features=self.c_atompair, initializer='zeros', precision=torch.float32)
            self.linear_no_bias_r = LinearNoBias(in_features=3, out_features=self.c_atom, precision=torch.float32)
        self.linear_no_bias_cl = LinearNoBias(in_features=self.c_atom, out_features=self.c_atompair)
        self.linear_no_bias_cm = LinearNoBias(in_features=self.c_atom, out_features=self.c_atompair)
        self.small_mlp = nn.Sequential(nn.ReLU(), LinearNoBias(in_features=self.c_atompair, out_features=self.c_atompair, initializer='relu'), nn.ReLU(), LinearNoBias(in_features=self.c_atompair, out_features=self.c_atompair, initializer='relu'), nn.ReLU(), LinearNoBias(in_features=self.c_atompair, out_features=self.c_atompair, initializer='zeros'))
        self.atom_transformer = AtomTransformer(n_blocks=n_blocks, n_heads=n_heads, c_atom=c_atom, c_atompair=c_atompair, n_queries=n_queries, n_keys=n_keys, blocks_per_ckpt=blocks_per_ckpt)
        self.linear_no_bias_q = LinearNoBias(in_features=self.c_atom, out_features=self.c_token)

    def prepare_cache(self, ref_pos: torch.Tensor, ref_charge: torch.Tensor, ref_mask: torch.Tensor, ref_element: torch.Tensor, ref_atom_name_chars: torch.Tensor, atom_to_token_idx: torch.Tensor, d_lm: torch.Tensor, v_lm: torch.Tensor, pad_info: torch.Tensor, r_l: Union[torch.Tensor, bool, None]=None, z: torch.Tensor=None, inplace_safe: bool=False) -> tuple[torch.Tensor, torch.Tensor]:
        batch_shape = ref_pos.shape[:-2]
        N_atom = ref_pos.shape[-2]
        c_l = self.linear_no_bias_ref_pos(ref_pos) + self.linear_no_bias_ref_charge(torch.arcsinh(ref_charge).reshape(*batch_shape, N_atom, 1))
        if inplace_safe:
            c_l += self.linear_no_bias_f(torch.cat([ref_mask.reshape(*batch_shape, N_atom, 1), ref_element.reshape(*batch_shape, N_atom, 128), ref_atom_name_chars.reshape(*batch_shape, N_atom, 4 * 64)], dim=-1).to(dtype=c_l.dtype))
            c_l *= ref_mask.reshape(*batch_shape, N_atom, 1)
        else:
            c_l = c_l + self.linear_no_bias_f(torch.cat([ref_mask.reshape(*batch_shape, N_atom, 1), ref_element.reshape(*batch_shape, N_atom, 128), ref_atom_name_chars.reshape(*batch_shape, N_atom, 4 * 64)], dim=-1).to(dtype=c_l.dtype))
            c_l = c_l * ref_mask.reshape(*batch_shape, N_atom, 1)
        p_lm = self.linear_no_bias_d(d_lm) * v_lm * pad_info['mask_trunked'].unsqueeze(dim=-1)
        if inplace_safe:
            p_lm += self.linear_no_bias_invd(1 / (1 + (d_lm ** 2).sum(dim=-1, keepdim=True))) * v_lm
            p_lm += self.linear_no_bias_v(v_lm.to(dtype=p_lm.dtype))
        else:
            p_lm = p_lm + self.linear_no_bias_invd(1 / (1 + (d_lm ** 2).sum(dim=-1, keepdim=True))) * v_lm
            p_lm = p_lm + self.linear_no_bias_v(v_lm.to(dtype=p_lm.dtype))
        if r_l is not None:
            p_lm = p_lm.unsqueeze(dim=-5) + broadcast_token_to_local_atom_pair(z_token=self.linear_no_bias_z(self.layernorm_z(z)), atom_to_token_idx=atom_to_token_idx, n_queries=self.n_queries, n_keys=self.n_keys, compute_mask=False)[0]
        return (p_lm, c_l)

    def forward(self, atom_to_token_idx: torch.Tensor, ref_pos: torch.Tensor, ref_charge: torch.Tensor, ref_mask: torch.Tensor, ref_atom_name_chars: torch.Tensor, ref_element: torch.Tensor, d_lm: torch.Tensor, v_lm: torch.Tensor, pad_info: torch.Tensor, r_l: torch.Tensor=None, s: torch.Tensor=None, z: torch.Tensor=None, p_lm: torch.Tensor=None, c_l: torch.Tensor=None, inplace_safe: bool=False, chunk_size: Optional[int]=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.has_coords:
            assert r_l is not None
            assert s is not None
            assert z is not None
        if p_lm is None or c_l is None:
            (p_lm, c_l) = self.prepare_cache(ref_pos=ref_pos, ref_charge=ref_charge, ref_mask=ref_mask, ref_atom_name_chars=ref_atom_name_chars, ref_element=ref_element, atom_to_token_idx=atom_to_token_idx, d_lm=d_lm, v_lm=v_lm, pad_info=pad_info, r_l=r_l, z=z, inplace_safe=inplace_safe)
        elif inplace_safe:
            p_lm_clone = p_lm.clone()
            c_l_clone = c_l.clone()
            p_lm = p_lm_clone
            c_l = c_l_clone
        n_token = None
        if r_l is not None:
            n_token = s.size(-2)
            c_l = c_l.unsqueeze(dim=-3) + broadcast_token_to_atom(x_token=self.linear_no_bias_s(self.layernorm_s(s)), atom_to_token_idx=atom_to_token_idx)
            q_l = c_l + self.linear_no_bias_r(r_l)
        else:
            q_l = c_l.clone()
        (c_l_q, c_l_k, _) = rearrange_qk_to_dense_trunk(q=c_l, k=c_l, dim_q=-2, dim_k=-2, n_queries=self.n_queries, n_keys=self.n_keys, compute_mask=False)
        if inplace_safe:
            p_lm = p_lm + self.linear_no_bias_cl(F.relu(c_l_q[..., None, :]))
            p_lm += self.linear_no_bias_cm(F.relu(c_l_k[..., None, :, :]))
            p_lm += self.small_mlp(p_lm)
        else:
            p_lm = p_lm + self.linear_no_bias_cl(F.relu(c_l_q[..., None, :])) + self.linear_no_bias_cm(F.relu(c_l_k[..., None, :, :]))
            p_lm = p_lm + self.small_mlp(p_lm)
        q_l = self.atom_transformer(q_l, c_l, p_lm, chunk_size=chunk_size)
        a = aggregate_atom_to_token(x_atom=F.relu(self.linear_no_bias_q(q_l)), atom_to_token_idx=atom_to_token_idx, n_token=n_token, reduce='mean')
        return (a, q_l, c_l, p_lm)

class AtomAttentionDecoder(nn.Module):

    def __init__(self, n_blocks: int=3, n_heads: int=4, c_token: int=384, c_atom: int=128, c_atompair: int=16, n_queries: int=32, n_keys: int=128, blocks_per_ckpt: Optional[int]=None) -> None:
        super(AtomAttentionDecoder, self).__init__()
        self.n_blocks = n_blocks
        self.n_heads = n_heads
        self.c_token = c_token
        self.c_atom = c_atom
        self.c_atompair = c_atompair
        self.n_queries = n_queries
        self.n_keys = n_keys
        self.linear_no_bias_a = LinearNoBias(in_features=c_token, out_features=c_atom)
        self.layernorm_q = LayerNorm(c_atom, create_offset=False)
        self.linear_no_bias_out = LinearNoBias(in_features=c_atom, out_features=3, precision=torch.float32)
        self.atom_transformer = AtomTransformer(n_blocks=n_blocks, n_heads=n_heads, c_atom=c_atom, c_atompair=c_atompair, n_queries=n_queries, n_keys=n_keys, blocks_per_ckpt=blocks_per_ckpt)

    def forward(self, atom_to_token_idx: torch.Tensor, a: torch.Tensor, q_skip: torch.Tensor, c_skip: torch.Tensor, p_skip: torch.Tensor, inplace_safe: bool=False, chunk_size: Optional[int]=None) -> torch.Tensor:
        q = broadcast_token_to_atom(x_token=self.linear_no_bias_a(a), atom_to_token_idx=atom_to_token_idx) + q_skip
        q = self.atom_transformer(q, c_skip, p_skip, inplace_safe=inplace_safe, chunk_size=chunk_size)
        r = self.linear_no_bias_out(self.layernorm_q(q))
        return r
