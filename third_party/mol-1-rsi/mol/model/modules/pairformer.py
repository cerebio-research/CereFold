from functools import partial
from typing import Any, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from mol.data.constants import STD_RESIDUES_WITH_GAP
from mol.model.modules.primitives import LinearNoBias, Transition
from mol.model.modules.transformer import AttentionPairBias
from mol.model.modules.fused_ops import dropout_add_rowwise
from mol.model.triangular.layers import DropoutRowwise, LayerNorm, OuterProductMean
from mol.model.triangular.triangular import TriangleAttention, TriangleMultiplicationIncoming, TriangleMultiplicationOutgoing
from mol.model.utils import checkpoint_blocks, expand_at_dim, get_checkpoint_fn, sample_msa_feature_dict_random_without_replacement

class PairformerBlock(nn.Module):

    def __init__(self, n_heads: int=16, c_z: int=128, c_s: int=384, c_hidden_mul: int=128, c_hidden_pair_att: int=32, no_heads_pair: int=4, num_intermediate_factor: int=4, dropout: float=0.25, hidden_scale_up: bool=False) -> None:
        super(PairformerBlock, self).__init__()
        self.n_heads = n_heads
        if hidden_scale_up:
            no_heads_pair = c_z // c_hidden_pair_att
            c_hidden_mul = c_z
        self.tri_mul_out = TriangleMultiplicationOutgoing(c_z=c_z, c_hidden=c_hidden_mul)
        self.tri_mul_in = TriangleMultiplicationIncoming(c_z=c_z, c_hidden=c_hidden_mul)
        self.tri_att_start = TriangleAttention(c_in=c_z, c_hidden=c_hidden_pair_att, no_heads=no_heads_pair)
        self.tri_att_end = TriangleAttention(c_in=c_z, c_hidden=c_hidden_pair_att, no_heads=no_heads_pair)
        self.dropout_row = DropoutRowwise(dropout)
        self.p_drop = dropout
        self.pair_transition = Transition(c_in=c_z, n=num_intermediate_factor)
        self.c_s = c_s
        if self.c_s > 0:
            self.attention_pair_bias = AttentionPairBias(has_s=False, create_offset_ln_z=True, n_heads=n_heads, c_a=c_s, c_z=c_z)
            self.single_transition = Transition(c_in=c_s, n=4)

    def forward(self, s: Optional[torch.Tensor], z: torch.Tensor, pair_mask: torch.Tensor, triangle_multiplicative: str='torch', triangle_attention: str='torch', inplace_safe: bool=False, chunk_size: Optional[int]=None, pair_transition_chunk_size: Optional[int]=None) -> tuple[Optional[torch.Tensor], torch.Tensor]:
        if inplace_safe:
            z = self.tri_mul_out(z, mask=pair_mask, inplace_safe=inplace_safe, _add_with_inplace=True, triangle_multiplicative=triangle_multiplicative)
            z = self.tri_mul_in(z, mask=pair_mask, inplace_safe=inplace_safe, _add_with_inplace=True, triangle_multiplicative=triangle_multiplicative)
            z += self.tri_att_start(z, mask=pair_mask, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size)
            z = z.transpose(-2, -3).contiguous()
            z += self.tri_att_end(z, mask=pair_mask.transpose(-1, -2) if pair_mask is not None else None, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size)
            z = z.transpose(-2, -3).contiguous()
            z += self.pair_transition(z, chunk_size=pair_transition_chunk_size)
        else:
            tmu_update = self.tri_mul_out(z, mask=pair_mask, inplace_safe=inplace_safe, _add_with_inplace=False, triangle_multiplicative=triangle_multiplicative)
            z = dropout_add_rowwise(z, tmu_update, self.p_drop, self.training)
            del tmu_update
            tmu_update = self.tri_mul_in(z, mask=pair_mask, inplace_safe=inplace_safe, _add_with_inplace=False, triangle_multiplicative=triangle_multiplicative)
            z = dropout_add_rowwise(z, tmu_update, self.p_drop, self.training)
            del tmu_update
            z = dropout_add_rowwise(z, self.tri_att_start(z, mask=pair_mask, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size), self.p_drop, self.training)
            z = z.transpose(-2, -3).contiguous()
            z = dropout_add_rowwise(z, self.tri_att_end(z, mask=pair_mask.transpose(-1, -2) if pair_mask is not None else None, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size), self.p_drop, self.training)
            z = z.transpose(-2, -3).contiguous()
            z = z + self.pair_transition(z, chunk_size=pair_transition_chunk_size)
        if self.c_s > 0:
            s = s + self.attention_pair_bias(a=s, s=None, z=z)
            s = s + self.single_transition(s)
        return (s, z)

class PairMixerBlock(nn.Module):

    def __init__(self, n_heads: int=16, c_z: int=128, c_s: int=384, c_hidden_mul: int=128, num_intermediate_factor: int=4, dropout: float=0.25, hidden_scale_up: bool=False) -> None:
        super(PairMixerBlock, self).__init__()
        self.n_heads = n_heads
        if hidden_scale_up:
            c_hidden_mul = c_z
        self.tri_mul_out = TriangleMultiplicationOutgoing(c_z=c_z, c_hidden=c_hidden_mul)
        self.tri_mul_in = TriangleMultiplicationIncoming(c_z=c_z, c_hidden=c_hidden_mul)
        self.dropout_row = DropoutRowwise(dropout)
        self.p_drop = dropout
        self.pair_transition = Transition(c_in=c_z, n=num_intermediate_factor)
        self.c_s = c_s
        if self.c_s > 0:
            self.attention_pair_bias = AttentionPairBias(has_s=False, create_offset_ln_z=True, n_heads=n_heads, c_a=c_s, c_z=c_z)
            self.single_transition = Transition(c_in=c_s, n=4)

    def forward(self, s: Optional[torch.Tensor], z: torch.Tensor, pair_mask: torch.Tensor, triangle_multiplicative: str='torch', triangle_attention: str='torch', inplace_safe: bool=False, chunk_size: Optional[int]=None, pair_transition_chunk_size: Optional[int]=None) -> tuple[Optional[torch.Tensor], torch.Tensor]:
        del triangle_attention, chunk_size
        if inplace_safe:
            z = self.tri_mul_out(z, mask=pair_mask, inplace_safe=inplace_safe, _add_with_inplace=True, triangle_multiplicative=triangle_multiplicative)
            z = self.tri_mul_in(z, mask=pair_mask, inplace_safe=inplace_safe, _add_with_inplace=True, triangle_multiplicative=triangle_multiplicative)
            z += self.pair_transition(z, chunk_size=pair_transition_chunk_size)
        else:
            tmu_update = self.tri_mul_out(z, mask=pair_mask, inplace_safe=inplace_safe, _add_with_inplace=False, triangle_multiplicative=triangle_multiplicative)
            z = dropout_add_rowwise(z, tmu_update, self.p_drop, self.training)
            del tmu_update
            tmu_update = self.tri_mul_in(z, mask=pair_mask, inplace_safe=inplace_safe, _add_with_inplace=False, triangle_multiplicative=triangle_multiplicative)
            z = dropout_add_rowwise(z, tmu_update, self.p_drop, self.training)
            del tmu_update
            z = z + self.pair_transition(z, chunk_size=pair_transition_chunk_size)
        if self.c_s > 0:
            s = s + self.attention_pair_bias(a=s, s=None, z=z)
            s = s + self.single_transition(s)
        return (s, z)
PairMixer = PairMixerBlock

class PairformerWidthAdapter(nn.Module):

    def __init__(self, c_z_in: int, c_z_out: int) -> None:
        super().__init__()
        self.pair_adapter = LinearNoBias(c_z_in, c_z_out) if c_z_in != c_z_out else nn.Identity()

    def forward(self, s: Optional[torch.Tensor], z: torch.Tensor, **_: Any) -> tuple[Optional[torch.Tensor], torch.Tensor]:
        return (s, self.pair_adapter(z))

class PairformerStack(nn.Module):

    def __init__(self, n_blocks: int=48, n_heads: int=16, c_z: int=128, c_s: int=384, num_intermediate_factor: int=4, dropout: float=0.25, blocks_per_ckpt: Optional[int]=None, hidden_scale_up: bool=False, n_pairmixer_blocks: int=0, c_z_pairmixer: Optional[int]=None, c_z_pairformer: Optional[int]=None) -> None:
        super(PairformerStack, self).__init__()
        if isinstance(n_pairmixer_blocks, bool) or not isinstance(n_pairmixer_blocks, int):
            raise TypeError(f'n_pairmixer_blocks must be an integer, got {type(n_pairmixer_blocks).__name__}')
        if not 0 <= n_pairmixer_blocks <= n_blocks:
            raise ValueError(f'n_pairmixer_blocks must satisfy 0 <= n_pairmixer_blocks <= n_blocks, got n_pairmixer_blocks={n_pairmixer_blocks}, n_blocks={n_blocks}')
        resident_c_z = c_z
        pairmixer_c_z = resident_c_z if c_z_pairmixer is None else c_z_pairmixer
        pairformer_c_z = resident_c_z if c_z_pairformer is None else c_z_pairformer
        if isinstance(pairmixer_c_z, bool) or not isinstance(pairmixer_c_z, int):
            raise TypeError(f'c_z_pairmixer must be an integer, got {type(pairmixer_c_z).__name__}')
        if isinstance(pairformer_c_z, bool) or not isinstance(pairformer_c_z, int):
            raise TypeError(f'c_z_pairformer must be an integer, got {type(pairformer_c_z).__name__}')
        if pairmixer_c_z <= 0:
            raise ValueError(f'c_z_pairmixer must be positive, got {pairmixer_c_z}')
        if pairformer_c_z <= 0:
            raise ValueError(f'c_z_pairformer must be positive, got {pairformer_c_z}')
        self.n_blocks = n_blocks
        self.n_heads = n_heads
        self.c_s = c_s
        self.c_z = c_z
        self.c_z_pairmixer = pairmixer_c_z
        self.c_z_pairformer = pairformer_c_z
        self.blocks_per_ckpt = blocks_per_ckpt
        self.n_pairmixer_blocks = n_pairmixer_blocks
        self.n_pairformer_blocks = n_blocks - n_pairmixer_blocks
        self.blocks = nn.ModuleList()
        self.adapters = nn.ModuleDict()
        self._adapter_before_block: dict[int, str] = {}
        current_c_z = resident_c_z
        for block_idx in range(n_blocks):
            block_cls = PairMixerBlock if block_idx < n_pairmixer_blocks else PairformerBlock
            block_c_z = pairmixer_c_z if block_cls is PairMixerBlock else pairformer_c_z
            if current_c_z != block_c_z:
                adapter_name = f'before_block_{block_idx}'
                self.adapters[adapter_name] = PairformerWidthAdapter(current_c_z, block_c_z)
                self._adapter_before_block[block_idx] = adapter_name
                current_c_z = block_c_z
            block = block_cls(n_heads=n_heads, c_z=block_c_z, c_s=c_s, num_intermediate_factor=num_intermediate_factor, dropout=dropout, hidden_scale_up=hidden_scale_up)
            self.blocks.append(block)
        self._output_adapter_name: Optional[str] = None
        if current_c_z != resident_c_z:
            self._output_adapter_name = 'after_blocks'
            self.adapters[self._output_adapter_name] = PairformerWidthAdapter(current_c_z, resident_c_z)

    def _prep_blocks(self, pair_mask: Optional[torch.Tensor], triangle_multiplicative: str='torch', triangle_attention: str='torch', inplace_safe: bool=False, chunk_size: Optional[int]=None, pairmixer_transition_chunk_size: Optional[int]=None, pairformer_transition_chunk_size: Optional[int]=None):
        block_kwargs = {'pair_mask': pair_mask, 'triangle_multiplicative': triangle_multiplicative, 'triangle_attention': triangle_attention, 'inplace_safe': inplace_safe, 'chunk_size': chunk_size}
        blocks = []
        for (block_idx, block) in enumerate(self.blocks):
            adapter_name = self._adapter_before_block.get(block_idx)
            if adapter_name is not None:
                blocks.append(partial(self.adapters[adapter_name], **block_kwargs))
            transition_chunk_size = pairmixer_transition_chunk_size if isinstance(block, PairMixerBlock) else pairformer_transition_chunk_size
            blocks.append(partial(block, pair_transition_chunk_size=transition_chunk_size, **block_kwargs))
        if self._output_adapter_name is not None:
            blocks.append(partial(self.adapters[self._output_adapter_name], **block_kwargs))
        return blocks

    def forward(self, s: torch.Tensor, z: torch.Tensor, pair_mask: torch.Tensor, triangle_multiplicative: str='torch', triangle_attention: str='torch', inplace_safe: bool=False, chunk_size: Optional[int]=None, pairmixer_transition_chunk_size: Optional[int]=None, pairformer_transition_chunk_size: Optional[int]=None) -> tuple[torch.Tensor, torch.Tensor]:
        blocks = self._prep_blocks(pair_mask=pair_mask, triangle_multiplicative=triangle_multiplicative, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size, pairmixer_transition_chunk_size=pairmixer_transition_chunk_size, pairformer_transition_chunk_size=pairformer_transition_chunk_size)
        blocks_per_ckpt = self.blocks_per_ckpt
        if not torch.is_grad_enabled():
            blocks_per_ckpt = None
        (s, z) = checkpoint_blocks(blocks, args=(s, z), blocks_per_ckpt=blocks_per_ckpt)
        return (s, z)

class MSAPairWeightedAveraging(nn.Module):

    def __init__(self, c_m: int=64, c: int=32, c_z: int=128, n_heads: int=8) -> None:
        super(MSAPairWeightedAveraging, self).__init__()
        self.c_m = c_m
        self.c = c
        self.n_heads = n_heads
        self.c_z = c_z
        self.layernorm_m = LayerNorm(self.c_m)
        self.linear_no_bias_mv = LinearNoBias(in_features=self.c_m, out_features=self.c * self.n_heads)
        self.layernorm_z = LayerNorm(self.c_z)
        self.linear_no_bias_z = LinearNoBias(in_features=self.c_z, out_features=self.n_heads)
        self.linear_no_bias_mg = LinearNoBias(in_features=self.c_m, out_features=self.c * self.n_heads, initializer='zeros')
        self.softmax_w = nn.Softmax(dim=-2)
        self.linear_no_bias_out = LinearNoBias(in_features=self.c * self.n_heads, out_features=self.c_m, initializer='zeros')

    def forward(self, m: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        m = self.layernorm_m(m)
        v = self.linear_no_bias_mv(m)
        v = v.reshape(*v.shape[:-1], self.n_heads, self.c)
        b = self.linear_no_bias_z(self.layernorm_z(z))
        g = torch.sigmoid(self.linear_no_bias_mg(m))
        g = g.reshape(*g.shape[:-1], self.n_heads, self.c)
        w = self.softmax_w(b)
        wv = torch.einsum('...ijh,...mjhc->...mihc', w, v)
        o = g * wv
        o = o.reshape(*o.shape[:-2], self.n_heads * self.c)
        m = self.linear_no_bias_out(o)
        if not self.training and m.shape[-3] > 5120:
            del v, b, g, w, wv, o
        return m

class MSAStack(nn.Module):

    def __init__(self, c_m: int=64, c_z: int=128, c: int=8, dropout: float=0.15, msa_chunk_size: Optional[int]=2048, msa_max_size: Optional[int]=16384) -> None:
        super(MSAStack, self).__init__()
        self.c = c
        self.msa_pair_weighted_averaging = MSAPairWeightedAveraging(c_m=c_m, c=self.c, c_z=c_z)
        self.dropout_row = DropoutRowwise(dropout)
        self.p_drop = dropout
        self.transition_m = Transition(c_in=c_m, n=4)
        self.msa_chunk_size = msa_chunk_size
        self.msa_max_size = msa_max_size

    def forward(self, m: torch.Tensor, z: torch.Tensor, msa_chunk_size: Optional[int]=None) -> torch.Tensor:
        chunk_size = self.msa_chunk_size if msa_chunk_size is None else msa_chunk_size
        if self.training:
            msa_pair_weighted = self.chunk_forward(self.msa_pair_weighted_averaging, m, z, chunk_size)
            m = dropout_add_rowwise(m, msa_pair_weighted, self.p_drop, self.training)
            m_transition = self.chunk_forward(self.transition_m, m, None, chunk_size)
            m = m + m_transition
        else:
            m = self.inference_forward(m, z, chunk_size)
        return m

    def chunk_forward(self, module: nn.Module, m: torch.Tensor, z: Optional[torch.Tensor], chunk_size: Optional[int]=2048) -> torch.Tensor:
        checkpoint_fn = get_checkpoint_fn()
        m_chunks = (m,) if chunk_size is None else torch.split(m, chunk_size, dim=-3)
        if z is not None:
            processed_chunks = [checkpoint_fn(module, chunk, z) for chunk in m_chunks]
        else:
            processed_chunks = [checkpoint_fn(module, chunk) for chunk in m_chunks]
        m = torch.cat(processed_chunks, dim=-3)
        return m

    def inference_forward(self, m: torch.Tensor, z: torch.Tensor, chunk_size: Optional[int]=2048) -> torch.Tensor:
        num_msa = m.shape[-3]
        if chunk_size is None:
            m += self.msa_pair_weighted_averaging(m, z)
            m += self.transition_m(m)
            return m
        no_chunks = num_msa // chunk_size + (num_msa % chunk_size != 0)
        for i in range(no_chunks):
            start = i * chunk_size
            end = min((i + 1) * chunk_size, num_msa)
            m[..., start:end, :, :] += self.msa_pair_weighted_averaging(m[..., start:end, :, :], z)
            m[..., start:end, :, :] += self.transition_m(m[..., start:end, :, :])
        return m

class MSABlock(nn.Module):

    def __init__(self, c_m: int=64, c_z: int=128, c_hidden: int=32, is_last_block: bool=False, msa_dropout: float=0.15, pair_dropout: float=0.25, msa_chunk_size: Optional[int]=2048, msa_max_size: Optional[int]=16384, hidden_scale_up: bool=False) -> None:
        super(MSABlock, self).__init__()
        self.c_m = c_m
        self.c_z = c_z
        self.c_hidden = c_hidden
        self.is_last_block = is_last_block
        self.outer_product_mean_msa = OuterProductMean(c_m=self.c_m, c_z=self.c_z, c_hidden=self.c_hidden)
        if not self.is_last_block:
            self.msa_stack = MSAStack(c_m=self.c_m, c_z=self.c_z, dropout=msa_dropout, msa_chunk_size=msa_chunk_size, msa_max_size=msa_max_size)
        self.pair_stack = PairformerBlock(c_z=c_z, c_s=0, dropout=pair_dropout, hidden_scale_up=hidden_scale_up)

    def forward(self, m: torch.Tensor, z: torch.Tensor, pair_mask, triangle_multiplicative: str='torch', triangle_attention: str='torch', inplace_safe: bool=False, chunk_size: Optional[int]=None, msa_chunk_size: Optional[int]=None, pair_transition_chunk_size: Optional[int]=None) -> tuple[torch.Tensor, torch.Tensor]:
        z = z + self.outer_product_mean_msa(m, inplace_safe=inplace_safe, chunk_size=chunk_size)
        if not self.is_last_block:
            m = self.msa_stack(m, z, msa_chunk_size=msa_chunk_size)
        (_, z) = self.pair_stack(s=None, z=z, pair_mask=pair_mask, triangle_multiplicative=triangle_multiplicative, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size, pair_transition_chunk_size=pair_transition_chunk_size)
        if not self.is_last_block:
            return (m, z)
        else:
            return (None, z)

class MSAModule(nn.Module):

    def __init__(self, n_blocks: int=4, c_m: int=64, c_z: int=128, c_s_inputs: int=449, msa_dropout: float=0.15, pair_dropout: float=0.25, blocks_per_ckpt: Optional[int]=1, msa_chunk_size: Optional[int]=2048, msa_max_size: Optional[int]=16384, msa_configs: Optional[dict[str, Any]]=None, hidden_scale_up: bool=False) -> None:
        super(MSAModule, self).__init__()
        self.n_blocks = n_blocks
        self.c_m = c_m
        self.c_s_inputs = c_s_inputs
        self.blocks_per_ckpt = blocks_per_ckpt
        self.msa_chunk_size = msa_chunk_size
        self.msa_max_size = msa_max_size
        self.input_feature = {'msa': 32, 'has_deletion': 1, 'deletion_value': 1}
        self.msa_configs = {'enable': msa_configs.get('enable', False), 'strategy': msa_configs.get('strategy', 'random')}
        if 'sample_cutoff' in msa_configs:
            self.msa_configs['train_cutoff'] = msa_configs['sample_cutoff'].get('train', 512)
            self.msa_configs['test_cutoff'] = msa_configs['sample_cutoff'].get('test', 16384)
            self.msa_max_size = self.msa_configs['train_cutoff']
        if 'min_size' in msa_configs:
            self.msa_configs['train_lowerb'] = msa_configs['min_size'].get('train', 1)
            self.msa_configs['test_lowerb'] = msa_configs['min_size'].get('test', 1)
        self.linear_no_bias_m = LinearNoBias(in_features=32 + 1 + 1, out_features=self.c_m)
        self.linear_no_bias_s = LinearNoBias(in_features=self.c_s_inputs, out_features=self.c_m)
        self.blocks = nn.ModuleList()
        for i in range(n_blocks):
            block = MSABlock(c_m=self.c_m, c_z=c_z, is_last_block=i + 1 == n_blocks, msa_dropout=msa_dropout, pair_dropout=pair_dropout, msa_chunk_size=self.msa_chunk_size, msa_max_size=self.msa_max_size, hidden_scale_up=hidden_scale_up)
            self.blocks.append(block)

    def _prep_blocks(self, pair_mask: Optional[torch.Tensor], triangle_multiplicative: str='torch', triangle_attention: str='torch', inplace_safe: bool=False, chunk_size: Optional[int]=None, msa_chunk_size: Optional[int]=None, pair_transition_chunk_size: Optional[int]=None):
        blocks = [partial(b, pair_mask=pair_mask, triangle_multiplicative=triangle_multiplicative, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size, msa_chunk_size=msa_chunk_size, pair_transition_chunk_size=pair_transition_chunk_size) for b in self.blocks]
        return blocks

    def one_hot_fp32(self, tensor: torch.Tensor, num_classes: int, dtype=torch.float32) -> torch.Tensor:
        shape = tensor.shape
        one_hot_tensor = torch.zeros(*shape, num_classes, dtype=dtype, device=tensor.device)
        one_hot_tensor.scatter_(len(shape), tensor.unsqueeze(-1), 1)
        return one_hot_tensor

    def forward(self, input_feature_dict: dict[str, Any], z: torch.Tensor, s_inputs: torch.Tensor, pair_mask: torch.Tensor, triangle_multiplicative: str='torch', triangle_attention: str='torch', inplace_safe: bool=False, chunk_size: Optional[int]=None, msa_chunk_size: Optional[int]=None, pair_transition_chunk_size: Optional[int]=None) -> torch.Tensor:
        if self.n_blocks < 1:
            return z
        if 'msa' not in input_feature_dict:
            return z
        if input_feature_dict['msa'].dim() < 2:
            return z
        msa_feat = sample_msa_feature_dict_random_without_replacement(feat_dict=input_feature_dict, dim_dict={feat_name: -2 for feat_name in self.input_feature}, cutoff=self.msa_configs['train_cutoff'] if self.training else self.msa_configs['test_cutoff'], lower_bound=self.msa_configs['train_lowerb'] if self.training else self.msa_configs['test_lowerb'], strategy=self.msa_configs['strategy'])
        if not self.training and z.shape[-2] > 2000:
            msa_feat['msa'] = self.one_hot_fp32(msa_feat['msa'], num_classes=self.input_feature['msa'])
        else:
            msa_feat['msa'] = torch.nn.functional.one_hot(msa_feat['msa'], num_classes=self.input_feature['msa'])
        target_shape = msa_feat['msa'].shape[:-1]
        msa_sample = torch.cat([msa_feat[name].reshape(*target_shape, d) for (name, d) in self.input_feature.items()], dim=-1)
        if not self.training:
            del msa_feat
        msa_sample = self.linear_no_bias_m(msa_sample)
        msa_sample = msa_sample + self.linear_no_bias_s(s_inputs)
        blocks = self._prep_blocks(pair_mask=pair_mask, triangle_multiplicative=triangle_multiplicative, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size, msa_chunk_size=msa_chunk_size, pair_transition_chunk_size=pair_transition_chunk_size)
        blocks_per_ckpt = self.blocks_per_ckpt
        if not torch.is_grad_enabled():
            blocks_per_ckpt = None
        (msa_sample, z) = checkpoint_blocks(blocks, args=(msa_sample, z), blocks_per_ckpt=blocks_per_ckpt)
        return z

class TemplateEmbedder(nn.Module):

    def __init__(self, n_blocks: int=2, c: int=64, c_z: int=128, num_intermediate_factor: int=2, dropout: float=0.25, blocks_per_ckpt: Optional[int]=None, hidden_scale_up: bool=False) -> None:
        super(TemplateEmbedder, self).__init__()
        self.n_blocks = n_blocks
        self.c = c
        self.c_z = c_z
        self.input_feature1 = {'template_distogram': 39, 'template_backbone_frame_mask': 1, 'template_unit_vector': 3, 'template_pseudo_beta_mask': 1}
        self.input_feature2 = {'template_restype_i': 32, 'template_restype_j': 32}
        self.distogram = {'max_bin': 50.75, 'min_bin': 3.25, 'no_bins': 39}
        self.inf = 100000.0
        self.linear_no_bias_z = LinearNoBias(in_features=self.c_z, out_features=self.c)
        self.layernorm_z = LayerNorm(self.c_z)
        self.linear_no_bias_a = LinearNoBias(in_features=sum(self.input_feature1.values()) + sum(self.input_feature2.values()), out_features=self.c)
        self.pairformer_stack = PairformerStack(c_s=0, c_z=c, n_blocks=self.n_blocks, num_intermediate_factor=num_intermediate_factor, dropout=dropout, blocks_per_ckpt=blocks_per_ckpt, hidden_scale_up=hidden_scale_up)
        self.layernorm_v = LayerNorm(self.c)
        self.relu = nn.ReLU()
        self.linear_no_bias_u = LinearNoBias(in_features=self.c, out_features=self.c_z)

    def forward(self, input_feature_dict: dict[str, Any], z: torch.Tensor, pair_mask: torch.Tensor=None, triangle_attention: str='torch', triangle_multiplicative: str='torch', inplace_safe: bool=False, chunk_size: Optional[int]=None) -> torch.Tensor:
        if 'template_aatype' not in input_feature_dict or self.n_blocks < 1:
            return 0
        asym_id = input_feature_dict['asym_id']
        multichain_mask = (asym_id[:, None] == asym_id[None, :]).to(z.dtype)
        num_residues = z.shape[0]
        num_templates = input_feature_dict['template_aatype'].shape[0]
        query_num_channels = z.shape[-1]
        if pair_mask is None:
            pair_mask = z.new_ones(z.shape[:-1])
        z = self.layernorm_z(z)
        u = 0
        for template_id in range(num_templates):
            u = u + self.single_template_forward(template_id=template_id, input_feature_dict=input_feature_dict, z=z, pair_mask=pair_mask, multichain_mask=multichain_mask, triangle_attention=triangle_attention, triangle_multiplicative=triangle_multiplicative, inplace_safe=inplace_safe, chunk_size=chunk_size)
        u = u / (1e-07 + num_templates)
        u = self.linear_no_bias_u(self.relu(u))
        assert u.shape == (num_residues, num_residues, query_num_channels)
        return u

    def single_template_forward(self, template_id: int, input_feature_dict: dict[str, Any], z: torch.Tensor, pair_mask: Optional[torch.Tensor]=None, multichain_mask: Optional[torch.Tensor]=None, triangle_attention: str='torch', triangle_multiplicative: str='torch', inplace_safe: bool=False, chunk_size: Optional[int]=None) -> torch.Tensor:
        to_concat = []
        dgram = input_feature_dict['template_distogram'][template_id]
        pseudo_beta_mask_2d = input_feature_dict['template_pseudo_beta_mask'][template_id]
        dgram = dgram * multichain_mask[..., None] * pair_mask[..., None]
        pseudo_beta_mask_2d = pseudo_beta_mask_2d * multichain_mask * pair_mask
        to_concat.append(dgram)
        to_concat.append(pseudo_beta_mask_2d.unsqueeze(-1))
        aatype = input_feature_dict['template_aatype'][template_id]
        aatype = F.one_hot(aatype, num_classes=len(STD_RESIDUES_WITH_GAP))
        to_concat.append(expand_at_dim(aatype, dim=-3, n=z.shape[0]))
        to_concat.append(expand_at_dim(aatype, dim=-2, n=z.shape[0]))
        unit_vector = input_feature_dict['template_unit_vector'][template_id]
        unit_vector = unit_vector * multichain_mask[..., None] * pair_mask[..., None]
        to_concat.append(unit_vector)
        backbone_mask_2d = input_feature_dict['template_backbone_frame_mask'][template_id]
        backbone_mask_2d = backbone_mask_2d * multichain_mask * pair_mask
        to_concat.append(backbone_mask_2d.unsqueeze(-1))
        at = torch.concat(to_concat, dim=-1)
        v = self.linear_no_bias_z(z) + self.linear_no_bias_a(at)
        (_, v) = self.pairformer_stack(s=None, z=v, pair_mask=pair_mask, triangle_multiplicative=triangle_multiplicative, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size)
        v = self.layernorm_v(v)
        return v
