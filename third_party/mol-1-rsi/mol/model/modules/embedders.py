from typing import Any, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from mol.model.modules.primitives import LinearNoBias
from mol.model.modules.transformer import AtomAttentionEncoder
from mol.utils.logger import get_logger
logger = get_logger(__name__)

class InputFeatureEmbedder(nn.Module):

    def __init__(self, c_atom: int=128, c_atompair: int=16, c_token: int=384) -> None:
        super(InputFeatureEmbedder, self).__init__()
        self.c_atom = c_atom
        self.c_atompair = c_atompair
        self.c_token = c_token
        self.atom_attention_encoder = AtomAttentionEncoder(c_atom=c_atom, c_atompair=c_atompair, c_token=c_token, has_coords=False)
        self.input_feature = {'restype': 32, 'profile': 32, 'deletion_mean': 1}

    def forward(self, input_feature_dict: dict[str, Any], inplace_safe: bool=False, chunk_size: Optional[int]=None) -> torch.Tensor:
        (a, _, _, _) = self.atom_attention_encoder(input_feature_dict['atom_to_token_idx'], input_feature_dict['ref_pos'], input_feature_dict['ref_charge'], input_feature_dict['ref_mask'], input_feature_dict['ref_atom_name_chars'], input_feature_dict['ref_element'], input_feature_dict['d_lm'], input_feature_dict['v_lm'], input_feature_dict['pad_info'], inplace_safe=inplace_safe, chunk_size=chunk_size)
        batch_shape = input_feature_dict['restype'].shape[:-1]
        s_inputs = torch.cat([a] + [input_feature_dict[name].reshape(*batch_shape, d) for (name, d) in self.input_feature.items()], dim=-1)
        return s_inputs

class RelativePositionEncoding(nn.Module):

    def __init__(self, r_max: int=32, s_max: int=2, c_z: int=128) -> None:
        super(RelativePositionEncoding, self).__init__()
        self.r_max = r_max
        self.s_max = s_max
        self.c_z = c_z
        self.linear_no_bias = LinearNoBias(in_features=4 * self.r_max + 2 * self.s_max + 7, out_features=self.c_z)
        self.input_feature = {'asym_id': 1, 'residue_index': 1, 'entity_id': 1, 'sym_id': 1, 'token_index': 1}

    def generate_relp(self, input_feature_dict: dict[str, Any]) -> dict[str, Any]:
        with torch.no_grad():
            asym_id = input_feature_dict['asym_id']
            residue_index = input_feature_dict['residue_index']
            entity_id = input_feature_dict['entity_id']
            token_index = input_feature_dict['token_index']
            sym_id = input_feature_dict['sym_id']
            b_same_chain = (asym_id[..., :, None] == asym_id[..., None, :]).long()
            b_same_residue = (residue_index[..., :, None] == residue_index[..., None, :]).long()
            b_same_entity = (entity_id[..., :, None] == entity_id[..., None, :]).long()
            d_residue = torch.clip(input=residue_index[..., :, None] - residue_index[..., None, :] + self.r_max, min=0, max=2 * self.r_max) * b_same_chain + (1 - b_same_chain) * (2 * self.r_max + 1)
            a_rel_pos = F.one_hot(d_residue, 2 * (self.r_max + 1))
            d_token = torch.clip(input=token_index[..., :, None] - token_index[..., None, :] + self.r_max, min=0, max=2 * self.r_max) * b_same_chain * b_same_residue + (1 - b_same_chain * b_same_residue) * (2 * self.r_max + 1)
            a_rel_token = F.one_hot(d_token, 2 * (self.r_max + 1))
            d_chain = torch.clip(input=sym_id[..., :, None] - sym_id[..., None, :] + self.s_max, min=0, max=2 * self.s_max) * b_same_entity + (1 - b_same_entity) * (2 * self.s_max + 1)
            a_rel_chain = F.one_hot(d_chain, 2 * (self.s_max + 1))
            relp = torch.cat([a_rel_pos, a_rel_token, b_same_entity[..., None], a_rel_chain], dim=-1).float()
            input_feature_dict['relp'] = relp
        return input_feature_dict

    def forward(self, relp_feature) -> torch.Tensor:
        return self.linear_no_bias(relp_feature)

class FourierEmbedding(nn.Module):

    def __init__(self, c: int, seed: int=42) -> None:
        super(FourierEmbedding, self).__init__()
        self.c = c
        self.seed = seed
        generator = torch.Generator()
        generator.manual_seed(seed)
        w_value = torch.randn(size=(c,), generator=generator)
        self.w = nn.Parameter(w_value, requires_grad=False)
        b_value = torch.randn(size=(c,), generator=generator)
        self.b = nn.Parameter(b_value, requires_grad=False)

    def forward(self, t_hat_noise_level: torch.Tensor) -> torch.Tensor:
        return torch.cos(input=2 * torch.pi * (t_hat_noise_level.unsqueeze(dim=-1) * self.w + self.b))
