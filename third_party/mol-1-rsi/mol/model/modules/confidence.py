from typing import Optional, Union
import torch
import torch.nn as nn
from mol.model.modules.pairformer import PairformerStack
from mol.model.modules.primitives import LinearNoBias
from mol.model.triangular.layers import LayerNorm
from mol.model.utils import broadcast_token_to_atom, one_hot

class ConfidenceHead(nn.Module):

    def __init__(self, n_blocks: int=4, c_s: int=384, c_z: int=128, c_s_inputs: int=449, b_pae: int=64, b_pde: int=64, b_plddt: int=50, b_resolved: int=2, max_atoms_per_token: int=20, pairformer_dropout: float=0.0, blocks_per_ckpt: Optional[int]=None, distance_bin_start: float=3.25, distance_bin_end: float=52.0, distance_bin_step: float=1.25, stop_gradient: bool=True, hidden_scale_up: bool=False) -> None:
        super(ConfidenceHead, self).__init__()
        self.n_blocks = n_blocks
        self.c_s = c_s
        self.c_z = c_z
        self.c_s_inputs = c_s_inputs
        self.b_pae = b_pae
        self.b_pde = b_pde
        self.b_plddt = b_plddt
        self.b_resolved = b_resolved
        self.max_atoms_per_token = max_atoms_per_token
        self.stop_gradient = stop_gradient
        self.linear_no_bias_s1 = LinearNoBias(in_features=self.c_s_inputs, out_features=self.c_z)
        self.linear_no_bias_s2 = LinearNoBias(in_features=self.c_s_inputs, out_features=self.c_z)
        lower_bins = torch.arange(distance_bin_start, distance_bin_end, distance_bin_step)
        upper_bins = torch.cat([lower_bins[1:], lower_bins.new_tensor([1000000.0])], dim=-1)
        self.lower_bins = nn.Parameter(lower_bins, requires_grad=False)
        self.upper_bins = nn.Parameter(upper_bins, requires_grad=False)
        self.num_bins = len(lower_bins)
        self.linear_no_bias_d = LinearNoBias(in_features=self.num_bins, out_features=self.c_z)
        self.linear_no_bias_d_wo_onehot = LinearNoBias(in_features=1, out_features=self.c_z)
        self.pairformer_stack = PairformerStack(c_z=self.c_z, c_s=self.c_s, n_blocks=n_blocks, dropout=pairformer_dropout, blocks_per_ckpt=blocks_per_ckpt, hidden_scale_up=hidden_scale_up)
        self.linear_no_bias_pae = LinearNoBias(in_features=self.c_z, out_features=self.b_pae)
        self.linear_no_bias_pde = LinearNoBias(in_features=self.c_z, out_features=self.b_pde)
        self.plddt_weight = nn.Parameter(data=torch.empty(size=(self.max_atoms_per_token, self.c_s, self.b_plddt)))
        self.resolved_weight = nn.Parameter(data=torch.empty(size=(self.max_atoms_per_token, self.c_s, self.b_resolved)))
        self.input_strunk_ln = LayerNorm(self.c_s)
        self.pae_ln = LayerNorm(self.c_z)
        self.pde_ln = LayerNorm(self.c_z)
        self.plddt_ln = LayerNorm(self.c_s)
        self.resolved_ln = LayerNorm(self.c_s)
        with torch.no_grad():
            nn.init.zeros_(self.linear_no_bias_pae.weight)
            nn.init.zeros_(self.linear_no_bias_pde.weight)
            nn.init.zeros_(self.plddt_weight)
            nn.init.zeros_(self.resolved_weight)

    def forward(self, input_feature_dict: dict[str, Union[torch.Tensor, int, float, dict]], s_inputs: torch.Tensor, s_trunk: torch.Tensor, z_trunk: torch.Tensor, pair_mask: torch.Tensor, x_pred_coords: torch.Tensor, use_embedding: bool=True, triangle_multiplicative: str='torch', triangle_attention: str='torch', inplace_safe: bool=False, chunk_size: Optional[int]=None, pair_transition_chunk_size: Optional[int]=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.stop_gradient:
            s_inputs = s_inputs.detach()
            s_trunk = s_trunk.detach()
            z_trunk = z_trunk.detach()
        s_trunk = self.input_strunk_ln(torch.clamp(s_trunk, min=-512, max=512))
        if not use_embedding:
            if inplace_safe:
                z_trunk *= 0
            else:
                z_trunk = 0 * z_trunk
        x_rep_atom_mask = input_feature_dict['distogram_rep_atom_mask'].bool()
        x_pred_rep_coords = x_pred_coords[..., x_rep_atom_mask, :]
        N_sample = x_pred_rep_coords.size(-3)
        z_init = self.linear_no_bias_s1(s_inputs)[..., None, :, :] + self.linear_no_bias_s2(s_inputs)[..., None, :]
        z_trunk = z_init + z_trunk
        if not self.training:
            del z_init
            torch.cuda.empty_cache()
        (plddt_preds, pae_preds, pde_preds, resolved_preds) = ([], [], [], [])
        for i in range(N_sample):
            (plddt_pred, pae_pred, pde_pred, resolved_pred) = self.memory_efficient_forward(input_feature_dict=input_feature_dict, s_trunk=s_trunk.clone() if inplace_safe else s_trunk, z_pair=z_trunk.clone() if inplace_safe else z_trunk, pair_mask=pair_mask, x_pred_rep_coords=x_pred_rep_coords[..., i, :, :], triangle_multiplicative=triangle_multiplicative, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size, pair_transition_chunk_size=pair_transition_chunk_size)
            if z_trunk.shape[-2] > 2000 and (not self.training):
                pae_pred = pae_pred.cpu()
                pde_pred = pde_pred.cpu()
                torch.cuda.empty_cache()
            plddt_preds.append(plddt_pred)
            pae_preds.append(pae_pred)
            pde_preds.append(pde_pred)
            resolved_preds.append(resolved_pred)
        plddt_preds = torch.stack(plddt_preds, dim=-3)
        pae_preds = torch.stack(pae_preds, dim=-4)
        pde_preds = torch.stack(pde_preds, dim=-4)
        resolved_preds = torch.stack(resolved_preds, dim=-3)
        return (plddt_preds, pae_preds, pde_preds, resolved_preds)

    def memory_efficient_forward(self, input_feature_dict: dict[str, Union[torch.Tensor, int, float, dict]], s_trunk: torch.Tensor, z_pair: torch.Tensor, pair_mask: torch.Tensor, x_pred_rep_coords: torch.Tensor, triangle_multiplicative: str='torch', triangle_attention: str='torch', inplace_safe: bool=False, chunk_size: Optional[int]=None, pair_transition_chunk_size: Optional[int]=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.amp.autocast('cuda', enabled=False):
            x_pred_rep_coords = x_pred_rep_coords.to(torch.float32)
            distance_pred = torch.cdist(x_pred_rep_coords, x_pred_rep_coords)
        if inplace_safe:
            z_pair += self.linear_no_bias_d(one_hot(x=distance_pred, lower_bins=self.lower_bins, upper_bins=self.upper_bins))
            z_pair += self.linear_no_bias_d_wo_onehot(distance_pred.unsqueeze(dim=-1))
        else:
            z_pair = z_pair + self.linear_no_bias_d(one_hot(x=distance_pred, lower_bins=self.lower_bins, upper_bins=self.upper_bins))
            z_pair = z_pair + self.linear_no_bias_d_wo_onehot(distance_pred.unsqueeze(dim=-1))
        (s_single, z_pair) = self.pairformer_stack(s_trunk, z_pair, pair_mask, triangle_multiplicative=triangle_multiplicative, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size, pairformer_transition_chunk_size=pair_transition_chunk_size)
        z_pair = z_pair.to(torch.float32)
        s_single = s_single.to(torch.float32)
        atom_to_token_idx = input_feature_dict['atom_to_token_idx']
        atom_to_tokatom_idx = input_feature_dict['atom_to_tokatom_idx']
        with torch.amp.autocast('cuda', enabled=False):
            pae_pred = self.linear_no_bias_pae(self.pae_ln(z_pair))
            pde_pred = self.linear_no_bias_pde(self.pde_ln(z_pair + z_pair.transpose(-2, -3)))
            a = broadcast_token_to_atom(x_token=s_single, atom_to_token_idx=atom_to_token_idx)
            plddt_pred = torch.einsum('...nc,ncb->...nb', self.plddt_ln(a), self.plddt_weight[atom_to_tokatom_idx])
            resolved_pred = torch.einsum('...nc,ncb->...nb', self.resolved_ln(a), self.resolved_weight[atom_to_tokatom_idx])
        if not self.training and z_pair.shape[-2] > 2000:
            torch.cuda.empty_cache()
        return (plddt_pred, pae_pred, pde_pred, resolved_pred)
