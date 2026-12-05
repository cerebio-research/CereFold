import copy
import random
from collections import defaultdict
from typing import Any, Optional
import numpy as np
import torch
from biotite.structure import AtomArray
from scipy.spatial.distance import cdist
from protenix.data.tokenizer import TokenArray

def identify_mol_type(ref_space_uid: torch.Tensor, atom_sums: torch.Tensor, chain_id: torch.Tensor, chain_lengths: torch.Tensor) -> torch.Tensor:
    assert ref_space_uid.shape == atom_sums.shape, 'ref_space_uid and atom_sums must have the same shape.'
    is_metal = torch.zeros_like(ref_space_uid, dtype=torch.bool)
    first_indices = torch.zeros_like(ref_space_uid, dtype=torch.long)
    last_indices = torch.zeros_like(ref_space_uid, dtype=torch.long)
    (unique_ids, counts) = torch.unique(ref_space_uid, return_counts=True)
    for (unique_id, count) in zip(unique_ids, counts):
        mask = ref_space_uid == unique_id
        first_index = mask.nonzero(as_tuple=False)[0].item()
        last_index = mask.nonzero(as_tuple=False)[-1].item()
        first_indices[mask] = first_index
        last_indices[mask] = last_index
        atom_sum = atom_sums[mask]
        if count == 1 and chain_lengths[chain_id[mask].long()] == 1:
            is_metal[mask] = atom_sum == 1
    return (is_metal, first_indices, last_indices)

def get_interface_token(chain_id: torch.Tensor, reference_chain_id: torch.Tensor, token_distance: torch.Tensor, token_distance_mask: torch.Tensor, interface_minimal_distance: int=15) -> torch.Tensor:
    expand_reference_chain_id = torch.zeros(chain_id.size(), dtype=torch.int)
    for _chain_id in reference_chain_id:
        expand_reference_chain_id += chain_id == _chain_id
    mask_distance = token_distance < interface_minimal_distance
    mask_diff_chain = (chain_id[None, :] != chain_id[:, None])[expand_reference_chain_id.nonzero(as_tuple=True)[0]]
    mask = mask_distance * mask_diff_chain * token_distance_mask
    mask_interface = torch.sum(mask, dim=-1)
    interface_token_indices = torch.nonzero(mask_interface, as_tuple=True)[0]
    return interface_token_indices

def get_spatial_crop_index(tokens: torch.Tensor, chain_id: torch.Tensor, token_distance: torch.Tensor, token_distance_mask: torch.Tensor, reference_chain_id: torch.Tensor, ref_space_uid_token: torch.Tensor, crop_size: int, crop_complete_ligand_unstdRes: bool=False, interface_crop: bool=False, interface_minimal_distance: int=15) -> torch.Tensor:
    if interface_crop and interface_minimal_distance is not None:
        reference_token_indices = get_interface_token(chain_id=chain_id, reference_chain_id=reference_chain_id, token_distance=token_distance, token_distance_mask=token_distance_mask, interface_minimal_distance=interface_minimal_distance)
        if len(reference_token_indices) < 1 and len(reference_chain_id) == 1:
            reference_token_indices = torch.nonzero(token_distance_mask.bool().any(-1), as_tuple=True)[0]
    else:
        reference_token_indices = torch.nonzero(token_distance_mask.bool().any(-1), as_tuple=True)[0]
    assert len(reference_token_indices) > 0, 'No resolved atoms in reference tokens!'
    random_idx = torch.randint(0, reference_token_indices.shape[0], (1,)).item()
    reference_token_idx = reference_token_indices[random_idx].item()
    assert token_distance_mask[reference_token_idx].bool().any(), 'Select a unresolved reference token'
    distance_to_reference = token_distance[reference_token_idx]
    noise_break_tie = torch.arange(0, distance_to_reference.shape[0]).float() * 0.001
    distance_to_reference_mask = token_distance_mask[reference_token_idx]
    distance_to_reference = torch.where(distance_to_reference_mask.bool(), distance_to_reference, torch.inf)
    nearest_k = min(crop_size, tokens.shape[0])
    selected_token_indices = torch.topk(distance_to_reference + noise_break_tie, nearest_k, largest=False).indices.sort().values

    def drop_uncompleted_mol(selected_token_indices):
        selected_uid = ref_space_uid_token[selected_token_indices]
        mask = torch.ones_like(ref_space_uid_token, dtype=torch.bool)
        mask[selected_token_indices] = False
        unselected_uid = ref_space_uid_token[mask]
        overlap_uid = torch.Tensor(np.intersect1d(selected_uid, unselected_uid))
        remain_indices = selected_token_indices[~torch.isin(selected_uid, overlap_uid)].long()
        return remain_indices
    selected_token_indices = torch.flatten(selected_token_indices)
    if crop_complete_ligand_unstdRes is True:
        selected_token_indices = drop_uncompleted_mol(selected_token_indices)
    assert selected_token_indices.shape[0] <= crop_size, f'Spatial cropping crop {selected_token_indices.shape[0]}, more than {crop_size} tokens!!'
    return (selected_token_indices, reference_token_idx)

def get_continues_crop_index(tokens: torch.Tensor, chain_id: torch.Tensor, ref_space_uid_token: torch.Tensor, atom_sums: torch.Tensor, crop_size: int, crop_complete_ligand_unstdRes: Optional[bool]=False, drop_last: Optional[bool]=False, remove_metal: Optional[bool]=False) -> torch.Tensor:
    unique_chain_id = torch.unique(chain_id)
    chain_lengths = torch.bincount(chain_id.long())
    chain_offset_list = torch.tensor([torch.where(chain_id == chain_idx)[0][0] for chain_idx in unique_chain_id])
    (is_metal, uid_first_indices, uid_last_indices) = identify_mol_type(ref_space_uid_token, atom_sums, chain_id, chain_lengths)

    def _qualify_crop_size(cur_crop_size, crop_size_min, N_added):
        if cur_crop_size < crop_size_min:
            return False
        if cur_crop_size + N_added > crop_size:
            return False
        return True

    def _determine_start_end_point(start_idx, end_idx, crop_size_min, N_added):
        if start_idx == end_idx:
            return (start_idx, end_idx)
        left_start_point = right_start_point = start_idx
        if uid_first_indices[start_idx] != start_idx:
            start_in_middle = True
            left_start_point = uid_first_indices[start_idx]
            right_start_point = uid_last_indices[start_idx] + 1
        else:
            start_in_middle = False
        left_end_point = right_end_point = end_idx
        if end_idx > 0 and uid_last_indices[end_idx - 1] != end_idx - 1:
            end_in_middle = True
            left_end_point = uid_first_indices[end_idx - 1]
            right_end_point = uid_last_indices[end_idx - 1] + 1
        else:
            end_in_middle = False
        if start_in_middle is False and end_in_middle is False:
            return (start_idx, end_idx)
        elif start_in_middle is True and end_in_middle is True:
            start_in_middle = False
            start_idx = left_start_point
        if start_in_middle is False and end_in_middle is True:
            left_crop_size = left_end_point - start_idx
            right_crop_size = right_end_point - start_idx
            is_left_ok = _qualify_crop_size(left_crop_size, crop_size_min, N_added)
            is_right_ok = _qualify_crop_size(right_crop_size, crop_size_min, N_added)
            if is_left_ok and is_right_ok:
                end_idx = left_end_point if torch.randint(low=0, high=2, size=(1,)).item() == 0 else right_end_point
                return (start_idx, end_idx)
            elif is_left_ok:
                return (start_idx, left_end_point)
            elif is_right_ok:
                return (start_idx, right_end_point)
            elif drop_last is True:
                end_point = left_end_point
                while end_point - start_idx + N_added > crop_size:
                    if end_point > start_idx:
                        end_point = uid_first_indices[end_point - 1]
                    else:
                        break
                return (start_idx, end_point)
            else:
                cur_crop_size = min(end_idx - start_idx, crop_size - N_added)
                return (start_idx, start_idx + cur_crop_size)
        elif start_in_middle is True and end_in_middle is False:
            left_crop_size = end_idx - left_start_point
            right_crop_size = end_idx - right_start_point
            is_left_ok = _qualify_crop_size(left_crop_size, crop_size_min, N_added)
            is_right_ok = _qualify_crop_size(right_crop_size, crop_size_min, N_added)
            if is_left_ok and is_right_ok:
                start_idx = left_start_point if torch.randint(low=0, high=2, size=(1,)).item() == 0 else right_start_point
                return (start_idx, end_idx)
            elif is_left_ok:
                return (left_start_point, end_idx)
            elif is_right_ok:
                return (right_start_point, end_idx)
            elif drop_last is True:
                return (right_start_point, end_idx)
            else:
                return (start_idx, end_idx)
    chain_shuffle_index = torch.randperm(len(unique_chain_id))
    selected_token_indices = []
    N_added = 0
    N_remaining = len(tokens)
    if remove_metal is True:
        N_remaining -= sum(is_metal).item()
    for idx in chain_shuffle_index:
        if N_added >= crop_size:
            break
        curr_is_metal = is_metal[chain_offset_list[idx]]
        if remove_metal is True and curr_is_metal:
            continue
        chain_length = chain_lengths[unique_chain_id[idx].int()]
        N_remaining -= chain_length
        crop_size_min = min(chain_length, max(0, crop_size - (N_added + N_remaining)))
        crop_size_max = min(crop_size - N_added, chain_length)
        if crop_size_min > crop_size_max:
            print(f'error crop_size: {crop_size_min} > {crop_size_max}')
        chain_crop_size = torch.randint(low=crop_size_min, high=crop_size_max + 1, size=(1,), device=tokens.device).item()
        chain_crop_start = torch.randint(low=0, high=chain_length - chain_crop_size + 1, size=(1,), device=tokens.device).item()
        chain_offset = chain_offset_list[idx]
        start_token_index = chain_offset + chain_crop_start
        end_token_index = chain_offset + chain_crop_start + chain_crop_size
        if crop_complete_ligand_unstdRes is True:
            (start_token_index, end_token_index) = _determine_start_end_point(start_token_index, end_token_index, crop_size_min, N_added)
            assert end_token_index >= start_token_index, f'invalid crop indices!! {start_token_index}, {end_token_index}'
            chain_crop_size = end_token_index - start_token_index
        selected_token_indices.append(torch.arange(start_token_index, end_token_index))
        N_added += chain_crop_size
        if crop_complete_ligand_unstdRes is True and drop_last is True:
            if start_token_index < end_token_index:
                assert uid_first_indices[start_token_index] == start_token_index
                assert uid_last_indices[end_token_index - 1] == end_token_index - 1
    selected_token_indices = torch.concat(selected_token_indices).sort().values
    selected_token_indices = torch.flatten(selected_token_indices)
    if drop_last is True:
        assert selected_token_indices.shape[0] <= crop_size, f'Continuous cropping crop {selected_token_indices.shape[0]}, more than {crop_size} tokens!!'
    return selected_token_indices

class CropData(object):

    def __init__(self, crop_size: int, ref_chain_indices: list[int], token_array: TokenArray, atom_array: AtomArray, method_weights: list[float]=[0.2, 0.4, 0.4], contiguous_crop_complete_lig: bool=False, spatial_crop_complete_lig: bool=False, drop_last: bool=False, remove_metal: bool=False) -> None:
        self.crop_size = crop_size
        self.ref_chain_indices = ref_chain_indices
        self.token_array = token_array
        self.atom_array = atom_array
        self.method_weights = method_weights
        self.cand_crop_methods = ['ContiguousCropping', 'SpatialCropping', 'SpatialInterfaceCropping']
        self.contiguous_crop_complete_lig = contiguous_crop_complete_lig
        self.spatial_crop_complete_lig = spatial_crop_complete_lig
        self.drop_last = drop_last
        self.remove_metal = remove_metal

    def random_crop_method(self) -> str:
        return random.choices(self.cand_crop_methods, k=1, weights=self.method_weights)[0]

    def get_token_dist_mat(self, token_indices_in_ref: np.ndarray) -> np.ndarray:
        centre_atom_indices = self.token_array.get_annotation('centre_atom_index')
        centre_atom_coords = self.atom_array.coord[centre_atom_indices]
        partial_token_dist_matrix = cdist(centre_atom_coords[token_indices_in_ref], centre_atom_coords, 'euclidean')
        assert partial_token_dist_matrix.shape == (len(token_indices_in_ref), len(self.token_array))
        return partial_token_dist_matrix

    def extract_info(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
        tokens = self.token_array.get_values()
        chain_id = []
        token_dist_mask_1d = []
        token_indices_in_ref = []
        token_centre_atom_indices = self.token_array.get_annotation('centre_atom_index')
        centre_atoms = self.atom_array[token_centre_atom_indices]
        chain_id = centre_atoms.asym_id_int
        token_dist_mask_1d = centre_atoms.is_resolved
        token_indices_in_ref = np.where(np.isin(centre_atoms.asym_id_int, self.ref_chain_indices))[0]
        is_ligand = centre_atoms.is_ligand
        tokens = torch.Tensor(tokens)
        chain_id = torch.Tensor(chain_id)
        token_dist_mask_1d = torch.Tensor(token_dist_mask_1d)
        is_ligand = torch.Tensor(is_ligand)
        return (tokens, chain_id, token_dist_mask_1d, token_indices_in_ref, is_ligand)

    def crop_by_indices(self, selected_token_indices: torch.Tensor) -> tuple[TokenArray, AtomArray, dict[str, Any], dict[str, Any]]:
        return self.select_by_token_indices(token_array=self.token_array, atom_array=self.atom_array, selected_token_indices=selected_token_indices)

    @staticmethod
    def select_by_token_indices(token_array: TokenArray, atom_array: AtomArray, selected_token_indices: torch.Tensor) -> tuple[TokenArray, AtomArray, dict[str, Any], dict[str, Any]]:
        cropped_token_array = copy.deepcopy(token_array[selected_token_indices])
        cropped_atom_indices = []
        totol_atom_num = 0
        for (idx, token) in enumerate(cropped_token_array):
            cropped_atom_indices.extend(token.atom_indices)
            centre_idx_in_token_atoms = token.atom_indices.index(token.centre_atom_index)
            token_atom_num = len(token.atom_indices)
            token.atom_indices = list(range(totol_atom_num, totol_atom_num + token_atom_num))
            token.centre_atom_index = token.atom_indices[centre_idx_in_token_atoms]
            totol_atom_num += token_atom_num
        cropped_atom_array = copy.deepcopy(atom_array[cropped_atom_indices])
        assert len(cropped_token_array) == selected_token_indices.shape[0]
        return (cropped_token_array, cropped_atom_array)

    def get_crop_indices(self, crop_method: str=None) -> torch.Tensor:
        (tokens, chain_id, token_dist_mask_1d, token_indices_in_ref, is_ligand) = self.extract_info()
        assert crop_method in self.cand_crop_methods, f'Unknown crop method: {crop_method}'
        ref_space_uid_token = self.atom_array.ref_space_uid[self.token_array.get_annotation('centre_atom_index')]
        atom_num_in_tokens = []
        for token in self.token_array:
            atom_num_in_tokens.append(len(token.atom_indices))
        uid_num_dict = defaultdict(int)
        for (idx, uid) in enumerate(ref_space_uid_token):
            uid_num_dict[uid] += atom_num_in_tokens[idx]
        atom_sums = torch.tensor([uid_num_dict[uid] for (idx, uid) in enumerate(ref_space_uid_token)])
        assert (atom_sums > 0).all().item(), 'zero atoms'
        ref_space_uid_token = torch.Tensor(ref_space_uid_token)
        if crop_method == 'ContiguousCropping':
            selected_token_indices = get_continues_crop_index(tokens=tokens, chain_id=chain_id, ref_space_uid_token=ref_space_uid_token, atom_sums=atom_sums, crop_size=self.crop_size, crop_complete_ligand_unstdRes=self.contiguous_crop_complete_lig, drop_last=self.drop_last, remove_metal=self.remove_metal)
            reference_token_index = -1
        else:
            interface_crop = True if crop_method == 'SpatialInterfaceCropping' else False
            token_distance = self.get_token_dist_mat(token_indices_in_ref=token_indices_in_ref)
            token_distance_mask = token_dist_mask_1d[token_indices_in_ref][:, None] * token_dist_mask_1d[None, :]
            (selected_token_indices, reference_token_index) = get_spatial_crop_index(tokens=tokens, chain_id=chain_id, token_distance=torch.Tensor(token_distance), token_distance_mask=torch.Tensor(token_distance_mask), reference_chain_id=self.ref_chain_indices, ref_space_uid_token=ref_space_uid_token, crop_size=self.crop_size, crop_complete_ligand_unstdRes=self.spatial_crop_complete_lig, interface_crop=interface_crop)
        return (selected_token_indices, token_indices_in_ref[reference_token_index].item())
