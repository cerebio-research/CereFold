from collections import defaultdict
from typing import Optional, Union
import numpy as np
import torch
from biotite.structure import Atom, AtomArray, get_residue_starts
from sklearn.neighbors import KDTree
from protenix.data.constants import get_all_elems, STD_RESIDUES, STD_RESIDUES_WITH_GAP
from protenix.data.tokenizer import Token, TokenArray
from protenix.data.utils import get_atom_level_token_mask, get_ligand_polymer_bond_mask
from protenix.utils.geometry import angle_3p, random_transform

class Featurizer(object):

    def __init__(self, cropped_token_array: TokenArray, cropped_atom_array: AtomArray, ref_pos_augment: bool=True, lig_atom_rename: bool=False, include_discont_poly_poly_bonds: bool=False) -> None:
        self.cropped_token_array = cropped_token_array
        self.cropped_atom_array = cropped_atom_array
        self.ref_pos_augment = ref_pos_augment
        self.lig_atom_rename = lig_atom_rename
        self.include_discont_poly_poly_bonds = include_discont_poly_poly_bonds

    @staticmethod
    def encoder(encode_def_dict_or_list: Optional[Union[dict, list[str]]], input_list: list[str]) -> torch.Tensor:
        num_keys = len(encode_def_dict_or_list)
        if isinstance(encode_def_dict_or_list, dict):
            assert num_keys == max(encode_def_dict_or_list.values()) + 1, 'Do not use discontinuous number, which might causing potential bugs in the code'
            idx_map = encode_def_dict_or_list
        elif isinstance(encode_def_dict_or_list, list):
            idx_map = {key: idx for (idx, key) in enumerate(encode_def_dict_or_list)}
        else:
            raise TypeError(f'encode_def_dict_or_list must be a list or dict, but got {type(encode_def_dict_or_list)}')
        indices = torch.tensor([idx_map[item] for item in input_list], dtype=torch.long)
        return torch.nn.functional.one_hot(indices, num_classes=num_keys).float()

    @staticmethod
    def restype_onehot_encoded(restype_list: list[str]) -> torch.Tensor:
        return Featurizer.encoder(STD_RESIDUES_WITH_GAP, restype_list)

    @staticmethod
    def elem_onehot_encoded(elem_list: list[str]) -> torch.Tensor:
        return Featurizer.encoder(get_all_elems(), elem_list)

    @staticmethod
    def ref_atom_name_chars_encoded(atom_names: list[str]) -> torch.Tensor:
        n = len(atom_names)
        padded = ''.join((name.ljust(4)[:4] for name in atom_names))
        char_codes = np.frombuffer(padded.encode('ascii'), dtype=np.uint8)
        indices = (char_codes.astype(np.int64) - 32).clip(0, 63)
        indices_tensor = torch.from_numpy(indices).reshape(n, 4)
        return torch.nn.functional.one_hot(indices_tensor, num_classes=64).float()

    @staticmethod
    def get_prot_nuc_frame(token: Token, centre_atom: Atom) -> tuple[int, list[int]]:
        if centre_atom.mol_type == 'protein':
            abc_atom_name = ['N', 'CA', 'C']
        else:
            abc_atom_name = ["C1'", "C3'", "C4'"]
        idx_in_atom_indices = []
        for i in abc_atom_name:
            if centre_atom.mol_type == 'protein' and 'N' not in token.atom_names:
                return (0, [-1, -1, -1])
            elif centre_atom.mol_type != 'protein' and "C1'" not in token.atom_names:
                return (0, [-1, -1, -1])
            idx_in_atom_indices.append(token.atom_names.index(i))
        has_frame = 1
        frame_atom_index = [token.atom_indices[i] for i in idx_in_atom_indices]
        return (has_frame, frame_atom_index)

    @staticmethod
    def get_lig_frame(token: Token, centre_atom: Atom, lig_res_ref_conf_kdtree: dict[str, tuple[KDTree, list[int]]], ref_pos: torch.Tensor, ref_mask: torch.Tensor) -> tuple[int, list[int]]:
        (kdtree, atom_ids) = lig_res_ref_conf_kdtree[centre_atom.ref_space_uid]
        b_ref_pos = ref_pos[token.centre_atom_index]
        b_idx = token.centre_atom_index
        if kdtree is None:
            frame_atom_index = [-1, b_idx, -1]
            has_frame = 0
        else:
            (_dist, ind) = kdtree.query([b_ref_pos], k=3)
            (a_idx, c_idx) = (atom_ids[ind[0][1]], atom_ids[ind[0][2]])
            frame_atom_index = [a_idx, b_idx, c_idx]
            has_frame = all([ref_mask[idx] for idx in frame_atom_index])
            if has_frame:
                vec1 = ref_pos[frame_atom_index[1]] - ref_pos[frame_atom_index[0]]
                vec2 = ref_pos[frame_atom_index[2]] - ref_pos[frame_atom_index[1]]
                is_zero_norm = np.isclose(np.linalg.norm(vec1, axis=-1), 0) or np.isclose(np.linalg.norm(vec2, axis=-1), 0)
                if is_zero_norm:
                    has_frame = 0
                else:
                    theta_degrees = angle_3p(*[ref_pos[idx] for idx in frame_atom_index])
                    is_colinear = theta_degrees <= 25 or theta_degrees >= 155
                    if is_colinear:
                        has_frame = 0
        return (has_frame, frame_atom_index)

    @staticmethod
    def get_token_frame(token_array: TokenArray, atom_array: AtomArray, ref_pos: torch.Tensor, ref_mask: torch.Tensor) -> TokenArray:
        token_array_w_frame = token_array
        atom_level_token_mask = get_atom_level_token_mask(token_array, atom_array)
        lig_res_ref_conf_kdtree = {}
        lig_atom_array = atom_array[(atom_array.mol_type == 'ligand') | ~np.isin(atom_array.res_name, list(STD_RESIDUES.keys())) | atom_level_token_mask]
        for ref_space_uid in np.unique(lig_atom_array.ref_space_uid):
            atom_ids = np.where(atom_array.ref_space_uid == ref_space_uid)[0]
            if len(atom_ids) >= 3:
                kdtree = KDTree(ref_pos[atom_ids], metric='euclidean')
            else:
                kdtree = None
            lig_res_ref_conf_kdtree[ref_space_uid] = (kdtree, atom_ids)
        has_frame = []
        for token in token_array_w_frame:
            centre_atom = atom_array[token.centre_atom_index]
            if centre_atom.mol_type != 'ligand' and centre_atom.res_name in STD_RESIDUES and (len(token.atom_indices) > 1):
                (has_frame, frame_atom_index) = Featurizer.get_prot_nuc_frame(token, centre_atom)
            else:
                (has_frame, frame_atom_index) = Featurizer.get_lig_frame(token, centre_atom, lig_res_ref_conf_kdtree, ref_pos, ref_mask)
            token.has_frame = has_frame
            token.frame_atom_index = frame_atom_index
        return token_array_w_frame

    def get_token_features(self) -> dict[str, torch.Tensor]:
        token_features = {}
        centre_atoms_indices = self.cropped_token_array.get_annotation('centre_atom_index')
        centre_atoms = self.cropped_atom_array[centre_atoms_indices]
        restype = centre_atoms.cano_seq_resname
        restype_onehot = self.restype_onehot_encoded(restype)
        token_features['token_index'] = torch.arange(0, len(self.cropped_token_array))
        token_features['residue_index'] = torch.from_numpy(centre_atoms.res_id.astype(np.int64))
        token_features['asym_id'] = torch.from_numpy(centre_atoms.asym_id_int.astype(np.int64))
        token_features['entity_id'] = torch.from_numpy(centre_atoms.entity_id_int.astype(np.int64))
        token_features['sym_id'] = torch.from_numpy(centre_atoms.sym_id_int.astype(np.int64))
        token_features['restype'] = restype_onehot
        return token_features

    def get_chain_perm_features(self) -> dict[str, torch.Tensor]:
        chain_perm_features = {}
        chain_perm_features['mol_id'] = torch.from_numpy(self.cropped_atom_array.mol_id.astype(np.int64))
        chain_perm_features['mol_atom_index'] = torch.from_numpy(self.cropped_atom_array.mol_atom_index.astype(np.int64))
        chain_perm_features['entity_mol_id'] = torch.from_numpy(self.cropped_atom_array.entity_mol_id.astype(np.int64))
        return chain_perm_features

    def get_renamed_atom_names(self) -> np.ndarray:
        res_starts = get_residue_starts(self.cropped_atom_array, add_exclusive_stop=True)
        new_atom_names = self.cropped_atom_array.atom_name.copy()
        for (start, stop) in zip(res_starts[:-1], res_starts[1:]):
            res_mol_type = self.cropped_atom_array.mol_type[start]
            if res_mol_type != 'ligand':
                continue
            elem_count = defaultdict(int)
            new_res_atom_names = []
            for elem in self.cropped_atom_array.element[start:stop]:
                elem_count[elem] += 1
                new_res_atom_names.append(f'{elem.upper()}{elem_count[elem]}')
            new_atom_names[start:stop] = new_res_atom_names
        return new_atom_names

    def get_reference_features(self) -> dict[str, torch.Tensor]:
        ref_pos = np.empty_like(self.cropped_atom_array.ref_pos)
        for ref_space_uid in np.unique(self.cropped_atom_array.ref_space_uid):
            mask = self.cropped_atom_array.ref_space_uid == ref_space_uid
            ref_pos[mask] = random_transform(self.cropped_atom_array.ref_pos[mask], apply_augmentation=self.ref_pos_augment, centralize=True)
        ref_features = {}
        ref_features['ref_pos'] = torch.Tensor(ref_pos)
        ref_features['ref_mask'] = torch.from_numpy(self.cropped_atom_array.ref_mask.astype(np.int64))
        ref_features['ref_element'] = Featurizer.elem_onehot_encoded(self.cropped_atom_array.element).long()
        ref_features['ref_charge'] = torch.from_numpy(self.cropped_atom_array.ref_charge.astype(np.int64))
        if self.lig_atom_rename:
            atom_names = self.get_renamed_atom_names()
        else:
            atom_names = self.cropped_atom_array.atom_name
        ref_features['ref_atom_name_chars'] = Featurizer.ref_atom_name_chars_encoded(atom_names).long()
        ref_features['ref_space_uid'] = torch.from_numpy(self.cropped_atom_array.ref_space_uid.astype(np.int64))
        token_array_with_frame = self.get_token_frame(token_array=self.cropped_token_array, atom_array=self.cropped_atom_array, ref_pos=ref_features['ref_pos'], ref_mask=ref_features['ref_mask'])
        ref_features['has_frame'] = torch.from_numpy(np.array(token_array_with_frame.get_annotation('has_frame')).astype(np.int64))
        ref_features['frame_atom_index'] = torch.from_numpy(np.array(token_array_with_frame.get_annotation('frame_atom_index')).astype(np.int64))
        return ref_features

    def _get_atom_to_token_idx(self) -> np.ndarray:
        if hasattr(self, '_atom_to_token_idx_cache'):
            return self._atom_to_token_idx_cache
        n_atoms = len(self.cropped_atom_array)
        atom_idx_to_token_idx = np.full(n_atoms, -1, dtype=int)
        for (idx, token) in enumerate(self.cropped_token_array.tokens):
            for atom_idx in token.atom_indices:
                atom_idx_to_token_idx[atom_idx] = idx
        self._atom_to_token_idx_cache = atom_idx_to_token_idx
        return atom_idx_to_token_idx

    def get_bond_features(self) -> dict[str, torch.Tensor]:
        bond_array = self.cropped_atom_array.bonds.as_array()
        bond_atom_i = bond_array[:, 0]
        bond_atom_j = bond_array[:, 1]
        ref_space_uid = self.cropped_atom_array.ref_space_uid
        polymer_mask = np.isin(self.cropped_atom_array.mol_type, ['protein', 'dna', 'rna'])
        std_res_mask = np.isin(self.cropped_atom_array.res_name, list(STD_RESIDUES.keys())) & polymer_mask
        unstd_res_mask = ~std_res_mask & polymer_mask
        std_std_bond_mask = std_res_mask[bond_atom_i] & std_res_mask[bond_atom_j]
        std_unstd_bond_mask = std_res_mask[bond_atom_i] & unstd_res_mask[bond_atom_j] | std_res_mask[bond_atom_j] & unstd_res_mask[bond_atom_i]
        inter_unstd_bond_mask = unstd_res_mask[bond_atom_i] & unstd_res_mask[bond_atom_j] & (ref_space_uid[bond_atom_i] != ref_space_uid[bond_atom_j])
        kept_mask = ~(std_std_bond_mask | std_unstd_bond_mask | inter_unstd_bond_mask)
        if self.include_discont_poly_poly_bonds:
            res_id_i = self.cropped_atom_array.res_id[bond_atom_i]
            res_id_j = self.cropped_atom_array.res_id[bond_atom_j]
            chain_i = self.cropped_atom_array.chain_id[bond_atom_i]
            chain_j = self.cropped_atom_array.chain_id[bond_atom_j]
            is_discont = (np.abs(res_id_i - res_id_j) > 1) | (chain_i != chain_j)
            kept_mask |= is_discont
        kept_bonds = bond_array[kept_mask]
        atom_idx_to_token_idx = self._get_atom_to_token_idx()
        assert np.all(atom_idx_to_token_idx >= 0), 'Some atoms are not in any token'
        num_tokens = len(self.cropped_token_array)
        token_adj_matrix = np.zeros((num_tokens, num_tokens), dtype=int)
        bond_token_i = atom_idx_to_token_idx[kept_bonds[:, 0]]
        bond_token_j = atom_idx_to_token_idx[kept_bonds[:, 1]]
        token_adj_matrix[bond_token_i, bond_token_j] = 1
        token_adj_matrix[bond_token_j, bond_token_i] = 1
        bond_features = {'token_bonds': torch.Tensor(token_adj_matrix)}
        return bond_features

    def get_extra_features(self) -> dict[str, torch.Tensor]:
        atom_to_token_idx = self._get_atom_to_token_idx()
        extra_features = {}
        extra_features['atom_to_token_idx'] = torch.from_numpy(atom_to_token_idx.astype(np.int64))
        extra_features['atom_to_tokatom_idx'] = torch.from_numpy(self.cropped_atom_array.tokatom_idx.astype(np.int64))
        extra_features['is_protein'] = torch.from_numpy(self.cropped_atom_array.is_protein.astype(np.int64))
        extra_features['is_ligand'] = torch.from_numpy(self.cropped_atom_array.is_ligand.astype(np.int64))
        extra_features['is_dna'] = torch.from_numpy(self.cropped_atom_array.is_dna.astype(np.int64))
        extra_features['is_rna'] = torch.from_numpy(self.cropped_atom_array.is_rna.astype(np.int64))
        if 'resolution' in self.cropped_atom_array._annot:
            extra_features['resolution'] = torch.Tensor([self.cropped_atom_array.resolution[0]])
        else:
            extra_features['resolution'] = torch.Tensor([-1])
        return extra_features

    @staticmethod
    def get_lig_pocket_mask(atom_array: AtomArray, lig_label_asym_id: Union[str, list]) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(lig_label_asym_id, str):
            lig_label_asym_ids = [lig_label_asym_id]
        else:
            lig_label_asym_ids = list(lig_label_asym_id)
        prot_backbone = (atom_array.is_protein & np.isin(atom_array.atom_name, ['C', 'N', 'CA'])).astype(bool)
        kdtree = KDTree(atom_array.coord)
        ligand_mask_list = []
        pocket_mask_list = []
        for lig_label_asym_id in lig_label_asym_ids:
            assert np.isin(lig_label_asym_id, atom_array.label_asym_id), f'{lig_label_asym_id} is not in the label_asym_id of the cropped atom array.'
            ligand_mask = atom_array.label_asym_id == lig_label_asym_id
            lig_pos = atom_array.coord[ligand_mask & atom_array.is_resolved]
            near_atom_indices = np.unique(np.concatenate(kdtree.query_radius(lig_pos, 10.0)))
            near_atoms = np.isin(np.arange(len(atom_array)), near_atom_indices) & atom_array.is_resolved.astype(bool)
            primary_chain_candidates = near_atoms & prot_backbone
            primary_chain_candidates_atoms = atom_array[primary_chain_candidates]
            max_atom = 0
            primary_chain_asym_id_int = None
            for asym_id_int in np.unique(primary_chain_candidates_atoms.asym_id_int):
                n_atoms = np.sum(primary_chain_candidates_atoms.asym_id_int == asym_id_int)
                if n_atoms > max_atom:
                    max_atom = n_atoms
                    primary_chain_asym_id_int = asym_id_int
            assert primary_chain_asym_id_int is not None, f'No primary chain found for ligand (lig_label_asym_id={lig_label_asym_id!r}).'
            pocket_mask = primary_chain_candidates & (atom_array.asym_id_int == primary_chain_asym_id_int)
            ligand_mask_list.append(ligand_mask)
            pocket_mask_list.append(pocket_mask)
        ligand_mask_by_pockets = torch.from_numpy(np.array(ligand_mask_list).astype(np.int64))
        pocket_mask_by_pockets = torch.from_numpy(np.array(pocket_mask_list).astype(np.int64))
        return (ligand_mask_by_pockets, pocket_mask_by_pockets)

    def get_mask_features(self) -> dict[str, torch.Tensor]:
        mask_features = {}
        mask_features['pae_rep_atom_mask'] = torch.from_numpy(self.cropped_atom_array.centre_atom_mask.astype(np.int64))
        mask_features['plddt_m_rep_atom_mask'] = torch.from_numpy(self.cropped_atom_array.plddt_m_rep_atom_mask.astype(np.int64))
        mask_features['distogram_rep_atom_mask'] = torch.from_numpy(self.cropped_atom_array.distogram_rep_atom_mask.astype(np.int64))
        mask_features['modified_res_mask'] = torch.from_numpy(self.cropped_atom_array.modified_res_mask.astype(np.int64))
        lig_polymer_bonds = get_ligand_polymer_bond_mask(self.cropped_atom_array)
        num_atoms = len(self.cropped_atom_array)
        bond_mask_mat = np.zeros((num_atoms, num_atoms))
        for (i, j, _) in lig_polymer_bonds:
            bond_mask_mat[i, j] = 1
            bond_mask_mat[j, i] = 1
        mask_features['bond_mask'] = torch.Tensor(bond_mask_mat).long()
        return mask_features

    def get_all_input_features(self):
        features = {}
        token_features = self.get_token_features()
        features.update(token_features)
        bond_features = self.get_bond_features()
        features.update(bond_features)
        reference_features = self.get_reference_features()
        features.update(reference_features)
        extra_features = self.get_extra_features()
        features.update(extra_features)
        chain_perm_features = self.get_chain_perm_features()
        features.update(chain_perm_features)
        mask_features = self.get_mask_features()
        features.update(mask_features)
        return features

    def get_labels(self) -> dict[str, torch.Tensor]:
        labels = {}
        labels['coordinate'] = torch.Tensor(self.cropped_atom_array.coord)
        labels['coordinate_mask'] = torch.from_numpy(self.cropped_atom_array.is_resolved.astype(np.int64))
        return labels

    def get_atom_permutation_list(self) -> list[list[int]]:
        atom_perm_list = []
        for i in self.cropped_atom_array.res_perm:
            atom_perm_list.append([int(j) for j in i.split('_')])
        idx_i = self.cropped_atom_array.bonds._bonds[:, 0]
        idx_j = self.cropped_atom_array.bonds._bonds[:, 1]
        diff_mask = self.cropped_atom_array.ref_space_uid[idx_i] != self.cropped_atom_array.ref_space_uid[idx_j]
        inter_residue_bonds = self.cropped_atom_array.bonds._bonds[diff_mask]
        fixed_atom_mask = np.isin(np.arange(len(self.cropped_atom_array)), np.unique(inter_residue_bonds[:, :2]))
        fixed_atom_perm_list = []
        res_starts = get_residue_starts(self.cropped_atom_array, add_exclusive_stop=True)
        for (r_start, r_stop) in zip(res_starts[:-1], res_starts[1:]):
            atom_res_perm = np.array(atom_perm_list[r_start:r_stop])
            res_fixed_atom_mask = fixed_atom_mask[r_start:r_stop]
            if np.sum(res_fixed_atom_mask) == 0:
                fixed_atom_perm_list.extend(atom_res_perm.tolist())
                continue
            (n_res_atoms, n_perm) = atom_res_perm.shape
            indices_template = atom_res_perm[:, 0].reshape(n_res_atoms, 1).repeat(n_perm, axis=1)
            fixed_atom_perm = atom_res_perm[res_fixed_atom_mask]
            fixed_indices_template = indices_template[res_fixed_atom_mask]
            unchanged_columns_mask = np.all(fixed_atom_perm == fixed_indices_template, axis=0)
            fixed_atom_res_perm = atom_res_perm[:, unchanged_columns_mask]
            fixed_atom_perm_list.extend(fixed_atom_res_perm.tolist())
        return fixed_atom_perm_list

    @staticmethod
    def get_gt_full_complex_features(atom_array: AtomArray, cropped_atom_array: AtomArray=None, get_cropped_asym_only: bool=True) -> dict[str, torch.Tensor]:
        gt_features = {}
        if cropped_atom_array is not None:
            entity_atom_set = set(zip(cropped_atom_array.entity_mol_id, cropped_atom_array.mol_atom_index))
            mask = [(entity, atom) in entity_atom_set for (entity, atom) in zip(atom_array.entity_mol_id, atom_array.mol_atom_index)]
            if get_cropped_asym_only:
                asyms = np.unique(cropped_atom_array.mol_id)
                mask = mask * np.isin(atom_array.mol_id, asyms)
            atom_array = atom_array[mask]
        gt_features['coordinate'] = torch.Tensor(atom_array.coord)
        gt_features['coordinate_mask'] = torch.from_numpy(atom_array.is_resolved.astype(np.int64))
        gt_features['entity_mol_id'] = torch.from_numpy(atom_array.entity_mol_id.astype(np.int64))
        gt_features['mol_id'] = torch.from_numpy(atom_array.mol_id.astype(np.int64))
        gt_features['mol_atom_index'] = torch.from_numpy(atom_array.mol_atom_index.astype(np.int64))
        gt_features['pae_rep_atom_mask'] = torch.from_numpy(atom_array.centre_atom_mask.astype(np.int64))
        return (gt_features, atom_array)
