from collections import defaultdict
import biotite.structure as struc
import networkx as nx
import numpy as np
from biotite.structure import AtomArray, get_residue_starts
from scipy.spatial import KDTree
from scipy.spatial.distance import cdist
from mol.data.constants import CRYSTALLIZATION_AIDS
from mol.data.utils import get_inter_residue_bonds

class Filter(object):

    @staticmethod
    def remove_hydrogens(atom_array: AtomArray) -> AtomArray:
        return atom_array[~np.isin(atom_array.element, ['H', 'D'])]

    @staticmethod
    def remove_water(atom_array: AtomArray) -> AtomArray:
        return atom_array[~np.isin(atom_array.res_name, ['HOH', 'DOD'])]

    @staticmethod
    def remove_element_X(atom_array: AtomArray) -> AtomArray:
        X_mask = np.zeros(len(atom_array), dtype=bool)
        starts = struc.get_residue_starts(atom_array, add_exclusive_stop=True)
        for (start, stop) in zip(starts[:-1], starts[1:]):
            res_name = atom_array.res_name[start]
            if res_name in ['UNX', 'UNL']:
                X_mask[start:stop] = True
        atom_array = atom_array[~X_mask]
        mask = atom_array.res_name == 'ASX'
        atom_array.res_name[mask] = 'ASP'
        atom_array.atom_name[mask & (atom_array.atom_name == 'XD1')] = 'OD1'
        atom_array.atom_name[mask & (atom_array.atom_name == 'XD2')] = 'OD2'
        atom_array.element[mask & (atom_array.element == 'X')] = 'O'
        mask = atom_array.res_name == 'GLX'
        atom_array.res_name[mask] = 'GLU'
        atom_array.atom_name[mask & (atom_array.atom_name == 'XE1')] = 'OE1'
        atom_array.atom_name[mask & (atom_array.atom_name == 'XE2')] = 'OE2'
        atom_array.element[mask & (atom_array.element == 'X')] = 'O'
        return atom_array

    @staticmethod
    def remove_crystallization_aids(atom_array: AtomArray, entity_poly_type: dict) -> AtomArray:
        non_aids_mask = ~np.isin(atom_array.res_name, CRYSTALLIZATION_AIDS)
        poly_mask = np.isin(atom_array.label_entity_id, list(entity_poly_type.keys()))
        return atom_array[poly_mask | non_aids_mask]

    @staticmethod
    def remove_polymer_chains_all_residues_unknown(atom_array: AtomArray, entity_poly_type: dict) -> AtomArray:
        chain_starts = struc.get_chain_starts(atom_array, add_exclusive_stop=True)
        invalid_chains = []
        for index in range(len(chain_starts) - 1):
            (start, end) = (chain_starts[index], chain_starts[index + 1])
            entity_id = atom_array.label_entity_id[start]
            if entity_poly_type.get(entity_id, 'non-poly') == 'polypeptide(L)' and np.all(atom_array.res_name[start:end] == 'UNK') or (entity_poly_type.get(entity_id, 'non-poly') in ('polyribonucleotide', 'polydeoxyribonucleotide') and np.all(atom_array.res_name[start:end] == 'N')):
                invalid_chains.append((start, end))
        mask = np.ones(len(atom_array), dtype=bool)
        for (start, end) in invalid_chains:
            mask[start:end] = False
        atom_array = atom_array[mask]
        return atom_array

    @staticmethod
    def remove_polymer_chains_too_short(atom_array: AtomArray, entity_poly_type: dict) -> AtomArray:
        chain_starts = struc.get_chain_starts(atom_array, add_exclusive_stop=True)
        invalid_chains = []
        for index in range(len(chain_starts) - 1):
            (start, end) = (chain_starts[index], chain_starts[index + 1])
            entity_id = atom_array.label_entity_id[start]
            num_residue_ids = len(set(atom_array.label_seq_id[start:end]))
            if entity_poly_type.get(entity_id, 'non-poly') in ('polypeptide(L)', 'polyribonucleotide', 'polydeoxyribonucleotide') and num_residue_ids < 4:
                invalid_chains.append((start, end))
        mask = np.ones(len(atom_array), dtype=bool)
        for (start, end) in invalid_chains:
            mask[start:end] = False
        atom_array = atom_array[mask]
        return atom_array

    @staticmethod
    def remove_polymer_chains_with_consecutive_c_alpha_too_far_away(atom_array: AtomArray, entity_poly_type: dict, max_distance: float=10.0) -> AtomArray:
        chain_starts = struc.get_chain_starts(atom_array, add_exclusive_stop=True)
        invalid_chains = []
        for index in range(len(chain_starts) - 1):
            (start, end) = (chain_starts[index], chain_starts[index + 1])
            entity_id = atom_array.label_entity_id[start]
            if entity_poly_type.get(entity_id, 'non-poly') == 'polypeptide(L)':
                peptide_atoms = atom_array[start:end]
                ca_atoms = peptide_atoms[peptide_atoms.atom_name == 'CA']
                seq_ids = ca_atoms.label_seq_id
                seq_ids[seq_ids == '.'] = '-100'
                seq_ids = seq_ids.astype(np.int64)
                dist_square = np.sum((ca_atoms[:-1].coord - ca_atoms[1:].coord) ** 2, axis=-1)
                invalid_neighbor_mask = (dist_square > max_distance ** 2) & (seq_ids[:-1] + 1 == seq_ids[1:])
                if np.any(invalid_neighbor_mask):
                    invalid_chains.append((start, end))
        mask = np.ones(len(atom_array), dtype=bool)
        for (start, end) in invalid_chains:
            mask[start:end] = False
        atom_array = atom_array[mask]
        return atom_array

    @staticmethod
    def too_many_chains_filter(atom_array: AtomArray, interface_radius: int=15, max_chains_num: int=20, core_indices: list[int]=None, max_tokens_num: int=None) -> tuple[AtomArray, int]:
        input_chains_num = len(np.unique(atom_array.mol_id))
        if input_chains_num <= max_chains_num:
            return (atom_array, input_chains_num)
        is_resolved_centre_atom = (atom_array.centre_atom_mask == 1) & atom_array.is_resolved
        cell_list = struc.CellList(atom_array, cell_size=interface_radius, selection=is_resolved_centre_atom)
        resolved_centre_atom = atom_array[is_resolved_centre_atom]
        assert resolved_centre_atom, 'There is no resolved central atom.'
        if core_indices is None:
            index_shuf = np.random.default_rng(seed=42).permutation(len(resolved_centre_atom))
        else:
            index_shuf = np.array(core_indices)
            resolved_centre_atom_indices = np.nonzero(is_resolved_centre_atom)[0]
            index_shuf = np.array([np.where(resolved_centre_atom_indices == idx)[0][0] for idx in index_shuf if idx in resolved_centre_atom_indices])
            np.random.default_rng(seed=42).shuffle(index_shuf)
        chosen_centre_atom = None
        for idx in index_shuf:
            centre_atom = resolved_centre_atom[idx]
            neighbors_indices = cell_list.get_atoms(centre_atom.coord, radius=interface_radius)
            neighbors_indices = neighbors_indices[neighbors_indices != -1]
            neighbors_chain_ids = np.unique(atom_array.mol_id[neighbors_indices])
            if len(neighbors_chain_ids) > 1:
                chosen_centre_atom = centre_atom
                break
        if chosen_centre_atom is None:
            return (None, input_chains_num)
        dist_mat = cdist(centre_atom.coord.reshape((1, -1)), resolved_centre_atom.coord)
        sorted_chain_id = np.array([chain_id for (chain_id, _dist) in sorted(zip(resolved_centre_atom.mol_id, dist_mat[0]), key=lambda pair: pair[1])])
        if core_indices is not None:
            core_mol_id = np.unique(atom_array.mol_id[core_indices])
            in_core_mask = np.isin(sorted_chain_id, core_mol_id)
            sorted_chain_id = np.concatenate((sorted_chain_id[in_core_mask], sorted_chain_id[~in_core_mask]))
        closest_chain_id = set()
        chain_ids_to_token_num = {}
        if max_tokens_num is None:
            max_tokens_num = 0
        tokens = 0
        for chain_id in sorted_chain_id:
            if chain_id not in chain_ids_to_token_num:
                chain_ids_to_token_num[chain_id] = atom_array.centre_atom_mask[atom_array.mol_id == chain_id].sum()
            chain_token_num = chain_ids_to_token_num[chain_id]
            if len(closest_chain_id) >= max_chains_num:
                if tokens + chain_token_num > max_tokens_num:
                    break
            closest_chain_id.add(chain_id)
            tokens += chain_token_num
        atom_array = atom_array[np.isin(atom_array.mol_id, list(closest_chain_id))]
        output_chains_num = len(np.unique(atom_array.mol_id))
        assert output_chains_num == max_chains_num or atom_array.centre_atom_mask.sum() <= max_tokens_num
        return (atom_array, input_chains_num)

    @staticmethod
    def _get_clash_mask(atom_array: AtomArray, kdtree_query_result: np.ndarray, removed_chain_ids: set[str]) -> np.ndarray:
        clash_mask = np.zeros(len(atom_array), dtype=bool)
        for (atom_idx, clashes) in enumerate(kdtree_query_result):
            chain_id_i = atom_array.chain_id[atom_idx]
            if chain_id_i in removed_chain_ids:
                continue
            if len(clashes) == 1:
                continue
            (bonded_atoms, _bond_types) = atom_array.bonds.get_bonds(atom_idx)
            for clashed_atom_idx in clashes:
                chain_id_j = atom_array.chain_id[clashed_atom_idx]
                if chain_id_j in removed_chain_ids:
                    continue
                if chain_id_i == chain_id_j:
                    continue
                if clashed_atom_idx in bonded_atoms:
                    continue
                clash_mask[atom_idx] = True
                break
        return clash_mask

    @staticmethod
    def remove_clashing_chains(atom_array: AtomArray, clash_radius=1.6, clash_ratio_threshold=0.3) -> list[str]:
        is_resolved_centre_atom = (atom_array.centre_atom_mask == 1) & atom_array.is_resolved
        assert is_resolved_centre_atom.sum() > 0, 'No resolved center atoms found'
        resolved_centre_atom_array = atom_array[is_resolved_centre_atom]
        kdtree = KDTree(resolved_centre_atom_array.coord)
        query_result = kdtree.query_ball_point(resolved_centre_atom_array.coord, r=clash_radius)
        chain_id_to_clashed_atom_index = defaultdict(set)
        atom_index_to_num_clashed_chains = {}
        clash_mask = np.zeros(len(resolved_centre_atom_array), dtype=bool)
        for (atom_idx, clashes) in enumerate(query_result):
            chain_id = resolved_centre_atom_array.chain_id[atom_idx]
            (bonded_atoms, _bond_types) = resolved_centre_atom_array.bonds.get_bonds(atom_idx)
            filtered_clashes = set(clashes) - set(bonded_atoms) - set([atom_idx])
            filtered_clashes = set([clash_atom_idx for clash_atom_idx in filtered_clashes if resolved_centre_atom_array.chain_id[clash_atom_idx] != chain_id])
            chain_id_to_clashed_atom_index[chain_id] = chain_id_to_clashed_atom_index[chain_id] | filtered_clashes
            atom_index_to_num_clashed_chains[atom_idx] = len(np.unique(resolved_centre_atom_array.chain_id[list(filtered_clashes)]))
            clash_mask[atom_idx] = atom_index_to_num_clashed_chains[atom_idx] > 0
        chain_ids = np.unique(resolved_centre_atom_array.chain_id)
        sorted_chain_indices = np.argsort(chain_ids)
        avg_occ_per_chain = []
        clash_ratio_per_chain = []
        atom_num_per_chain = []
        clash_num_per_chain = []
        first_altloc_per_chain = [sorted(np.unique(resolved_centre_atom_array.label_alt_id[resolved_centre_atom_array.chain_id == chain_id]))[0] for chain_id in chain_ids]
        ranked_altloc_per_chain = np.searchsorted(np.unique(first_altloc_per_chain), first_altloc_per_chain)
        chain_id_to_index = {}
        for (i, chain_id) in enumerate(chain_ids):
            chain_mask = resolved_centre_atom_array.chain_id == chain_id
            atom_num = np.sum(chain_mask)
            clash_num = np.sum(clash_mask[chain_mask])
            clash_ratio = clash_num / atom_num
            avg_occ = np.mean(resolved_centre_atom_array.occupancy[chain_mask])
            avg_occ_per_chain.append(avg_occ)
            atom_num_per_chain.append(atom_num)
            clash_num_per_chain.append(clash_num)
            clash_ratio_per_chain.append(clash_ratio)
            chain_id_to_index[chain_id] = i
        in_core_clashing_chain_ids = [1 if '.' not in chain_id else 0 for chain_id in chain_ids]
        removed_chain_ids = set()
        last_removed_chain_id = None
        for _cycle in range(len(chain_ids)):
            if last_removed_chain_id is not None:
                chain_i = chain_id_to_index[last_removed_chain_id]
                clashing_atoms = chain_id_to_clashed_atom_index[last_removed_chain_id]
                for atom_idx in clashing_atoms:
                    chain_id_j = resolved_centre_atom_array.chain_id[atom_idx]
                    if chain_id_j in removed_chain_ids:
                        continue
                    chain_j = chain_id_to_index[chain_id_j]
                    assert clash_ratio_per_chain[chain_j] > 0
                    atom_index_to_num_clashed_chains[atom_idx] -= 1
                    assert atom_index_to_num_clashed_chains[atom_idx] >= 0
                    if atom_index_to_num_clashed_chains[atom_idx] == 0:
                        clash_num_per_chain[chain_j] -= 1
                        assert clash_num_per_chain[chain_j] >= 0
                        clash_ratio_per_chain[chain_j] = clash_num_per_chain[chain_j] / atom_num_per_chain[chain_j]
                clash_ratio_per_chain[chain_i] = 0
            has_clash_chain = np.any([clash_ratio > clash_ratio_threshold for clash_ratio in clash_ratio_per_chain])
            if not has_clash_chain:
                break
            filtered_chains = [item for item in zip(in_core_clashing_chain_ids, avg_occ_per_chain, ranked_altloc_per_chain, clash_ratio_per_chain, atom_num_per_chain, sorted_chain_indices, chain_ids) if item[3] > clash_ratio_threshold]
            remove_priority = sorted(filtered_chains, key=lambda x: (x[0], x[1], -x[2], -x[3], x[4], -x[5]))
            last_removed_chain_id = remove_priority[0][6]
            removed_chain_ids.add(last_removed_chain_id)
        else:
            raise ValueError('Find the number of clashes in chain incidents matching the total number of chains, indicating a likely record issue with the removed_chain_ids.')
        return list(removed_chain_ids)

    @staticmethod
    def remove_unresolved_chains(atom_array: AtomArray) -> AtomArray:
        valid_chain_id = []
        for chain_id in np.unique(atom_array.chain_id):
            resolved = atom_array.is_resolved[atom_array.chain_id == chain_id]
            if np.any(resolved):
                valid_chain_id.append(chain_id)
        atom_array = atom_array[np.isin(atom_array.chain_id, valid_chain_id)]
        return atom_array

    @staticmethod
    def remove_asymmetric_polymer_ligand_bonds(atom_array: AtomArray, entity_poly_type: dict[str, str]) -> AtomArray:
        bonds = atom_array.bonds.as_array()[:, :2]
        inter_chain_bonds_all = bonds[atom_array.chain_id[bonds[:, 0]] != atom_array.chain_id[bonds[:, 1]]]
        i_is_polymer_mask = np.isin(atom_array.label_entity_id[inter_chain_bonds_all[:, 0]], list(entity_poly_type.keys()))
        j_is_polymer_mask = np.isin(atom_array.label_entity_id[inter_chain_bonds_all[:, 1]], list(entity_poly_type.keys()))
        inter_chain_bonds = inter_chain_bonds_all[i_is_polymer_mask | j_is_polymer_mask]
        if len(inter_chain_bonds) == 0:
            return atom_array
        bonded_entity_to_chains = defaultdict(set)
        bond_site_and_paired_entity_to_chains = defaultdict(set)
        for (i, j) in inter_chain_bonds:
            chain_i = atom_array.chain_id[i]
            chain_j = atom_array.chain_id[j]
            entity_i = atom_array.label_entity_id[i]
            entity_j = atom_array.label_entity_id[j]
            sorted_entity_key = tuple(sorted([entity_i, entity_j]))
            bonded_entity_to_chains[sorted_entity_key, entity_i].add(chain_i)
            bonded_entity_to_chains[sorted_entity_key, entity_j].add(chain_j)
            bond_site_i = (atom_array.label_entity_id[i], atom_array.res_id[i], atom_array.res_name[i], atom_array.atom_name[i])
            bond_site_j = (atom_array.label_entity_id[j], atom_array.res_id[j], atom_array.res_name[j], atom_array.atom_name[j])
            bond_site_and_paired_entity_to_chains[bond_site_i, entity_j].add(chain_j)
            bond_site_and_paired_entity_to_chains[bond_site_j, entity_i].add(chain_i)
        bonded_entity_to_num_copies = {entity_key: len(chain_ids) for (entity_key, chain_ids) in bonded_entity_to_chains.items()}
        bond_site_and_paired_entity_to_num_copies = {bond_site_and_entity_key: len(chain_ids) for (bond_site_and_entity_key, chain_ids) in bond_site_and_paired_entity_to_chains.items()}
        asymmetric_bonds = set()
        for (i, j) in inter_chain_bonds:
            entity_i = atom_array.label_entity_id[i]
            entity_j = atom_array.label_entity_id[j]
            i_copies = bonded_entity_to_num_copies[tuple(sorted([entity_i, entity_j])), entity_i]
            j_copies = bonded_entity_to_num_copies[tuple(sorted([entity_i, entity_j])), entity_j]
            num_copies = min(i_copies, j_copies)
            if entity_i not in entity_poly_type:
                polymer_atom = j
                ligand_atom = i
            else:
                polymer_atom = i
                ligand_atom = j
            polymer_bond_site = (atom_array.label_entity_id[polymer_atom], atom_array.res_id[polymer_atom], atom_array.res_name[polymer_atom], atom_array.atom_name[polymer_atom])
            bonded_ligand_num = bond_site_and_paired_entity_to_num_copies[polymer_bond_site, atom_array.label_entity_id[ligand_atom]]
            if bonded_ligand_num != num_copies:
                asymmetric_bonds.add((i, j))
        for (i, j) in asymmetric_bonds:
            atom_array.bonds.remove_bond(i, j)
        return atom_array

    @staticmethod
    def remove_ligand_absent_atoms(atom_array: AtomArray) -> AtomArray:
        res_to_atom_name = defaultdict(set)
        lig_indices = np.flatnonzero(atom_array.label_seq_id == '.')
        lig_res_name = atom_array.res_name[lig_indices]
        lig_atom_name = atom_array.atom_name[lig_indices]
        lig_is_resolved = atom_array.is_resolved[lig_indices]
        for (res_name, atom_name) in zip(lig_res_name[lig_is_resolved], lig_atom_name[lig_is_resolved]):
            res_to_atom_name[res_name].add(atom_name)
        remove_indices = []
        for (idx, res_name, atom_name) in zip(lig_indices, lig_res_name, lig_atom_name):
            if atom_name not in res_to_atom_name[res_name]:
                remove_indices.append(idx)
        keep_mask = np.ones(len(atom_array), dtype=bool)
        keep_mask[remove_indices] = False
        return atom_array[keep_mask]

    @staticmethod
    def remove_ligand_unresolved_leaving_atoms(atom_array: AtomArray) -> AtomArray:
        inter_residue_bonds = get_inter_residue_bonds(atom_array)
        bonds = atom_array.bonds.copy()
        removed_indices = []
        for centre_idx in np.unique(inter_residue_bonds):
            if atom_array.label_seq_id[centre_idx] != '.':
                continue
            (neighbors, _) = bonds.get_bonds(centre_idx)
            bonds.remove_bonds_to(centre_idx)
            if atom_array.is_resolved[neighbors].sum() == 1:
                continue
            for n in neighbors:
                if not atom_array.is_resolved[n]:
                    group_idx = struc.find_connected(bonds, n)
                    if atom_array.is_resolved[group_idx].any():
                        continue
                    if (atom_array.chain_id[group_idx] != atom_array.chain_id[centre_idx]).any():
                        continue
                    if (atom_array.res_id[group_idx] != atom_array.res_id[centre_idx]).any():
                        continue
                    removed_indices.extend(group_idx)
        keep_mask = np.ones(len(atom_array), dtype=bool)
        keep_mask[removed_indices] = False
        return atom_array[keep_mask]

    @staticmethod
    def get_rep_chains_for_too_many_chains(atom_array: AtomArray, radius: float=5.0) -> list[str]:
        core_chains = set()
        sele_entities = set()
        all_entities = np.unique(atom_array.label_entity_id)
        (chains, chain_atom_counts) = np.unique(atom_array.chain_id, return_counts=True)
        sort_idx_by_atom_cnt = np.argsort(chain_atom_counts)[::-1]
        sorted_chains = chains[sort_idx_by_atom_cnt]
        cell_list = struc.CellList(atom_array, cell_size=radius, selection=atom_array.is_resolved)
        for chain in sorted_chains:
            chain_mask = (atom_array.chain_id == chain) & atom_array.is_resolved
            if not np.any(chain_mask):
                continue
            entity_id = atom_array.label_entity_id[chain_mask][0]
            if entity_id in sele_entities:
                continue
            coords = atom_array.coord[chain_mask]
            neighbors_ids_2d = cell_list.get_atoms_in_cells(coords, cell_radius=1)
            neighbors_ids = np.unique(neighbors_ids_2d)
            neighbors_entity_ids = np.unique(atom_array.label_entity_id[neighbors_ids])
            sele_entities |= set(neighbors_entity_ids)
            neighbors_chain_ids = set(atom_array.chain_id[neighbors_ids])
            core_chains |= neighbors_chain_ids
            if sele_entities == set(all_entities):
                break
        return list(core_chains)

    @staticmethod
    def _filter_altloc_by_local_largest(atom_array: AtomArray) -> np.ndarray:
        res_starts = get_residue_starts(atom_array, add_exclusive_stop=True)
        res_groups_list = []
        last_res_has_alt = False
        last_chain_id = None
        last_res_id = None
        for (start, end) in zip(res_starts[:-1], res_starts[1:]):
            chain_id = atom_array.chain_id[start]
            res_id = atom_array.res_id[start]
            altloc = atom_array.label_alt_id[start:end]
            if np.all(altloc == '.'):
                last_res_has_alt = False
            elif chain_id == last_chain_id and res_id == last_res_id:
                assert last_res_has_alt
                res_groups_list[-1][-1] = (res_groups_list[-1][-1][0], end)
            else:
                if chain_id == last_chain_id and last_res_has_alt:
                    res_groups_list[-1].append((start, end))
                else:
                    res_groups_list.append([(start, end)])
                last_res_has_alt = True
            last_chain_id = chain_id
            last_res_id = res_id
        selected_mask = np.ones(len(atom_array), dtype=bool)
        for group in res_groups_list:
            occ_dict = defaultdict(list)
            chars_set = None
            for (start, end) in group:
                label_alt_id = atom_array.label_alt_id[start:end]
                (altloc_chars, char_indices) = np.unique(label_alt_id, return_index=True)
                if chars_set is None:
                    chars_set = set(altloc_chars)
                else:
                    chars_set &= set(altloc_chars)
                for (altloc_char, idx) in zip(altloc_chars, char_indices):
                    occupancy = atom_array.occupancy[start:end][idx]
                    occ_dict[altloc_char].append(occupancy)
            alt_and_avg_occ = [(altloc_char, np.mean(occ_list)) for (altloc_char, occ_list) in occ_dict.items()]
            sorted_altloc_chars = [i[0] for i in sorted(alt_and_avg_occ, key=lambda x: x[1], reverse=True)]
            for (start, end) in group:
                label_alt_id = atom_array.label_alt_id[start:end]
                chosen_char = None
                for i in sorted_altloc_chars:
                    if i == '.':
                        continue
                    elif i not in label_alt_id:
                        continue
                    elif chars_set and i not in chars_set:
                        continue
                    else:
                        chosen_char = i
                        break
                selected_mask[start:end] = (label_alt_id == chosen_char) + (label_alt_id == '.')
        return selected_mask

    @staticmethod
    def filter_altloc(atom_array: AtomArray, altloc: str='local_largest') -> AtomArray:
        if altloc == 'all':
            return atom_array
        elif altloc == 'first':
            letter_altloc_ids = np.unique(atom_array.label_alt_id)
            if len(letter_altloc_ids) == 1 and letter_altloc_ids[0] == '.':
                return atom_array
            letter_altloc_ids = letter_altloc_ids[letter_altloc_ids != '.']
            altloc_id = np.sort(letter_altloc_ids)[0]
            return atom_array[np.isin(atom_array.label_alt_id, [altloc_id, '.'])]
        elif altloc == 'local_largest':
            selected_mask = Filter._filter_altloc_by_local_largest(atom_array)
            return atom_array[selected_mask]
        else:
            return atom_array[np.isin(atom_array.label_alt_id, [altloc, '.'])]

    @staticmethod
    def remove_dissociation(atom_array: AtomArray, all_chain_pairs: list[tuple[str, str]]) -> AtomArray:
        interface_graph = nx.Graph()
        interface_graph.add_edges_from(all_chain_pairs)
        if len(all_chain_pairs) == 0:
            unique_chain_ids = np.unique(atom_array.chain_id)
            if len(unique_chain_ids) == 1:
                return atom_array
            else:
                chain_info = []
                for chain_id in unique_chain_ids:
                    num_resolved_atoms = np.sum((atom_array.chain_id == chain_id) & atom_array.is_resolved)
                    chain_info.append((chain_id, num_resolved_atoms))
                sorted_chain_info = sorted(chain_info, key=lambda x: x[1], reverse=True)
                largest_chain = sorted_chain_info[0][0]
                return atom_array[atom_array.chain_id == largest_chain]
        else:
            largest_cc = max(nx.connected_components(interface_graph), key=len)
            atom_array = atom_array[np.isin(atom_array.chain_id, list(largest_cc))]
            return atom_array

    @staticmethod
    def remove_too_far_away_chains(atom_array: AtomArray, dist_thres: float=30.0) -> AtomArray:
        resolved_asym_unit_mask = (np.char.find(atom_array.chain_id, '.') == -1) & atom_array.is_resolved
        other_resolved_mask = (np.char.find(atom_array.chain_id, '.') != -1) & atom_array.is_resolved
        asym_unit_coord = atom_array.coord[resolved_asym_unit_mask]
        xyz_min = np.min(asym_unit_coord, axis=0)
        xyz_max = np.max(asym_unit_coord, axis=0)
        inner_chain_id = list(np.unique(atom_array.chain_id[resolved_asym_unit_mask]))
        for chain_id in np.unique(atom_array.chain_id[other_resolved_mask]):
            chain_mask = (atom_array.chain_id == chain_id) & atom_array.is_resolved
            coords = atom_array.coord[chain_mask]
            if np.any((coords - xyz_min > -dist_thres) | (coords - xyz_max < dist_thres)):
                inner_chain_id.append(chain_id)
        atom_array = atom_array[np.isin(atom_array.chain_id, inner_chain_id)]
        resolved_asym_unit_mask = (np.char.find(atom_array.chain_id, '.') == -1) & atom_array.is_resolved
        other_resolved_mask = (np.char.find(atom_array.chain_id, '.') != -1) & atom_array.is_resolved
        kdtree = KDTree(atom_array.coord[resolved_asym_unit_mask])
        query_result = kdtree.query_ball_point(atom_array.coord[other_resolved_mask], r=dist_thres)
        in_dist_mask = [True if q else False for q in query_result]
        selected_chain_ids = np.unique(atom_array.chain_id[other_resolved_mask][in_dist_mask])
        atom_array = atom_array[np.isin(atom_array.chain_id, selected_chain_ids) | (np.char.find(atom_array.chain_id, '.') == -1)]
        return atom_array
