import copy
import functools
import gzip
import io
import logging
import random
from collections import Counter, defaultdict
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Union
import biotite
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
import networkx as nx
import numpy as np
import pandas as pd
from biotite.structure import AtomArray, get_chain_starts, get_residue_starts
from biotite.structure.io.pdbx import convert as pdbx_convert
from biotite.structure.molecules import get_molecule_indices
from packaging import version
from protenix.data.constants import CRYSTALLIZATION_METHODS, DNA_STD_RESIDUES, GLYCANS, IONS, LIGAND_EXCLUSION, PRO_STD_RESIDUES, PROT_STD_RESIDUES_ONE_TO_THREE, RES_ATOMS_DICT, RNA_STD_RESIDUES, STD_RESIDUES, EntityPolyTypeDict
from protenix.data.core import ccd
from protenix.data.core.ccd import get_ccd_ref_info
from protenix.data.core.filter import Filter
from protenix.data.utils import atom_select, get_inter_residue_bonds, get_ligand_polymer_bond_mask, get_obsolete_dict, parse_pdb_cluster_file_to_dict
from protenix.utils.logger import get_logger
logger = get_logger(__name__)
if not hasattr(pdbx_convert, 'PDBX_COVALENT_TYPES'):
    pdbx_convert.PDBX_COVALENT_TYPES = list(pdbx_convert.PDBX_BOND_TYPE_ID_TO_TYPE.keys())
pdbx_convert.PDBX_BOND_TYPE_ID_TO_TYPE.pop('metalc', None)

class MMCIFParser:

    def __init__(self, mmcif_file: Union[str, Path]=None, mmcif_string: Optional[str]=None) -> None:
        self.cif = self._parse(mmcif_file=mmcif_file, mmcif_string=mmcif_string)

    def _parse(self, mmcif_file: Union[str, Path], mmcif_string: Optional[str]=None) -> pdbx.CIFFile:
        if mmcif_file is not None:
            mmcif_file = Path(mmcif_file)
            if mmcif_file.suffix == '.gz':
                with gzip.open(mmcif_file, 'rt') as f:
                    cif_file = pdbx.CIFFile.read(f)
            else:
                with open(mmcif_file, 'rt') as f:
                    cif_file = pdbx.CIFFile.read(f)
            return cif_file
        elif mmcif_string is not None:
            cif_file = io.StringIO(mmcif_string)
            cif_file = pdbx.CIFFile.read(cif_file)
            return cif_file
        else:
            raise ValueError('mmcif_file and mmcif_string are both None')

    def get_category_table(self, name: str) -> Union[pd.DataFrame, None]:
        if name not in self.cif.block:
            return None
        category = self.cif.block[name]
        category_dict = {k: column.as_array() for (k, column) in category.items()}
        return pd.DataFrame(category_dict, dtype=str)

    @functools.cached_property
    def pdb_id(self) -> str:
        if 'entry' not in self.cif.block:
            return ''
        else:
            return self.cif.block['entry']['id'].as_item().lower()

    def num_assembly_polymer_chains(self, assembly_id: str='1') -> int:
        chain_count = 0
        for (_assembly_id, _chain_count) in zip(self.cif.block['pdbx_struct_assembly']['id'].as_array(), self.cif.block['pdbx_struct_assembly']['oligomeric_count'].as_array()):
            if assembly_id == 'all' or _assembly_id == assembly_id:
                try:
                    chain_count += int(_chain_count)
                except ValueError:
                    return
        return chain_count

    @functools.cached_property
    def resolution(self) -> float:
        block = self.cif.block
        resolution_names = ['refine.ls_d_res_high', 'em_3d_reconstruction.resolution', 'reflns.d_resolution_high']
        for category_item in resolution_names:
            (category, item) = category_item.split('.')
            if category in block and item in block[category]:
                try:
                    resolution = block[category][item].as_array(float)[0]
                    if resolution == 0.0:
                        continue
                    return resolution
                except ValueError:
                    continue
        return -1.0

    @functools.cached_property
    def release_date(self) -> str:

        def _is_valid_date_format(date_string):
            try:
                datetime.strptime(date_string, '%Y-%m-%d')
                return True
            except ValueError:
                return False
        obsolete_dict = get_obsolete_dict()
        if self.pdb_id in obsolete_dict:
            date = obsolete_dict[self.pdb_id]
        elif 'pdbx_audit_revision_history' in self.cif.block:
            history = self.cif.block['pdbx_audit_revision_history']
            date = history['revision_date'].as_array()[0]
        else:
            date = '9999-12-31'
        valid_date = _is_valid_date_format(date)
        assert valid_date, f'Invalid date format: {date}, it should be yyyy-mm-dd format'
        return date

    @functools.cached_property
    def methods(self) -> list[str]:
        if 'exptl' not in self.cif.block:
            return []
        else:
            methods = self.cif.block['exptl']['method']
            return methods.as_array()

    def get_poly_res_names(self, atom_array: Optional[AtomArray]=None) -> dict[str, list[str]]:
        entity_res_names = {}
        if atom_array is not None:
            res_starts = struc.get_residue_starts(atom_array, add_exclusive_stop=False)
            for start in res_starts:
                entity_id = atom_array.label_entity_id[start]
                res_id = atom_array.res_id[start]
                res_name = atom_array.res_name[start]
                if entity_id in entity_res_names:
                    entity_res_names[entity_id][res_id] = res_name
                else:
                    entity_res_names[entity_id] = {res_id: res_name}
        entity_poly_seq = self.get_category_table('entity_poly_seq')
        if entity_poly_seq is None:
            return {}
        poly_res_names = {}
        for (entity_id, poly_type) in self.entity_poly_type.items():
            chain_mask = entity_poly_seq.entity_id == entity_id
            seq_mon_ids = entity_poly_seq.mon_id[chain_mask].to_numpy(dtype=str)
            seq_mon_ids[seq_mon_ids == 'MSE'] = 'MET'
            seq_nums = entity_poly_seq.num[chain_mask].to_numpy(dtype=int)
            uniq_seq_num = np.unique(seq_nums).size
            if uniq_seq_num == seq_nums.size:
                poly_res_names[entity_id] = seq_mon_ids
                continue
            select_mask = np.zeros(len(seq_nums), dtype=bool)
            matching_res_id = seq_nums[0]
            for (i, res_id) in enumerate(seq_nums):
                if res_id != matching_res_id:
                    continue
                res_name_in_atom_array = entity_res_names.get(entity_id, {}).get(res_id)
                if res_name_in_atom_array is None:
                    select_mask[i] = True
                elif res_name_in_atom_array == seq_mon_ids[i]:
                    select_mask[i] = True
                if select_mask[i]:
                    matching_res_id += 1
            new_seq_mon_ids = seq_mon_ids[select_mask]
            new_seq_nums = seq_nums[select_mask]
            assert len(new_seq_nums) == uniq_seq_num, f'seq_nums not match:\nseq_nums={seq_nums!r}\nnew_seq_nums={new_seq_nums!r}\nseq_mon_ids={seq_mon_ids!r}\nnew_seq_mon_ids={new_seq_mon_ids!r}'
            poly_res_names[entity_id] = new_seq_mon_ids
        return poly_res_names

    def get_sequences(self, atom_array=None) -> dict:
        sequences = {}
        for (entity_id, res_names) in self.get_poly_res_names(atom_array).items():
            seq = ccd.res_names_to_sequence(res_names)
            sequences[entity_id] = seq
        return sequences

    @functools.cached_property
    def entity_poly_type(self) -> dict[str, str]:
        entity_poly = self.get_category_table('entity_poly')
        if entity_poly is None:
            entity_poly_seq = self.cif.block.get('entity_poly_seq', None)
            if entity_poly_seq:
                entity_id = entity_poly_seq['entity_id'].as_array()
                entity_id = np.unique(entity_id).tolist()
                return {i: 'missing' for i in entity_id}
            return {}
        return {i: t for (i, t) in zip(entity_poly.entity_id, entity_poly.type)}

    @functools.cached_property
    def entity_infos(self) -> dict:
        entity = self.get_category_table('entity')
        if entity is None:
            return {}
        else:
            return {_id: {'type': _type, 'pdbx_description': _pdbx_description.strip(), 'pdbx_number_of_molecules': _pdbx_number_of_molecules} for (_id, _type, _pdbx_description, _pdbx_number_of_molecules) in zip(entity.id, entity.type, entity.pdbx_description, entity.pdbx_number_of_molecules)}

    def filter_altloc(self, atom_array: AtomArray, altloc: str='first') -> AtomArray:
        if altloc == 'all':
            return atom_array
        elif altloc == 'first':
            letter_altloc_ids = np.unique(atom_array.label_alt_id)
            if len(letter_altloc_ids) == 1 and letter_altloc_ids[0] == '.':
                return atom_array
            letter_altloc_ids = letter_altloc_ids[letter_altloc_ids != '.']
            altloc_id = np.sort(letter_altloc_ids)[0]
            return atom_array[np.isin(atom_array.label_alt_id, [altloc_id, '.'])]
        elif altloc == 'global_largest':
            occ_dict = defaultdict(list)
            res_altloc = defaultdict(list)
            res_starts = get_residue_starts(atom_array, add_exclusive_stop=True)
            for (res_start, _res_end) in zip(res_starts[:-1], res_starts[1:]):
                altloc_char = atom_array.label_alt_id[res_start]
                if altloc_char == '.':
                    continue
                occupency = atom_array.occupancy[res_start]
                occ_dict[altloc_char].append(occupency)
                chain_id = atom_array.chain_id[res_start]
                res_id = atom_array.res_id[res_start]
                res_altloc[chain_id, res_id].append(altloc_char)
            alt_and_avg_occ = [(altloc_char, np.mean(occ_list)) for (altloc_char, occ_list) in occ_dict.items()]
            sorted_altloc_chars = [i[0] for i in sorted(alt_and_avg_occ, key=lambda x: x[1], reverse=True)]
            selected_mask = np.zeros(len(atom_array), dtype=bool)
            for (res_start, res_end) in zip(res_starts[:-1], res_starts[1:]):
                chain_id = atom_array.chain_id[res_start]
                res_id = atom_array.res_id[res_start]
                altloc_char = atom_array.label_alt_id[res_start]
                if altloc_char == '.':
                    selected_mask[res_start:res_end] = True
                else:
                    res_sorted_altloc = [i for i in sorted_altloc_chars if i in res_altloc[chain_id, res_id]]
                    selected_altloc = res_sorted_altloc[0]
                    if altloc_char == selected_altloc:
                        selected_mask[res_start:res_end] = True
            return atom_array[selected_mask]
        else:
            return atom_array[np.isin(atom_array.label_alt_id, [altloc, '.'])]

    @staticmethod
    def replace_auth_with_label(atom_array: AtomArray) -> AtomArray:
        atom_array.chain_id = atom_array.label_asym_id
        res_id = copy.deepcopy(atom_array.label_seq_id)
        chain_starts = get_chain_starts(atom_array, add_exclusive_stop=True)
        for (chain_start, chain_stop) in zip(chain_starts[:-1], chain_starts[1:]):
            if atom_array.label_seq_id[chain_start] != '.':
                continue
            else:
                res_starts = get_residue_starts(atom_array[chain_start:chain_stop], add_exclusive_stop=True)
                num = 1
                for (res_start, res_stop) in zip(res_starts[:-1], res_starts[1:]):
                    res_id[chain_start:chain_stop][res_start:res_stop] = num
                    num += 1
        atom_array.res_id = res_id.astype(int)
        return atom_array

    def get_structure(self, altloc: str='first', model: int=1, bond_lenth_threshold: Union[float, None]=2.4) -> AtomArray:
        use_author_fields = True
        extra_fields = ['label_asym_id', 'label_entity_id', 'auth_asym_id']
        extra_fields += ['label_seq_id', 'auth_seq_id']
        atom_site_fields = {'occupancy': 'occupancy', 'pdbx_formal_charge': 'charge', 'B_iso_or_equiv': 'b_factor', 'label_alt_id': 'label_alt_id'}
        for (atom_site_name, alt_name) in atom_site_fields.items():
            if atom_site_name in self.cif.block['atom_site']:
                extra_fields.append(alt_name)
        block = self.cif.block
        extra_fields = set(extra_fields)
        atom_site = block.get('atom_site')
        biotite_version = version.parse(biotite.__version__)
        if biotite_version >= version.parse('1.2.0'):
            model_atom_site = pdbx_convert._filter_model(atom_site, model)
        else:
            models = atom_site['pdbx_PDB_model_num'].as_array(np.int32)
            model_starts = pdbx_convert._get_model_starts(models)
            model_count = len(model_starts)
            if model == 0:
                raise ValueError('The model index must not be 0')
            model = model_count + model + 1 if model < 0 else model
            if model > model_count:
                raise ValueError(f'The file has {model_count} models, the given model {model} does not exist')
            model_atom_site = pdbx_convert._filter_model(atom_site, model_starts, model)
        model_length = model_atom_site.row_count
        atoms = AtomArray(model_length)
        atoms.coord[:, 0] = model_atom_site['Cartn_x'].as_array(np.float32)
        atoms.coord[:, 1] = model_atom_site['Cartn_y'].as_array(np.float32)
        atoms.coord[:, 2] = model_atom_site['Cartn_z'].as_array(np.float32)
        atoms.box = pdbx_convert._get_box(block)
        pdbx_convert._fill_annotations(atoms, model_atom_site, extra_fields, use_author_fields)
        bonds = struc.connect_via_residue_names(atoms, inter_residue=False)
        if 'struct_conn' in block:
            conn_bonds = pdbx_convert._parse_inter_residue_bonds(model_atom_site, block['struct_conn'])
            coord1 = atoms.coord[conn_bonds._bonds[:, 0]]
            coord2 = atoms.coord[conn_bonds._bonds[:, 1]]
            dist = np.linalg.norm(coord1 - coord2, axis=1)
            if bond_lenth_threshold is not None:
                conn_bonds._bonds = conn_bonds._bonds[dist < bond_lenth_threshold]
            bonds = bonds.merge(conn_bonds)
        atoms.bonds = bonds
        atom_array = self.filter_altloc(atoms, altloc=altloc)
        atom_array = ccd.add_inter_residue_bonds(atom_array, exclude_struct_conn_pairs=True, remove_far_inter_chain_pairs=True)
        atom_array = self.replace_auth_with_label(atom_array)
        atom_array = ccd.add_inter_residue_bonds(atom_array, exclude_struct_conn_pairs=True)
        return atom_array

    def expand_assembly(self, structure: AtomArray, assembly_id: str='1') -> AtomArray:
        block = self.cif.block
        try:
            assembly_gen_category = block['pdbx_struct_assembly_gen']
        except KeyError:
            logger.info("File has no 'pdbx_struct_assembly_gen' category, return original structure.")
            return structure
        try:
            struct_oper_category = block['pdbx_struct_oper_list']
        except KeyError:
            logger.info("File has no 'pdbx_struct_oper_list' category, return original structure.")
            return structure
        assembly_ids = assembly_gen_category['assembly_id'].as_array(str)
        if assembly_id != 'all':
            if assembly_id is None:
                assembly_id = assembly_ids[0]
            elif assembly_id not in assembly_ids:
                raise KeyError(f"File has no Assembly ID '{assembly_id}'")
        transformations = pdbx_convert._get_transformations(struct_oper_category)
        assembly = None
        assembly_1_mask = []
        for (id, op_expr, asym_id_expr) in zip(assembly_gen_category['assembly_id'].as_array(str), assembly_gen_category['oper_expression'].as_array(str), assembly_gen_category['asym_id_list'].as_array(str)):
            if assembly_id == 'all' or id == assembly_id:
                operations = pdbx_convert._parse_operation_expression(op_expr)
                asym_ids = asym_id_expr.split(',')
                sub_structure = copy.deepcopy(structure[..., np.isin(structure.label_asym_id, asym_ids)])
                sub_assembly = pdbx_convert._apply_transformations(sub_structure, transformations, operations)
                if assembly is None:
                    assembly = sub_assembly
                else:
                    assembly += sub_assembly
                if id == '1':
                    assembly_1_mask.extend([True] * len(sub_assembly))
                else:
                    assembly_1_mask.extend([False] * len(sub_assembly))
        if assembly_id == '1' or assembly_id == 'all':
            assembly.set_annotation('assembly_1', np.array(assembly_1_mask))
        return assembly

    def _get_core_indices(self, atom_array):
        if 'assembly_1' in atom_array._annot:
            core_indices = np.where(atom_array.assembly_1)[0]
        else:
            core_indices = None
        return core_indices

    def get_asym_unit(self, include_polymer_only: bool=True):
        bioassembly_dict = {'pdb_id': self.pdb_id, 'sequences': self.get_sequences(), 'release_date': self.release_date, 'entity_poly_type': self.entity_poly_type, 'resolution': self.resolution, 'atom_array': None}
        atom_array = self.get_structure()
        bioassembly_dict['sequences'] = self.get_sequences(atom_array)
        pipeline_functions = [Filter.remove_water, Filter.remove_hydrogens, self.fix_arginine, self.add_missing_atoms_and_residues, self.mse_to_met, Filter.remove_element_X]
        if set(self.methods) & CRYSTALLIZATION_METHODS:
            pipeline_functions.append(lambda aa: Filter.remove_crystallization_aids(aa, self.entity_poly_type))
        for func in pipeline_functions:
            atom_array = func(atom_array)
            if len(atom_array) == 0:
                return bioassembly_dict
        atom_array = AddAtomArrayAnnot.add_token_mol_type(atom_array, self.entity_poly_type)
        atom_array = AddAtomArrayAnnot.add_centre_atom_mask(atom_array)
        atom_array = AddAtomArrayAnnot.add_atom_mol_type_mask(atom_array)
        atom_array = AddAtomArrayAnnot.add_distogram_rep_atom_mask(atom_array)
        atom_array = AddAtomArrayAnnot.add_plddt_m_rep_atom_mask(atom_array)
        atom_array = AddAtomArrayAnnot.add_cano_seq_resname(atom_array)
        atom_array = AddAtomArrayAnnot.add_tokatom_idx(atom_array)
        atom_array = AddAtomArrayAnnot.add_modified_res_mask(atom_array)
        assert atom_array.centre_atom_mask.sum() == atom_array.distogram_rep_atom_mask.sum()
        if include_polymer_only:
            atom_array = atom_array[np.isin(atom_array.label_entity_id, list(self.entity_poly_type.keys()))]
        bioassembly_dict['atom_array'] = atom_array
        return bioassembly_dict

    def get_bioassembly(self, assembly_id: str='1', max_assembly_chains: int=1000) -> dict[str, Any]:
        num_assembly_polymer_chains = self.num_assembly_polymer_chains(assembly_id)
        bioassembly_dict = {'pdb_id': self.pdb_id, 'sequences': self.get_sequences(), 'release_date': self.release_date, 'assembly_id': assembly_id, 'num_assembly_polymer_chains': num_assembly_polymer_chains, 'num_prot_chains': -1, 'entity_poly_type': self.entity_poly_type, 'resolution': self.resolution, 'atom_array': None}
        if not num_assembly_polymer_chains or num_assembly_polymer_chains > max_assembly_chains:
            return bioassembly_dict
        atom_array = self.get_structure()
        bioassembly_dict['sequences'] = self.get_sequences(atom_array)
        pipeline_functions = [Filter.remove_water, Filter.remove_hydrogens, lambda aa: Filter.remove_polymer_chains_all_residues_unknown(aa, self.entity_poly_type), lambda aa: Filter.remove_polymer_chains_with_consecutive_c_alpha_too_far_away(aa, self.entity_poly_type), self.fix_arginine, self.add_missing_atoms_and_residues, self.mse_to_met, Filter.remove_element_X]
        if set(self.methods) & CRYSTALLIZATION_METHODS:
            pipeline_functions.append(lambda aa: Filter.remove_crystallization_aids(aa, self.entity_poly_type))
        for func in pipeline_functions:
            atom_array = func(atom_array)
            if len(atom_array) == 0:
                return bioassembly_dict
        atom_array = AddAtomArrayAnnot.add_token_mol_type(atom_array, self.entity_poly_type)
        atom_array = AddAtomArrayAnnot.add_centre_atom_mask(atom_array)
        atom_array = AddAtomArrayAnnot.add_atom_mol_type_mask(atom_array)
        atom_array = AddAtomArrayAnnot.add_distogram_rep_atom_mask(atom_array)
        atom_array = AddAtomArrayAnnot.add_plddt_m_rep_atom_mask(atom_array)
        atom_array = AddAtomArrayAnnot.add_cano_seq_resname(atom_array)
        atom_array = AddAtomArrayAnnot.add_tokatom_idx(atom_array)
        atom_array = AddAtomArrayAnnot.add_modified_res_mask(atom_array)
        assert atom_array.centre_atom_mask.sum() == atom_array.distogram_rep_atom_mask.sum()
        atom_array = self.expand_assembly(atom_array, assembly_id)
        if len(atom_array) == 0:
            return bioassembly_dict
        atom_array.coord[~atom_array.is_resolved, :] = 0.0
        atom_array = AddAtomArrayAnnot.unique_chain_and_add_ids(atom_array)
        core_indices = self._get_core_indices(atom_array)
        if core_indices is not None:
            ori_chain_ids = np.unique(atom_array.chain_id[core_indices])
        else:
            ori_chain_ids = np.unique(atom_array.chain_id)
        atom_array = AddAtomArrayAnnot.add_mol_id(atom_array)
        atom_array = Filter.remove_unresolved_mols(atom_array)
        core_indices = np.where(np.isin(atom_array.chain_id, ori_chain_ids))[0]
        (atom_array, _input_chains_num) = Filter.too_many_chains_filter(atom_array, core_indices=core_indices, max_chains_num=20, max_tokens_num=5120)
        if atom_array is None:
            return bioassembly_dict
        core_indices = np.where(np.isin(atom_array.chain_id, ori_chain_ids))[0]
        (atom_array, _removed_chain_ids) = Filter.remove_clashing_chains(atom_array, core_indices=core_indices)
        atom_array = Filter.remove_asymmetric_polymer_ligand_bonds(atom_array, self.entity_poly_type)
        atom_array = AddAtomArrayAnnot.find_equiv_mol_and_assign_ids(atom_array, self.entity_poly_type)
        atom_array = AddAtomArrayAnnot.add_ref_space_uid(atom_array)
        atom_array = AddAtomArrayAnnot.add_ref_info_and_res_perm(atom_array)
        prot_label_entity_ids = [k for (k, v) in self.entity_poly_type.items() if 'polypeptide' in v]
        num_prot_chains = len(np.unique(atom_array.chain_id[np.isin(atom_array.label_entity_id, prot_label_entity_ids)]))
        bioassembly_dict['num_prot_chains'] = num_prot_chains
        bioassembly_dict['atom_array'] = atom_array
        bioassembly_dict['num_tokens'] = atom_array.centre_atom_mask.sum()
        return bioassembly_dict

    @staticmethod
    def mse_to_met(atom_array: AtomArray) -> AtomArray:
        mse = atom_array.res_name == 'MSE'
        se = mse & (atom_array.atom_name == 'SE')
        atom_array.atom_name[se] = 'SD'
        atom_array.element[se] = 'S'
        atom_array.res_name[mse] = 'MET'
        atom_array.hetero[mse] = False
        return atom_array

    @staticmethod
    def fix_arginine(atom_array: AtomArray) -> AtomArray:
        starts = struc.get_residue_starts(atom_array, add_exclusive_stop=True)
        for (start_i, stop_i) in zip(starts[:-1], starts[1:]):
            if atom_array[start_i].res_name != 'ARG':
                continue
            (cd_idx, nh1_idx, nh2_idx) = (None, None, None)
            for idx in range(start_i, stop_i):
                if atom_array.atom_name[idx] == 'CD':
                    cd_idx = idx
                if atom_array.atom_name[idx] == 'NH1':
                    nh1_idx = idx
                if atom_array.atom_name[idx] == 'NH2':
                    nh2_idx = idx
            if cd_idx and nh1_idx and nh2_idx:
                cd_nh1 = atom_array.coord[nh1_idx] - atom_array.coord[cd_idx]
                d2_cd_nh1 = np.sum(cd_nh1 ** 2)
                cd_nh2 = atom_array.coord[nh2_idx] - atom_array.coord[cd_idx]
                d2_cd_nh2 = np.sum(cd_nh2 ** 2)
                if d2_cd_nh2 < d2_cd_nh1:
                    atom_array.coord[[nh1_idx, nh2_idx]] = atom_array.coord[[nh2_idx, nh1_idx]]
        return atom_array

    @staticmethod
    def create_empty_annotation_like(source_array: AtomArray, target_array: AtomArray) -> AtomArray:
        for (k, v) in source_array._annot.items():
            if k not in target_array._annot:
                target_array._annot[k] = np.zeros(len(target_array), dtype=v.dtype)
        return target_array

    @staticmethod
    def find_non_ccd_leaving_atoms(atom_array: AtomArray, select_dict: dict[str, Any], component: AtomArray) -> list[str]:
        indices_in_atom_array = atom_select(atom_array, select_dict)
        if len(indices_in_atom_array) == 0:
            return []
        if component.bonds is None:
            return []
        atom_name = select_dict['atom_name']
        idx_in_comp = np.where(component.atom_name == atom_name)[0]
        if len(idx_in_comp) == 0:
            return []
        idx_in_comp = idx_in_comp[0]
        remove_atom_names = []
        for idx in indices_in_atom_array:
            (neighbor_idx, types) = atom_array.bonds.get_bonds(idx)
            (ref_neighbor_idx, types) = component.bonds.get_bonds(idx_in_comp)
            ref_neighbor_idx = [i for i in ref_neighbor_idx if len(component.bonds.get_bonds(i)[0]) == 1]
            removed_mask = ~np.isin(component.atom_name[ref_neighbor_idx], atom_array.atom_name[neighbor_idx])
            remove_atom_names.append(component.atom_name[ref_neighbor_idx][removed_mask].tolist())
        max_id = np.argmax(map(len, remove_atom_names))
        return remove_atom_names[max_id]

    def build_ref_chain_with_atom_array(self, atom_array: AtomArray) -> AtomArray:
        central_bond_count = Counter()
        poly_res_names = self.get_poly_res_names(atom_array)
        entity_atom_array = {}
        for (entity_id, poly_type) in self.entity_poly_type.items():
            chain = struc.AtomArray(0)
            for (res_id, res_name) in enumerate(poly_res_names[entity_id]):
                residue = ccd.get_component_atom_array(res_name, keep_leaving_atoms=True, keep_hydrogens=False)
                residue.res_id[:] = res_id + 1
                chain += residue
            res_starts = struc.get_residue_starts(chain, add_exclusive_stop=True)
            inter_bonds = ccd._connect_inter_residue(chain, res_starts)
            bond_mask = np.ones(len(inter_bonds._bonds), dtype=bool)
            for (b_idx, (atom_i, atom_j, b_type)) in enumerate(inter_bonds._bonds):
                idx_i = atom_select(atom_array, {'label_entity_id': entity_id, 'res_id': chain.res_id[atom_i], 'atom_name': chain.atom_name[atom_i]})
                idx_j = atom_select(atom_array, {'label_entity_id': entity_id, 'res_id': chain.res_id[atom_j], 'atom_name': chain.atom_name[atom_j]})
                for i in idx_i:
                    for j in idx_j:
                        if atom_array.chain_id[i] == atom_array.chain_id[j]:
                            (bonds, types) = atom_array.bonds.get_bonds(i)
                            if j not in bonds:
                                bond_mask[b_idx] = False
                                break
                if bond_mask[b_idx]:
                    central_atom_idx = atom_i if chain.atom_name[atom_i] in ('C', 'P') else atom_j
                    atom_key = (entity_id, chain.res_id[central_atom_idx], chain.atom_name[central_atom_idx])
                    central_bond_count[atom_key] = 1
            inter_bonds._bonds = inter_bonds._bonds[bond_mask]
            chain.bonds = chain.bonds.merge(inter_bonds)
            chain.hetero[:] = False
            entity_atom_array[entity_id] = chain
        inter_residue_bonds = get_inter_residue_bonds(atom_array)
        for i in inter_residue_bonds.flat:
            (bonds, types) = atom_array.bonds.get_bonds(i)
            bond_count = ((atom_array.res_id[bonds] != atom_array.res_id[i]) | (atom_array.chain_id[bonds] != atom_array.chain_id[i])).sum()
            atom_key = (atom_array.label_entity_id[i], atom_array.res_id[i], atom_array.atom_name[i])
            central_bond_count[atom_key] = max(central_bond_count[atom_key], bond_count)
        for (entity_id, chain) in entity_atom_array.items():
            keep_atom_mask = np.ones(len(chain), dtype=bool)
            starts = struc.get_residue_starts(chain, add_exclusive_stop=True)
            for (start, stop) in zip(starts[:-1], starts[1:]):
                res_name = chain.res_name[start]
                remove_atom_names = []
                for i in range(start, stop):
                    central_atom_name = chain.atom_name[i]
                    atom_key = (entity_id, chain.res_id[i], central_atom_name)
                    inter_bond_count = central_bond_count[atom_key]
                    if inter_bond_count == 0:
                        continue
                    component = ccd.get_component_atom_array(res_name, keep_leaving_atoms=True)
                    if component.central_to_leaving_groups is None:
                        break
                    if central_atom_name in component.central_to_leaving_groups:
                        leaving_groups = component.central_to_leaving_groups[central_atom_name]
                        if inter_bond_count >= len(leaving_groups):
                            remove_groups = leaving_groups
                        else:
                            exist_group = []
                            not_exist_group = []
                            for group in leaving_groups:
                                for leaving_atom_name in group:
                                    atom_idx = atom_select(atom_array, select_dict={'label_entity_id': entity_id, 'res_id': chain.res_id[i], 'atom_name': leaving_atom_name})
                                    if len(atom_idx) > 0:
                                        exist_group.append(group)
                                        break
                                else:
                                    not_exist_group.append(group)
                            if inter_bond_count <= len(not_exist_group):
                                remove_groups = random.sample(not_exist_group, inter_bond_count)
                            else:
                                remove_groups = not_exist_group + random.sample(exist_group, inter_bond_count - len(not_exist_group))
                        names = [name for group in remove_groups for name in group]
                        remove_atom_names.extend(names)
                    else:
                        non_std_leaving_atoms = self.find_non_ccd_leaving_atoms(atom_array=atom_array, select_dict={'label_entity_id': entity_id, 'res_id': chain.res_id[i], 'atom_name': chain.atom_name[i]}, component=component)
                        if len(non_std_leaving_atoms) > 0:
                            remove_atom_names.extend(non_std_leaving_atoms)
                remove_mask = np.isin(chain.atom_name[start:stop], remove_atom_names)
                keep_atom_mask[np.arange(start, stop)[remove_mask]] = False
            entity_atom_array[entity_id] = chain[keep_atom_mask]
        return entity_atom_array

    @staticmethod
    def make_new_residue(atom_array, res_start, res_stop, ref_chain=None) -> tuple[AtomArray, dict[int, int]]:
        res_id = atom_array.res_id[res_start]
        res_name = atom_array.res_name[res_start]
        ref_residue = ccd.get_component_atom_array(res_name, keep_leaving_atoms=True, keep_hydrogens=False)
        if ref_residue is None:
            return atom_array[res_start:res_stop]
        if ref_residue.central_to_leaving_groups is None:
            return atom_array[res_start:res_stop]
        if ref_chain is not None:
            return ref_chain[ref_chain.res_id == res_id]
        keep_atom_mask = np.ones(len(ref_residue), dtype=bool)
        for i in range(res_start, res_stop):
            central_name = atom_array.atom_name[i]
            old_atom_names = atom_array.atom_name[res_start:res_stop]
            idx = np.where(old_atom_names == central_name)[0]
            if len(idx) == 0:
                continue
            idx = idx[0] + res_start
            (bonds, types) = atom_array.bonds.get_bonds(idx)
            bond_count = (res_id != atom_array.res_id[bonds]).sum()
            if bond_count == 0:
                continue
            if central_name in ref_residue.central_to_leaving_groups:
                leaving_groups = ref_residue.central_to_leaving_groups[central_name]
                if bond_count >= len(leaving_groups):
                    remove_groups = leaving_groups
                else:
                    exist_group = []
                    not_exist_group = []
                    for group in leaving_groups:
                        for leaving_atom_name in group:
                            atom_idx = atom_select(atom_array, select_dict={'chain_id': atom_array.chain_id[i], 'res_id': atom_array.res_id[i], 'atom_name': leaving_atom_name})
                            if len(atom_idx) > 0:
                                exist_group.append(group)
                                break
                        else:
                            not_exist_group.append(group)
                    if central_name in ['B', 'BE']:
                        if not not_exist_group:
                            continue
                    if bond_count <= len(not_exist_group):
                        remove_groups = random.sample(not_exist_group, bond_count)
                    else:
                        remove_groups = not_exist_group + random.sample(exist_group, bond_count - len(not_exist_group))
            else:
                leaving_atoms = MMCIFParser.find_non_ccd_leaving_atoms(atom_array=atom_array, select_dict={'chain_id': atom_array.chain_id[i], 'res_id': atom_array.res_id[i], 'atom_name': atom_array.atom_name[i]}, component=ref_residue)
                remove_groups = [leaving_atoms]
            names = [name for group in remove_groups for name in group]
            remove_mask = np.isin(ref_residue.atom_name, names)
            keep_atom_mask &= ~remove_mask
        return ref_residue[keep_atom_mask]

    def add_missing_atoms_and_residues(self, atom_array: AtomArray) -> AtomArray:
        entity_atom_array = self.build_ref_chain_with_atom_array(atom_array)
        new_array = None
        new_global_start = 0
        o2n_amap = {}
        chain_starts = struc.get_chain_starts(atom_array, add_exclusive_stop=True)
        res_starts = struc.get_residue_starts(atom_array, add_exclusive_stop=True)
        for (c_start, c_stop) in zip(chain_starts[:-1], chain_starts[1:]):
            entity_id = atom_array.label_entity_id[c_start]
            has_ref_chain = False
            if entity_id in entity_atom_array:
                has_ref_chain = True
                ref_chain_array = entity_atom_array[entity_id].copy()
                ref_chain_array = self.create_empty_annotation_like(atom_array, ref_chain_array)
            chain_array = None
            c_res_starts = res_starts[(c_start <= res_starts) & (res_starts <= c_stop)]
            prev_res_id = 0
            for (r_start, r_stop) in zip(c_res_starts[:-1], c_res_starts[1:]):
                curr_res_id = atom_array.res_id[r_start]
                if has_ref_chain and curr_res_id - prev_res_id > 1:
                    segment = ref_chain_array[(prev_res_id < ref_chain_array.res_id) & (ref_chain_array.res_id < curr_res_id)]
                    if chain_array is None:
                        chain_array = segment
                    else:
                        chain_array += segment
                new_global_start = 0 if new_array is None else len(new_array)
                new_global_start += 0 if chain_array is None else len(chain_array)
                ref_chain = ref_chain_array if has_ref_chain else None
                new_residue = self.make_new_residue(atom_array, r_start, r_stop, ref_chain)
                new_residue = self.create_empty_annotation_like(atom_array, new_residue)
                residue_fields = ['res_id', 'hetero', 'label_seq_id', 'auth_seq_id']
                for k in residue_fields:
                    v = atom_array._annot[k][r_start]
                    new_residue._annot[k][:] = v
                name_to_index_new = {name: idx for (idx, name) in enumerate(new_residue.atom_name)}
                res_o2n_amap = {}
                res_mismatch_idx = []
                for old_idx in range(r_start, r_stop):
                    old_name = atom_array.atom_name[old_idx]
                    if old_name not in name_to_index_new:
                        res_mismatch_idx.append(old_idx)
                    else:
                        new_idx = name_to_index_new[old_name]
                        res_o2n_amap[old_idx] = new_global_start + new_idx
                if len(res_o2n_amap) > len(res_mismatch_idx):
                    o2n_amap.update(res_o2n_amap)
                if chain_array is None:
                    chain_array = new_residue
                else:
                    chain_array += new_residue
                prev_res_id = curr_res_id
            if has_ref_chain:
                last_res_id = ref_chain_array.res_id[-1]
                if last_res_id > curr_res_id:
                    chain_array += ref_chain_array[ref_chain_array.res_id > curr_res_id]
            chain_fields = ['chain_id', 'label_asym_id', 'label_entity_id', 'auth_asym_id']
            for k in chain_fields:
                chain_array._annot[k][:] = atom_array._annot[k][c_start]
            if new_array is None:
                new_array = chain_array
            else:
                new_array += chain_array
        old_idx = list(o2n_amap.keys())
        new_idx = list(o2n_amap.values())
        atom_fields = ['b_factor', 'occupancy', 'charge']
        for k in atom_fields:
            if k not in atom_array._annot:
                continue
            new_array._annot[k][new_idx] = atom_array._annot[k][old_idx]
        is_resolved = np.zeros(len(new_array), dtype=bool)
        is_resolved[new_idx] = True
        new_array.set_annotation('is_resolved', is_resolved)
        new_array.coord[:] = 0.0
        new_array.coord[new_idx] = atom_array.coord[old_idx]
        old_bonds = atom_array.bonds.as_array()
        old_bonds = old_bonds[np.isin(old_bonds[:, 0], old_idx) & np.isin(old_bonds[:, 1], old_idx)]
        old_bonds[:, 0] = [o2n_amap[i] for i in old_bonds[:, 0]]
        old_bonds[:, 1] = [o2n_amap[i] for i in old_bonds[:, 1]]
        new_bonds = struc.BondList(len(new_array), old_bonds)
        if new_array.bonds is None:
            new_array.bonds = new_bonds
        else:
            new_array.bonds = new_array.bonds.merge(new_bonds)
        new_array = ccd.add_inter_residue_bonds(new_array, exclude_struct_conn_pairs=True, remove_far_inter_chain_pairs=True)
        return new_array

    def make_chain_indices(self, atom_array: AtomArray, pdb_cluster_file: Union[str, Path]=None) -> list:
        if pdb_cluster_file is None:
            pdb_cluster_dict = {}
        else:
            pdb_cluster_dict = parse_pdb_cluster_file_to_dict(pdb_cluster_file)
        poly_res_names = self.get_poly_res_names(atom_array)
        starts = struc.get_chain_starts(atom_array, add_exclusive_stop=True)
        chain_indices_list = []
        is_centre_atom_and_is_resolved = atom_array.is_resolved & atom_array.centre_atom_mask.astype(bool)
        for (start, stop) in zip(starts[:-1], starts[1:]):
            chain_id = atom_array.chain_id[start]
            entity_id = atom_array.label_entity_id[start]
            if ~np.any(is_centre_atom_and_is_resolved[start:stop]):
                continue
            entity_type = self.entity_poly_type.get(entity_id, 'non-poly')
            res_names = poly_res_names.get(entity_id, None)
            if res_names is None:
                chain_atoms = atom_array[start:stop]
                (res_ids, res_names) = struc.get_residues(chain_atoms)
            if 'polypeptide' in entity_type:
                mol_type = 'prot'
                sequence = ccd.res_names_to_sequence(res_names)
                if len(sequence) < 10:
                    cluster_id = sequence
                else:
                    pdb_entity = f'{self.pdb_id}_{entity_id}'
                    if pdb_entity in pdb_cluster_dict:
                        (cluster_id, _) = pdb_cluster_dict[pdb_entity]
                    elif entity_type == 'polypeptide(D)':
                        cluster_id = sequence
                    elif sequence == 'X' * len(sequence):
                        chain_atoms = atom_array[start:stop]
                        (res_ids, res_names) = struc.get_residues(chain_atoms)
                        if np.all(res_names == 'UNK'):
                            cluster_id = 'poly_UNK'
                        else:
                            cluster_id = '_'.join(res_names)
                    else:
                        cluster_id = 'NotInClusterTxt'
            elif 'ribonucleotide' in entity_type:
                mol_type = 'nuc'
                cluster_id = ccd.res_names_to_sequence(res_names)
            else:
                mol_type = 'ligand'
                cluster_id = '_'.join(res_names)
            chain_dict = {'entity_id': entity_id, 'chain_id': chain_id, 'mol_type': mol_type, 'cluster_id': cluster_id}
            chain_indices_list.append(chain_dict)
        return chain_indices_list

    def make_interface_indices(self, atom_array: AtomArray, chain_indices_list: list, radius: float=5) -> list:
        chain_indices_dict = {i['chain_id']: i for i in chain_indices_list}
        interface_indices_dict = {}
        cell_list = struc.CellList(atom_array, cell_size=5, selection=atom_array.is_resolved)
        for (chain_i, chain_i_dict) in chain_indices_dict.items():
            chain_mask = atom_array.chain_id == chain_i
            coord = atom_array.coord[chain_mask & atom_array.is_resolved]
            neighbors_indices_2d = cell_list.get_atoms(coord, radius=radius)
            neighbors_indices = np.unique(neighbors_indices_2d)
            neighbors_indices = neighbors_indices[neighbors_indices != -1]
            chain_j_list = np.unique(atom_array.chain_id[neighbors_indices])
            for chain_j in chain_j_list:
                if chain_i == chain_j:
                    continue
                if chain_j not in chain_indices_dict:
                    continue
                interface_id = '_'.join(sorted([chain_i, chain_j]))
                if interface_id in interface_indices_dict:
                    continue
                chain_j_dict = chain_indices_dict[chain_j]
                interface_dict = {}
                interface_dict.update({k.replace('_', '_1_'): v for (k, v) in chain_i_dict.items()})
                interface_dict.update({k.replace('_', '_2_'): v for (k, v) in chain_j_dict.items()})
                interface_indices_dict[interface_id] = interface_dict
        return list(interface_indices_dict.values())

    @staticmethod
    def add_sub_mol_type(atom_array: AtomArray, indices_dict: dict[str, Any]) -> dict[str, Any]:
        polymer_lig_bonds = get_ligand_polymer_bond_mask(atom_array)
        if len(polymer_lig_bonds) == 0:
            lig_polymer_bond_chain_id = []
        else:
            lig_polymer_bond_chain_id = atom_array.chain_id[np.unique(polymer_lig_bonds[:, :2])]
        for i in ['1', '2']:
            if indices_dict[f'entity_{i}_id'] == '':
                indices_dict[f'sub_mol_{i}_type'] = ''
                continue
            entity_type = indices_dict[f'mol_{i}_type']
            mol_id = atom_array.mol_id[atom_array.label_entity_id == indices_dict[f'entity_{i}_id']][0]
            mol_all_res_name = atom_array.res_name[atom_array.mol_id == mol_id]
            chain_all_mol_type = atom_array.mol_type[atom_array.chain_id == indices_dict[f'chain_{i}_id']]
            chain_all_res_name = atom_array.res_name[atom_array.chain_id == indices_dict[f'chain_{i}_id']]
            if entity_type == 'ligand':
                ccd_code = indices_dict[f'cluster_{i}_id']
                if any([True if i in GLYCANS else False for i in ccd_code.split('_')]):
                    indices_dict[f'sub_mol_{i}_type'] = 'glycans'
                elif ccd_code in LIGAND_EXCLUSION:
                    indices_dict[f'sub_mol_{i}_type'] = 'excluded_ligand'
                elif indices_dict[f'chain_{i}_id'] in lig_polymer_bond_chain_id:
                    indices_dict[f'sub_mol_{i}_type'] = 'bonded_ligand'
                else:
                    indices_dict[f'sub_mol_{i}_type'] = 'non_bonded_ligand'
            elif entity_type == 'prot':
                if np.any(np.isin(mol_all_res_name, list(GLYCANS))):
                    indices_dict[f'sub_mol_{i}_type'] = 'glycosylation_prot'
                if ~np.all(np.isin(chain_all_res_name, list(PRO_STD_RESIDUES.keys()))):
                    indices_dict[f'sub_mol_{i}_type'] = 'modified_prot'
            elif entity_type == 'nuc':
                if np.all(chain_all_mol_type == 'dna'):
                    if np.any(np.isin(chain_all_res_name, list(DNA_STD_RESIDUES.keys()))):
                        indices_dict[f'sub_mol_{i}_type'] = 'dna'
                    else:
                        indices_dict[f'sub_mol_{i}_type'] = 'modified_dna'
                elif np.all(chain_all_mol_type == 'rna'):
                    if np.any(np.isin(chain_all_res_name, list(RNA_STD_RESIDUES.keys()))):
                        indices_dict[f'sub_mol_{i}_type'] = 'rna'
                    else:
                        indices_dict[f'sub_mol_{i}_type'] = 'modified_rna'
                else:
                    indices_dict[f'sub_mol_{i}_type'] = 'dna_rna_hybrid'
            else:
                indices_dict[f'sub_mol_{i}_type'] = indices_dict[f'mol_{i}_type']
            if indices_dict.get(f'sub_mol_{i}_type') is None:
                indices_dict[f'sub_mol_{i}_type'] = indices_dict[f'mol_{i}_type']
        return indices_dict

    @staticmethod
    def add_eval_type(indices_dict: dict[str, Any]) -> dict[str, Any]:
        if indices_dict['mol_type_group'] not in ['intra_nuc', 'nuc_prot']:
            eval_type = indices_dict['mol_type_group']
        elif 'dna_rna_hybrid' in [indices_dict['sub_mol_1_type'], indices_dict['sub_mol_2_type']]:
            eval_type = indices_dict['mol_type_group']
        elif indices_dict['mol_type_group'] == 'intra_nuc':
            nuc_type = str(indices_dict['sub_mol_1_type']).split('_')[-1]
            eval_type = f'intra_{nuc_type}'
        else:
            nuc_type1 = str(indices_dict['sub_mol_1_type']).split('_')[-1]
            nuc_type2 = str(indices_dict['sub_mol_2_type']).split('_')[-1]
            if 'dna' in [nuc_type1, nuc_type2]:
                eval_type = 'dna_prot'
            else:
                eval_type = 'rna_prot'
        indices_dict['eval_type'] = eval_type
        return indices_dict

    def make_indices(self, bioassembly_dict: dict[str, Any], pdb_cluster_file: Union[str, Path]=None, interface_radius: float=5) -> list:
        atom_array = bioassembly_dict['atom_array']
        if atom_array is None:
            print(f"Warning: make_indices() input atom_array is None, return empty list (PDB Code:{bioassembly_dict['pdb_id']})")
            return []
        chain_indices_list = self.make_chain_indices(atom_array, pdb_cluster_file)
        interface_indices_list = self.make_interface_indices(atom_array, chain_indices_list, radius=interface_radius)
        meta_dict = {'pdb_id': bioassembly_dict['pdb_id'], 'assembly_id': bioassembly_dict['assembly_id'], 'release_date': self.release_date, 'num_tokens': bioassembly_dict['num_tokens'], 'num_prot_chains': bioassembly_dict['num_prot_chains'], 'resolution': self.resolution}
        sample_indices_list = []
        for chain_dict in chain_indices_list:
            chain_dict_out = {k.replace('_', '_1_'): v for (k, v) in chain_dict.items()}
            chain_dict_out.update({k.replace('_', '_2_'): '' for (k, v) in chain_dict.items()})
            chain_dict_out['cluster_id'] = chain_dict['cluster_id']
            chain_dict_out.update(meta_dict)
            chain_dict_out['type'] = 'chain'
            sample_indices_list.append(chain_dict_out)
        for interface_dict in interface_indices_list:
            cluster_ids = [interface_dict['cluster_1_id'], interface_dict['cluster_2_id']]
            interface_dict['cluster_id'] = ':'.join(sorted(cluster_ids))
            interface_dict.update(meta_dict)
            interface_dict['type'] = 'interface'
            sample_indices_list.append(interface_dict)
        for indices in sample_indices_list:
            for i in ['1', '2']:
                chain_id = indices[f'chain_{i}_id']
                if chain_id == '':
                    continue
                chain_atom_num = np.sum([atom_array.chain_id == chain_id])
                if chain_atom_num == 1:
                    indices[f'mol_{i}_type'] = 'ions'
            if indices['type'] == 'chain':
                indices['mol_type_group'] = f"intra_{indices['mol_1_type']}"
            else:
                indices['mol_type_group'] = '_'.join(sorted([indices['mol_1_type'], indices['mol_2_type']]))
            indices = self.add_sub_mol_type(atom_array, indices)
            indices = self.add_eval_type(indices)
        return sample_indices_list

    @staticmethod
    def to_res_arrays(atom_array: AtomArray, label_chain_id, atom_order: Mapping[str, int]) -> tuple[np.ndarray, np.ndarray]:
        atom_array = atom_array[atom_array.label_asym_id == label_chain_id]
        num_res = atom_array.centre_atom_mask.sum()
        atom_type_num = len(atom_order)
        atom_positions = np.zeros((num_res, atom_type_num, 3), dtype=np.float32)
        atom_mask = np.zeros((num_res, atom_type_num), dtype=np.float32)
        residue_starts = struc.get_residue_starts(atom_array, add_exclusive_stop=True)
        for (i, (r_start, r_stop)) in enumerate(zip(residue_starts[:-1], residue_starts[1:])):
            for atom in atom_array[r_start:r_stop]:
                atom_idx = atom_order.get(atom.atom_name)
                if atom_idx is not None:
                    atom_positions[i, atom_idx, 0] = atom.coord[0]
                    atom_positions[i, atom_idx, 1] = atom.coord[1]
                    atom_positions[i, atom_idx, 2] = atom.coord[2]
                    if np.all(atom.coord == 0):
                        atom_mask[i, atom_idx] = 0.0
                    else:
                        atom_mask[i, atom_idx] = 1.0
        return (atom_positions, atom_mask)

    @staticmethod
    def get_unresolved_res_id(atom_array: AtomArray, auth_chain_id) -> list[int]:
        atom_array = atom_array[atom_array.auth_asym_id == auth_chain_id]
        unresolved_res_id = []
        residue_starts = struc.get_residue_starts(atom_array, add_exclusive_stop=True)
        for (i, (r_start, r_stop)) in enumerate(zip(residue_starts[:-1], residue_starts[1:])):
            if atom_array[r_start:r_stop].is_resolved.sum() == 0:
                unresolved_res_id.append(atom_array[r_start].res_id)
        return unresolved_res_id

class PoseBusterMMCIFParser(MMCIFParser):

    def get_altloc_by_ligand_label_asym_id(self, lig_label_asym_id: str) -> str:
        atom_site = self.cif.block.get('atom_site')
        altloc = atom_site['label_alt_id'].as_array()
        asym_id = atom_site['label_asym_id'].as_array()
        lig_alt_id = altloc[asym_id == lig_label_asym_id][0]
        if lig_alt_id == '.':
            lig_alt_id = 'first'
        return lig_alt_id

    def get_structure_dict(self, lig_label_asym_id: str) -> dict[str, Any]:
        lig_alt_id = self.get_altloc_by_ligand_label_asym_id(lig_label_asym_id)
        atom_array = self.get_structure(altloc=lig_alt_id)
        structure_dict = {'pdb_id': self.pdb_id, 'atom_array': None, 'assembly_id': None, 'sequences': self.get_sequences(atom_array), 'entity_poly_type': self.entity_poly_type, 'num_tokens': -1, 'num_prot_chains': -1}
        pipeline_functions = [Filter.remove_water, Filter.remove_hydrogens, Filter.remove_element_X, self.fix_arginine, self.add_missing_atoms_and_residues, self.mse_to_met]
        if set(self.methods) & CRYSTALLIZATION_METHODS:
            pipeline_functions.append(lambda aa: Filter.remove_crystallization_aids(aa, self.entity_poly_type))
        for func in pipeline_functions:
            atom_array = func(atom_array)
            if len(atom_array) == 0:
                return structure_dict
        atom_array = Filter.remove_asymmetric_polymer_ligand_bonds(atom_array, self.entity_poly_type)
        atom_array = AddAtomArrayAnnot.add_token_mol_type(atom_array, self.entity_poly_type)
        atom_array = AddAtomArrayAnnot.add_centre_atom_mask(atom_array)
        atom_array = AddAtomArrayAnnot.add_atom_mol_type_mask(atom_array)
        atom_array = AddAtomArrayAnnot.add_distogram_rep_atom_mask(atom_array)
        atom_array = AddAtomArrayAnnot.add_plddt_m_rep_atom_mask(atom_array)
        atom_array = AddAtomArrayAnnot.add_cano_seq_resname(atom_array)
        atom_array = AddAtomArrayAnnot.add_tokatom_idx(atom_array)
        atom_array = AddAtomArrayAnnot.add_modified_res_mask(atom_array)
        assert atom_array.centre_atom_mask.sum() == atom_array.distogram_rep_atom_mask.sum()
        atom_array = AddAtomArrayAnnot.unique_chain_and_add_ids(atom_array)
        atom_array = AddAtomArrayAnnot.find_equiv_mol_and_assign_ids(atom_array, self.entity_poly_type)
        atom_array = Filter.remove_unresolved_mols(atom_array)
        atom_array = AddAtomArrayAnnot.add_ref_space_uid(atom_array)
        atom_array = AddAtomArrayAnnot.add_ref_info_and_res_perm(atom_array)
        if atom_array.centre_atom_mask.sum() > 5120:
            atom_array = self.cut_struct_by_ligand(atom_array, lig_label_asym_id)
        prot_label_entity_ids = [k for (k, v) in self.entity_poly_type.items() if 'polypeptide' in v]
        num_prot_chains = len(np.unique(atom_array.chain_id[np.isin(atom_array.label_entity_id, prot_label_entity_ids)]))
        structure_dict['num_prot_chains'] = num_prot_chains
        structure_dict['atom_array'] = atom_array
        structure_dict['num_tokens'] = atom_array.centre_atom_mask.sum()
        return structure_dict

    def cut_struct_by_ligand(self, atom_array: AtomArray, lig_label_asym_id: str) -> AtomArray:
        selection = atom_array.is_resolved & atom_array.is_protein.astype(bool) | (atom_array.label_asym_id == lig_label_asym_id)
        cell_list = struc.CellList(atom_array, cell_size=20, selection=selection)
        lig_atom_array = atom_array[atom_array.label_asym_id == lig_label_asym_id]
        neighbors_indices = cell_list.get_atoms(lig_atom_array.coord[lig_atom_array.is_resolved], radius=20)
        neighbors_indices = neighbors_indices[neighbors_indices != -1]
        neighbors_chain_ids = np.unique(atom_array.asym_id_int[neighbors_indices])
        neighbor_prot_mask = np.isin(atom_array.asym_id_int, list(neighbors_chain_ids))
        cell_list = struc.CellList(atom_array, cell_size=5, selection=atom_array.is_resolved)
        other_neighbors_indices = cell_list.get_atoms(lig_atom_array.coord[lig_atom_array.is_resolved], radius=5)
        other_neighbors_indices = other_neighbors_indices[other_neighbors_indices != -1]
        other_neighbors_chain_ids = np.unique(atom_array.asym_id_int[other_neighbors_indices])
        other_neighbor_mask = np.isin(atom_array.asym_id_int, list(other_neighbors_chain_ids))
        other_components = ~atom_array.is_protein.astype(bool)
        atom_array = atom_array[other_neighbor_mask & other_components | neighbor_prot_mask]
        return atom_array

    def filter_indices_by_lig(self, indices_list: list[dict[str, Any]], structure_dict: dict, lig_label_asym_id: str) -> list[dict[str, Any]]:
        atom_array = structure_dict['atom_array']
        lig_chain_id = atom_array.chain_id[atom_array.label_asym_id == lig_label_asym_id][0]
        lig_indices_list = []
        pocket_chains = set()
        for indices_dict in indices_list:
            if lig_chain_id in (indices_dict['chain_1_id'], indices_dict['chain_2_id']):
                indices_dict['is_pocket'] = 0
                lig_indices_list.append(indices_dict)
                pocket_chain_id = indices_dict['chain_1_id'] if indices_dict['chain_1_id'] != lig_chain_id else indices_dict['chain_2_id']
                pocket_chains.add(pocket_chain_id)
        pocket_indices_list = []
        for indices_dict in indices_list:
            chain_ids = set([indices_dict['chain_1_id'], indices_dict['chain_2_id']])
            if indices_dict['type'] == 'chain' and len(pocket_chains & chain_ids) == 1:
                indices_dict['is_pocket'] = 1
                pocket_indices_list.append(indices_dict)
            elif len(pocket_chains & chain_ids) == 2:
                indices_dict['is_pocket'] = 1
                pocket_indices_list.append(indices_dict)
        indices_list = lig_indices_list + pocket_indices_list
        return indices_list

class RecentPDB_MMCIFParser(MMCIFParser):

    def get_bioassembly(self, assembly_id: str='1') -> dict[str, Any]:
        bioassembly_dict = {'pdb_id': self.pdb_id, 'sequences': self.get_sequences(), 'release_date': self.release_date, 'assembly_id': assembly_id, 'entity_poly_type': self.entity_poly_type, 'resolution': self.resolution, 'num_tokens': -1, 'num_prot_chains': -1, 'atom_array': None, 'num_asym_chains': -1, 'max_res_num_per_chain': -1}
        release_date = datetime.strptime(bioassembly_dict['release_date'], '%Y-%m-%d')
        recent_cufoff_1 = datetime.strptime('2022-05-01', '%Y-%m-%d')
        recent_cufoff_2 = datetime.strptime('2023-01-12', '%Y-%m-%d')
        if not recent_cufoff_1 <= release_date <= recent_cufoff_2:
            return bioassembly_dict
        if bioassembly_dict['resolution'] < 0 or bioassembly_dict['resolution'] > 4.5:
            return bioassembly_dict
        atom_array = self.get_structure()
        bioassembly_dict['sequences'] = self.get_sequences(atom_array)
        pipeline_functions = [Filter.remove_water, Filter.remove_hydrogens, Filter.remove_element_X, self.fix_arginine, self.add_missing_atoms_and_residues, self.mse_to_met, lambda aa: Filter.remove_crystallization_aids(aa, self.entity_poly_type)]
        for func in pipeline_functions:
            atom_array = func(atom_array)
        atom_array = AddAtomArrayAnnot.add_token_mol_type(atom_array, self.entity_poly_type)
        atom_array = AddAtomArrayAnnot.add_centre_atom_mask(atom_array)
        atom_array = AddAtomArrayAnnot.add_atom_mol_type_mask(atom_array)
        atom_array = AddAtomArrayAnnot.add_distogram_rep_atom_mask(atom_array)
        atom_array = AddAtomArrayAnnot.add_plddt_m_rep_atom_mask(atom_array)
        atom_array = AddAtomArrayAnnot.add_cano_seq_resname(atom_array)
        atom_array = AddAtomArrayAnnot.add_tokatom_idx(atom_array)
        atom_array = AddAtomArrayAnnot.add_modified_res_mask(atom_array)
        assert atom_array.centre_atom_mask.sum() == atom_array.distogram_rep_atom_mask.sum()
        atom_array = self.expand_assembly(atom_array, assembly_id)
        if len(atom_array) == 0:
            return bioassembly_dict
        bioassembly_dict['num_tokens'] = atom_array.centre_atom_mask.sum()
        if bioassembly_dict['num_tokens'] > 5120:
            return bioassembly_dict
        atom_array = Filter.remove_asymmetric_polymer_ligand_bonds(atom_array, self.entity_poly_type)
        atom_array.coord[~atom_array.is_resolved, :] = 0.0
        atom_array = AddAtomArrayAnnot.unique_chain_and_add_ids(atom_array)
        atom_array = AddAtomArrayAnnot.find_equiv_mol_and_assign_ids(atom_array, self.entity_poly_type)
        atom_array = Filter.remove_unresolved_mols(atom_array)
        if atom_array is None:
            return bioassembly_dict
        atom_array = AddAtomArrayAnnot.add_ref_space_uid(atom_array)
        atom_array = AddAtomArrayAnnot.add_ref_info_and_res_perm(atom_array)
        max_res_num_per_chain = -1
        chain_starts = struc.get_chain_starts(atom_array, add_exclusive_stop=True)
        for (start, end) in zip(chain_starts[:-1], chain_starts[1:]):
            res_num = len(np.unique(atom_array.res_id[start:end]))
            if res_num > max_res_num_per_chain:
                max_res_num_per_chain = res_num
        prot_label_entity_ids = [k for (k, v) in self.entity_poly_type.items() if v in EntityPolyTypeDict['protein']]
        num_prot_chains = len(np.unique(atom_array.chain_id[np.isin(atom_array.label_entity_id, prot_label_entity_ids)]))
        bioassembly_dict['num_prot_chains'] = num_prot_chains
        bioassembly_dict['atom_array'] = atom_array
        bioassembly_dict['num_asym_chains'] = len(np.unique(atom_array.asym_id_int))
        bioassembly_dict['max_res_num_per_chain'] = max_res_num_per_chain
        return bioassembly_dict

    @staticmethod
    def change_lig_mol_type(indices_dict: dict[str, Any]) -> dict[str, Any]:
        for i in ['1', '2']:
            entity_type = indices_dict[f'mol_{i}_type']
            if entity_type != 'ligand':
                continue
            ccd_code = indices_dict[f'cluster_{i}_id']
            if ccd_code in GLYCANS:
                indices_dict[f'mol_{i}_type'] = 'glycans'
            elif ccd_code in IONS:
                indices_dict[f'mol_{i}_type'] = 'ions'
            elif ccd_code in LIGAND_EXCLUSION:
                indices_dict[f'mol_{i}_type'] = 'excluded_ligand'
        return indices_dict

    def get_entity_filter_info(self, entity_id: str, poly_res_names: dict[str, list[str]]) -> dict[str, bool]:
        if entity_id == '':
            return {}
        entity_filter_info_dict = {'rare_entity_type': False, 'is_peptide': False, 'modified_peptides': False}
        entity_type = self.entity_poly_type.get(entity_id, 'non-poly')
        if entity_type in ['polydeoxyribonucleotide/polyribonucleotide hybrid', 'peptide nucleic acid', 'polypeptide(D)']:
            entity_filter_info_dict['rare_entity_type'] = True
        if entity_type in EntityPolyTypeDict['protein']:
            res_names = poly_res_names[entity_id]
            if len(res_names) < 16:
                entity_filter_info_dict['is_peptide'] = True
                if not np.all(np.isin(res_names, list(PRO_STD_RESIDUES.keys()))):
                    entity_filter_info_dict['modified_peptides'] = True
        return entity_filter_info_dict

    @staticmethod
    def change_cluster_id(atom_array: AtomArray, indices_dict: dict[str, Any]) -> dict[str, Any]:
        for i in ['1', '2']:
            sub_mol_type = indices_dict[f'sub_mol_{i}_type']
            if 'modified_' in sub_mol_type:
                chain_all_res_name = atom_array.res_name[atom_array.chain_id == indices_dict[f'chain_{i}_id']]
                if sub_mol_type == 'modified_prot':
                    std_res = PRO_STD_RESIDUES
                elif sub_mol_type == 'modified_dna':
                    std_res = DNA_STD_RESIDUES
                elif sub_mol_type == 'modified_rna':
                    std_res = RNA_STD_RESIDUES
                else:
                    raise KeyError(f'Unknown sub_mol_type: {sub_mol_type}')
                un_std_res = sorted(list(set(chain_all_res_name) - set(std_res)))
                indices_dict[f'cluster_{i}_id'] = indices_dict[f'cluster_{i}_id'] + '_' + '_'.join(un_std_res)
        indices_dict['cluster_id'] = ':'.join(sorted([indices_dict['cluster_1_id'], indices_dict['cluster_2_id']]))
        if indices_dict['mol_type_group'] in ['ligand_prot', 'ligand_nuc']:
            if indices_dict['mol_1_type'] == 'ligand':
                indices_dict['cluster_id'] = indices_dict['cluster_2_id']
            else:
                indices_dict['cluster_id'] = indices_dict['cluster_1_id']
        return indices_dict

    def modified_recent_pdb_indices(self, sample_indices_list: list[dict], atom_array: AtomArray) -> list[dict]:
        valid_sample_indices_list = []
        poly_res_names = self.get_poly_res_names(atom_array)
        for indices_dict in sample_indices_list:
            origin_indices_dict = copy.deepcopy(indices_dict)
            for field in ['mol_1_type', 'mol_2_type', 'cluster_1_id', 'cluster_2_id', 'cluster_id']:
                indices_dict[f'ori_{field}'] = origin_indices_dict[field]
            entity_1_dict = self.get_entity_filter_info(indices_dict['entity_1_id'], poly_res_names)
            entity_2_dict = self.get_entity_filter_info(indices_dict['entity_2_id'], poly_res_names)
            entity_dicts = [entity_1_dict, entity_2_dict]
            if all([d.get('is_peptide', True) for d in entity_dicts]):
                continue
            if any([d.get('modified_peptides', False) for d in entity_dicts]):
                pass
            if any([d.get('rare_entity_type', False) for d in entity_dicts]):
                continue
            mol_1_type = 'peptide' if entity_1_dict.get('is_peptide') else indices_dict['mol_1_type']
            indices_dict['mol_1_type'] = mol_1_type
            mol_2_type = 'peptide' if entity_2_dict.get('is_peptide', False) else indices_dict['mol_2_type']
            indices_dict['mol_2_type'] = mol_2_type
            if indices_dict['type'] == 'interface':
                mol_type_pair = [mol_1_type, mol_2_type]
                if 'nuc' not in mol_type_pair and 'prot' not in mol_type_pair:
                    continue
            has_mod_res_1 = 'y' if entity_1_dict['modified_peptides'] else 'n'
            has_mod_res_2 = 'y' if entity_2_dict.get('modified_peptides') else 'n'
            indices_dict['entity_1_mod_res_peptide'] = has_mod_res_1
            indices_dict['entity_2_mod_res_peptide'] = has_mod_res_2
            indices_dict = self.change_lig_mol_type(indices_dict)
            if indices_dict['type'] == 'chain':
                indices_dict['mol_type_group'] = f"intra_{indices_dict['mol_1_type']}"
            else:
                indices_dict['mol_type_group'] = '_'.join(sorted([indices_dict['mol_1_type'], indices_dict['mol_2_type']]))
            indices_dict = self.add_sub_mol_type(atom_array, indices_dict)
            indices_dict = self.change_cluster_id(atom_array, indices_dict)
            indices_dict = self.add_eval_type(indices_dict)
            valid_sample_indices_list.append(indices_dict)
        return valid_sample_indices_list

class DistillationMMCIFParser(MMCIFParser):

    def get_structure_dict(self) -> dict[str, Any]:
        atom_array = self.get_structure()
        structure_dict = {'pdb_id': self.pdb_id, 'atom_array': None, 'assembly_id': None, 'sequences': self.get_sequences(atom_array), 'entity_poly_type': self.entity_poly_type, 'num_tokens': -1, 'num_prot_chains': -1}
        pipeline_functions = [self.fix_arginine, self.add_missing_atoms_and_residues, self.mse_to_met]
        for func in pipeline_functions:
            atom_array = func(atom_array)
            if len(atom_array) == 0:
                return structure_dict
        atom_array.set_annotation('is_resolved', np.ones(len(atom_array)).astype(bool))
        atom_array = AddAtomArrayAnnot.add_token_mol_type(atom_array, self.entity_poly_type)
        atom_array = AddAtomArrayAnnot.add_centre_atom_mask(atom_array)
        atom_array = AddAtomArrayAnnot.add_atom_mol_type_mask(atom_array)
        atom_array = AddAtomArrayAnnot.add_distogram_rep_atom_mask(atom_array)
        atom_array = AddAtomArrayAnnot.add_plddt_m_rep_atom_mask(atom_array)
        atom_array = AddAtomArrayAnnot.add_cano_seq_resname(atom_array)
        atom_array = AddAtomArrayAnnot.add_tokatom_idx(atom_array)
        atom_array = AddAtomArrayAnnot.add_modified_res_mask(atom_array)
        assert atom_array.centre_atom_mask.sum() == atom_array.distogram_rep_atom_mask.sum()
        atom_array = AddAtomArrayAnnot.unique_chain_and_add_ids(atom_array)
        atom_array = AddAtomArrayAnnot.find_equiv_mol_and_assign_ids(atom_array, self.entity_poly_type)
        atom_array = AddAtomArrayAnnot.add_ref_space_uid(atom_array)
        atom_array = AddAtomArrayAnnot.add_ref_info_and_res_perm(atom_array)
        prot_label_entity_ids = [k for (k, v) in self.entity_poly_type.items() if 'polypeptide' in v]
        num_prot_chains = len(np.unique(atom_array.chain_id[np.isin(atom_array.label_entity_id, prot_label_entity_ids)]))
        structure_dict['num_prot_chains'] = num_prot_chains
        structure_dict['atom_array'] = atom_array
        structure_dict['num_tokens'] = atom_array.centre_atom_mask.sum()
        return structure_dict

class AddAtomArrayAnnot(object):

    @staticmethod
    def add_token_mol_type(atom_array: AtomArray, sequences: dict[str, str]) -> AtomArray:
        mol_types = np.zeros(len(atom_array), dtype='U7')
        starts = struc.get_residue_starts(atom_array, add_exclusive_stop=True)
        for (start, stop) in zip(starts[:-1], starts[1:]):
            entity_id = atom_array.label_entity_id[start]
            if entity_id not in sequences:
                mol_types[start:stop] = 'ligand'
                continue
            res_name = atom_array.res_name[start]
            mol_types[start:stop] = ccd.get_mol_type(res_name)
        atom_array.set_annotation('mol_type', mol_types)
        return atom_array

    @staticmethod
    def add_atom_mol_type_mask(atom_array: AtomArray) -> AtomArray:
        chain_starts = struc.get_chain_starts(atom_array, add_exclusive_stop=True)
        chain_mol_type = []
        for (start, end) in zip(chain_starts[:-1], chain_starts[1:]):
            mol_types = atom_array.mol_type[start:end]
            mol_type_count = Counter(mol_types)
            most_freq_mol_type = max(mol_type_count, key=mol_type_count.get)
            chain_mol_type.extend([most_freq_mol_type] * (end - start))
        atom_array.set_annotation('chain_mol_type', np.array(chain_mol_type, dtype=object))
        for type_str in ['ligand', 'dna', 'rna', 'protein']:
            mask = (atom_array.chain_mol_type == type_str).astype(int)
            atom_array.set_annotation(f'is_{type_str}', mask)
        return atom_array

    @staticmethod
    def add_modified_res_mask(atom_array: AtomArray) -> AtomArray:
        modified_res_mask = []
        starts = struc.get_residue_starts(atom_array, add_exclusive_stop=True)
        for (start, stop) in zip(starts[:-1], starts[1:]):
            res_name = atom_array.res_name[start]
            mol_type = atom_array.mol_type[start]
            res_atom_nums = stop - start
            if res_name not in STD_RESIDUES and mol_type != 'ligand':
                modified_res_mask.extend([1] * res_atom_nums)
            else:
                modified_res_mask.extend([0] * res_atom_nums)
        atom_array.set_annotation('modified_res_mask', modified_res_mask)
        return atom_array

    @staticmethod
    def add_centre_atom_mask(atom_array: AtomArray) -> AtomArray:
        res_name = list(STD_RESIDUES.keys())
        std_res = np.isin(atom_array.res_name, res_name) & (atom_array.mol_type != 'ligand')
        prot_res = np.char.str_len(atom_array.res_name) == 3
        prot_centre_atom = prot_res & (atom_array.atom_name == 'CA')
        nuc_centre_atom = ~prot_res & (atom_array.atom_name == "C1'")
        not_std_res = ~std_res
        centre_atom_mask = std_res & (prot_centre_atom | nuc_centre_atom) | not_std_res
        centre_atom_mask = centre_atom_mask.astype(int)
        atom_array.set_annotation('centre_atom_mask', centre_atom_mask)
        return atom_array

    @staticmethod
    def add_distogram_rep_atom_mask(atom_array: AtomArray) -> AtomArray:
        std_res = np.isin(atom_array.res_name, list(STD_RESIDUES.keys())) & (atom_array.mol_type != 'ligand')
        std_prot_res = std_res & (np.char.str_len(atom_array.res_name) == 3)
        gly = atom_array.res_name == 'GLY'
        prot_cb = std_prot_res & ~gly & (atom_array.atom_name == 'CB')
        prot_gly_ca = gly & (atom_array.atom_name == 'CA')
        purines_c4 = np.isin(atom_array.res_name, ['DA', 'DG', 'A', 'G']) & (atom_array.atom_name == 'C4')
        pyrimidines_c2 = np.isin(atom_array.res_name, ['DC', 'DT', 'C', 'U']) & (atom_array.atom_name == 'C2')
        unk_nuc = np.isin(atom_array.res_name, ['DN', 'N']) & (atom_array.atom_name == "C1'")
        distogram_rep_atom_mask = prot_cb | prot_gly_ca | purines_c4 | pyrimidines_c2 | unk_nuc | ~std_res
        distogram_rep_atom_mask = distogram_rep_atom_mask.astype(int)
        atom_array.set_annotation('distogram_rep_atom_mask', distogram_rep_atom_mask)
        if np.sum(atom_array.distogram_rep_atom_mask) != np.sum(atom_array.centre_atom_mask):
            starts = struc.get_residue_starts(atom_array, add_exclusive_stop=True)
            for (start, stop) in zip(starts[:-1], starts[1:]):
                if ~np.any(atom_array.distogram_rep_atom_mask[start:stop]):
                    logger.warning(f'This residue has no distogram_rep_atom,                             use the first atom:                             res_chain:{atom_array.chain_id[start]}                                 res_id: {atom_array.res_id[start]},                                     res_name: {atom_array.res_name[start]}')
                    atom_array.distogram_rep_atom_mask[start] = 1
        return atom_array

    @staticmethod
    def add_plddt_m_rep_atom_mask(atom_array: AtomArray) -> AtomArray:
        std_res = np.isin(atom_array.res_name, list(STD_RESIDUES.keys())) & (atom_array.mol_type != 'ligand')
        ca_or_c1 = (atom_array.atom_name == 'CA') | (atom_array.atom_name == "C1'")
        plddt_m_rep_atom_mask = (std_res & ca_or_c1).astype(int)
        atom_array.set_annotation('plddt_m_rep_atom_mask', plddt_m_rep_atom_mask)
        return atom_array

    @staticmethod
    def add_ref_space_uid(atom_array: AtomArray) -> AtomArray:
        chain_res_id = np.vstack((atom_array.asym_id_int, atom_array.res_id)).T
        unique_id = np.unique(chain_res_id, axis=0)
        mapping_dict = {}
        for (idx, chain_res_id_pair) in enumerate(unique_id):
            (asym_id_int, res_id) = chain_res_id_pair
            mapping_dict[asym_id_int, res_id] = idx
        ref_space_uid = [mapping_dict[asym_id_int, res_id] for (asym_id_int, res_id) in chain_res_id]
        atom_array.set_annotation('ref_space_uid', ref_space_uid)
        return atom_array

    @staticmethod
    def add_cano_seq_resname(atom_array: AtomArray) -> AtomArray:
        cano_seq_resname = []
        starts = struc.get_residue_starts(atom_array, add_exclusive_stop=True)
        for (start, stop) in zip(starts[:-1], starts[1:]):
            res_atom_nums = stop - start
            mol_type = atom_array.mol_type[start]
            resname = atom_array.res_name[start]
            one_letter_code = ccd.get_one_letter_code(resname)
            if one_letter_code is None or len(one_letter_code) != 1:
                one_letter_code = 'X' if mol_type == 'protein' else 'N'
            if mol_type == 'protein':
                res_name_in_cano_seq = PROT_STD_RESIDUES_ONE_TO_THREE.get(one_letter_code, 'UNK')
            elif mol_type == 'dna':
                res_name_in_cano_seq = 'D' + one_letter_code
                if res_name_in_cano_seq not in DNA_STD_RESIDUES:
                    res_name_in_cano_seq = 'DN'
            elif mol_type == 'rna':
                res_name_in_cano_seq = one_letter_code
                if res_name_in_cano_seq not in RNA_STD_RESIDUES:
                    res_name_in_cano_seq = 'N'
            else:
                res_name_in_cano_seq = 'UNK'
            cano_seq_resname.extend([res_name_in_cano_seq] * res_atom_nums)
        atom_array.set_annotation('cano_seq_resname', cano_seq_resname)
        return atom_array

    @staticmethod
    def remove_bonds_between_polymer_chains(atom_array: AtomArray, entity_poly_type: dict[str, str]) -> struc.BondList:
        copy = atom_array.bonds.copy()
        polymer_mask = np.isin(atom_array.label_entity_id, list(entity_poly_type.keys()))
        i = copy._bonds[:, 0]
        j = copy._bonds[:, 1]
        pp_bond_mask = polymer_mask[i] & polymer_mask[j]
        diff_chain_mask = atom_array.chain_id[i] != atom_array.chain_id[j]
        pp_bond_mask = pp_bond_mask & diff_chain_mask
        copy._bonds = copy._bonds[~pp_bond_mask]
        copy._remove_redundant_bonds()
        copy._max_bonds_per_atom = copy._get_max_bonds_per_atom()
        return copy

    @staticmethod
    def find_equiv_mol_and_assign_ids(atom_array: AtomArray, entity_poly_type: Optional[dict[str, str]]=None, pdb_id: Optional[str]=None) -> AtomArray:
        if hasattr(atom_array, 'is_resolved'):
            valid_mask = atom_array.is_resolved
        else:
            valid_mask = np.ones(len(atom_array), dtype=bool)
        if entity_poly_type is None:
            mol_indices: list[np.ndarray] = get_molecule_indices(atom_array[valid_mask])
        else:
            bonds_filtered = AddAtomArrayAnnot.remove_bonds_between_polymer_chains(atom_array[valid_mask], entity_poly_type)
            mol_indices: list[np.ndarray] = get_molecule_indices(bonds_filtered)
        mol_ids = np.array([-1] * len(atom_array), dtype=int)
        chain_graph = nx.Graph()
        chain_graph.add_nodes_from(np.unique(atom_array.chain_id))
        for atom_indices in mol_indices:
            chain_ids_in_mol = np.unique(atom_array.chain_id[valid_mask][atom_indices])
            for i in zip(chain_ids_in_mol[:-1], chain_ids_in_mol[1:]):
                chain_graph.add_edge(i[0], i[1])
        for (mol_id, subgraph) in enumerate(nx.connected_components(chain_graph)):
            atom_indices = np.where(np.isin(atom_array.chain_id, list(subgraph)))[0]
            mol_ids[atom_indices] = mol_id
        atom_array.set_annotation('mol_id', mol_ids)
        assert ~np.isin(-1, atom_array.mol_id), 'Some mol_id is not assigned.'
        mol_id_to_atom_name = {}
        entity_mol_dict = defaultdict(list)
        for mol_id in np.unique(atom_array.mol_id):
            mol_mask = atom_array.mol_id == mol_id
            (_, chain_starts) = np.unique(atom_array.chain_id[mol_mask], return_index=True)
            entity_ids = atom_array.label_entity_id[mol_mask][chain_starts].tolist()
            entity_mol_dict[tuple(sorted(entity_ids))].append(mol_id)
            mol_id_to_atom_name[mol_id] = atom_array.atom_name[mol_mask]
        entity_mol_id_num = 0
        mol_id_to_entity_mol_ids = {}
        for (entity_ids, mol_ids) in entity_mol_dict.items():
            checked_mol_id = []
            for mol_id in mol_ids:
                mol_atom_name = mol_id_to_atom_name[mol_id]
                if checked_mol_id:
                    for ref_mol_id in checked_mol_id:
                        ref_atom_name = mol_id_to_atom_name[ref_mol_id]
                        if len(mol_atom_name) == len(ref_atom_name):
                            if np.all(ref_atom_name == mol_atom_name):
                                mol_id_to_entity_mol_ids[mol_id] = mol_id_to_entity_mol_ids[ref_mol_id]
                                break
                            else:
                                warning_msg = f'Two mols have same entity_ids, but diff atom name:\nref_atom_name={ref_atom_name[:5]}\natom_name={mol_atom_name[:5]}'
                                if pdb_id is not None:
                                    warning_msg = f'PDB ID: {pdb_id} - ' + warning_msg
                                logging.warning(warning_msg)
                                continue
                        else:
                            warning_msg = f'Two mols have same entity_ids, but diff atom num:\nref_atom_num={len(ref_atom_name)}\natom_num={len(mol_atom_name)}'
                            if pdb_id is not None:
                                warning_msg = f'PDB ID: {pdb_id} - ' + warning_msg
                                logging.warning(warning_msg)
                            continue
                    else:
                        entity_mol_id_num += 1
                        mol_id_to_entity_mol_ids[mol_id] = entity_mol_id_num
                else:
                    mol_id_to_entity_mol_ids[mol_id] = entity_mol_id_num
                checked_mol_id.append(mol_id)
            entity_mol_id_num += 1
        entity_mol_ids = np.array([mol_id_to_entity_mol_ids[mol_id] for mol_id in atom_array.mol_id], dtype=np.int32)
        atom_array.set_annotation('entity_mol_id', entity_mol_ids)
        (unique, indices) = np.unique(atom_array.mol_id, return_inverse=True)
        counts = np.bincount(indices)
        mol_atom_index = np.zeros_like(atom_array.mol_id)
        for i in range(len(unique)):
            mol_atom_index[indices == i] = np.arange(counts[i])
        atom_array.set_annotation('mol_atom_index', mol_atom_index)
        return atom_array

    @staticmethod
    def add_tokatom_idx(atom_array: AtomArray) -> AtomArray:
        tokatom_idx_list = []
        for atom in atom_array:
            atom_name_position = RES_ATOMS_DICT.get(atom.res_name, None)
            if atom.mol_type == 'ligand' or atom_name_position is None:
                tokatom_idx = 0
            else:
                tokatom_idx = atom_name_position[atom.atom_name]
            tokatom_idx_list.append(tokatom_idx)
        atom_array.set_annotation('tokatom_idx', tokatom_idx_list)
        return atom_array

    @staticmethod
    def add_mol_id(atom_array: AtomArray) -> AtomArray:
        mol_indices = get_molecule_indices(atom_array)
        mol_ids = np.array([-1] * len(atom_array), dtype=np.int32)
        for (mol_id, atom_indices) in enumerate(mol_indices):
            mol_ids[atom_indices] = mol_id
        atom_array.set_annotation('mol_id', mol_ids)
        return atom_array

    @staticmethod
    def unique_chain_and_add_ids(atom_array: AtomArray) -> AtomArray:
        chain_ids = np.zeros(len(atom_array), dtype='<U16')
        chain_starts = get_chain_starts(atom_array, add_exclusive_stop=True)
        chain_counter = Counter()
        for (start, stop) in zip(chain_starts[:-1], chain_starts[1:]):
            ori_chain_id = atom_array.chain_id[start]
            cnt = chain_counter[ori_chain_id]
            if cnt == 0:
                new_chain_id = ori_chain_id
            else:
                new_chain_id = f'{ori_chain_id}.{chain_counter[ori_chain_id]}'
            chain_ids[start:stop] = new_chain_id
            chain_counter[ori_chain_id] += 1
        assert '' not in chain_ids
        atom_array.del_annotation('chain_id')
        atom_array.set_annotation('chain_id', chain_ids)
        entity_id_uniq = np.sort(np.unique(atom_array.label_entity_id))
        entity_id_dict = {e: i for (i, e) in enumerate(entity_id_uniq)}
        asym_ids = np.zeros(len(atom_array), dtype=int)
        entity_ids = np.zeros(len(atom_array), dtype=int)
        sym_ids = np.zeros(len(atom_array), dtype=int)
        counter = Counter()
        start_indices = struc.get_chain_starts(atom_array, add_exclusive_stop=True)
        for i in range(len(start_indices) - 1):
            start_i = start_indices[i]
            stop_i = start_indices[i + 1]
            asym_ids[start_i:stop_i] = i
            entity_id = atom_array.label_entity_id[start_i]
            entity_ids[start_i:stop_i] = entity_id_dict[entity_id]
            sym_ids[start_i:stop_i] = counter[entity_id]
            counter[entity_id] += 1
        atom_array.set_annotation('asym_id_int', asym_ids)
        atom_array.set_annotation('entity_id_int', entity_ids)
        atom_array.set_annotation('sym_id_int', sym_ids)
        return atom_array

    @staticmethod
    def add_int_id(atom_array):
        entity_id_uniq = np.sort(np.unique(atom_array.label_entity_id))
        entity_id_dict = {e: i for (i, e) in enumerate(entity_id_uniq)}
        asym_ids = np.zeros(len(atom_array), dtype=int)
        entity_ids = np.zeros(len(atom_array), dtype=int)
        sym_ids = np.zeros(len(atom_array), dtype=int)
        counter = Counter()
        start_indices = struc.get_chain_starts(atom_array, add_exclusive_stop=True)
        for i in range(len(start_indices) - 1):
            start_i = start_indices[i]
            stop_i = start_indices[i + 1]
            asym_ids[start_i:stop_i] = i
            entity_id = atom_array.label_entity_id[start_i]
            entity_ids[start_i:stop_i] = entity_id_dict[entity_id]
            sym_ids[start_i:stop_i] = counter[entity_id]
            counter[entity_id] += 1
        atom_array.set_annotation('asym_id_int', asym_ids)
        atom_array.set_annotation('entity_id_int', entity_ids)
        atom_array.set_annotation('sym_id_int', sym_ids)
        return atom_array

    @staticmethod
    def add_ref_feat_info(atom_array: AtomArray) -> tuple[np.ndarray, np.ndarray, list[int]]:
        info_dict = {}
        for ccd_id in np.unique(atom_array.res_name):
            ref_result = get_ccd_ref_info(ccd_id)
            if ref_result:
                for space_uid in np.unique(atom_array[atom_array.res_name == ccd_id].ref_space_uid):
                    if ref_result:
                        info_dict[space_uid] = [ref_result['atom_map'], ref_result['coord'], ref_result['charge'], ref_result['mask']]
            else:
                continue
        ref_mask = []
        ref_pos = []
        ref_charge = []
        for atom in atom_array:
            ref_result = info_dict.get(atom.ref_space_uid)
            if ref_result is None:
                ref_mask.append(0)
                ref_pos.append([0.0, 0.0, 0.0])
                ref_charge.append(0)
            else:
                (atom_map, coord, charge, mask) = ref_result
                atom_sub_idx = atom_map[atom.atom_name]
                ref_mask.append(mask[atom_sub_idx])
                ref_pos.append(coord[atom_sub_idx])
                ref_charge.append(charge[atom_sub_idx])
        ref_pos = np.array(ref_pos)
        ref_charge = np.array(ref_charge).astype(int)
        ref_mask = np.array(ref_mask).astype(int)
        return (ref_pos, ref_charge, ref_mask)

    @staticmethod
    def add_res_perm(atom_array: AtomArray) -> tuple[np.ndarray, np.ndarray, list[int]]:
        starts = get_residue_starts(atom_array, add_exclusive_stop=True)
        res_perm = []
        for (start, stop) in zip(starts[:-1], starts[1:]):
            res_atom = atom_array[start:stop]
            curr_res_atom_idx = list(range(len(res_atom)))
            res_dict = get_ccd_ref_info(ccd_code=res_atom.res_name[0])
            if not res_dict:
                res_perm.extend([[i] for i in curr_res_atom_idx])
                continue
            perm_array = res_dict['perm']
            perm_atom_idx_in_res_order = [res_dict['atom_map'][i] for i in res_atom.atom_name]
            perm_idx_to_present_atom_idx = dict(zip(perm_atom_idx_in_res_order, curr_res_atom_idx))
            precent_row_mask = np.isin(perm_array[:, 0], perm_atom_idx_in_res_order)
            perm_array_row_filtered = perm_array[precent_row_mask]
            precent_col_mask = np.isin(perm_array_row_filtered, perm_atom_idx_in_res_order).all(axis=0)
            perm_array_filtered = perm_array_row_filtered[:, precent_col_mask]
            new_perm_array = np.vectorize(perm_idx_to_present_atom_idx.get)(perm_array_filtered)
            assert new_perm_array.shape[1] <= 1000 and new_perm_array.shape[1] <= perm_array.shape[1]
            assert new_perm_array.shape[0] == stop - start, f'Number of atoms in residue ({stop - start})does not match the number of permutations ({new_perm_array.shape[0]})'
            res_perm.extend(new_perm_array.tolist())
        return res_perm

    @staticmethod
    def add_ref_info_and_res_perm(atom_array: AtomArray) -> AtomArray:
        (ref_pos, ref_charge, ref_mask) = AddAtomArrayAnnot.add_ref_feat_info(atom_array)
        res_perm = AddAtomArrayAnnot.add_res_perm(atom_array)
        str_res_perm = []
        for i in res_perm:
            str_res_perm.append('_'.join([str(j) for j in i]))
        assert len(atom_array) == len(ref_pos) == len(ref_charge) == len(ref_mask) == len(res_perm), f'len(atom_array)={len(atom_array)!r}, len(ref_pos)={len(ref_pos)!r}, len(ref_charge)={len(ref_charge)!r}, len(ref_mask)={len(ref_mask)!r}, len(str_res_perm)={len(str_res_perm)!r}'
        atom_array.set_annotation('ref_pos', ref_pos)
        atom_array.set_annotation('ref_charge', ref_charge)
        atom_array.set_annotation('ref_mask', ref_mask)
        atom_array.set_annotation('res_perm', str_res_perm)
        return atom_array
