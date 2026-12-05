import copy
import functools
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional, Union
import biotite
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
import numpy as np
from biotite.structure import AtomArray
from rdkit import Chem
from mol.data.tools.rewrite_biotite import bond_rows, select_bonds
from mol.config.data import data_configs
from mol.data.core.substructure_perms import get_substructure_perms
from mol.utils.logger import get_logger
logger = get_logger(__name__)
COMPONENTS_FILE = data_configs['ccd_components_file']
RKDIT_MOL_PKL = Path(data_configs['ccd_components_rdkit_mol_file'])

@functools.lru_cache
def biotite_load_ccd_cif() -> pdbx.CIFFile:
    return pdbx.CIFFile.read(COMPONENTS_FILE)

def _map_central_to_leaving_groups(component) -> Optional[dict[str, list[list[str]]]]:
    comp = component.copy()
    if comp.bonds is None:
        return {}
    central_to_leaving_groups = defaultdict(list)
    for c_idx in np.flatnonzero(~comp.leaving_atom_flag):
        (bonds, _) = comp.bonds.get_bonds(c_idx)
        for l_idx in bonds:
            if comp.leaving_atom_flag[l_idx]:
                comp.bonds.remove_bond(c_idx, l_idx)
                group_idx = struc.find_connected(comp.bonds, l_idx)
                if not np.all(comp.leaving_atom_flag[group_idx]):
                    return None
                central_to_leaving_groups[comp.atom_name[c_idx]].append(comp.atom_name[group_idx].tolist())
    return central_to_leaving_groups

@functools.lru_cache
def get_component_atom_array(ccd_code: str, keep_leaving_atoms: bool=False, keep_hydrogens=False) -> AtomArray:
    ccd_cif = biotite_load_ccd_cif()
    if ccd_code not in ccd_cif:
        logger.warning(f'Warning: get_component_atom_array() can not parse {ccd_code}')
        return None
    try:
        comp = pdbx.get_component(ccd_cif, data_block=ccd_code, use_ideal_coord=True, allow_missing_coord=True)
    except biotite.InvalidFileError as e:
        logger.warning(f'Warning: get_component_atom_array() can not parse {ccd_code} for {e}')
        return None
    atom_category = ccd_cif[ccd_code]['chem_comp_atom']
    leaving_atom_flag = atom_category['pdbx_leaving_atom_flag'].as_array()
    comp.set_annotation('leaving_atom_flag', leaving_atom_flag == 'Y')
    for atom_id in ['alt_atom_id', 'pdbx_component_atom_id']:
        comp.set_annotation(atom_id, atom_category[atom_id].as_array())
    if not keep_leaving_atoms:
        comp = comp[~comp.leaving_atom_flag]
    if not keep_hydrogens:
        comp = comp[~np.isin(comp.element, ['H', 'D'])]
    comp.central_to_leaving_groups = _map_central_to_leaving_groups(comp)
    if comp.central_to_leaving_groups is None:
        logger.debug(f'CCD {ccd_code} has leaving atom group bond to more than one central atom, central_to_leaving_groups is None.')
    return comp

@functools.lru_cache(maxsize=None)
def get_one_letter_code(ccd_code: str) -> Union[str, None]:
    ccd_cif = biotite_load_ccd_cif()
    if ccd_code not in ccd_cif:
        return None
    one = ccd_cif[ccd_code]['chem_comp']['one_letter_code'].as_item()
    if one == '?':
        return None
    else:
        return one

@functools.lru_cache(maxsize=None)
def get_mol_type(ccd_code: str) -> str:
    ccd_cif = biotite_load_ccd_cif()
    if ccd_code not in ccd_cif:
        return 'ligand'
    link_type = ccd_cif[ccd_code]['chem_comp']['type'].as_item().upper()
    if 'PEPTIDE' in link_type and link_type != 'PEPTIDE-LIKE':
        return 'protein'
    if 'DNA' in link_type:
        return 'dna'
    if 'RNA' in link_type:
        return 'rna'
    return 'ligand'

def get_all_ccd_code() -> list[str]:
    ccd_cif = biotite_load_ccd_cif()
    return list(ccd_cif.keys())
_ccd_rdkit_mols: dict[str, Chem.Mol] = {}

def get_component_rdkit_mol(ccd_code: str) -> Union[Chem.Mol, None]:
    global _ccd_rdkit_mols
    if _ccd_rdkit_mols:
        return _ccd_rdkit_mols.get(ccd_code, None)
    rdkit_mol_pkl = RKDIT_MOL_PKL
    if rdkit_mol_pkl.exists():
        with open(rdkit_mol_pkl, 'rb') as f:
            _ccd_rdkit_mols = pickle.load(f)
        return _ccd_rdkit_mols.get(ccd_code, None)
    else:
        raise FileNotFoundError(f'CCD components file {rdkit_mol_pkl} not found. Set MOL_ROOT_DIR and fetch the shared caches with scripts/database/download_mol_data.sh before running.')

@functools.lru_cache
def get_ccd_ref_info(ccd_code: str, return_perm: bool=True, ccd_mols: Optional[tuple[tuple[str, Chem.Mol]]]=None, return_atomic_number: bool=False) -> dict[str, Any]:
    if ccd_mols is None:
        ccd_mols = {}
    else:
        ccd_mols = {k: v for (k, v) in ccd_mols}
    if ccd_code in ccd_mols:
        mol = copy.deepcopy(ccd_mols[ccd_code])
    else:
        mol = copy.deepcopy(get_component_rdkit_mol(ccd_code))
    if mol is None:
        return {}
    if mol.GetNumAtoms() == 0:
        logger.warning(f'Warning: mol {ccd_code} from get_component_rdkit_mol() has no atoms,get_ccd_ref_info() return empty dict')
        return {}
    conf = mol.GetConformer(mol.ref_conf_id)
    coord = conf.GetPositions()
    charge = np.array([atom.GetFormalCharge() for atom in mol.GetAtoms()])
    results = {'ccd': ccd_code, 'atom_map': mol.atom_map, 'coord': coord, 'mask': mol.ref_mask, 'charge': charge}
    if return_atomic_number:
        results['atomic_number'] = np.array([atom.GetAtomicNum() for atom in mol.GetAtoms()])
    if return_perm:
        try:
            Chem.SanitizeMol(mol)
            perm = get_substructure_perms(mol, MaxMatches=1000)
        except Exception:
            perm = np.array([[i for (i, atom) in enumerate(mol.GetAtoms()) if atom.GetAtomicNum() != 1]])
        results['perm'] = perm.T
    return results

def _connect_inter_residue(atoms: AtomArray, residue_starts: np.ndarray) -> struc.BondList:
    bonds = []
    atom_names = atoms.atom_name
    res_names = atoms.res_name
    res_ids = atoms.res_id
    chain_ids = atoms.chain_id
    for i in range(len(residue_starts) - 2):
        curr_start_i = residue_starts[i]
        next_start_i = residue_starts[i + 1]
        after_next_start_i = residue_starts[i + 2]
        if chain_ids[next_start_i] != chain_ids[curr_start_i]:
            continue
        if res_ids[next_start_i] - res_ids[curr_start_i] > 1:
            continue
        curr_link = get_mol_type(res_names[curr_start_i])
        next_link = get_mol_type(res_names[next_start_i])
        if curr_link == 'protein' and next_link in 'protein':
            curr_connect_atom_name = 'C'
            next_connect_atom_name = 'N'
        elif curr_link in ['dna', 'rna'] and next_link in ['dna', 'rna']:
            curr_connect_atom_name = "O3'"
            next_connect_atom_name = 'P'
        else:
            continue
        curr_connect_indices = np.where(atom_names[curr_start_i:next_start_i] == curr_connect_atom_name)[0]
        curr_connect_indices += curr_start_i
        next_connect_indices = np.where(atom_names[next_start_i:after_next_start_i] == next_connect_atom_name)[0]
        next_connect_indices += next_start_i
        if len(curr_connect_indices) == 0 or len(next_connect_indices) == 0:
            continue
        bonds.append((curr_connect_indices[0], next_connect_indices[0], struc.BondType.SINGLE))
    return struc.BondList(atoms.array_length(), np.array(bonds, dtype=np.uint32))

def add_inter_residue_bonds(atom_array: AtomArray, exclude_struct_conn_pairs: bool=False, remove_far_inter_chain_pairs: bool=False) -> AtomArray:
    res_starts = struc.get_residue_starts(atom_array, add_exclusive_stop=True)
    inter_bonds = _connect_inter_residue(atom_array, res_starts)
    if atom_array.bonds is None:
        atom_array.bonds = inter_bonds
        return atom_array
    inter_rows = bond_rows(inter_bonds)
    select_mask = np.ones(len(inter_rows), dtype=bool)
    if exclude_struct_conn_pairs:
        for (b_idx, (atom_i, atom_j, b_type)) in enumerate(inter_rows):
            atom_k = atom_i if atom_array.atom_name[atom_i] in ('N', "O3'") else atom_j
            (bonds, types) = atom_array.bonds.get_bonds(atom_k)
            if len(bonds) == 0:
                continue
            for b in bonds:
                if abs((res_starts <= b).sum() - (res_starts <= atom_k).sum()) == 1 and atom_array.chain_id[b] == atom_array.chain_id[atom_k] and (atom_array.atom_name[b] not in ('C', 'P')):
                    select_mask[b_idx] = False
                    break
    if remove_far_inter_chain_pairs:
        if not hasattr(atom_array, 'label_asym_id'):
            logger.warning('label_asym_id not found, far inter chain bonds will not be removed')
        for (b_idx, (atom_i, atom_j, b_type)) in enumerate(inter_rows):
            if atom_array.label_asym_id[atom_i] != atom_array.label_asym_id[atom_j]:
                coord_i = atom_array.coord[atom_i]
                coord_j = atom_array.coord[atom_j]
                if np.linalg.norm(coord_i - coord_j) > 2.5:
                    select_mask[b_idx] = False
    remove_bonds = inter_rows[~select_mask]
    all_rows = bond_rows(atom_array.bonds)
    remove_mask = np.isin(all_rows[:, 0], remove_bonds[:, 0]) & np.isin(all_rows[:, 1], remove_bonds[:, 1])
    kept_bonds = select_bonds(atom_array.bonds, ~remove_mask)
    inter_bonds = select_bonds(inter_bonds, select_mask)
    atom_array.bonds = kept_bonds.merge(inter_bonds)
    return atom_array

def res_names_to_sequence(res_names: list[str]) -> str:
    seq = ''
    for res_name in res_names:
        one = get_one_letter_code(res_name)
        one = 'X' if one is None else one
        one = 'X' if len(one) > 1 else one
        seq += one
    return seq
