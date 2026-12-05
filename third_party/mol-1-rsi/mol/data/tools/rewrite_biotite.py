from collections.abc import Sequence
import numpy as np
from biotite.file import InvalidFileError
from biotite.structure import AtomArray, AtomArrayStack
from biotite.structure.bonds import BondList, BondType
from biotite.structure.box import coord_to_fraction, fraction_to_coord
from biotite.structure.io.pdbx import convert as pdbx_convert
PDBX_BOND_TYPE_ID_TO_TYPE = {'covale': BondType.SINGLE, 'covale_base': BondType.SINGLE, 'covale_phosphate': BondType.SINGLE, 'covale_sugar': BondType.SINGLE, 'disulf': BondType.SINGLE, 'modres': BondType.SINGLE, 'modres_link': BondType.SINGLE}
PDBX_BOND_TYPE_TO_ORDER = {BondType.SINGLE: 'sing', BondType.DOUBLE: 'doub', BondType.TRIPLE: 'trip', BondType.QUADRUPLE: 'quad', BondType.AROMATIC_SINGLE: 'sing', BondType.AROMATIC_DOUBLE: 'doub', BondType.AROMATIC_TRIPLE: 'trip', BondType.ANY: ''}
FIND_MATCHES_SWITCH_THRES = 4000000

def _find_matches_by_dense_array(query_arrays, reference_arrays):
    match_masks_for_all_columns = np.stack([query[:, np.newaxis] == reference[np.newaxis, :] for (query, reference) in zip(query_arrays, reference_arrays)], axis=-1)
    match_masks = np.all(match_masks_for_all_columns, axis=-1)
    (query_matches, reference_matches) = np.where(match_masks)
    (unique_query_matches, counts) = np.unique(query_matches, return_counts=True)
    if np.any(counts > 1):
        ambiguous_query = unique_query_matches[np.where(counts > 1)[0][0]]
        raise InvalidFileError(f"The covalent bond in the 'struct_conn' category at index {ambiguous_query} cannot be unambiguously assigned to atoms in the 'atom_site' category")
    match_indices = np.full(len(query_arrays[0]), -1, dtype=int)
    match_indices[query_matches] = reference_matches
    return match_indices

def _find_matches_by_dict(query_arrays, reference_arrays):
    reference_dict = {}
    ambiguous_keys = set()
    for (ref_idx, ref_row) in enumerate(zip(*reference_arrays)):
        ref_key = tuple(ref_row)
        if ref_key in reference_dict:
            ambiguous_keys.add(ref_key)
            continue
        reference_dict[ref_key] = ref_idx
    match_indices = []
    for (query_idx, query_row) in enumerate(zip(*query_arrays)):
        query_key = tuple(query_row)
        occurrence = reference_dict.get(query_key)
        if occurrence is None:
            match_indices.append(-1)
        elif query_key in ambiguous_keys:
            raise InvalidFileError(f"The covalent bond in the 'struct_conn' category at index {query_idx} cannot be unambiguously assigned to atoms in the 'atom_site' category")
        else:
            match_indices.append(occurrence)
    return np.array(match_indices)

def _find_matches(query_arrays, reference_arrays):
    if query_arrays[0].shape[0] * reference_arrays[0].shape[0] <= FIND_MATCHES_SWITCH_THRES:
        match_indices = _find_matches_by_dense_array(query_arrays, reference_arrays)
    else:
        match_indices = _find_matches_by_dict(query_arrays, reference_arrays)
    return match_indices

def _parse_inter_residue_bonds(atom_site, struct_conn):
    IDENTITY = '1_555'
    COLUMNS = ['label_asym_id', 'label_comp_id', 'label_seq_id', 'label_atom_id', 'label_alt_id', 'auth_asym_id', 'auth_comp_id', 'auth_seq_id', 'pdbx_PDB_ins_code']
    covale_mask = np.isin(struct_conn['conn_type_id'].as_array(str), list(PDBX_BOND_TYPE_ID_TO_TYPE.keys()))
    if 'ptnr1_symmetry' in struct_conn:
        covale_mask &= struct_conn['ptnr1_symmetry'].as_array(str, IDENTITY) == IDENTITY
    if 'ptnr2_symmetry' in struct_conn:
        covale_mask &= struct_conn['ptnr2_symmetry'].as_array(str, IDENTITY) == IDENTITY
    atom_indices = [None] * 2
    for i in range(2):
        reference_arrays = []
        query_arrays = []
        for col_name in COLUMNS:
            struct_conn_col_name = pdbx_convert._get_struct_conn_col_name(col_name, i + 1)
            if col_name not in atom_site or struct_conn_col_name not in struct_conn:
                continue
            reference = atom_site[col_name].as_array()
            dtype = reference.dtype
            query = struct_conn[struct_conn_col_name].as_array(dtype)
            if np.issubdtype(reference.dtype, str):
                reference[reference == '?'] = '.'
                query[query == '?'] = '.'
            reference_arrays.append(reference)
            query_arrays.append(query[covale_mask])
        atom_indices[i] = _find_matches(query_arrays, reference_arrays)
    atoms_indices_1 = atom_indices[0]
    atoms_indices_2 = atom_indices[1]
    mapping_exists_mask = (atoms_indices_1 != -1) & (atoms_indices_2 != -1)
    atoms_indices_1 = atoms_indices_1[mapping_exists_mask]
    atoms_indices_2 = atoms_indices_2[mapping_exists_mask]
    bond_type_id = struct_conn['conn_type_id'].as_array()
    bond_type_id = bond_type_id[covale_mask][mapping_exists_mask]
    bond_types = [PDBX_BOND_TYPE_ID_TO_TYPE[type_id] for type_id in bond_type_id]
    return BondList(atom_site.row_count, np.stack([atoms_indices_1, atoms_indices_2, bond_types], axis=-1))

def concatenate(atoms):
    if not isinstance(atoms, Sequence):
        atoms = list(atoms)
    length = 0
    depth = None
    element_type = None
    common_categories = set(atoms[0].get_annotation_categories())
    box = None
    has_bonds = False
    for element in atoms:
        if element_type is None:
            element_type = type(element)
        elif not isinstance(element, element_type):
            raise TypeError(f"Cannot concatenate '{type(element).__name__}' with '{element_type.__name__}'")
        length += element.array_length()
        if isinstance(element, AtomArrayStack):
            if depth is None:
                depth = element.stack_depth()
            elif element.stack_depth() != depth:
                raise IndexError('The stack depths are not equal')
        common_categories &= set(element.get_annotation_categories())
        if element.box is not None and box is None:
            box = element.box
        if element.bonds is not None:
            has_bonds = True
    if element_type == AtomArray:
        concat_atoms = AtomArray(length)
    elif element_type == AtomArrayStack:
        concat_atoms = AtomArrayStack(depth, length)
    concat_atoms.coord = np.concatenate([element.coord for element in atoms], axis=-2)
    for category in common_categories:
        concat_atoms.set_annotation(category, np.concatenate([element.get_annotation(category) for element in atoms], axis=0))
    concat_atoms.box = box
    if has_bonds:
        concat_atoms.bonds = BondList.concatenate([element.bonds if element.bonds is not None else BondList(element.array_length()) for element in atoms])
    return concat_atoms

def bond_rows(bonds):
    return bonds.as_array()

def select_bonds(bonds, mask):
    return BondList(bonds.get_atom_count(), bonds.as_array()[mask])

def move_inside_box(coord, box):
    fractions = coord_to_fraction(coord, box)
    fractions_rem = fractions % 1
    offset = (fractions_rem - fractions).astype(int)
    assert np.all(np.abs(offset) < 5)
    translation_operation_id = offset[:, 0] * 100 + offset[:, 1] * 10 + offset[:, 2]
    return (fraction_to_coord(fractions_rem, box), translation_operation_id)
