import pandas as pd
from .chain import Chain
import numpy as np


def _slice_df(df, col, val):
    return df[df[col] == val]


def _parse_branched(cif, entity_id, asym_id):

    branch = cif["_pdbx_entity_branch"].set_index("entity_id").loc[entity_id]
    branch_seq = _slice_df(cif["_pdbx_entity_branch_list"], "entity_id", entity_id)
    atoms = _slice_df(cif["_atom_site"], "label_asym_id", asym_id)
    scheme = _slice_df(cif["_pdbx_branch_scheme"], "asym_id", asym_id)

    # this part is unfortunate. there is no _label_seq_id for branched entities!
    lookup = {row.pdb_seq_num: row.num for _, row in scheme.iterrows()}
    atoms = atoms.assign(label_seq_id=[lookup[i] for i in atoms["auth_seq_id"]])

    # handle microheterogeneity: keep first residue at each position
    branch_seq = branch_seq.drop_duplicates(subset=["num"], keep="first")

    # populate the chain identifies
    coords = []
    aname = []
    asymb = []
    a2r = []

    residues = []
    atoms = dict(tuple(atoms.groupby("label_seq_id")))
    for i, (_, res) in enumerate(branch_seq.iterrows()):

        if res.num in atoms:
            res_atoms = atoms[res.num]

            if not res_atoms.label_atom_id.is_unique:
                res_atoms = res_atoms.sort_values("occupancy", ascending=False)
                res_atoms = res_atoms.drop_duplicates(subset=["label_atom_id"])

            coords.append(np.stack([res_atoms[f"Cartn_{i}"] for i in "xyz"]).T)
            aname.append(res_atoms["label_atom_id"].to_numpy())
            asymb.append(res_atoms["type_symbol"].to_numpy())
            a2r.append(i * np.ones(len(res_atoms), dtype=int))

    chain = Chain._from_flat_arrays(
        coords=np.concatenate(coords),
        aname=np.concatenate(aname),
        asymb=np.concatenate(asymb),
        a2r=np.concatenate(a2r),
        rname=branch_seq["comp_id"].to_numpy(),
        ridx=branch_seq["num"].to_numpy(),
    )
    chain.asym_id = asym_id
    chain.entity_id = entity_id
    chain.type = "branched:" + branch["type"]

    return chain


def _parse_polymer(
    cif, entity_id, asym_id, poly_seq=None, poly_seq_type="polypeptide(L)"
):

    if poly_seq is None:
        # get the polymer entity and its sequence
        poly = cif["_entity_poly"].set_index("entity_id").loc[entity_id]
        poly_seq = _slice_df(cif["_entity_poly_seq"], "entity_id", entity_id)

        # handle microheterogeneity: keep first residue at each position
        poly_seq = poly_seq.drop_duplicates(subset=["num"], keep="first")

        type_ = "polymer:" + poly["type"]

    else:
        type_ = "polymer:" + poly_seq_type

    # get the atoms
    atoms = _slice_df(cif["_atom_site"], "label_asym_id", asym_id)
    atoms = atoms.assign(label_seq_id=pd.to_numeric(atoms["label_seq_id"]))

    coords = []
    aname = []
    asymb = []
    a2r = []

    residues = []
    atoms = dict(tuple(atoms.groupby("label_seq_id")))
    for i, (_, res) in enumerate(poly_seq.iterrows()):

        if res.num in atoms:
            res_atoms = atoms[res.num]

            if not res_atoms.label_atom_id.is_unique:
                res_atoms = res_atoms.sort_values("occupancy", ascending=False)
                res_atoms = res_atoms.drop_duplicates(subset=["label_atom_id"])

            coords.append(np.stack([res_atoms[f"Cartn_{i}"] for i in "xyz"]).T)
            aname.append(res_atoms["label_atom_id"].to_numpy())
            asymb.append(res_atoms["type_symbol"].to_numpy())
            a2r.append(i * np.ones(len(res_atoms), dtype=int))

    chain = Chain._from_flat_arrays(
        coords=np.concatenate(coords),
        aname=np.concatenate(aname),
        asymb=np.concatenate(asymb),
        a2r=np.concatenate(a2r),
        rname=poly_seq["mon_id"].to_numpy(),
        ridx=poly_seq["num"].to_numpy(),
        leaving=False,
    )
    chain.asym_id = asym_id
    chain.entity_id = entity_id
    chain.type = type_

    return chain


def _parse_nonpolymer(cif, entity_id, asym_id):

    nonpoly = cif["_pdbx_entity_nonpoly"].set_index("entity_id").loc[entity_id]

    atoms = _slice_df(cif["_atom_site"], "label_asym_id", asym_id)

    if not atoms.label_atom_id.is_unique:
        atoms = atoms.sort_values("occupancy", ascending=False)
        atoms = atoms.drop_duplicates(subset=["label_atom_id"])

    chain = Chain._from_flat_arrays(
        coords=np.stack([atoms[f"Cartn_{i}"] for i in "xyz"]).T,
        aname=atoms["label_atom_id"].to_numpy(),
        asymb=atoms["type_symbol"].to_numpy(),
        a2r=np.zeros(len(atoms), dtype=int),
        rname=np.array([nonpoly["comp_id"]]),
        ridx=np.array([1], dtype=int),
    )
    chain.asym_id = asym_id
    chain.entity_id = entity_id
    chain.type = "non-polymer"

    return chain
