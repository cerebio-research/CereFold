import numpy as np
import time

from .geometry import (
    get_contact_mask,
    compute_rmsd,
    rmsdalign,
    _prot_bb,
    _na_bb,
)


def get_bb_coords(chain, mask=None):
    bb_anames = np.array(_na_bb if "nucleotide" in chain.type else _prot_bb)
    is_bb = (chain.aname[..., None] == bb_anames).any(-1)
    if mask is not None:
        idx = np.argwhere(mask[..., None] & is_bb)
    else:
        idx = np.argwhere(is_bb)
    return chain.coords[idx[:, 0], idx[:, 1]], chain.mask[idx[:, 0], idx[:, 1]]


def get_interface_coords(contact_mask, chainA, chainB):
    coordsA, maskA = get_bb_coords(chainA, contact_mask.any(1))
    coordsB, maskB = get_bb_coords(chainB, contact_mask.any(0))
    return np.concatenate([coordsA, coordsB]), np.concatenate([maskA, maskB])


def compute_ligand_rmsd(ref, pred, keys, mapping):
    keyA, keyB = keys
    if len(ref.chains[keyB].rname) > len(ref.chains[keyA].rname):
        keyA, keyB = keyB, keyA  # now keyA is always receptor

    ref_receptor_coords, ref_receptor_mask = get_bb_coords(ref.chains[keyA])
    pred_receptor_coords, pred_receptor_mask = get_bb_coords(pred.chains[mapping[keyA]])

    ref_ligand_coords, ref_ligand_mask = get_bb_coords(ref.chains[keyB])
    pred_ligand_coords, pred_ligand_mask = get_bb_coords(pred.chains[mapping[keyB]])

    pred_ligand_coords = rmsdalign(
        ref_receptor_coords,
        pred_receptor_coords,
        weights=ref_receptor_mask & pred_receptor_mask,
        target=pred_ligand_coords,
    )
    sqdist = np.square(ref_ligand_coords - pred_ligand_coords).sum(-1)
    weights = ref_ligand_mask & pred_ligand_mask
    return np.sqrt((sqdist * weights).sum(-1) / weights.sum(-1))


def LDDT(ref, pred, per_atom=False):
    idx = np.argwhere(ref.aname != "")
    ref_coords = ref.coords[idx[:, 0], idx[:, 1]]
    pred_coords = pred.coords[idx[:, 0], idx[:, 1]]
    ref_dmat = np.linalg.norm(ref_coords[:, None] - ref_coords[None], axis=-1)
    pred_dmat = np.linalg.norm(pred_coords[:, None] - pred_coords[None], axis=-1)

    ref_mask = ref.mask[idx[:, 0], idx[:, 1]]
    pair_mask = ref_mask[None] & ref_mask[:, None]
    np.fill_diagonal(pair_mask, False)

    cutoff = 15.0
    dists_to_score = (ref_dmat < cutoff) & pair_mask
    dist_l1 = np.abs(ref_dmat - pred_dmat)

    score_mat = 0.25 * (
        (dist_l1 < 0.5).astype(float)
        + (dist_l1 < 1.0).astype(float)
        + (dist_l1 < 2.0).astype(float)
        + (dist_l1 < 4.0).astype(float)
    )

    if per_atom:
        mask_no_match = dists_to_score.sum(-1) != 0
        norm = 1.0 / (1e-10 + dists_to_score.sum(-1))
        score = norm * (1e-10 + (dists_to_score * score_mat).sum(-1))
        return {"LDDT": score, "valid_mask": mask_no_match}
    else:
        norm = 1.0 / (1e-10 + dists_to_score.sum((-2, -1)))
        score = norm * (1e-10 + (dists_to_score * score_mat).sum((-2, -1)))
        total = dists_to_score.sum((-1, -2))
        return {"LDDT": score, "count": total // 2}


def iLDDT(refA, refB, predA, predB):

    idxA = np.argwhere(refA.aname != "")
    idxB = np.argwhere(refB.aname != "")

    refA_coords = refA.coords[idxA[:, 0], idxA[:, 1]]
    refB_coords = refB.coords[idxB[:, 0], idxB[:, 1]]

    predA_coords = predA.coords[idxA[:, 0], idxA[:, 1]]
    predB_coords = predB.coords[idxB[:, 0], idxB[:, 1]]

    ref_dmat = np.linalg.norm(refA_coords[:, None] - refB_coords[None], axis=-1)
    pred_dmat = np.linalg.norm(predA_coords[:, None] - predB_coords[None], axis=-1)

    refA_mask = refA.mask[idxA[:, 0], idxA[:, 1]]
    refB_mask = refB.mask[idxB[:, 0], idxB[:, 1]]
    pair_mask = refA_mask[:, None] & refB_mask[None]

    cutoff = 15.0
    dists_to_score = (ref_dmat < cutoff) & pair_mask
    dist_l1 = np.abs(ref_dmat - pred_dmat)

    score_mat = 0.25 * (
        (dist_l1 < 0.5).astype(float)
        + (dist_l1 < 1.0).astype(float)
        + (dist_l1 < 2.0).astype(float)
        + (dist_l1 < 4.0).astype(float)
    )

    norm = 1.0 / (1e-10 + dists_to_score.sum((-2, -1)))
    score = norm * (1e-10 + (dists_to_score * score_mat).sum((-2, -1)))
    total = dists_to_score.sum((-1, -2))
    return {"LDDT": score, "count": total}


def _apply_atom_perm(chain, atom_idx, perm):
    """Return a copy of chain with flat atoms reordered by perm.

    atom_idx is the (k, 2) result of np.argwhere(chain.aname != "").
    perm[i] = j means position i in the output takes the atom from position j.
    """
    import copy

    new_chain = copy.copy(chain)
    new_chain.coords = chain.coords.copy()
    new_chain.mask = chain.mask.copy()
    src = atom_idx[perm]
    dst = atom_idx
    new_chain.coords[dst[:, 0], dst[:, 1]] = chain.coords[src[:, 0], src[:, 1]]
    new_chain.mask[dst[:, 0], dst[:, 1]] = chain.mask[src[:, 0], src[:, 1]]
    return new_chain


def complex_LDDT(
    ref, pred, mapping=None, permute_ligands=True, max_ligand_symmetries=None
):
    if mapping is None:
        # Stage 1: find best chain-level mapping
        best_lddt = -1
        best_mapping = None

        for mapping in ref.get_chain_symmetries(include_ligands=True):
            start = time.time()
            out = complex_LDDT(ref, pred, mapping, permute_ligands=False)
            # print(time.time() - start)
            if out[0] > best_lddt:
                best_mapping = mapping
                best_lddt = out[0]
        return complex_LDDT(
            ref,
            pred,
            best_mapping,
            permute_ligands=permute_ligands,
            max_ligand_symmetries=max_ligand_symmetries,
        )
    ## Stage 2: greedy atom-level ligand symmetry
    ### mapping is fixed, but maybe still need to permute ligands ###

    if permute_ligands:
        from .ccd import _get_atom_symmetries
        import copy

        current_pred = pred
        for key in ref.chains:

            if ref.chains[key].type != "non-polymer":
                continue
            # doesn't work for branched ligands ATM

            pred_key = mapping[key]
            ref_chain = ref.chains[key]
            pred_chain = current_pred.chains[pred_key]

            atom_idx = np.argwhere(ref_chain.aname != "")
            perms = _get_atom_symmetries(
                ref_chain.rname[0], leaving=True, max_symmetries=max_ligand_symmetries
            )

            best_lig_lddt = -1
            best_perm_chain = pred_chain
            for perm in perms:
                permuted = _apply_atom_perm(pred_chain, atom_idx, perm)
                test_pred = copy.copy(current_pred)
                test_pred.chains = dict(current_pred.chains)
                test_pred.chains[pred_key] = permuted
                out = complex_LDDT(ref, test_pred, mapping, permute_ligands=False)

                if out[0] > best_lig_lddt:
                    best_lig_lddt = out[0]
                    best_perm_chain = permuted

            current_pred = copy.copy(current_pred)
            current_pred.chains = dict(current_pred.chains)
            current_pred.chains[pred_key] = best_perm_chain

        return complex_LDDT(ref, current_pred, mapping, permute_ligands=False)

    ### mapping and ligands are both fixed ###
    out = {}

    num = 0
    denom = 0
    for keyA in ref.chains:
        for keyB in ref.chains:
            if keyA > keyB:
                continue

            refA = ref.chains[keyA]
            refB = ref.chains[keyB]
            predA = pred.chains[mapping[keyA]]
            predB = pred.chains[mapping[keyB]]

            assert np.all(refA.aname == predA.aname)
            assert np.all(refB.aname == predB.aname)

            if keyA == keyB:
                result = LDDT(refA, predA)
            else:
                result = iLDDT(refA, refB, predA, predB)

            if result["count"] == 0:  # no contacts
                continue

            out[(keyA, keyB)] = result
            num += result["LDDT"] * result["count"]
            denom += result["count"]

    agg = num / denom
    return agg, out


def dockQ(ref, pred, mapping=None, exclude_nonstd=True, bb_only=False):
    if mapping is None:
        best_dockQ = -1
        best_result = None
        for mapping in ref.get_chain_symmetries(include_ligands=False):
            out = dockQ(
                ref, pred, mapping, exclude_nonstd=exclude_nonstd, bb_only=bb_only
            )
            if sum(out[k]["DockQ"] for k in out) > best_dockQ:
                best_result = out
                best_dockQ = sum(out[k]["DockQ"] for k in out)
        return best_result

    #### mapping provided ####
    out = {}
    total_num = 0
    total_denom = 0
    start = time.time()
    for keyA in ref.chains:
        if not ref.chains[keyA].type.startswith("polymer"):
            continue
        for keyB in ref.chains:
            if keyA >= keyB:
                continue
            if not ref.chains[keyB].type.startswith("polymer"):
                continue

            chainA_std_mask = (
                ref.chains[keyA].get_std_mask()
                & pred.chains[mapping[keyA]].get_std_mask()
            )
            chainB_std_mask = (
                ref.chains[keyB].get_std_mask()
                & pred.chains[mapping[keyB]].get_std_mask()
            )

            if exclude_nonstd:
                refA = ref.chains[keyA].residue_slice(chainA_std_mask)
                refB = ref.chains[keyB].residue_slice(chainB_std_mask)
                predA = pred.chains[mapping[keyA]].residue_slice(chainA_std_mask)
                predB = pred.chains[mapping[keyB]].residue_slice(chainB_std_mask)

            else:
                refA = ref.chains[keyA]
                refB = ref.chains[keyB]
                predA = pred.chains[mapping[keyA]]
                predB = pred.chains[mapping[keyB]]

            assert np.all(refA.aname == predA.aname)
            assert np.all(refB.aname == predB.aname)

            contact_thresh = 8.0 if bb_only else 5.0
            ref_mask = get_contact_mask(
                refA, refB, thresh=contact_thresh, bb_only=bb_only
            )

            if ref_mask.sum() == 0:
                continue

            pred_mask = get_contact_mask(
                predA, predB, thresh=contact_thresh, bb_only=bb_only
            )
            fnat_ = (ref_mask * pred_mask).sum() / ref_mask.sum()
            interface_thresh = 13.0 if bb_only else 10.0
            ref_mask_i = get_contact_mask(
                refA, refB, thresh=interface_thresh, bb_only=bb_only
            )
            ref_interface, ref_imask = get_interface_coords(ref_mask_i, refA, refB)
            pred_interface, pred_imask = get_interface_coords(ref_mask_i, predA, predB)

            iRMSD_ = compute_rmsd(ref_interface, pred_interface, ref_imask & pred_imask)

            LRMSD_ = compute_ligand_rmsd(ref, pred, keys=[keyA, keyB], mapping=mapping)
            out[(keyA, keyB)] = {
                "fnat": fnat_,
                "iRMSD": iRMSD_,
                "LRMSD": LRMSD_,
            }
            out[(keyA, keyB)]["DockQ"] = (
                fnat_ + 1 / (1 + (iRMSD_ / 1.5) ** 2) + 1 / (1 + (LRMSD_ / 8.5) ** 2)
            ) / 3

    return out
