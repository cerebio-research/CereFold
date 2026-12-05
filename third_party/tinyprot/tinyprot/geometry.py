import numpy as np

_prot_bb = ["N", "CA", "C", "O"]
_na_bb = [
    "P",
    "OP1",
    "OP2",
    "O2'",
    "O3'",
    "O4'",
    "O5'",
    "C1'",
    "C2'",
    "C3'",
    "C4'",
    "C5'",
]


def _bb_atom_mask(chain):
    bb_anames = np.array(_na_bb if "nucleotide" in chain.type else _prot_bb)
    return (chain.aname[..., None] == bb_anames).any(-1)


def get_contact_mask(chainA, chainB, thresh=5.0, bb_only=False):
    maskA = chainA.mask
    maskB = chainB.mask
    if bb_only:
        maskA = maskA & _bb_atom_mask(chainA)
        maskB = maskB & _bb_atom_mask(chainB)
    idxA = np.argwhere(maskA)
    idxB = np.argwhere(maskB)
    flatA = chainA.coords[idxA[:, 0], idxA[:, 1]]
    flatB = chainB.coords[idxB[:, 0], idxB[:, 1]]
    dmat = np.square(flatA[:, None] - flatB[None, :]).sum(-1)
    mask = dmat < thresh ** 2
    idx = np.argwhere(mask)
    mask = np.zeros((len(chainA.mask), len(chainB.mask)), dtype=bool)
    mask[idxA[idx[:, 0]][:, 0], idxB[idx[:, 1]][:, 0]] = True
    return mask


def compute_rmsd(a, b, align_mask=None, score_mask=None, reduce=True):
    B = a.shape[:-2]
    N = a.shape[-2]

    if align_mask is None:
        align_mask = np.ones((*B, N), dtype=float)
    else:
        align_mask = align_mask.astype(float)

    if score_mask is None:
        score_mask = align_mask
    else:
        score_mask = score_mask.astype(float)

    b_aligned = rmsdalign(a, b, weights=align_mask, target=b)

    sqdist = np.square(a - b_aligned).sum(-1)

    if reduce:
        return np.sqrt((sqdist * score_mask).sum(-1) / score_mask.sum(-1))
    else:
        return np.sqrt(sqdist)


def rmsdalign(
    a,
    b,
    weights=None,
    target=None,
):  # aligns B to A  # [*, N, 3] applies to target if not None
    B = a.shape[:-2]
    N = a.shape[-2]
    if weights is None:
        weights = np.ones((*B, N), dtype=float)
    weights = weights[..., None]

    a_mean = (a * weights).sum(-2, keepdims=True) / weights.sum(-2, keepdims=True)
    a = a - a_mean
    b_mean = (b * weights).sum(-2, keepdims=True) / weights.sum(-2, keepdims=True)
    b = b - b_mean

    B = np.einsum("...ji,...jk->...ik", weights * a, b)
    u, s, vh = np.linalg.svd(B)

    # Correct improper rotation if necessary (as in Kabsch algorithm)
    sgn = np.sign(np.linalg.det((u @ vh)))
    s[..., -1] *= sgn
    u[..., :, -1] *= sgn[..., None]
    C = u @ vh  # C rotates B to A

    if target is not None:
        target = target - b_mean
    else:
        target = b

    return target @ C.T + a_mean
