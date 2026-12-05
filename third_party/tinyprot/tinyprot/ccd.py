import io, gzip
import numpy as np
import lmdb
from scipy.spatial.transform import Rotation as R
import rustworkx as rx
import itertools

_ATOMIC_NUMS = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10,
    "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18,
    "K": 19, "Ca": 20, "Sc": 21, "Ti": 22, "V": 23, "Cr": 24, "Mn": 25, "Fe": 26,
    "Co": 27, "Ni": 28, "Cu": 29, "Zn": 30, "Ga": 31, "Ge": 32, "As": 33, "Se": 34,
    "Br": 35, "Kr": 36, "Rb": 37, "Sr": 38, "Y": 39, "Zr": 40, "Nb": 41, "Mo": 42,
    "Tc": 43, "Ru": 44, "Rh": 45, "Pd": 46, "Ag": 47, "Cd": 48, "In": 49, "Sn": 50,
    "Sb": 51, "Te": 52, "I": 53, "Xe": 54, "Cs": 55, "Ba": 56, "La": 57, "Ce": 58,
    "Pr": 59, "Nd": 60, "Pm": 61, "Sm": 62, "Eu": 63, "Gd": 64, "Tb": 65, "Dy": 66,
    "Ho": 67, "Er": 68, "Tm": 69, "Yb": 70, "Lu": 71, "Hf": 72, "Ta": 73, "W": 74,
    "Re": 75, "Os": 76, "Ir": 77, "Pt": 78, "Au": 79, "Hg": 80, "Tl": 81, "Pb": 82,
    "Bi": 83, "Po": 84, "At": 85, "Rn": 86, "Fr": 87, "Ra": 88, "Ac": 89, "Th": 90,
    "Pa": 91, "U": 92, "Np": 93, "Pu": 94, "Am": 95, "Cm": 96, "Bk": 97, "Cf": 98,
    "Es": 99, "Fm": 100, "Md": 101, "No": 102, "Lr": 103, "Rf": 104, "Db": 105,
    "Sg": 106, "Bh": 107, "Hs": 108, "Mt": 109, "Ds": 110, "Rg": 111, "Cn": 112,
    "Nh": 113, "Fl": 114, "Mc": 115, "Lv": 116, "Ts": 117, "Og": 118,
}

from .init import _ccd_path

_CCD = None  # opened lazily per-process
_entry_cache = {}  # per-process cache keyed by rname


class _CCDAtom:
    """Thin wrapper that mimics the RDKit atom API, backed by parsed CCD data."""

    __slots__ = ("_d",)

    def __init__(self, d):
        self._d = d

    def GetAtomicNum(self):
        return self._d["atomic_num"]

    def GetSymbol(self):
        return self._d["symbol"]

    def GetFormalCharge(self):
        return self._d["formal_charge"]

    def GetTotalNumHs(self, includeNeighbors=False):
        return self._d["h_count"]

    def GetProp(self, key):
        if key == "name":
            return self._d["name"]
        if key == "leaving_atom":
            return "1" if self._d["leaving"] else "0"
        raise KeyError(key)


def _parse_cif_block(cif_text):
    """Extract (atoms, bonds) from a raw CIF text block."""
    from .mmcif import read_mmcif
    import pandas as pd

    cif = read_mmcif(io.StringIO(cif_text))

    if "_chem_comp_atom" not in cif:
        return None, None

    atoms_df = cif["_chem_comp_atom"]
    if isinstance(atoms_df, dict):
        atoms_df = pd.DataFrame([atoms_df])
    bonds_df = cif.get("_chem_comp_bond")
    if isinstance(bonds_df, dict):
        bonds_df = pd.DataFrame([bonds_df])

    h_names = set(
        atoms_df.loc[
            atoms_df["type_symbol"].str.strip().str.upper().isin({"H", "D"}), "atom_id"
        ].astype(str)
    )
    heavy_df = atoms_df[~atoms_df["atom_id"].astype(str).isin(h_names)]

    h_count = {}
    if bonds_df is not None:
        for _, row in bonds_df.iterrows():
            a1, a2 = str(row["atom_id_1"]), str(row["atom_id_2"])
            if a1 in h_names:
                h_count[a2] = h_count.get(a2, 0) + 1
            elif a2 in h_names:
                h_count[a1] = h_count.get(a1, 0) + 1

    name_to_idx = {}
    atoms = []
    for _, row in heavy_df.iterrows():
        name = str(row["atom_id"])
        symbol = str(row["type_symbol"]).capitalize()
        leaving = str(row.get("pdbx_leaving_atom_flag", "N")).strip().upper() == "Y"

        xyz = None
        for xcol, ycol, zcol in [
            (
                "pdbx_model_Cartn_x_ideal",
                "pdbx_model_Cartn_y_ideal",
                "pdbx_model_Cartn_z_ideal",
            ),
            ("model_Cartn_x", "model_Cartn_y", "model_Cartn_z"),
        ]:
            try:
                xyz = float(row[xcol]), float(row[ycol]), float(row[zcol])
                break
            except (ValueError, KeyError):
                continue
        assert xyz is not None, f"missing coordinates for atom {name}"

        atoms.append(
            {
                "name": name,
                "symbol": symbol,
                "atomic_num": _ATOMIC_NUMS.get(symbol, 0),
                "formal_charge": (
                    int(row["charge"])
                    if str(row.get("charge", "0")).lstrip("-").isdigit()
                    else 0
                ),
                "h_count": h_count.get(name, 0),
                "leaving": leaving,
                "x": xyz[0],
                "y": xyz[1],
                "z": xyz[2],
            }
        )
        name_to_idx[name] = len(atoms) - 1

    bonds = []
    if bonds_df is not None:
        for _, row in bonds_df.iterrows():
            i = name_to_idx.get(str(row["atom_id_1"]))
            j = name_to_idx.get(str(row["atom_id_2"]))
            if i is not None and j is not None:
                bonds.append([i, j])

    return atoms, bonds


def _get_ccd():
    global _CCD
    if _CCD is None:
        try:
            _CCD = lmdb.open(_ccd_path, readonly=True, lock=False, subdir=True)
        except lmdb.Error:
            raise RuntimeError(
                f"CCD database not found at {_ccd_path}. "
                "Run `python -m tinyprot.init` to download it."
            )
    return _CCD


def _get_entry(rname):
    if rname not in _entry_cache:
        with _get_ccd().begin() as txn:
            data = txn.get(rname.encode())
        _entry_cache[rname] = (
            _parse_cif_block(gzip.decompress(data).decode("utf-8"))
            if data is not None
            else (None, None)
        )
    return _entry_cache[rname]


def _get_atom_symmetries(rname, leaving=False, max_symmetries=None):
    """
    Returns all valid atom index permutations for a ligand residue based on
    molecular graph automorphisms. Node invariant is (atomic_num, n_hydrogens).

    Parameters
    ----------
    rname : str
        Residue name (CCD code), e.g. "ATP"
    leaving : bool
        Whether to include leaving atoms. Default False.

    Returns
    -------
    list of np.ndarray
        Each array is a permutation of [0, ..., n-1].
    """
    labels = _get_attrs(
        rname, lambda at: (at.GetAtomicNum(), at.GetTotalNumHs()), leaving=leaving
    )
    bonds = _get_bonds(rname, leaving=leaving)

    n = len(labels)
    adj = np.zeros((n, n), dtype=bool)
    for i, j in bonds:
        adj[i, j] = adj[j, i] = True

    G = rx.PyGraph.from_adjacency_matrix(adj.astype(float))
    for i in G.node_indices():
        G[i] = labels[i]

    isomorphisms = rx.vf2_mapping(G, G, lambda a, b: a == b)
    if max_symmetries is not None:
        isomorphisms = itertools.islice(isomorphisms, max_symmetries)
    return [np.array([m[i] for i in range(n)]) for m in isomorphisms]


def _get_bonds(rname, leaving=False):
    atoms, bonds = _get_entry(rname)
    if not leaving:
        is_not_leaving = [not a["leaving"] for a in atoms]
        new_idx = [0] + list(np.cumsum(is_not_leaving)[:-1])
        bonds = [
            [new_idx[i], new_idx[j]]
            for (i, j) in bonds
            if is_not_leaving[i] and is_not_leaving[j]
        ]
    return bonds


def _get_conformer(rname, leaving=False, center=True, jitter=1.0, randrot=True):
    atoms, _ = _get_entry(rname)
    if not leaving:
        atoms = [a for a in atoms if not a["leaving"]]
    ref_pos = np.array([[a["x"], a["y"], a["z"]] for a in atoms])
    if center:
        ref_pos = ref_pos - ref_pos.mean(0)
    if jitter:
        ref_pos = ref_pos + np.random.randn(3) * jitter
    if randrot:
        ref_pos = ref_pos @ (R.random().as_matrix()).T
    return ref_pos


def _get_attr_grid(rname, func, leaving=False):
    attrs = {}
    for name in rname:
        if name not in attrs:
            attrs[name] = _get_attrs(name, func, leaving)
    return [attrs[name] for name in rname]


def _get_attrs(rname, func, leaving=False):
    atoms, _ = _get_entry(rname)
    return [func(_CCDAtom(a)) for a in atoms if leaving or not a["leaving"]]


def _pad_arr(arr, empty=""):
    max_len = max(len(a) for a in arr)
    arr = [a + [empty] * (max_len - len(a)) for a in arr]
    return np.array(arr)


# ─── standard residue tables ─────────────────────────────────────────────────

_std_aa = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "MSE": "M",  # selenomethionine occurs randomly 10% of the time
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "UNK": "X",
}
_std_rna = {"A": "A", "G": "G", "C": "C", "U": "U", "N": "N"}
_std_dna = {"DA": "A", "DG": "G", "DC": "C", "DT": "T", "DN": "N"}

_std_keys = _std_aa | _std_rna | _std_dna
_std_types = [
    "polymer:polypeptide(L)",
    "polymer:polyribonucleotide",
    "polymer:polydeoxyribonucleotide",
]


def _is_std(rname, type_):
    if type_ not in _std_types:
        return False
    if type_ == "polymer:polypeptide(L)":
        return rname in _std_aa
    if type_ == "polymer:polyribonucleotide":
        return rname in _std_rna
    if type_ == "polymer:polydeoxyribonucleotide":
        return rname in _std_dna


def _is_std_excluding_unk(rname, type_):
    if type_ not in _std_types:
        return False
    if type_ == "polymer:polypeptide(L)":
        return rname in _std_aa and rname != "UNK"
    if type_ == "polymer:polyribonucleotide":
        return rname in _std_rna and rname != "N"
    if type_ == "polymer:polydeoxyribonucleotide":
        return rname in _std_dna and rname != "DN"


def _letter_to_std_rname(letter, type_):
    if type_ == "polymer:polypeptide(L)":
        lookup = {v: k for k, v in _std_aa.items()}
        lookup["M"] = "MET"  # special case
    elif type_ == "polymer:polyribonucleotide":
        lookup = {v: k for k, v in _std_rna.items()}
    elif type_ == "polymer:polydeoxyribonucleotide":
        lookup = {v: k for k, v in _std_dna.items()}
    else:
        raise Exception("Unrecognized type")
    return lookup[letter]
