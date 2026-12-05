from .ccd import (
    _is_std,
    _std_aa,
    _std_rna,
    _std_dna,
    _std_types,
    _get_attrs,
    _get_bonds,
    _get_conformer,
)
from .tokenize import AF3Tokenizer
from collections import defaultdict
import numpy as np

_tokens = [
    "<pad>",
    "<gap>",
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
    "UNK",
    "A",
    "G",
    "C",
    "U",
    "N",
    "DA",
    "DG",
    "DC",
    "DT",
    "DN",
    "<other>",
]
_ntoks = len(_tokens)


# for purposes of tokenization
def _rname_to_std_rname(rname, type_):
    if type_ == "polymer:polypeptide(L)":
        if rname == "MSE":
            return "MET"
        return rname if rname in _std_aa else "<other>"
    elif type_ == "polymer:polyribonucleotide":
        return rname if rname in _std_rna else "<other>"
    elif type_ == "polymer:polydeoxyribonucleotide":
        return rname if rname in _std_dna else "<other>"
    else:
        return "<other>"


def _get_padded_name_chars(aname):
    return [ord(c) - 32 for c in aname] + [0] * (4 - len(aname))


def _check_aname(rname, aname, leaving):
    expected_anames = _get_attrs(rname, lambda at: at.GetProp("name"), leaving)
    assert all([(a == b) for (a, b) in zip(expected_anames, aname)])
    assert all([a == "" for a in aname[len(expected_anames) :]])


# for purposes of converting a MSA char array into an int array
def _msa_letter_to_index(arr, type_="polymer:polypeptide(L)"):
    _index_array = np.array([-1] * 256)
    if type_ == "polymer:polypeptide(L)":
        _letter_to_rname = {v: k for k, v in _std_aa.items()}
        _letter_to_rname["M"] = "MET"
    elif type_ == "polymer:polyribonucleotide":
        _letter_to_rname = {v: k for k, v in _std_rna.items()}
    elif type_ == "polymer:polydeoxyribonucleotide":
        _letter_to_rname = {v: k for k, v in _std_dna.items()}
    else:
        _letter_to_rname = {"X": "<other>"}
    _letter_to_rname |= {"-": "<gap>"}

    for key in _letter_to_rname:
        _index_array[ord(key)] = _tokens.index(_letter_to_rname[key])

    idx = _index_array[arr.view(np.uint32)]
    assert (idx >= 0).all() and (idx < _ntoks).all()
    return idx


def _compute_frames(feats, is_std, chain, aname, ref_pos, aidx):
    if is_std:
        if chain.type == "polymer:polypeptide(L)":
            frame_aname = ["N", "CA", "C"]
        else:
            frame_aname = ["C1'", "C3'", "C4'"]
        feats["frames_idx"].append(
            [aidx[list(aname).index(name)] for name in frame_aname]
        )
        feats["frames_mask"].append(True)
    else:
        feats["frames_idx"].extend([[0, 0, 0] for _ in aname[aname != ""]])
        feats["frames_mask"].extend([False for _ in aname[aname != ""]])


class AF3Featurizer:
    def __init__(self, struct, msas=None, pairing=None):
        self.struct = struct
        self.msas = msas
        self.pairing = pairing

    def featurize(self, compute_frames=False):

        struct = self.struct
        AF3Tokenizer(struct).tokenize()

        feats = defaultdict(list)

        asym_ids = []
        entity_ids = []
        sym_ids = defaultdict(list)

        uid = 0
        for key, chain in struct.chains.items():
            if chain.asym_id not in asym_ids:
                asym_ids.append(chain.asym_id)
            if chain.entity_id not in entity_ids:
                entity_ids.append(chain.entity_id)
            if chain.asym_id not in sym_ids[chain.entity_id]:
                sym_ids[chain.entity_id].append(chain.asym_id)

        self._add_atom_features(feats, asym_ids, sym_ids, compute_frames=compute_frames)

        self._add_token_features(feats, asym_ids, entity_ids, sym_ids)

        for key in feats:
            feats[key] = np.array(feats[key])
        if "token_bonds" not in feats:
            feats["token_bonds"] = np.zeros((0, 2), dtype=int)

        self._add_connection_features(feats, asym_ids, sym_ids)
        if self.msas is not None:
            self._add_msa_features(feats, asym_ids, sym_ids)
        if len(feats["token_bonds"]) > 0:
            assert feats["token_bonds"].max() < len(feats["restype"])

        return dict(feats)

    def _add_atom_features(self, feats, asym_ids, sym_ids, compute_frames=False):

        uid = 0
        struct = self.struct
        for key, chain in struct.chains.items():

            for coords, mask, aname, rname, tidx, is_token, aidx in zip(
                chain.coords,
                chain.mask,
                chain.aname,
                chain.rname,
                chain.tidx,
                chain.is_token,
                chain.aidx,
            ):

                is_std = _is_std(rname, chain.type)

                leaving = not chain.type.startswith("polymer")
                _check_aname(rname, aname, leaving)

                ref_pos = _get_conformer(rname, leaving)
                feats["ref_pos"].extend(ref_pos)
                feats["ref_element"].extend(
                    _get_attrs(rname, lambda at: at.GetAtomicNum(), leaving)
                )
                feats["ref_charge"].extend(
                    _get_attrs(rname, lambda at: at.GetFormalCharge(), leaving)
                )
                feats["ref_hydrogens"].extend(
                    _get_attrs(
                        rname,
                        lambda at: at.GetTotalNumHs(includeNeighbors=True),
                        leaving,
                    )
                )
                feats["ref_atom_name"].extend(
                    _get_attrs(rname, lambda at: at.GetProp("name"), leaving)
                )
                feats["ref_space_uid"].extend([uid] * (aname != "").sum())
                uid += 1
                if not is_std:
                    bonds = np.array(_get_bonds(rname, leaving))
                    if len(bonds) > 0:
                        bonds = list(zip(tidx[bonds[:, 0]], tidx[bonds[:, 1]]))
                        feats["token_bonds"].extend(bonds)

                feats["atom_to_token"].extend(tidx[aname != ""])
                feats["token_to_rep_atom"].extend(
                    aidx[is_token]
                )  # TODO: this is redundant

                if compute_frames:
                    _compute_frames(feats, is_std, chain, aname, ref_pos, aidx)

                feats["atom_coords"].extend(coords[aname != ""])
                feats["atom_resolved_mask"].extend(mask[aname != ""])

            assert len(feats["ref_pos"]) - 1 == chain.aidx.max()

        feats["ref_atom_name_chars"] = [
            _get_padded_name_chars(name) for name in feats["ref_atom_name"]
        ]

    def _add_token_features(self, feats, asym_ids, entity_ids, sym_ids):

        struct = self.struct
        for token_index, (key, i, j) in enumerate(struct.tokens):
            chain = struct.chains[key]
            feats["residue_index"].append(chain.ridx[i])
            feats["residue_name"].append(chain.rname[i])
            feats["asym_id"].append(asym_ids.index(chain.asym_id))
            feats["entity_id"].append(entity_ids.index(chain.entity_id))
            feats["asym_id_"].append(chain.asym_id)
            feats["entity_id_"].append(chain.entity_id)
            feats["sym_id"].append(sym_ids[chain.entity_id].index(chain.asym_id))
            feats["restype"].append(
                _tokens.index(_rname_to_std_rname(chain.rname[i], chain.type))
            )
            feats["is_protein"].append(int(chain.type == "polymer:polypeptide(L)"))
            feats["is_rna"].append(int(chain.type == "polymer:polyribonucleotide"))
            feats["is_dna"].append(int(chain.type == "polymer:polydeoxyribonucleotide"))
            feats["is_ligand"].append(int(chain.type not in _std_types))
            feats["is_std"].append(_is_std(chain.rname[i], chain.type))
            feats["token_index"].append(chain.tidx[i, j])
            feats["token_pos"].append(chain.coords[i, j])
            feats["token_pos_mask"].append(chain.mask[i, j])
            assert token_index == chain.tidx[i, j]

    def _add_connection_features(self, feats, asym_ids, sym_ids):
        struct = self.struct
        if struct.connections is None:
            return
        conn_bonds = []
        for _, row in struct.connections.iterrows():
            idx1 = struct.locate(row.chain1, row.ridx1, row.aname1, attr="tidx")
            idx2 = struct.locate(row.chain2, row.ridx2, row.aname2, attr="tidx")
            if idx1 is None or idx2 is None:
                continue
            if feats["is_ligand"][idx1] or feats["is_ligand"][idx2]:
                conn_bonds.append([idx1, idx2])
        if conn_bonds:
            feats["token_bonds"] = np.concatenate(
                [feats["token_bonds"], np.array(conn_bonds)]
            )
        return feats

    def _add_msa_features(self, feats, asym_ids, sym_ids):
        struct = self.struct
        msas = self.msas

        pairing, is_paired = self.pairing

        L = len(feats["restype"])
        N = len(pairing)
        feats["msa_chars"] = np.full((N, L), "-")
        feats["msa"] = np.zeros((N, L), dtype=int)

        ### consider moving this to anyfold
        feats["msa_mask"] = np.zeros((N, L), dtype=bool)
        feats["msa_mask"][:] = True

        feats["msa_paired"] = np.full((N, L), False)
        feats["deletion_value"] = np.zeros((N, L))
        feats["profile"] = np.zeros((L, _ntoks))
        feats["deletion_mean"] = np.zeros(L)

        for chain_numeric_id, chain_letter_id in enumerate(asym_ids):
            msa = msas[chain_letter_id]
            ### get the masks to select the MSA toks
            token_mask = feats["asym_id"] == chain_numeric_id
            ridx = feats["residue_index"][token_mask]  # still one-indexed

            seq_idx = np.array([d[chain_letter_id] for d in pairing])
            seq_mask = seq_idx != -1

            # MSA as raw letters
            RHS = msa.seqs[seq_idx[seq_mask]][:, ridx - 1]
            feats["msa_chars"][np.ix_(seq_mask, token_mask)] = RHS

            # MSA as token indeces
            msa_as_number = _msa_letter_to_index(
                msa.seqs, type_=struct.chains[chain_letter_id].type
            )
            RHS = msa_as_number[seq_idx[seq_mask]][:, ridx - 1]
            feats["msa"][np.ix_(seq_mask, token_mask)] = RHS
            # feats["msa_mask"][np.ix_(seq_mask, token_mask)] = True

            # number of deletions
            RHS = msa.dels[seq_idx[seq_mask]][:, ridx - 1]
            feats["deletion_value"][np.ix_(seq_mask, token_mask)] = RHS

            # is paired feature
            seq_is_paired = np.array([d[chain_letter_id] for d in is_paired])
            feats["msa_paired"][:, token_mask] = seq_is_paired[:, None]

            feats["deletion_mean"][token_mask] = msa.dels.mean(0)[ridx - 1]

            # MSA profile
            feats["profile"][token_mask] = np.eye(_ntoks, dtype=int)[
                msa_as_number[:, ridx - 1]
            ].mean(0)

        feats["has_deletion"] = feats["deletion_value"] > 0
        feats["deletion_value"] = (2 / np.pi) * np.arctan(feats["deletion_value"] / 3)
