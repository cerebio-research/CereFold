import numpy as np
import copy
from .structure import Structure
from .tokenize import AF3Tokenizer
import pandas as pd

inf = 1e6


def get_curr_token_atom_count(cache):
    ntok = natom = 0
    for key in cache:
        ntok += cache[key]["toks_per_res"][cache[key]["current_crop"]].sum()
        natom += cache[key]["atoms_per_res"][cache[key]["current_crop"]].sum()
    return ntok, natom


def get_nearest_outside_crop(cache):
    best_key = None
    best_idx = None
    best_val = np.inf

    for key in cache:
        arr = np.where(
            cache[key]["current_crop"][..., None], np.inf, cache[key]["distance"]
        )
        if arr.size > 0:  # exclude empty chains
            dist = arr.min()
            if dist < best_val:
                best_key = key
                best_idx = np.unravel_index(arr.argmin(), arr.shape)
                best_val = dist

    return best_key, best_idx


# Adapted from https://github.com/jwohlwend/boltz/blob/main/src/boltz/data/crop/boltz.py
class AF3Cropper:
    def __init__(self, structure):
        self.structure = structure

    def crop(self, center, max_tokens=384, max_atoms=3456, neighborhood=20):
        struct = self.structure

        AF3Tokenizer(struct).tokenize()

        if type(center[0]) == str:
            center = struct.locate(*center)

        cache = {key: {} for key in struct.chains}
        for key, chain in struct.chains.items():
            dist = np.square(chain.coords - center).sum(-1) ** 0.5
            cache[key]["distance"] = np.where(chain.mask, dist, inf)
            cache[key]["current_crop"] = np.zeros(len(chain.rname), dtype=bool)
            cache[key]["toks_per_res"] = chain.is_token.sum(-1)
            cache[key]["atoms_per_res"] = (chain.aname != "").sum(-1)

        while True:
            chain_id, idx = get_nearest_outside_crop(cache)
            if idx is None:
                break  # we have everything
            i, j = idx
            ridx = struct.chains[chain_id].ridx

            proposal = copy.deepcopy(cache)
            new_mask = np.abs(ridx - ridx[i]) < neighborhood
            proposal[chain_id]["current_crop"][new_mask] = True

            prop_toks, prop_atoms = get_curr_token_atom_count(proposal)

            # proposal passes
            if prop_toks <= max_tokens and prop_atoms <= max_atoms:
                cache = proposal

            # proposal doesn't pass, try with a smaller neighborhood
            else:
                neighborhood -= 1

            if neighborhood == 0:
                break  # can't add anymore

        new = Structure()
        new.chains = {}
        for key, chain in struct.chains.items():
            if cache[key]["current_crop"].any():
                new.chains[key] = chain.residue_slice(cache[key]["current_crop"])

        if struct.connections is not None:
            connections = []
            for _, conn in struct.connections.iterrows():
                if (new.locate(conn.chain1, conn.ridx1, conn.aname1) is not None) and (
                    new.locate(conn.chain2, conn.ridx2, conn.aname2) is not None
                ):
                    connections.append(conn)
            new.connections = pd.DataFrame(connections)
        else:
            new.connections = None
        return new
