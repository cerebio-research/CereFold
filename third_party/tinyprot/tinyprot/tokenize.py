from .ccd import _is_std
import numpy as np


class AF3Tokenizer:
    def __init__(self, struct):
        self.struct = struct

    def tokenize(self):

        toks = []
        num_atoms = 0
        for key in self.struct.chains:
            chain = self.struct.chains[key]
            chain.tidx = -1 * np.ones(chain.mask.shape, dtype=int)
            chain.aidx = -1 * np.ones(chain.mask.shape, dtype=int)
            chain.is_token = np.zeros(chain.mask.shape, dtype=bool)

            for i, rname in enumerate(chain.rname):
                atoms_in_this_res = (chain.aname[i] != "").sum()
                chain.aidx[i, chain.aname[i] != ""] = num_atoms + np.arange(
                    atoms_in_this_res
                )
                num_atoms += atoms_in_this_res

                is_std = _is_std(rname, chain.type)
                if not is_std:
                    for j, aname in enumerate(chain.aname[i]):
                        if aname != "":
                            chain.tidx[i, j] = len(toks)
                            toks.append((key, i, j))
                            chain.is_token[i, j] = True
                else:
                    mask = chain.aname[i] != ""
                    chain.tidx[i, mask] = len(toks)

                    if rname in ["GLY", "UNK"]:
                        cidx = "CA"
                    elif rname in ["A", "G", "DA", "DG"]:
                        cidx = "C4"
                    elif rname in ["C", "U", "DC", "DT"]:
                        cidx = "C2"
                    elif rname in ["N", "DN"]:
                        cidx = "C1'"
                    else:
                        cidx = "CB"

                    cidx = chain.aname[i].tolist().index(cidx)

                    toks.append((key, i, cidx))
                    chain.is_token[i, cidx] = True

        self.struct.tokens = toks
