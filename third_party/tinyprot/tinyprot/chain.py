import numpy as np
from .ccd import (
    _get_attr_grid,
    _is_std_excluding_unk,
    _letter_to_std_rname,
)


def _pad_arr(arr, empty=""):
    max_len = max(len(a) for a in arr)
    arr = [a + [empty] * (max_len - len(a)) for a in arr]
    return np.array(arr)


class Chain:
    def __repr__(self):

        return f"Chain(asym_id={self.asym_id} entity_id={self.entity_id} type={self.type}) with {len(self.rname)} residues, {(self.aname != '').sum()} atoms"

    def _from_flat_arrays(coords, aname, asymb, a2r, rname, ridx, leaving=True):

        new = Chain()
        rname = np.array([str(s) for s in rname])  # sometimes will be parsed as int
        new.rname, new.ridx = rname, ridx

        new.aname = _pad_arr(
            _get_attr_grid(rname, lambda at: at.GetProp("name"), leaving)
        )
        new.asymb = _pad_arr(_get_attr_grid(rname, lambda at: at.GetSymbol(), leaving))
        new.mask = np.zeros(new.aname.shape, dtype=bool)
        new.coords = np.zeros((*new.aname.shape, 3))

        for residx, aname, coord in zip(a2r, aname, coords):
            if aname in new.aname[residx]:
                aidx = new.aname[residx].tolist().index(aname)
                new.coords[residx, aidx] = coord
                new.mask[residx, aidx] = True
            elif aname in ["OXT", "OP3"] or aname[0] in ["H", "D"]:
                pass
            elif rname[residx] in ["UNK", "N", "DN", "UNL"]:
                pass
            else:
                print(f"Residue {rname[residx]} has non-CCD atom {aname}")
        return new

    def get_std_mask(self):
        return np.array(
            [_is_std_excluding_unk(rname, self.type) for rname in self.rname]
        )

    def residue_slice(self, mask):

        new = Chain()

        new.asym_id, new.entity_id, new.type = self.asym_id, self.entity_id, self.type
        new.aname = self.aname[mask]
        new.asymb = self.asymb[mask]
        new.coords = self.coords[mask]
        new.mask = self.mask[mask]
        new.rname = self.rname[mask]
        new.ridx = self.ridx[mask]
        if hasattr(self, "seq"):
            new.seq = self.seq

        return new

    def from_sequence(seq, type_, modifications=None):
        leaving = not type_.startswith("polymer")
        if type_.startswith("polymer"):
            if type(seq) is str:
                seq = [_letter_to_std_rname(l, type_) for l in seq]
            if modifications is not None:
                for i in modifications:
                    ii = int(i)  # json keys are strings
                    assert seq[ii - 1] in ["UNK", "N", "DN"]
                    seq[ii - 1] = modifications[i]

        elif type(seq) is str:
            seq = [seq]

        new = Chain()
        new.rname = np.array(seq)
        new.ridx = np.arange(len(seq)) + 1
        new.type = type_

        new.aname = _pad_arr(
            _get_attr_grid(new.rname, lambda at: at.GetProp("name"), leaving)
        )
        new.asymb = _pad_arr(
            _get_attr_grid(new.rname, lambda at: at.GetSymbol(), leaving)
        )
        new.coords = np.zeros((*new.asymb.shape, 3), dtype=float)
        new.mask = np.zeros(new.asymb.shape, dtype=bool)
        return new
