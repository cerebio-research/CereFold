import biotite.structure as struc
import numpy as np
from biotite.structure import AtomArray
from protenix.data.constants import ELEMS, STD_RESIDUES

class Token(object):

    def __init__(self, value, **kwargs):
        self.value = value
        self._annot = {}
        for (name, annotation) in kwargs.items():
            self._annot[name] = annotation

    def __getattr__(self, attr):
        if attr in super().__getattribute__('_annot'):
            return self._annot[attr]
        else:
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{attr}'")

    def __repr__(self):
        annot_lst = []
        for (k, v) in self._annot.items():
            annot_lst.append(f'{k}={v}')
        return f"Token({self.value}, {','.join(annot_lst)})"

    def __setattr__(self, attr, value):
        if attr == '_annot':
            super().__setattr__(attr, value)
        elif attr == 'value':
            super().__setattr__(attr, value)
        else:
            self._annot[attr] = value

class TokenArray(object):

    def __init__(self, tokens: list[Token]):
        self.tokens = tokens

    def __repr__(self):
        repr_str = 'TokenArray(\n'
        for token in self.tokens:
            repr_str += f'\t{token}\n'
        repr_str += ')'
        return repr_str

    def __len__(self):
        return len(self.tokens)

    def __iter__(self):
        for token in self.tokens:
            yield token

    def __getitem__(self, index):
        if isinstance(index, int):
            return self.tokens[index]
        else:
            return TokenArray([self.tokens[i] for i in index])

    def get_annotation(self, category):
        return [token._annot[category] for token in self.tokens]

    def set_annotation(self, category, values):
        assert len(values) == len(self.tokens), 'Length of values must match the number of tokens'
        for (token, value) in zip(self.tokens, values):
            token._annot[category] = value

    def get_values(self):
        return [token.value for token in self.tokens]

class AtomArrayTokenizer(object):

    def __init__(self, atom_array: AtomArray):
        self.atom_array = atom_array

    def tokenize(self) -> list[Token]:
        tokens = []
        total_atom_num = 0
        for res in struc.residue_iter(self.atom_array):
            atom_num = len(res)
            first_atom = res[0]
            res_name = first_atom.res_name
            mol_type = first_atom.mol_type
            res_token = STD_RESIDUES.get(res_name, None)
            if res_token is not None and mol_type != 'ligand':
                token = Token(res_token)
                atom_indices = [i for i in range(total_atom_num, total_atom_num + atom_num)]
                atom_names = [self.atom_array[i].atom_name for i in atom_indices]
                token.atom_indices = atom_indices
                token.atom_names = atom_names
                tokens.append(token)
                total_atom_num += atom_num
            else:
                for atom in res:
                    atom_elem = atom.element
                    atom_token = ELEMS.get(atom_elem, None)
                    if atom_token is None:
                        raise ValueError(f'Unknown atom element: {atom_elem}')
                    token = Token(atom_token)
                    token.atom_indices = [total_atom_num]
                    token.atom_names = [self.atom_array[token.atom_indices[0]].atom_name]
                    tokens.append(token)
                    total_atom_num += 1
        assert total_atom_num == len(self.atom_array)
        return tokens

    def _set_token_annotations(self, token_array: TokenArray) -> TokenArray:
        centre_atom_indices = np.where(self.atom_array.centre_atom_mask == 1)[0]
        token_array.set_annotation('centre_atom_index', centre_atom_indices)
        assert len(token_array) == len(centre_atom_indices)
        return token_array

    def get_token_array(self) -> TokenArray:
        tokens = self.tokenize()
        token_array = TokenArray(tokens=tokens)
        token_array = self._set_token_annotations(token_array=token_array)
        return token_array
