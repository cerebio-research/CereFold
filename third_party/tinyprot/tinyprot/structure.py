from .mmcif import read_mmcif, write_mmcif
from .parsing import _parse_polymer, _parse_nonpolymer, _parse_branched
import gzip, copy
import pandas as pd
import numpy as np
from .msa import _get_seq_for_msa, _rname_to_std_letter
from .chain import Chain
from .ccd import _is_std
import math
from collections import defaultdict
import itertools


def _slice_df(df, col, val):
    return df[df[col] == val]


def _parse_oper_expression(expr):
    """Parse pdbx_struct_assembly_gen.oper_expression into a list of string IDs.

    Handles:
      - int (pandas-parsed)        → ['1']
      - '1'                        → ['1']
      - '1,2,3'                    → ['1', '2', '3']
      - '(1-60)'                   → ['1', '2', ..., '60']
      - '(1,2,6,10,23,24)'        → ['1', '2', '6', '10', '23', '24']
      - 'P'                        → ['P']
    """
    if type(expr) is int:
        return [str(expr)]
    expr = str(expr).strip()
    if ")(" in expr:
        raise NotImplementedError(
            f"Cartesian product oper_expression not supported: {expr!r}"
        )
    if expr.startswith("(") and expr.endswith(")"):
        expr = expr[1:-1]
    tokens = []
    for token in expr.split(","):
        token = token.strip()
        if "-" in token:
            start, end = token.split("-", 1)
            tokens.extend(str(i) for i in range(int(start), int(end) + 1))
            continue
        tokens.append(token)
    return tokens


class Structure:
    def __repr__(self):
        return f"Structure with {len(self.chains)} chains"

    def locate(self, chain, ridx, aname, attr="coords"):
        if chain not in self.chains:
            return None
        chain = self.chains[chain]
        if ridx not in chain.ridx:
            return None
        row = chain.ridx.tolist().index(ridx)
        if aname not in chain.aname[row]:
            return None
        return getattr(chain, attr)[row][chain.aname[row].tolist().index(aname)]

    def from_single_chain_mmcif(path):
        # load as mmCIF dict
        if path.endswith(".cif"):
            with open(path) as f:
                cif = read_mmcif(f)
        elif path.endswith(".cif.gz"):
            with gzip.open(path, "rt") as f:
                cif = read_mmcif(f)
        else:
            raise Exception("Path should end in .cif[.gz]")

        poly_seq = cif["_atom_site"][["label_seq_id", "label_comp_id"]]
        poly_seq = poly_seq.drop_duplicates().reset_index(drop=True)
        poly_seq.columns = ["num", "mon_id"]
        chain = _parse_polymer(cif, entity_id=1, asym_id="A", poly_seq=poly_seq)

        chain.seq = _get_seq_for_msa(chain)

        struct = Structure()
        struct.chains = {"A": chain}
        struct.connections = None
        struct.assemblies = None
        return struct

    def from_mmcif(path, model_num=1):

        # load as mmCIF dict
        if path.endswith(".cif"):
            with open(path) as f:
                cif = read_mmcif(f)
        elif path.endswith(".cif.gz"):
            with gzip.open(path, "rt") as f:
                cif = read_mmcif(f)
        else:
            raise Exception("Path should end in .cif[.gz]")

        cif["_entity"] = cif["_entity"].set_index("id")
        cif["_atom_site"] = _slice_df(
            cif["_atom_site"], "pdbx_PDB_model_num", model_num
        )

        chains = {}

        # parse each asym (=chain)
        for _, asym in cif["_struct_asym"].iterrows():
            entity = cif["_entity"].loc[asym.entity_id]

            if entity.type == "water":
                continue
            if entity.type == "polymer":
                chains[asym.id] = _parse_polymer(cif, asym.entity_id, asym.id)
            elif entity.type == "non-polymer":
                comp_id = (
                    cif["_pdbx_entity_nonpoly"]
                    .set_index("entity_id")
                    .loc[asym.entity_id, "comp_id"]
                )
                if comp_id in ("UNX", "UNL"):
                    continue
                chains[asym.id] = _parse_nonpolymer(cif, asym.entity_id, asym.id)
            elif entity.type == "branched":
                chains[asym.id] = _parse_branched(cif, asym.entity_id, asym.id)
            else:
                raise Exception(f"Unrecognized entity type {entity.type}")

        for chain in chains.values():
            chain.seq = _get_seq_for_msa(chain)

        struct = Structure()
        struct.chains = chains

        # parse the connections
        if "_struct_conn" in cif:
            connections = []
            for _, row in cif["_struct_conn"].iterrows():
                if (
                    row.ptnr1_label_asym_id not in chains
                    or row.ptnr2_label_asym_id not in chains
                ):  # one of the chains is water, probably
                    continue
                if row.conn_type_id != "covale":
                    continue
                type1 = chains[row.ptnr1_label_asym_id].type
                if type1 == "non-polymer":
                    ridx1 = 1
                elif type1.startswith("branched"):
                    ridx1 = row.ptnr1_auth_seq_id
                else:
                    ridx1 = row.ptnr1_label_seq_id

                type2 = chains[row.ptnr2_label_asym_id].type
                if type2 == "non-polymer":
                    ridx2 = 1
                elif type2.startswith("branched"):
                    ridx2 = row.ptnr2_auth_seq_id
                else:
                    ridx2 = row.ptnr2_label_seq_id

                connections.append(
                    {
                        "type": row.conn_type_id,
                        "chain1": row.ptnr1_label_asym_id,
                        "ridx1": ridx1,
                        "aname1": row.ptnr1_label_atom_id,
                        "chain2": row.ptnr2_label_asym_id,
                        "ridx2": ridx2,
                        "aname2": row.ptnr2_label_atom_id,
                        # "dist": row.pdbx_dist_value,  # include for sanity check
                    }
                )

            struct.connections = pd.DataFrame(connections)
        else:
            struct.connections = None

        if "_pdbx_struct_oper_list" in cif:
            try:
                struct._add_assemblies(cif)
            except Exception as e:
                import traceback

                print(path, flush=True)
                traceback.print_exc()
                struct.assemblies = None
        else:
            struct.assemblies = None

        return struct

    def _add_assemblies(self, cif):
        assemblies = {}
        transforms = {}
        for _, row in cif["_pdbx_struct_oper_list"].iterrows():
            R = np.array(
                [
                    [row["matrix[1][1]"], row["matrix[1][2]"], row["matrix[1][3]"]],
                    [row["matrix[2][1]"], row["matrix[2][2]"], row["matrix[2][3]"]],
                    [row["matrix[3][1]"], row["matrix[3][2]"], row["matrix[3][3]"]],
                ]
            )
            t = np.array([row["vector[1]"], row["vector[2]"], row["vector[3]"]])
            transforms[str(row.id)] = {"rotation": R, "translation": t}

        for _, row in cif["_pdbx_struct_assembly_gen"].iterrows():
            try:
                opers = _parse_oper_expression(row.oper_expression)
            except NotImplementedError as e:
                print(f"Warning: skipping assembly {row.assembly_id}: {e}", flush=True)
                continue
            chains = row.asym_id_list.split(",")
            chains = [
                c for c in chains if c in self.chains
            ]  # water chains not in self.chains
            if row.assembly_id not in assemblies:
                assemblies[row.assembly_id] = {"transforms": []}
            for i in opers:
                assemblies[row.assembly_id]["transforms"].append(
                    {"asym_ids": chains} | transforms[i]
                )
        for key in assemblies:
            assemblies[key]["num_chains"] = sum(
                [len(elem["asym_ids"]) for elem in assemblies[key]["transforms"]]
            )
        self.assemblies = assemblies

    def get_assembly(self, i):
        new = Structure()
        new.chains = {}

        connections = []
        for j, transform in enumerate(self.assemblies[i]["transforms"]):
            for asym_id in transform["asym_ids"]:
                new_key = f"{asym_id}{j+1}"
                new.chains[new_key] = copy.deepcopy(self.chains[asym_id])
                new.chains[new_key].asym_id = new_key
                new.chains[new_key].coords @= transform["rotation"].T
                new.chains[new_key].coords += transform["translation"].T

            if self.connections is not None:
                for _, row in self.connections.iterrows():
                    if (
                        row.chain1 in transform["asym_ids"]
                        and row.chain2 in transform["asym_ids"]
                    ):
                        connections.append(
                            dict(row)
                            | {
                                "chain1": f"{row.chain1}{j+1}",
                                "chain2": f"{row.chain2}{j+1}",
                            }
                        )

        if connections:
            new.connections = pd.DataFrame(connections)
        else:
            new.connections = None

        new.assembles = None
        return new

    def _add_metadata_to_cif(self, cif):
        seen = []
        keys = [
            "_entity",
            "_struct_asym",
            "_pdbx_entity_nonpoly",
            "_entity_poly",
            "_entity_poly_seq",
            "_pdbx_entity_branch",
            "_pdbx_entity_branch_list",
            "_pdbx_branch_scheme",
        ]
        for key in keys:
            cif[key] = []

        for asym_id, chain in self.chains.items():
            cif["_struct_asym"].append(
                {
                    "id": asym_id,
                    "entity_id": chain.entity_id,
                }
            )
            if chain.type.startswith("branched"):
                for ridx in chain.ridx:
                    cif["_pdbx_branch_scheme"].append(
                        {
                            "asym_id": asym_id,
                            "pdb_seq_num": ridx,
                            "num": ridx,
                        }
                    )
            if chain.entity_id in seen:
                continue
            seen.append(chain.entity_id)
            cif["_entity"].append(
                {
                    "id": chain.entity_id,
                    "type": chain.type.split(":")[0],
                }
            )
            if chain.type == "non-polymer":
                assert len(chain.rname) == 1
                cif["_pdbx_entity_nonpoly"].append(
                    {
                        "entity_id": chain.entity_id,
                        "comp_id": chain.rname[0],
                    }
                )
            elif chain.type.startswith("polymer"):
                cif["_entity_poly"].append(
                    {
                        "entity_id": chain.entity_id,
                        "type": chain.type.split(":")[1],
                    }
                )
                for rname, ridx in zip(chain.rname, chain.ridx):
                    cif["_entity_poly_seq"].append(
                        {
                            "entity_id": chain.entity_id,
                            "num": ridx,
                            "mon_id": rname,
                            "hetero": "n",
                        }
                    )
            elif chain.type.startswith("branched"):
                cif["_pdbx_entity_branch"].append(
                    {
                        "entity_id": chain.entity_id,
                        "type": chain.type.split(":")[1],
                    }
                )
                for rname, ridx in zip(chain.rname, chain.ridx):
                    cif["_pdbx_entity_branch_list"].append(
                        {
                            "entity_id": chain.entity_id,
                            "num": ridx,
                            "comp_id": rname,
                            "hetero": "n",
                        }
                    )

        for key in keys:
            if cif[key]:
                cif[key] = pd.DataFrame(cif[key])
            else:
                del cif[key]

    def _populate_atom_site(self, _atom_site, coords_dict, model_num=1):
        for asym_id, chain in self.chains.items():
            coords = coords_dict[asym_id]
            for i in range(len(chain.rname)):
                for j in range(len(chain.aname[i])):
                    if chain.mask[i, j] and chain.aname[i, j] != "":
                        _atom_site.append(
                            {
                                "group_PDB": (
                                    "ATOM"
                                    if chain.type.startswith("polymer")
                                    else "HETATM"
                                ),
                                "id": len(_atom_site) + 1,
                                "type_symbol": chain.asymb[i, j],
                                "label_atom_id": chain.aname[i, j],
                                "label_alt_id": ".",
                                "label_comp_id": chain.rname[i],
                                "label_asym_id": asym_id,
                                "label_entity_id": chain.entity_id,
                                "label_seq_id": chain.ridx[i],
                                "pdbx_PDB_ins_code": "?",
                                "Cartn_x": f"{coords[i, j, 0]:.3f}",
                                "Cartn_y": f"{coords[i, j, 1]:.3f}",
                                "Cartn_z": f"{coords[i, j, 2]:.3f}",
                                "occupancy": 1.0,
                                "B_iso_or_equiv": 0.0,
                                "pdbx_formal_charge": "?",
                                "auth_seq_id": chain.ridx[i],
                                "auth_comp_id": chain.rname[i],
                                "auth_asym_id": asym_id,
                                "auth_atom_id": chain.aname[i, j],
                                "pdbx_PDB_model_num": model_num,
                            }
                        )

    def to_mmcif(self, path=None, metadata=False, models=None):
        cif = {}

        if metadata:
            self._add_metadata_to_cif(cif)

        _atom_site = []

        if models is not None:
            for i, coords_dict in enumerate(models):
                self._populate_atom_site(
                    _atom_site, coords_dict=coords_dict, model_num=i + 1
                )
        else:
            self._populate_atom_site(
                _atom_site, coords_dict={k: self.chains[k].coords for k in self.chains}
            )
        cif["_atom_site"] = pd.DataFrame(_atom_site)

        if path is not None:
            if path.endswith(".cif"):
                with open(path, "w") as f:
                    f.write(write_mmcif(cif))
            elif path.endswith(".cif.gz"):
                with gzip.open(path, "wt") as f:
                    f.write(write_mmcif(cif))
            else:
                raise Exception("Unknown file extension.")
        else:
            return write_mmcif(cif)

    def restrict_to(self, other, mapping=None):
        for keyA in self.chains:
            if mapping is not None:
                keyB = mapping[keyA]
            else:
                keyB = keyA
            assert self.chains[keyA].mask.shape == other.chains[keyB].mask.shape
            self.chains[keyA].mask = other.chains[keyB].mask.copy()
        return self

    def _get_comp_groups(self, include_ligands=False):
        valid = {
            key
            for key, chain in self.chains.items()
            if include_ligands or chain.type.startswith("polymer")
        }

        parent = {key: key for key in valid}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x, y):
            px, py = find(x), find(y)
            if px != py:
                parent[px] = py

        if self.connections is not None:
            for _, row in self.connections.iterrows():
                if row.chain1 in valid and row.chain2 in valid:
                    union(row.chain1, row.chain2)

        components_dict = defaultdict(list)
        for key in sorted(valid):
            components_dict[find(key)].append(key)

        sig_to_comps = defaultdict(list)
        for comp in components_dict.values():
            sig = tuple(sorted(self.chains[k].entity_id for k in comp))
            sig_to_comps[sig].append(comp)

        return list(sig_to_comps.values())

    def count_chain_symmetries(self, include_ligands=False):
        sym = 1
        for group in self._get_comp_groups(include_ligands):
            sym *= math.factorial(len(group))
        return sym

    def get_chain_symmetries(self, include_ligands=False, max_symmetries=None):
        comp_groups = self._get_comp_groups(include_ligands)
        per_group_perms = [RestartablePermutations(group) for group in comp_groups]

        it = LazyProduct(*per_group_perms)
        if max_symmetries:
            it = itertools.islice(it, max_symmetries)

        mappings = []
        for combo in it:
            mapping = {}
            for group, perm in zip(comp_groups, combo):
                for comp_a, comp_b in zip(group, perm):
                    # Match chains within components by (entity_id, asym_id)
                    sorted_a = sorted(
                        comp_a, key=lambda k: (self.chains[k].entity_id, k)
                    )
                    sorted_b = sorted(
                        comp_b, key=lambda k: (self.chains[k].entity_id, k)
                    )
                    mapping.update(zip(sorted_a, sorted_b))
            mappings.append(mapping)

        return mappings

    def from_schema(schema):
        struct = Structure()
        struct.chains = {}

        for i, key in enumerate(k for k in schema if k != "connections"):
            type_ = {
                "protein": "polymer:polypeptide(L)",
                "rna": "polymer:polyribonucleotide",
                "dna": "polymer:polydeoxyribonucleotide",
                "ligand": "non-polymer",
                "branched": "branched:oligosaccharide",
            }[schema[key]["type"]]
            chain = Chain.from_sequence(
                schema[key]["sequence"],
                type_,
                modifications=schema[key].get("modifications", None),
            )
            chain.entity_id = schema[key].get("entity_id", i + 1)
            chain.asym_id = key
            chain.seq = _get_seq_for_msa(chain)
            struct.chains[key] = chain

        if "connections" in schema:
            struct.connections = pd.DataFrame(schema["connections"])
        else:
            struct.connections = None
        struct.assemblies = None

        return struct

    def to_schema(self):
        _type_map = {
            "polymer:polypeptide(L)": "protein",
            "polymer:polyribonucleotide": "rna",
            "polymer:polydeoxyribonucleotide": "dna",
            "non-polymer": "ligand",
            "branched:oligosaccharide": "branched",
        }
        schema = {}
        for asym_id, chain in self.chains.items():
            entry = {"type": _type_map[chain.type]}

            if chain.type.startswith("polymer"):
                seq = []
                modifications = {}
                for ridx, rname in zip(chain.ridx.tolist(), chain.rname.tolist()):
                    seq.append(_rname_to_std_letter(rname, chain.type))
                    if not _is_std(rname, chain.type):
                        modifications[str(ridx)] = rname
                entry["sequence"] = "".join(seq)
                if modifications:
                    entry["modifications"] = modifications

            elif chain.type == "non-polymer":
                entry["sequence"] = chain.rname[0]

            elif chain.type == "branched:oligosaccharide":
                entry["sequence"] = chain.rname.tolist()

            if hasattr(chain, "entity_id"):
                entry["entity_id"] = chain.entity_id

            schema[asym_id] = entry

        if self.connections is not None and len(self.connections):
            schema["connections"] = self.connections.to_dict(orient="records")

        return schema

    def transform(self, R=None, t=None):
        if R is not None:
            for chain in self.chains.values():
                chain.coords @= R.T
        if t is not None:
            for chain in self.chains.values():
                chain.coords += t


class RestartablePermutations:
    def __init__(self, iterable, r=None):
        self.iterable = iterable
        self.r = r

    def __iter__(self):
        return itertools.permutations(self.iterable, self.r)


class LazyProduct:
    def __init__(self, *iterables):
        self.iterables = iterables

    def __iter__(self):
        return self._gen(0)

    def _gen(self, idx):
        if idx == len(self.iterables):
            yield ()
            return

        for item in self.iterables[idx]:
            for rest in self._gen(idx + 1):
                yield (item,) + rest
