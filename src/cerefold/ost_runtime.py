"""Run the installed OST scorer with narrow, recorded compatibility fixes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import runpy
import sys

from . import paths

SCORING_VERSION = 2


def install_minimum_alignment_overlap(min_residues):
    """Do not group entire chains from an overlap shorter than a scored chain.

    OST 2.8 semi-global alignments can match just one terminal residue and
    report 100% identity. Its internal-gap filter does not reject this case.
    Keep the native identity/gap criteria, adding the evaluator's existing
    minimum chain length to the aligned overlap used for chemical grouping.
    """
    from ost.mol.alg import chain_mapping

    original = chain_mapping._GetAlnPropsOne
    rejected = []

    def properties(aln):
        identity, gap1, gap2 = original(aln)
        overlap = sum(col[0] != "-" and col[1] != "-" for col in aln)
        if overlap < min_residues:
            if identity >= 95:
                rejected.append({
                    "chains": [aln.GetSequence(i).GetName() for i in range(2)],
                    "aligned_residues": overlap,
                    "sequence_identity": identity,
                })
            identity = 0.0
        return identity, gap1, gap2

    chain_mapping._GetAlnPropsOne = properties
    return original, rejected


def install_integer_mapping_indices():
    """OST 2.8 creates float arrays for empty residue mappings."""
    import numpy as np
    from ost.mol.alg import qsscore

    original = qsscore.QSScorer._IndexMapping

    def index_mapping(self, chain1, chain2):
        return tuple(np.asarray(indices, dtype=np.intp)
                     for indices in original(self, chain1, chain2))

    qsscore.QSScorer._IndexMapping = index_mapping
    return original


def normalize_reference_chain_names(reference, reference_path):
    """Apply only a recorded, hash-checked benchmark chain-name correction."""
    source = Path(reference_path).resolve()
    source_dir = paths.DATA / "foldbench_abag/ground_truth"
    if source.parent != source_dir.resolve():
        return {}
    manifest = paths.DATA / "foldbench_abag/scoring_chain_aliases.json"
    entry = json.loads(manifest.read_text()).get(source.name)
    if entry is None:
        return {}
    if hashlib.sha256(source.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"Revalidate scoring chain aliases for changed reference: {source}")
    names = {chain.name for chain in reference.chains}
    for old, new in entry["aliases"].items():
        if old not in names or new in names:
            raise ValueError(f"Cannot apply scoring chain alias {old}->{new}: {sorted(names)}")
    editor = reference.EditXCS()
    for old, new in entry["aliases"].items():
        editor.RenameChain(reference.FindChain(old), new)
    return entry["aliases"]


def main(argv=None):
    import ost
    from ost.mol.alg import qsscore, chain_mapping

    action = Path(sys.executable).resolve().parent.parent / "libexec/openstructure/ost-compare-structures"
    namespace = runpy.run_path(str(action))
    native_main = namespace["_Main"]
    original_process = native_main.__globals__["_Process"]
    original_indices = install_integer_mapping_indices()

    def process(model, reference, args, model_format, reference_format):
        aliases = normalize_reference_chain_names(reference, args.reference)
        min_overlap = min(args.min_pep_length, args.min_nuc_length)
        original_props, rejected = install_minimum_alignment_overlap(min_overlap)
        try:
            result = original_process(model, reference, args, model_format, reference_format)
        finally:
            chain_mapping._GetAlnPropsOne = original_props
        result["cerefold_ost_compatibility"] = {
            "scoring_version": SCORING_VERSION,
            "ost_version": ost.__version__,
            "integer_mapping_indices": True,
            "reference_chain_aliases": aliases,
            "minimum_chemical_group_overlap": min_overlap,
            "rejected_chemical_group_alignments": rejected,
            "custom_chain_mapping": args.chain_mapping,
        }
        return result

    original_argv = sys.argv
    try:
        native_main.__globals__["_Process"] = process
        sys.argv = [str(action), *(argv if argv is not None else original_argv[1:])]
        native_main()
    finally:
        sys.argv = original_argv
        qsscore.QSScorer._IndexMapping = original_indices
        native_main.__globals__["_Process"] = original_process


if __name__ == "__main__":
    main()
