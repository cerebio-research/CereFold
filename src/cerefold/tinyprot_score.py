"""Official CoFold Arena–style DockQ via tinyprot.

Uses ``tinyprot.metrics.dockQ`` (https://github.com/bjing2016/tinyprot).

CoFold Arena treats **all antibody chains as one partner** and **all antigen
chains as one partner**, then computes a single Ab–Ag DockQ. Chain roles come
from ``data/cofold_arena/structures.json`` (panel files use remapped ids
``H``/``L`` + ``A``/``B``/…).

FoldBench OST scoring is unchanged and is **not** used for ``metric_mode: cofoldarena``.
"""

from __future__ import annotations

import json
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from . import paths
COFOLD_ARENA_ANTIBODY_CHAINS = frozenset({"H", "L"})

AB_MERGED_ID = "Ab"
AG_MERGED_ID = "Ag"


def _require_tinyprot():
    try:
        from tinyprot.metrics import dockQ  # noqa: F401
        from tinyprot.structure import Structure  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "tinyprot is required for CoFold Arena scoring. Install with:\n"
            "  pip install -e third_party/tinyprot\n"
            "  # CCD: python -m tinyprot.init --download\n"
            "  # or build from a local components.cif if HF is unreachable\n"
            f"Original error: {exc}"
        ) from exc
    from tinyprot.metrics import dockQ
    from tinyprot.structure import Structure

    return dockQ, Structure


def ensure_struct_asym(cif_path: Path, cache_dir: Path) -> Path:
    """Add missing polymer metadata to a scoring copy without changing atoms.

    Some predictors emit only atoms plus _entity. tinyprot additionally requires
    _struct_asym, _entity_poly and _entity_poly_seq. Reconstruct missing sequence
    metadata from the prediction's own residues, never from the native structure.
    """
    from tinyprot.mmcif import read_mmcif

    cif_path, cache_dir = Path(cif_path), Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with cif_path.open() as handle:
        cif = read_mmcif(handle)
    required = {"_struct_asym", "_entity", "_entity_poly", "_entity_poly_seq"}
    if required.issubset(cif):
        return cif_path
    out = cache_dir / f"{cif_path.stem}.tinyprot.v2.cif"
    if out.is_file() and out.stat().st_mtime >= cif_path.stat().st_mtime:
        return out
    atoms = cif["_atom_site"]
    pairs = atoms[["label_asym_id", "label_entity_id"]].drop_duplicates()
    blocks = []
    if "_struct_asym" not in cif:
        blocks += ["loop_", "_struct_asym.id", "_struct_asym.entity_id"]
        blocks += [f"{row.label_asym_id} {row.label_entity_id}" for row in pairs.itertuples()]
        blocks += ["#"]
    if "_entity" in cif:
        polymer_ids = list(cif["_entity"].loc[cif["_entity"].type == "polymer", "id"])
    else:
        # This adapter is for protein-only Arena predictions. Reject ambiguous
        # atom-only entities rather than fabricating a ligand's polymer sequence.
        polymer_ids = list(atoms.label_entity_id.unique())
        for entity in polymer_ids:
            entity_atoms = atoms[atoms.label_entity_id == entity]
            residues = set(entity_atoms.label_seq_id)
            if residues != set(entity_atoms.loc[entity_atoms.label_atom_id == "CA", "label_seq_id"]):
                raise ValueError(f"Cannot infer protein entity {entity} in {cif_path}")
        blocks += ["loop_", "_entity.id", "_entity.type"]
        blocks += [f"{entity} polymer" for entity in polymer_ids]
        blocks += ["#"]
    if "_entity_poly" not in cif:
        blocks += ["loop_", "_entity_poly.entity_id", "_entity_poly.type"]
        blocks += [f"{entity} 'polypeptide(L)'" for entity in polymer_ids]
        blocks += ["#"]
    if "_entity_poly_seq" not in cif:
        blocks += ["loop_", "_entity_poly_seq.entity_id", "_entity_poly_seq.num", "_entity_poly_seq.mon_id", "_entity_poly_seq.hetero"]
        for entity in polymer_ids:
            rows = atoms.loc[atoms.label_entity_id == entity, ["label_seq_id", "label_comp_id"]].drop_duplicates()
            if rows.label_seq_id.duplicated().any():
                raise ValueError(f"Conflicting residue identities in entity {entity}: {cif_path}")
            for row in rows.sort_values("label_seq_id").itertuples():
                blocks.append(f"{entity} {int(row.label_seq_id)} {row.label_comp_id} n")
        blocks += ["#"]
    # Append only metadata. Existing atom lines, precision and coordinates stay
    # byte-for-byte unchanged in this separate scoring copy.
    out.write_text(cif_path.read_text().rstrip() + "\n#\n" + "\n".join(blocks) + "\n")
    return out


def _sequence_aligner():
    """Local aligner: GT often has signal peptides / insertions vs the AF3 input."""
    from Bio.Align import PairwiseAligner

    aligner = PairwiseAligner()
    aligner.mode = "local"
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
    return aligner


def aligned_identity_indices(
    ref_seq: str,
    pred_seq: str,
    *,
    aligner=None,
) -> tuple[list[int], list[int], str]:
    """Map identical residues between native and prediction sequences.

    Fast path: ``pred_seq`` is a contiguous substring of ``ref_seq``.
    Else: local alignment; keep columns where both sides are the same AA
    (GT insertions / pred-only stretches are dropped). ``dockQ`` requires
    matching ``aname`` arrays, so mismatches cannot be retained.
    """
    if not ref_seq or not pred_seq:
        raise ValueError("empty sequence for alignment")
    idx = ref_seq.find(pred_seq)
    if idx >= 0:
        return (
            list(range(idx, idx + len(pred_seq))),
            list(range(len(pred_seq))),
            "exact",
        )
    if aligner is None:
        aligner = _sequence_aligner()
    aln = next(iter(aligner.align(ref_seq, pred_seq)))
    coords = aln.coordinates
    ref_idxs: list[int] = []
    pred_idxs: list[int] = []
    for k in range(coords.shape[1] - 1):
        r0, r1 = int(coords[0, k]), int(coords[0, k + 1])
        p0, p1 = int(coords[1, k]), int(coords[1, k + 1])
        if r1 - r0 == p1 - p0 and r1 > r0:
            for d in range(r1 - r0):
                if ref_seq[r0 + d] == pred_seq[p0 + d]:
                    ref_idxs.append(r0 + d)
                    pred_idxs.append(p0 + d)
    return ref_idxs, pred_idxs, "align"


def trim_structures_to_aligned_sequence(
    ref,
    pred,
    *,
    min_pred_coverage: float = 0.85,
    min_matched_residues: int = 30,
) -> dict[str, dict[str, Any]]:
    """Trim *both* native and prediction to common identical residues.

    Arena evaluates a trimmed native against the prediction. Deposited GT often
    differs from the AF3 input by signal peptides, construct insertions, or a
    few mutations — exact substring match is not enough. After trim, every
    retained chain has the same length and residue types on both sides so
    ``tinyprot.metrics.dockQ``'s ``aname`` asserts succeed.

    Chains present on only one side are dropped. Returns per-chain trim stats.
    """
    aligner = _sequence_aligner()
    shared = sorted(set(ref.chains) & set(pred.chains))
    if not shared:
        raise ValueError("no shared chain ids between native and prediction")

    stats: dict[str, dict[str, Any]] = {}
    for key in shared:
        ref_c = ref.chains[key]
        pred_c = pred.chains[key]
        ref_seq = ref_c.seq or ""
        pred_seq = pred_c.seq or ""
        ref_idxs, pred_idxs, mode = aligned_identity_indices(
            ref_seq, pred_seq, aligner=aligner
        )
        cov = len(pred_idxs) / len(pred_seq) if pred_seq else 0.0
        # Short peptides (e.g. 17 aa) need full coverage, not a fixed ≥30 floor.
        min_needed = min(min_matched_residues, len(pred_seq)) if pred_seq else min_matched_residues
        if len(pred_idxs) < min_needed or cov < min_pred_coverage:
            raise ValueError(
                f"chain {key}: insufficient sequence overlap after alignment "
                f"(matched={len(pred_idxs)}/{len(pred_seq)}, coverage={cov:.1%}, "
                f"mode={mode}; need ≥{min_needed} residues and "
                f"≥{min_pred_coverage:.0%} pred coverage)"
            )
        if len(ref_idxs) != len(pred_idxs):
            raise ValueError(f"chain {key}: internal align index length mismatch")
        # residue_slice needs a dense boolean mask over the chain's residues
        if len(ref_c.ridx) != len(ref_seq) or len(pred_c.ridx) != len(pred_seq):
            # Fall back to positional masks sized by ridx (seq is 1:1 with residues
            # for polymer chains loaded by tinyprot; defend if not).
            if max(ref_idxs, default=-1) >= len(ref_c.ridx) or max(
                pred_idxs, default=-1
            ) >= len(pred_c.ridx):
                raise ValueError(f"chain {key}: align index out of residue range")
        ref_keep = np.zeros(len(ref_c.ridx), dtype=bool)
        pred_keep = np.zeros(len(pred_c.ridx), dtype=bool)
        ref_keep[np.asarray(ref_idxs, dtype=int)] = True
        pred_keep[np.asarray(pred_idxs, dtype=int)] = True
        ref.chains[key] = ref_c.residue_slice(ref_keep)
        pred.chains[key] = pred_c.residue_slice(pred_keep)
        if len(ref.chains[key].ridx) != len(pred.chains[key].ridx):
            raise ValueError(f"chain {key}: post-trim length mismatch")
        stats[key] = {
            "mode": mode,
            "matched": len(pred_idxs),
            "pred_len": len(pred_seq),
            "ref_len": len(ref_seq),
            "pred_coverage": cov,
        }

    # Drop chains that cannot be paired (extra antigen copies, ligands, etc.).
    for key in list(ref.chains):
        if key not in shared:
            del ref.chains[key]
    for key in list(pred.chains):
        if key not in shared:
            del pred.chains[key]
    return stats


def harmonize_ref_atoms_to_pred(ref, pred) -> None:
    """Force native chains onto the prediction atom/residue layout.

    Deposited mmCIFs often pad CCD atom tables differently from model outputs
    (aname width 12 vs 11) or use alternate residue names (MSE vs MET). tinyprot
    ``dockQ`` asserts ``ref.aname == pred.aname``; remap native coords by atom
    name into the prediction layout so that assert can succeed.
    """
    for key in list(ref.chains):
        if key not in pred.chains:
            continue
        ref_c = ref.chains[key]
        pred_c = pred.chains[key]
        if len(ref_c.ridx) != len(pred_c.ridx):
            raise ValueError(
                f"chain {key}: length mismatch before atom harmonize "
                f"({len(ref_c.ridx)} vs {len(pred_c.ridx)})"
            )
        n = len(pred_c.ridx)
        new_coords = np.zeros_like(pred_c.coords)
        new_mask = np.zeros(pred_c.aname.shape, dtype=bool)
        for i in range(n):
            ref_map = {
                str(name): j
                for j, name in enumerate(ref_c.aname[i])
                if name not in ("", None)
            }
            for j, name in enumerate(pred_c.aname[i]):
                if name in ("", None):
                    continue
                src = ref_map.get(str(name))
                if src is None or not ref_c.mask[i, src]:
                    continue
                new_coords[i, j] = ref_c.coords[i, src]
                new_mask[i, j] = True
        ref_c.aname = pred_c.aname.copy()
        ref_c.asymb = pred_c.asymb.copy()
        ref_c.coords = new_coords
        ref_c.mask = new_mask
        ref_c.rname = pred_c.rname.copy()
        if hasattr(pred_c, "seq"):
            ref_c.seq = pred_c.seq
        # Unique entity ids avoid tinyprot swapping unequal antigen copies (A↔B).
        ref_c.entity_id = pred_c.entity_id


def identity_chain_mapping(ref, pred) -> Optional[dict[str, str]]:
    """Identity mapping when every shared chain id has matching length."""
    keys = sorted(set(ref.chains) & set(pred.chains))
    if not keys or set(ref.chains) != set(pred.chains):
        return None
    for key in keys:
        if len(ref.chains[key].ridx) != len(pred.chains[key].ridx):
            return None
    return {key: key for key in keys}


@lru_cache(maxsize=1)
def load_cofold_arena_chain_roles(
    structures_json: Optional[str] = None,
) -> dict[str, dict[str, Any]]:
    """Map complex_id -> antibody/antigen panel chain ids.

    ``structures.json`` stores original auth ids; this panel remaps every target
    to ``H`` (+ ``L`` if Fab) and antigens ``A``, ``B``, … in ``agChains`` order.
    """
    path = Path(structures_json) if structures_json else (
        paths.DATA / "cofold_arena" / "structures.json"
    )
    rows = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        pdb = str(row["pdb"])
        ab_id = str(row["abId"]).removeprefix("sabdab2_")
        complex_id = f"{pdb}_{ab_id}"
        ab_chains = ["H"]
        if row.get("Lchain"):
            ab_chains.append("L")
        n_ag = len(row.get("agChains") or [])
        ag_chains = [chr(ord("A") + i) for i in range(n_ag)]
        out[complex_id] = {
            "ab_chains": ab_chains,
            "ag_chains": ag_chains,
            "format": row.get("format"),
            "pdb": pdb,
        }
    return out


def panel_ab_ag_chains(complex_id: str) -> tuple[list[str], list[str]]:
    roles = load_cofold_arena_chain_roles()
    if complex_id not in roles:
        # Fallback: H/L antibody, everything else antigen (legacy panel convention).
        return ["H", "L"], []
    info = roles[complex_id]
    return list(info["ab_chains"]), list(info["ag_chains"])


def merge_polymer_chains(struct, keys: Sequence[str], new_id: str):
    """Concatenate polymer chains into one tinyprot Chain (Arena Ab or Ag partner)."""
    from tinyprot.chain import Chain

    present = [struct.chains[k] for k in keys if k in struct.chains]
    if not present:
        raise ValueError(f"no chains to merge into {new_id!r} from {list(keys)}")
    if len(present) == 1:
        chain = present[0]
        chain.asym_id = new_id
        return chain

    width = max(int(c.aname.shape[1]) for c in present)
    anames, asymbs, coords, masks = [], [], [], []
    for c in present:
        w = int(c.aname.shape[1])
        if w < width:
            pad = width - w
            anames.append(np.pad(c.aname, ((0, 0), (0, pad)), constant_values=""))
            asymbs.append(np.pad(c.asymb, ((0, 0), (0, pad)), constant_values=""))
            coords.append(np.pad(c.coords, ((0, 0), (0, pad), (0, 0))))
            masks.append(np.pad(c.mask, ((0, 0), (0, pad))))
        else:
            anames.append(c.aname)
            asymbs.append(c.asymb)
            coords.append(c.coords)
            masks.append(c.mask)

    new = Chain()
    new.asym_id = new_id
    new.entity_id = 1
    new.type = present[0].type
    new.rname = np.concatenate([c.rname for c in present])
    new.ridx = np.arange(1, len(new.rname) + 1)
    new.aname = np.concatenate(anames)
    new.asymb = np.concatenate(asymbs)
    new.coords = np.concatenate(coords)
    new.mask = np.concatenate(masks)
    new.seq = "".join((c.seq or "") for c in present)
    return new


def collapse_to_ab_ag_partners(
    struct,
    ab_chains: Sequence[str],
    ag_chains: Sequence[str],
) -> tuple[list[str], list[str]]:
    """Replace ``struct.chains`` with merged ``Ab`` and ``Ag`` partners."""
    ab_keys = [k for k in ab_chains if k in struct.chains]
    if ag_chains:
        ag_keys = [k for k in ag_chains if k in struct.chains]
    else:
        ab_set = set(ab_keys)
        ag_keys = [k for k in struct.chains if k not in ab_set]
    if not ab_keys:
        raise ValueError(f"missing antibody chains {list(ab_chains)} in structure")
    if not ag_keys:
        raise ValueError(f"missing antigen chains {list(ag_chains)} in structure")
    ab = merge_polymer_chains(struct, ab_keys, AB_MERGED_ID)
    ag = merge_polymer_chains(struct, ag_keys, AG_MERGED_ID)
    ab.entity_id = 1
    ag.entity_id = 2
    struct.chains = {AB_MERGED_ID: ab, AG_MERGED_ID: ag}
    return ab_keys, ag_keys


def load_structure(path: Path):
    _, Structure = _require_tinyprot()
    return Structure.from_mmcif(str(path))


def is_ab_ag_pair(
    chain_a: str,
    chain_b: str,
    *,
    antibody_chains: frozenset[str] = COFOLD_ARENA_ANTIBODY_CHAINS,
) -> bool:
    """True iff one chain is antibody (H/L or merged Ab) and the other is not."""
    if {chain_a, chain_b} == {AB_MERGED_ID, AG_MERGED_ID}:
        return True
    a_ab = chain_a in antibody_chains or chain_a == AB_MERGED_ID
    b_ab = chain_b in antibody_chains or chain_b == AB_MERGED_ID
    return a_ab != b_ab


def aggregate_abag_dockq(
    pair_scores: dict[tuple[str, str], dict[str, Any]],
    *,
    antibody_chains: frozenset[str] = COFOLD_ARENA_ANTIBODY_CHAINS,
) -> tuple[Optional[float], list[dict[str, Any]], str]:
    """DockQ for the Ab–Ag interface(s).

    Preferred: single merged ``(Ab, Ag)`` pair from CoFold Arena semantics.
    Legacy fallback: mean over H/L vs antigen chain pairs.
    """
    rows: list[dict[str, Any]] = []
    vals: list[float] = []
    for (c1, c2), metrics in sorted(pair_scores.items()):
        if not is_ab_ag_pair(c1, c2, antibody_chains=antibody_chains):
            continue
        dq = metrics.get("DockQ")
        if dq is None:
            continue
        try:
            dq_f = float(dq)
        except (TypeError, ValueError):
            continue
        rows.append(
            {
                "interface_chain_id_1": c1,
                "interface_chain_id_2": c2,
                "dockq": dq_f,
                "fnat": metrics.get("fnat"),
                "irmsd": metrics.get("iRMSD"),
                "lrmsd": metrics.get("LRMSD"),
            }
        )
        vals.append(dq_f)
    if not vals:
        return None, rows, "no_abag_native_interface"
    # Merged Ab/Ag -> one value; legacy multi-pair -> mean (should be unused).
    return sum(vals) / len(vals), rows, "ok"


def score_abag_dockq(
    native_cif: Path,
    pred_cif: Path,
    *,
    complex_id: Optional[str] = None,
    antibody_chains: frozenset[str] = COFOLD_ARENA_ANTIBODY_CHAINS,
    exclude_nonstd: bool = True,
    bb_only: bool = False,
    cif_cache_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Run tinyprot ``dockQ`` on merged antibody vs merged antigen.

    Trimmed native: sequence-align GT to the prediction, keep identical residues
    on both sides, then concatenate Ab chains → ``Ab`` and Ag chains → ``Ag``
    (CoFold Arena semantics from ``structures.json``).
    """
    dockQ, _Structure = _require_tinyprot()
    native_cif = Path(native_cif)
    pred_cif = Path(pred_cif)
    if complex_id is None:
        complex_id = native_cif.stem
    if not native_cif.is_file():
        return {
            "dockq": None,
            "status": "missing_native",
            "error": f"missing native: {native_cif}",
            "interfaces": [],
            "n_tinyprot_pairs": 0,
        }
    if not pred_cif.is_file():
        return {
            "dockq": None,
            "status": "missing_prediction",
            "error": f"missing prediction: {pred_cif}",
            "interfaces": [],
            "n_tinyprot_pairs": 0,
        }
    try:
        cache = Path(cif_cache_dir) if cif_cache_dir else pred_cif.parent / ".tinyprot_cif"
        pred_ready = ensure_struct_asym(pred_cif, cache)
        ref = load_structure(native_cif)
        pred = load_structure(pred_ready)
        trim_stats = trim_structures_to_aligned_sequence(ref, pred)
        harmonize_ref_atoms_to_pred(ref, pred)
        ab_chains, ag_chains = panel_ab_ag_chains(complex_id)
        ab_used, ag_used = collapse_to_ab_ag_partners(ref, ab_chains, ag_chains)
        collapse_to_ab_ag_partners(pred, ab_chains, ag_chains)
        try:
            pred.restrict_to(ref)
        except Exception:
            pass
        mapping = {AB_MERGED_ID: AB_MERGED_ID, AG_MERGED_ID: AG_MERGED_ID}
        pair_scores = dockQ(
            ref,
            pred,
            mapping=mapping,
            exclude_nonstd=exclude_nonstd,
            bb_only=bb_only,
        )
        if pair_scores is None:
            pair_scores = {}
        mean_dq, iface_rows, status = aggregate_abag_dockq(
            pair_scores, antibody_chains=antibody_chains
        )
        return {
            "dockq": mean_dq,
            "status": status,
            "error": "" if status == "ok" else status,
            "interfaces": iface_rows,
            "n_tinyprot_pairs": len(pair_scores),
            "trim": trim_stats,
            "ab_chains": ab_used,
            "ag_chains": ag_used,
        }
    except Exception as exc:
        return {
            "dockq": None,
            "status": "tinyprot_error",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=4),
            "interfaces": [],
            "n_tinyprot_pairs": 0,
        }




