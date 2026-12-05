"""Validate source features without rewriting A3M rows or template coordinates.

MSA validation is streaming and cached by file identity. CIF syntax validation
uses Biopython, already present in the prediction image; geometry is checked
again by the model featurizer before inference can run.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import hashlib
import io
import math
from pathlib import Path
import re
import string


_INSERTIONS = str.maketrans("", "", string.ascii_lowercase + ".")
_A3M_CHARS = re.compile(r"^[A-Za-z.\-]+$")
_TAX = re.compile(r"\b(?:OX|TaxID)=(\d+)\b")
_UNIREF_TAX = re.compile(r"^UniRef100_[^_]+_(\d+)(?:/|\s|$)")


def ncbi_species(description: str) -> str:
    """One namespace only. Conflicting or mnemonic-only IDs remain unpaired."""
    values = {str(int(x)) for x in _TAX.findall(description) if int(x) > 0}
    suffix = _UNIREF_TAX.match(description.strip())
    if suffix and int(suffix[1]) > 0:
        values.add(str(int(suffix[1])))
    return next(iter(values)) if len(values) == 1 else ""


def validate_a3m(lines, sequence: str, *, source: str) -> dict:
    digest = hashlib.sha256()
    rows = 0
    description = None
    fragments = []
    taxa = Counter()
    unknown = conflicts = 0

    def flush():
        nonlocal rows, unknown, conflicts
        row = "".join(fragments)
        if not row or not _A3M_CHARS.fullmatch(row):
            raise ValueError(f"{source}: A3M row {rows + 1} is empty or has unsupported characters")
        aligned = row.translate(_INSERTIONS)
        if len(aligned) != len(sequence):
            raise ValueError(f"{source}: A3M row {rows + 1} aligned width {len(aligned)} != query length {len(sequence)}")
        if rows == 0 and aligned != sequence:
            raise ValueError(f"{source}: query sequence mismatch")
        if rows:
            taxid = ncbi_species(description)
            if taxid:
                taxa[taxid] += 1
            else:
                unknown += 1
                conflicts += len(set(_TAX.findall(description))) > 1
        rows += 1

    for line_number, raw in enumerate(lines, 1):
        digest.update(raw.encode("utf-8"))
        line = raw.rstrip("\r\n")
        if not line.strip():
            continue
        if line.startswith(">"):
            if description is not None:
                flush()
            description = line[1:].strip()
            if not description:
                raise ValueError(f"{source}: empty A3M header at line {line_number}")
            fragments = []
        else:
            if description is None:
                raise ValueError(f"{source}: missing query header at line {line_number}")
            fragments.append(line)
    if description is not None:
        flush()
    return {"state": "empty" if not rows else "query_only" if rows == 1 else "hits",
            "rows": rows, "nonquery_rows": max(0, rows - 1), "sha256": digest.hexdigest(),
            "numeric_species": dict(sorted(taxa.items())), "unknown_species_rows": unknown,
            "conflicting_species_rows": conflicts, "taxonomy_policy": "ncbi_taxid"}


@lru_cache(maxsize=8192)
def _validate_msa_file(path: str, size: int, mtime: int, sequence: str) -> dict:
    with open(path, encoding="utf-8", newline="") as handle:
        result = validate_a3m(handle, sequence, source=path)
    stat = Path(path).stat()
    if (stat.st_size, stat.st_mtime_ns) != (size, mtime):
        raise ValueError(f"MSA changed during validation: {path}")
    return result


def validate_msa_file(path: Path, sequence: str) -> dict:
    path = path.resolve()
    stat = path.stat()
    return _validate_msa_file(str(path), stat.st_size, stat.st_mtime_ns, sequence)


def source_text(payload: dict, key: str, base_dir: Path | None) -> str | None:
    """An empty inline string is explicit data; a missing key means not supplied."""
    path_key = key + "Path"
    if key in payload and path_key in payload:
        raise ValueError(f"Specify exactly one of {key} and {path_key}")
    if key in payload:
        if not isinstance(payload[key], str):
            raise ValueError(f"{key} must be a string (empty is allowed)")
        return payload[key]
    if path_key in payload:
        if not isinstance(payload[path_key], str) or not payload[path_key]:
            raise ValueError(f"{path_key} must be a nonempty path")
        path = Path(payload[path_key])
        if not path.is_absolute():
            if base_dir is None:
                raise ValueError(f"{path_key}: relative paths require the source JSON directory")
            path = base_dir / path
        with path.open(encoding="utf-8", newline="") as handle:
            return handle.read()
    return None


def validate_indices(template: dict, sequence: str, source: str) -> None:
    q, t = template.get("queryIndices"), template.get("templateIndices")
    if not isinstance(q, list) or not isinstance(t, list) or not q or len(q) != len(t):
        raise ValueError(f"{source}: explicit equal nonempty queryIndices/templateIndices required; automatic alignment is unsupported")
    if any(type(x) is not int or not 0 <= x < len(sequence) for x in q):
        raise ValueError(f"{source}: queryIndices out of range")
    if any(type(x) is not int or x < -1 for x in t):
        raise ValueError(f"{source}: templateIndices must be >= -1")
    mapped = [x for x in t if x >= 0]
    if not mapped or len(set(q)) != len(q) or len(set(mapped)) != len(mapped):
        raise ValueError(f"{source}: empty mapping or duplicate indices")


@lru_cache(maxsize=256)
def cif_metadata(mmcif: str) -> dict:
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    raw = MMCIF2Dict(io.StringIO(mmcif))
    required = ("group_PDB", "label_asym_id", "auth_asym_id", "label_seq_id", "auth_seq_id",
                "label_atom_id", "label_comp_id", "Cartn_x", "Cartn_y", "Cartn_z", "pdbx_PDB_model_num")
    n = len(raw.get("_atom_site.id", []))
    if not n or any(len(raw.get("_atom_site." + key, [])) != n for key in required):
        raise ValueError("CIF has no complete atom_site table")
    for axis in "xyz":
        if any(not math.isfinite(float(x)) for x in raw["_atom_site.Cartn_" + axis]):
            raise ValueError("CIF contains nonfinite coordinates")
    return raw


def validate_template(template: dict, sequence: str, *, source: str, base_dir: Path | None = None) -> dict:
    if not isinstance(template, dict):
        raise ValueError(f"{source}: template must be an object")
    validate_indices(template, sequence, source)
    mmcif = source_text(template, "mmcif", base_dir)
    if mmcif is None or not mmcif.strip():
        raise ValueError(f"{source}: missing/empty mmcif or mmcifPath")
    try:
        raw = cif_metadata(mmcif)
    except Exception as exc:
        raise ValueError(f"{source}: invalid CIF: {exc}") from exc
    full = "_entity_poly_seq.num" in raw
    space = template.get("indexSpace", "polymer_seqres" if full else "observed_residue_order")
    if space not in ("polymer_seqres", "observed_residue_order"):
        raise ValueError(f"{source}: unsupported indexSpace {space!r}")
    if space == "polymer_seqres" and not full:
        raise ValueError(f"{source}: polymer_seqres requires entity_poly_seq metadata")
    models = set(raw["_atom_site.pdbx_PDB_model_num"])
    model = str(template.get("modelId", next(iter(models)) if len(models) == 1 else ""))
    if model not in models:
        raise ValueError(f"{source}: explicit valid modelId required for multi-model CIF")
    auth, label = template.get("authChainId"), template.get("labelChainId")
    if (auth is not None and not isinstance(auth, str)) or (label is not None and not isinstance(label, str)):
        raise ValueError(f"{source}: chain selectors must be strings")
    peptide_labels = None
    if full:
        comp_types = dict(zip(raw.get("_chem_comp.id", []), raw.get("_chem_comp.type", [])))
        protein_entities = {eid for eid, mon in zip(raw.get("_entity_poly_seq.entity_id", []), raw.get("_entity_poly_seq.mon_id", []))
                            if "peptide" in comp_types.get(mon, "").lower()}
        peptide_labels = {l for l, e in zip(raw.get("_struct_asym.id", []), raw.get("_struct_asym.entity_id", [])) if e in protein_entities}
    chains = {(a, l) for a, l, m, r in zip(raw["_atom_site.auth_asym_id"], raw["_atom_site.label_asym_id"],
               raw["_atom_site.pdbx_PDB_model_num"], raw["_atom_site.label_seq_id"])
              if m == model and (peptide_labels is None or l in peptide_labels)
              and (auth is None or a == auth) and (label is None or l == label)}
    if len(chains) != 1:
        raise ValueError(f"{source}: select exactly one protein chain with authChainId/labelChainId; got {sorted(chains)}")
    auth, label = next(iter(chains))
    if space == "polymer_seqres":
        entities = dict(zip(raw["_struct_asym.id"], raw["_struct_asym.entity_id"]))
        nums = [int(n) for e, n in zip(raw["_entity_poly_seq.entity_id"], raw["_entity_poly_seq.num"]) if e == entities[label]]
        if not nums or nums != list(range(min(nums), min(nums) + len(nums))):
            raise ValueError(f"{source}: invalid polymer sequence numbering")
        length, start = len(nums), min(nums)
        observed = {int(r) - start for l, m, r in zip(raw["_atom_site.label_asym_id"], raw["_atom_site.pdbx_PDB_model_num"], raw["_atom_site.label_seq_id"])
                    if l == label and m == model and r not in (".", "?")}
    else:
        from Bio.Data.PDBData import protein_letters_3to1_extended
        residues = {(r, i) for l, m, r, i, comp in zip(raw["_atom_site.label_asym_id"], raw["_atom_site.pdbx_PDB_model_num"],
                    raw["_atom_site.auth_seq_id"], raw.get("_atom_site.pdbx_PDB_ins_code", ["?"] * len(raw["_atom_site.id"])), raw["_atom_site.label_comp_id"])
                    if l == label and m == model and comp in protein_letters_3to1_extended}
        length = len(residues)
        observed = set(range(length))
    target = template["templateIndices"]
    if any(t >= length for t in target):
        raise ValueError(f"{source}: templateIndices exceed {space} length {length}")
    if not observed.intersection(target):
        raise ValueError(f"{source}: mapping has no observed residues")
    digest = hashlib.sha256(mmcif.encode()).hexdigest()
    if template.get("sourceSha256", digest) != digest:
        raise ValueError(f"{source}: CIF checksum mismatch")
    return {**{k: v for k, v in template.items() if k not in ("mmcifPath", "mmcif_file")},
            "mmcif": mmcif, "indexSpace": space, "modelId": model, "authChainId": auth, "labelChainId": label,
            "sourceSha256": hashlib.sha256(mmcif.encode()).hexdigest()}


def validate_template_list(templates, sequence: str, *, source: str, base_dir: Path | None = None,
                           enforce_inference_limits: bool = True) -> list:
    if not isinstance(templates, list):
        raise ValueError(f"{source}: templates must be an explicit list (empty is allowed)")
    if enforce_inference_limits and (len(templates) > 4 or (templates and len(sequence) <= 4)):
        raise ValueError(f"{source}: at most 4 templates per protein with length > 4 are supported")
    return [validate_template(t, sequence, source=f"{source} template {i}", base_dir=base_dir)
            for i, t in enumerate(templates)]
