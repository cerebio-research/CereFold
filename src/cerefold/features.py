"""Lossless AF3 input and precomputed feature adapters."""
from __future__ import annotations

import argparse

import hashlib

import json

import io

import os

import re

import shutil

import tempfile

import fcntl

import sys

from pathlib import Path

from typing import Any, Iterable, Optional


from .feature_contract import source_text, validate_a3m, validate_msa_file, validate_template_list


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))

def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")

def _ids_and_count(entry: dict[str, Any]) -> tuple[list[str], int]:
    ids = entry.get("id")
    if isinstance(ids, list) and ids:
        if any(not isinstance(x, str) or not x for x in ids):
            raise ValueError("Chain IDs must be nonempty strings")
        return list(ids), len(ids)
    if isinstance(ids, str) and ids:
        return [ids], 1
    return [], 1

def iter_protein_chains(af3_data: dict[str, Any]) -> Iterable[dict[str, Any]]:
    """Yield protein entries (the only ones that get MSA/template search)."""
    for entry in af3_data.get("sequences", []):
        if isinstance(entry, dict) and isinstance(entry.get("protein"), dict):
            yield entry["protein"]

def cache_entry_dir(cache_dir: Path, sequence: str) -> Path:
    return cache_dir / "protein" / sha256_text(sequence)

def _read_templates(entry_dir: Path) -> list[dict[str, Any]]:
    meta_path = entry_dir / "metadata.json"
    meta = load_json(meta_path)
    if meta.get("template_state") == "not_searched":
        raise ValueError(f"{meta_path}: template search was not performed")
    templates = meta.get("templates")
    if not isinstance(templates, list):
        raise ValueError(f"{meta_path}: templates must be an explicit list")
    resolved = []
    for i, t in enumerate(templates):
        if not isinstance(t, dict) or not isinstance(t.get("mmcif_file"), str):
            raise ValueError(f"{meta_path}: invalid template {i}")
        cif = (entry_dir / "templates" / t["mmcif_file"]).resolve()
        if cif.parent != (entry_dir / "templates").resolve():
            raise ValueError(f"{meta_path}: template path escapes cache entry")
        resolved.append({**t, "mmcifPath": str(cif)})
    return validate_template_list(resolved, meta["sequence"], source=str(meta_path))

def _cached_protein_paths(cache_dir: Path, sequence: str, use_msa: bool, use_template: bool, *,
                          use_paired_msa: bool = True, template_cache_dir: Optional[Path] = None):
    entry_dir = cache_entry_dir(cache_dir, sequence)
    unpaired = paired = ""
    if use_msa:
        meta = load_json(entry_dir / "metadata.json")
        if meta.get("sequence") != sequence or meta.get("sequence_sha256") != sha256_text(sequence):
            raise ValueError(f"{entry_dir}: MSA metadata sequence mismatch")
        for kind in (["unpaired", "paired"] if use_paired_msa else ["unpaired"]):
            msa = entry_dir / f"{kind}.a3m"
            declared = meta.get("msa", {}).get(kind, {})
            if declared.get("state") == "not_searched":
                raise ValueError(f"{entry_dir}: requested {kind} MSA was not searched")
            stats = validate_msa_file(msa, sequence)
            if stats["state"] == "empty" and declared.get("state") != "empty":
                raise ValueError(f"{msa}: empty file has no explicit searched-empty metadata")
            if declared.get("sha256") and stats["sha256"] != declared["sha256"]:
                raise ValueError(f"{msa}: MSA checksum mismatch")
            if kind == "paired":
                # Older caches use has_paired to mean that homolog hits exist;
                # schema v2 uses it for file availability. A validated query-only
                # A3M is a valid zero-hit search result. Keep missing, unsearched
                # and inconsistent caches as errors.
                query_only = meta.get("has_paired") is False and stats["state"] == "query_only"
                if meta.get("has_paired") is not True and not query_only:
                    raise ValueError(f"{entry_dir}: paired MSA requested but metadata.has_paired is not true")
                paired = str(msa.resolve())
            else:
                unpaired = str(msa.resolve())
    templates = []
    if use_template:
        template_entry = cache_entry_dir(template_cache_dir or cache_dir, sequence)
        if load_json(template_entry / "metadata.json").get("sequence") != sequence:
            raise ValueError(f"{template_entry}: template metadata sequence mismatch")
        templates = _read_templates(template_entry)
    return unpaired, paired, templates

def _protein_modifications(protein: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for mod in protein.get("modifications", []) or []:
        if (not isinstance(mod, dict) or not isinstance(mod.get("ptmType"), str)
                or not re.fullmatch(r"[A-Za-z0-9]+", mod["ptmType"])
                or type(mod.get("ptmPosition")) is not int
                or not 1 <= mod["ptmPosition"] <= len(protein["sequence"])):
            raise ValueError("Invalid protein modification")
        out.append({"ptmType": f"CCD_{mod['ptmType']}", "ptmPosition": mod["ptmPosition"]})
    return out

def _nucleic_modifications(entry: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for mod in entry.get("modifications", []) or []:
        if (not isinstance(mod, dict) or not isinstance(mod.get("modificationType"), str)
                or not re.fullmatch(r"[A-Za-z0-9]+", mod["modificationType"])
                or type(mod.get("basePosition")) is not int
                or not 1 <= mod["basePosition"] <= len(entry["sequence"])):
            raise ValueError("Invalid nucleic acid modification")
        out.append(
            {"modificationType": f"CCD_{mod['modificationType']}", "basePosition": mod["basePosition"]}
        )
    return out

def build_model_input(
    af3_data: dict[str, Any], *, cache_dir: Path, use_msa: bool, use_template: bool,
    seeds: list[int], template_out_dir: Path, use_paired_msa: bool = True,
    template_cache_dir: Optional[Path] = None, source_dir: Optional[Path] = None,
    msa_source: str = "auto", template_source: str = "auto",
) -> list[dict[str, Any]]:
    """Preserve entity/copy identity and attach explicitly selected source features.

    auto: nonempty supplied features select provided; empty AF3 benchmark fields
    are placeholders selecting cache. provided: empty fields mean zero hits.
    cache: reject conflicting nonempty supplied data. No fallback after errors.
    """
    for mode in (msa_source, template_source):
        if mode not in ("auto", "cache", "provided"):
            raise ValueError(f"Unsupported feature source {mode!r}")
    if af3_data.get("userCCD") or af3_data.get("userCCDPath"):
        raise ValueError("Model adapter does not support AF3 userCCD; register CCD in the native runtime first")
    name = af3_data.get("name")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in (".", ".."):
        raise ValueError("Complex name must be a nonempty safe filename")
    entries = af3_data.get("sequences")
    if not isinstance(entries, list) or not entries:
        raise ValueError("At least one entity is required")
    sequences, provenance, chain_map = [], [], {}

    def selected(mode, supplied, kind):
        if mode == "cache" and supplied:
            raise ValueError(f"{name}: nonempty provided {kind} conflicts with cache mode; choose auto/provided")
        return "provided" if mode == "provided" or (mode == "auto" and supplied) else "cache"

    for eid, entry in enumerate(entries, 1):
        if not isinstance(entry, dict) or len(entry) != 1:
            raise ValueError(f"{name}: each entity must have exactly one type")
        etype, payload = next(iter(entry.items()))
        if etype not in ("protein", "rna", "dna", "ligand") or not isinstance(payload, dict):
            raise ValueError(f"{name}: unsupported entity type {etype!r}")
        ids, count = _ids_and_count(payload)
        if not ids or any(not x or x in chain_map for x in ids) or len(set(ids)) != len(ids):
            raise ValueError(f"{name}: entity {eid} needs unique chain IDs")
        seq = payload.get("sequence", "")
        if etype != "ligand" and (not isinstance(seq, str) or not re.fullmatch(r"[A-Z]+", seq)):
            raise ValueError(f"{name}: entity {eid} has an invalid sequence")
        for copy, cid in enumerate(ids, 1):
            chain_map[cid] = (eid, copy, payload, etype)
        chain = {"count": count, "id": ids}
        audit = {"entity": eid, "chain_ids": ids, "type": etype}
        if etype == "protein":
            chain["sequence"] = seq
            mods = _protein_modifications(payload)
            if mods:
                chain["modifications"] = mods
            msa_mode = selected(msa_source, any(payload.get(k) for k in ("unpairedMsa", "pairedMsa", "unpairedMsaPath", "pairedMsaPath")), "MSA")
            tmpl_mode = selected(template_source, bool(payload.get("templates")), "templates")
            unpaired, paired, templates = "", "", []
            if (use_msa and msa_mode == "cache") or (use_template and tmpl_mode == "cache"):
                unpaired, paired, templates = _cached_protein_paths(
                    cache_dir, seq, use_msa and msa_mode == "cache", use_template and tmpl_mode == "cache",
                    use_paired_msa=use_paired_msa, template_cache_dir=template_cache_dir)
            audit.update(msa_source=msa_mode if use_msa else "disabled", template_source=tmpl_mode if use_template else "disabled", msa={})
            if use_msa:
                for kind in (["unpaired", "paired"] if use_paired_msa else ["unpaired"]):
                    if msa_mode == "provided":
                        text = source_text(payload, kind + "Msa", source_dir)
                        if text is None:
                            raise ValueError(f"{name}/{ids}: provided mode requires {kind}Msa or {kind}MsaPath; use empty string for zero hits")
                        stats = validate_a3m(io.StringIO(text), seq, source=f"{name}/{ids}/{kind}")
                        msa_path = template_out_dir / f"{name}_entity{eid}_{kind}.a3m"
                        msa_path.parent.mkdir(parents=True, exist_ok=True)
                        msa_path.write_bytes(text.encode("utf-8"))
                    else:
                        msa_path = Path(unpaired if kind == "unpaired" else paired)
                        stats = validate_msa_file(msa_path, seq)
                    chain[kind + "MsaPath"] = str(msa_path.resolve())
                    audit["msa"][kind] = stats
            if use_template:
                if tmpl_mode == "provided":
                    templates = validate_template_list(payload.get("templates"), seq, source=f"{name}/{ids}", base_dir=source_dir)
                audit["template_state"] = "hits" if templates else "empty"
                audit["templates"] = [{k: v for k, v in t.items() if k != "mmcif"} for t in templates]
                if templates:
                    tpath = template_out_dir / f"{name}_entity{eid}.json"
                    write_json(tpath, templates)
                    chain["templatesPath"] = str(tpath.resolve())
            sequences.append({"proteinChain": chain})
        elif etype in ("rna", "dna"):
            chain["sequence"] = seq
            mods = _nucleic_modifications(payload)
            if mods:
                chain["modifications"] = mods
            sequences.append({"rnaSequence" if etype == "rna" else "dnaSequence": chain})
        else:
            codes, smiles = payload.get("ccdCodes"), payload.get("smiles")
            if bool(codes) == bool(smiles):
                raise ValueError(f"{name}/{ids}: ligand requires exactly one of ccdCodes/smiles")
            if codes and (not isinstance(codes, list) or any(not isinstance(c, str) or not re.fullmatch(r"[A-Za-z0-9]+", c) for c in codes)):
                raise ValueError(f"{name}/{ids}: invalid ligand CCD codes")
            if smiles and not isinstance(smiles, str):
                raise ValueError(f"{name}/{ids}: smiles must be a string")
            chain["ligand"] = "CCD_" + "_".join(codes) if codes else smiles
            sequences.append({"ligand": chain})
        provenance.append(audit)
    bonds = []
    for bond in af3_data.get("bondedAtomPairs", []) or []:
        if not isinstance(bond, list) or len(bond) != 2:
            raise ValueError(f"{name}: invalid bondedAtomPairs entry")
        converted = {}
        for side, atom in enumerate(bond, 1):
            if not isinstance(atom, list) or len(atom) != 3 or atom[0] not in chain_map:
                raise ValueError(f"{name}: bond references an unknown chain")
            eid, copy, payload, etype = chain_map[atom[0]]
            if etype == "ligand" and payload.get("smiles"):
                raise ValueError(f"{name}: bonded SMILES atom naming is unsupported; use CCD ligands")
            length = len(payload["ccdCodes"]) if etype == "ligand" else len(payload["sequence"])
            if type(atom[1]) is not int or not 1 <= atom[1] <= length or not isinstance(atom[2], str) or not atom[2]:
                raise ValueError(f"{name}: invalid bond residue or atom name")
            converted.update({f"entity{side}": eid, f"copy{side}": copy, f"position{side}": atom[1], f"atom{side}": atom[2]})
        bonds.append(converted)
    result = {"name": name, "sequences": sequences, "covalent_bonds": bonds,
              "featureProvenance": {"schema_version": 2, "entities": provenance}}
    if seeds:
        result["modelSeeds"] = seeds
    return [result]

