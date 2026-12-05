#!/usr/bin/env python3
"""Check the publishable CereFold source tree and dataset inventories without GPUs or weights."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def source_files(folder: Path) -> list[Path]:
    return [
        p for p in sorted(folder.rglob("*"))
        if p.is_file()
        and not any(part in ("__pycache__", ".pytest_cache", ".ruff_cache") or part.endswith(".egg-info") for part in p.parts)
        and not p.name.endswith((".pyc", ".pyo"))
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-only", action="store_true", help="Skip dataset resource inventory checks")
    parser.add_argument("--data-root", type=Path, help="Also verify unpacked dataset bundles")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    errors = []

    required = [
        "LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "CITATION.cff", "Dockerfile", "README.md",
        "configs/docker.yaml", "configs/local.example.yaml",
        "docs/assets.md", "docs/environment.md", "docs/metrics.md", "docs/model_card.md", "docs/kernels.md", "docs/validation.md", "docs/docker.md", "docs/references.md",
        "resources/offline-resources.manifest.json", "resources/archives.json", "resources/SHA256SUMS",
        "third_party/mol-1-rsi/LICENSE",
        "third_party/mol-1-rsi/mol/runner/inference.py",
        "third_party/mol-1-rsi/mol/data/inference/infer_dataloader.py",
        "third_party/protenix-v2-rsi/LICENSE",
        "third_party/protenix-v2-rsi/runner/inference.py",
        "third_party/protenix-v2-rsi/protenix/data/inference/infer_dataloader.py",
        "third_party/accel_upstream/common/opt_core/LICENSE",
    ]
    for env in ("cerefold-control", "cerefold-mol1", "cerefold-eval"):
        required += [f"envs/{env}.yaml"]
    for name in required:
        if not (root / name).is_file():
            errors.append("Missing required source: " + name)

    files = []
    for folder in ("src", "third_party", "scripts", "docs", "configs", "datasets", "resources", "tests", "envs"):
        files.extend(source_files(root / folder))

    for path in files:
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            errors.append("Source symlink must be materialized: " + relative)
        if path.stat().st_size > 99 * 1024 * 1024:
            errors.append("File exceeds ordinary GitHub file limit: " + relative)
        if path.name in ("build.ninja", ".ninja_deps", ".ninja_log") or path.suffix == ".o":
            errors.append("Build cache artifact must not be committed: " + relative)
        if path.suffix in (".py", ".sh", ".json", ".md", ".yaml", ".toml") and path != Path(__file__).resolve():
            text = path.read_text(encoding="utf-8")
            if re.search(r"(?<![:/\w])/(?:home|nas|mnt|root|Users)/", text):
                errors.append("Nonportable absolute path: " + relative)
        if path.suffix == ".py" and path.is_relative_to(root / "src"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                    module = node.module.split(".")[0]
                    if not (root / "src/cerefold" / (module + ".py")).exists():
                        errors.append(f"Unresolved local import {node.module}: {relative}")

    for name in ("mol-1-rsi", "protenix-v2-rsi", "accel_upstream", "tinyprot", "foldbench"):
        path = root / "third_party" / (name + ".sha256.json")
        if not path.is_file():
            errors.append("Missing source hash inventory: " + name)
            continue
        expected = json.loads(path.read_text())
        actual = {p.relative_to(root / "third_party" / name).as_posix(): sha(p) for p in source_files(root / "third_party" / name)}
        if actual != expected:
            changed = sorted(k for k in set(expected) | set(actual) if expected.get(k) != actual.get(k))
            errors.append(f"Source hash inventory differs for {name}: {changed[:8]}")

    with tempfile.TemporaryDirectory(prefix="cerefold-git-check-") as temporary:
        subprocess.run(["git", "init", "--quiet", temporary], check=True)
        relative_list = [p.relative_to(root).as_posix() for p in files]
        result = subprocess.run(
            ["git", f"--git-dir={temporary}/.git", f"--work-tree={root}", "check-ignore", "--no-index", "-z", "--stdin"],
            input="\0".join(relative_list) + "\0",
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if result.returncode not in (0, 1):
            errors.append("Git inclusion check failed: " + result.stderr)
        elif result.stdout:
            errors.append("Git would omit release files: " + str(result.stdout.rstrip("\0").split("\0")[:15]))

    if not args.source_only:
        try:
            archives = json.loads((root / "resources/archives.json").read_text())["archives"]
            if len(archives) != 7 or any(not re.fullmatch(r"[0-9a-f]{64}", r["sha256"]) or r["bytes"] <= 0 for r in archives):
                errors.append("Expected six dataset archives and one offline resource archive with SHA256")
            if not any(r.get("contains_checkpoints") is False for r in archives):
                errors.append("Public resource archive must explicitly exclude checkpoints")
            for record in archives:
                if "dataset" in record and record.get("manifest_sha256") != sha(root / "datasets" / record["dataset"] / "manifest.json"):
                    errors.append("Archive catalog refers to a different dataset manifest: " + record["dataset"])
        except (OSError, KeyError, ValueError) as exc:
            errors.append("Invalid public resource inventory: " + str(exc))

        counts = {
            "foldbench_abag": (113, 172),
            "foldbench_protein": (239, 279),
            "foldbench_ligand": (554, 558),
            "cofold_arena": (378, 378),
            "af3_ab": (71, 166),
            "pxmeter_ab": (528, 1209),
        }
        for name, (complexes, interfaces) in counts.items():
            directory = root / "datasets" / name
            try:
                manifest = json.loads((directory / "manifest.json").read_text())
                targets = list(csv.DictReader((directory / "targets.csv").open()))
                if len(manifest["complex_ids"]) != complexes or len(targets) != interfaces:
                    errors.append("Raw dataset panel count differs: " + name)
                if manifest.get("schema_version") != 1 or not manifest.get("template_max_date"):
                    errors.append("Invalid dataset manifest metadata: " + name)
                validation = json.loads((directory / "validation.json").read_text())
                if not validation.get("ok") or not validation.get("geometry_validated") or validation["manifest_sha256"] != sha(directory / "manifest.json"):
                    errors.append("Missing complete geometry/hash validation: " + name)
            except (OSError, KeyError, ValueError) as exc:
                errors.append(f"Missing or invalid frozen dataset {name}: {exc}")
            if args.data_root:
                sys.path.insert(0, str(root / "src"))
                from cerefold.dataset import verify_bundle

                bundle = args.data_root / name
                try:
                    evidence = verify_bundle(bundle)
                    if evidence["manifest_sha256"] != sha(directory / "manifest.json"):
                        errors.append("Actual bundle differs from release catalog: " + name)
                    absolute = re.compile(r"(?<![:/\w])/(?:home|nas|work|opt|mnt|root|tmp|Users)/")
                    for path in bundle.rglob("*.json"):
                        if path.name == "manifest.json":
                            continue
                        if absolute.search(path.read_text()):
                            errors.append("Nonportable absolute path in bundle: " + str(path.relative_to(bundle)))
                except (OSError, KeyError, ValueError) as exc:
                    errors.append(f"Actual bundle validation failed for {name}: {exc}")

    output = {
        "ok": not errors,
        "scope": "source" if args.source_only else "source_and_dataset_inventories",
        "files_checked": len(files),
        "errors": errors,
    }
    print(json.dumps(output, indent=2))
    return 0 if output["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
