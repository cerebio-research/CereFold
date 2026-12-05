#!/usr/bin/env python3
"""Verify offline CCD/tinyprot resources and optionally the model checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-root", type=Path, required=True)
    parser.add_argument("--checkpoints", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from cerefold.config import CHECKPOINT_SHA256

    expected = json.loads((root / "resources/offline-resources.manifest.json").read_text())["files"]
    if args.checkpoints:
        expected.update({f"{name}.pt": {"sha256": digest} for name, digest in CHECKPOINT_SHA256.items()})
    errors = []
    for name, record in expected.items():
        path = args.weights_root / name
        if not path.is_file():
            errors.append("Missing: " + name)
        elif ("bytes" in record and path.stat().st_size != record["bytes"]) or sha(path) != record["sha256"]:
            errors.append("Checksum mismatch: " + name)
    print(json.dumps({"ok": not errors, "files_checked": len(expected), "errors": errors}, indent=2))
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
