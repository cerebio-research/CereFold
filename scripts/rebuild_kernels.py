#!/usr/bin/env python3
"""Rebuild A100 kernels in a separate tree, preserving numerical reference bytes."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for data in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(data)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--test", action="store_true", help="Run the original byte and numerical gates on an A100")
    parser.add_argument("--verify-prebuilt", action="store_true", help="Test shipped kernels without rebuilding")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    core = root / "third_party/accel_upstream/common/opt_core/opt_core/kernels"
    triattn = core / "triattn/triattn_native/pkg/v11"
    trimul = core / "trimul/native/pkg/v5"
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Choose a new empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        TORCH_EXTENSIONS_DIR=str(output / "torch_extensions"),
        MAX_JOBS=os.environ.get("MAX_JOBS", "4"),
    )
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    report = {"python": sys.executable, "rebuild": not args.verify_prebuilt, "commands": []}

    def run(name, command, environment=None, cwd=None):
        with (output / (name + ".log")).open("w") as log:
            process = subprocess.run(command, env=environment or env, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
        report["commands"].append({"name": name, "argv": command, "exit_code": process.returncode})
        (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        if process.returncode:
            raise RuntimeError(f'{name} failed; see {output / (name + ".log")}')

    reference = {"triattn": sha(triattn / "testvectors/manifest.json"), "trimul": sha(trimul / "testvectors/manifest.json")}
    if not args.verify_prebuilt:
        if shutil.which("nvcc") is None:
            parser.error("nvcc is required; use the CUDA development image")
        shutil.copytree(triattn, output / "triattn", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copytree(trimul, output / "trimul", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        triattn, trimul = output / "triattn", output / "trimul"
        run("triattn-build", [sys.executable, str(triattn / "tools/build_prebuilt.py"), "--exts", "triattn_sm80_ext", "--no-loadcheck"])
        native_env = dict(env, PYTHONPATH=str(trimul / "python"))
        run("trimul-build", [sys.executable, "-m", "trimul_native.build", "--archs", "sm_80", "--units", "trimul_k1_sm80,trimul_k3_sm80", "--jobs", env["MAX_JOBS"]], native_env)
    if args.test or args.verify_prebuilt:
        import torch

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 0):
            parser.error("The arithmetic gates require an A100/sm80")
        report.update(torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name())
        tri_env = dict(env, TRIATTN_PKG_PREBUILT="always")
        run("triattn-gate", [sys.executable, str(triattn / "test_pkg.py"), "--json", str(output / "triattn-gate.json")], tri_env)
        native_env = dict(env, PYTHONPATH=str(trimul / "python"))
        command = [sys.executable, "-m", "trimul_native.vectors", "replay", "--which", "gate"]
        if not args.verify_prebuilt:
            command += ["--ignore-build"]
        run("trimul-gate", command, native_env)
    for name, folder in [("triattn", triattn), ("trimul", trimul)]:
        if sha(folder / "testvectors/manifest.json") != reference[name]:
            raise RuntimeError("Reference numerical vectors changed during verification")
    report.update(state="complete", reference_manifests_sha256=reference, numerical_gates_run=bool(args.test or args.verify_prebuilt))
    (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
