"""Environment checks, standalone inference, and benchmark orchestration CLI."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

MODELS = ("mol-1-rsi", "protenix-v2-rsi")
ENVS = ("cerefold-control", "cerefold-mol1", "cerefold-eval")


def release_root() -> Path:
    explicit = os.environ.get("CEREFOLD_ROOT")
    if explicit:
        return Path(explicit).resolve()
    marker = Path(sys.prefix) / "cerefold-root.txt"
    if marker.is_file():
        return Path(marker.read_text().strip()).resolve()
    raise RuntimeError("Set CEREFOLD_ROOT to the CereFold repository root")


def env_root(root: Path) -> Path:
    marker = Path(sys.prefix) / "cerefold-envs.txt"
    default = marker.read_text().strip() if marker.is_file() else root / ".conda/envs"
    return Path(os.environ.get("CEREFOLD_ENVS_DIR", default)).resolve()


def isolated_env(prefix: Path, root: Path) -> dict[str, str]:
    env = dict(os.environ)
    for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE"):
        env.pop(key, None)
    env.update(
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        CEREFOLD_ROOT=str(root),
        CONDA_PREFIX=str(prefix),
        PATH=str(prefix / "bin") + os.pathsep + env.get("PATH", ""),
        LAYERNORM_TYPE="torch",
    )
    return env


PROBE = r'''
import importlib, importlib.metadata as md, inspect, json, os, pathlib, sys
name, root, gpu, expected = sys.argv[1:]
root = pathlib.Path(root)
out = {"environment": name, "python": sys.version.split()[0], "prefix": sys.prefix}
if name == "cerefold-control":
    import yaml
    out["PyYAML"] = md.version("PyYAML")
elif name == "cerefold-eval":
    from ost import io, mol
    from tinyprot.metrics import dockQ
    import numpy, pandas, scipy, lmdb, rustworkx, ost
    assert pathlib.Path(ost.__file__).resolve().is_relative_to(pathlib.Path(sys.prefix))
    metadata = list((pathlib.Path(sys.prefix) / "conda-meta").glob("openstructure-*.json"))
    assert len(metadata) == 1, metadata
    out["openstructure"] = json.loads(metadata[0].read_text())["version"]
else:
    import torch
    import numpy, pandas, scipy, rdkit, biotite, ml_collections, optree
    assert (root / "third_party/accel_upstream/common/opt_core/opt_core").is_dir()
    if name == "cerefold-mol1":
        wanted = root / "third_party/mol-1-rsi"
        import mol
        source = pathlib.Path(mol.__file__).resolve()
        assert source.is_relative_to(wanted), (source, wanted)
        import mol.runner.inference as runner_mod
        assert pathlib.Path(runner_mod.__file__).resolve().is_relative_to(wanted)
        import mol.acceleration as accel_mod
        assert pathlib.Path(accel_mod.__file__).resolve().is_relative_to(wanted)
        import runtime.mol_feature_runtime as feat_rt
        assert pathlib.Path(feat_rt.__file__).resolve().is_relative_to(wanted)
    else:
        raise ValueError(f"Unknown environment: {name}")
    for distribution in ("cuequivariance-torch", "cuequivariance-ops-cu12", "cuequivariance-ops-torch-cu12"):
        md.version(distribution)
    assert importlib.util.find_spec("cuequivariance_ops_torch") is not None
    out.update(
        torch=torch.__version__,
        cuda=torch.version.cuda,
        source=str(source),
        numpy=numpy.__version__,
        cuequivariance_torch=md.version("cuequivariance-torch"),
    )
    if gpu == "true":
        import cuequivariance_torch, cuequivariance_ops_torch
        if name == "cerefold-mol1":
            from cuequivariance_ops_torch.fused_layer_norm_torch import layer_norm_transpose
            from cuequivariance_ops_torch.gated_gemm_torch import (
                fused_sigmoid_gated_dual_gemm,
                fused_sigmoid_gated_dual_gemm_dual_x,
            )
            from cuequivariance_ops.triton.utils import Precision
            from cuequivariance_ops.triton import fused_sigmoid_gated_dual_gemm_forward_kernel
        out["native_cuda_extension"] = "loaded"
        assert torch.cuda.is_available(), "CUDA is unavailable"
        count = torch.cuda.device_count()
        if expected:
            assert count == int(expected), (count, expected)
        devices = []
        for index in range(count):
            with torch.cuda.device(index):
                value = torch.ones((32, 32), device="cuda", dtype=torch.bfloat16)
                assert (value @ value).float().sum().item() == 32768
                capability = torch.cuda.get_device_capability(index)
                assert capability == (8, 0), "Accelerated kernels require A100/sm80"
                devices.append({"index": index, "name": torch.cuda.get_device_name(index), "capability": capability})
        out["devices"] = devices
print("CEREFOLD_PROBE=" + json.dumps(out))
'''


def doctor(args: argparse.Namespace) -> int:
    from .config import BACKEND_ENV

    root = release_root()
    envs = env_root(root)
    if args.model == "all":
        selected = ENVS
    else:
        selected = ("cerefold-control", BACKEND_ENV[args.model], "cerefold-eval")

    def check(name: str) -> dict:
        prefix = envs / name
        python = prefix / "bin/python"
        if not python.is_file():
            return {"environment": name, "ok": False, "error": f"Missing interpreter: {python}"}
        environment = isolated_env(prefix, root)
        if args.cpu:
            environment["CUDA_VISIBLE_DEVICES"] = ""
        result = subprocess.run(
            [
                str(python),
                "-c",
                PROBE,
                name,
                str(root),
                str(not args.cpu).lower(),
                str(args.expected_gpus) if args.expected_gpus is not None else "",
            ],
            env=environment,
            cwd=root,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        lines = result.stdout.splitlines()
        if result.returncode == 0:
            evidence = next(
                (line.partition("=")[2] for line in reversed(lines) if line.startswith("CEREFOLD_PROBE=")),
                None,
            )
            if evidence is not None:
                return {**json.loads(evidence), "ok": True}
        return {
            "environment": name,
            "ok": False,
            "exit_code": result.returncode,
            "error": result.stdout[-12000:],
        }

    with ThreadPoolExecutor(max_workers=len(selected)) as pool:
        checks = list(pool.map(check, selected))
    report = {
        "schema_version": 1,
        "mode": "cpu" if args.cpu else "gpu",
        "ok": all(c["ok"] for c in checks),
        "checks": checks,
    }
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(rendered)
        temporary.replace(target)
    print(rendered, end="")
    return 0 if report["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    from .config import BACKEND_DIR, BACKEND_ENV, DATASETS

    parser = argparse.ArgumentParser(prog="cerefold")
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser("doctor", help="Check isolated environments and visible GPUs")
    check.add_argument("--cpu", action="store_true", help="Check imports without requiring a GPU")
    check.add_argument("--model", choices=("all", *MODELS), default="all")
    check.add_argument("--expected-gpus", type=int)
    check.add_argument("--output", type=Path)

    infer = commands.add_parser("infer", help="Run direct inference via a model backend's infer.py")
    infer.add_argument("--model", choices=MODELS, required=True)
    infer.add_argument("arguments", nargs=argparse.REMAINDER)

    run = commands.add_parser("run", help="Run or resume multi-GPU benchmark inference, CPU scoring, and reports")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--dataset", choices=DATASETS, required=True)
    run.add_argument("--model", choices=("all", *MODELS), default="mol-1-rsi")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--seeds", help="Comma-separated uint32 seeds overriding the defaults for all selected models")
    run.add_argument("--samples", type=int, default=5)
    run.add_argument("--limit", type=int)
    run.add_argument("--complex-ids", help="Comma-separated subset, explicitly marked in the report")
    run.add_argument("--stage", choices=("all", "predict", "evaluate", "summarize"), default="all")
    run.add_argument(
        "--mol-acceleration",
        choices=("accelerated", "off"),
        default="accelerated",
        help="Acceleration mode for mol-1-rsi (default: accelerated; automatically disabled when --fks or --sampler boltz_perturb is set)",
    )
    run.add_argument("--sampler", choices=("edm", "boltz_perturb"), default="edm", help="Diffusion sampler mode (default: edm)")
    run.add_argument("--fks", action="store_true", help="Enable Feynman-Kac Steering (requires --samples >= 2 and multi-chain targets)")
    run.add_argument("--fks-strength", type=float, default=4.0)
    run.add_argument("--fks-ess-threshold", type=float, default=0.6)
    run.add_argument("--fks-reward-steps", help="Comma-separated 1-based diffusion steps for FKS reward; defaults to 150,175,190")
    run.add_argument("--fks-rejuvenation-scale", type=float, default=0.0)
    run.add_argument("--perturb-mode", choices=("single", "pair", "both"), default="both")
    run.add_argument("--perturb-scale", type=float, default=0.1)
    run.add_argument("--perturb-single-scale", type=float, default=1.0)
    run.add_argument("--perturb-pair-scale", type=float, default=1.0)
    run.add_argument("--perturb-t-min", type=float, default=0.2)
    run.add_argument("--perturb-t-max", type=float, default=0.8)

    dataset = commands.add_parser("dataset", help="Verify or package a portable dataset bundle")
    ds = dataset.add_subparsers(dest="dataset_command", required=True)
    verify = ds.add_parser("verify")
    verify.add_argument("bundle", type=Path)
    verify.add_argument("--geometry", action="store_true", help="Also parse template coordinates (requires a model env)")
    pack = ds.add_parser("pack")
    pack.add_argument("bundle", type=Path)
    pack.add_argument("--output", type=Path, required=True)

    status = commands.add_parser("status", help="Print durable task progress")
    status.add_argument("--output", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "doctor":
        return doctor(args)
    if args.command == "run":
        from .runtime import run as execute

        try:
            return execute(args)
        except KeyboardInterrupt:
            print("cerefold: interrupted; repeat the same command to resume", file=sys.stderr)
            return 130
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"cerefold: {exc}", file=sys.stderr)
            return 1
    if args.command == "dataset":
        from .dataset import verify_bundle, pack_bundle

        result = (
            verify_bundle(args.bundle, geometry=args.geometry)
            if args.dataset_command == "verify"
            else pack_bundle(args.bundle, args.output)
        )
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "status":
        from collections import Counter
        from .queue import Queue

        state_file = args.output / "tasks.json"
        if not state_file.is_file():
            parser.error("No task state file in this output directory")
        rows = Queue(state_file).rows()
        print(
            json.dumps(
                {m: dict(Counter(r["state"] for r in rows if r["model"] == m)) for m in sorted({r["model"] for r in rows})},
                indent=2,
            )
        )
        return 0

    root = release_root()
    prefix = env_root(root) / BACKEND_ENV[args.model]
    backend_dir = root / "third_party" / BACKEND_DIR[args.model]
    arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    python = prefix / "bin/python"
    os.chdir(backend_dir)
    os.execve(
        python,
        [str(python), str(backend_dir / "infer.py"), "--model", args.model, *arguments],
        isolated_env(prefix, root),
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
