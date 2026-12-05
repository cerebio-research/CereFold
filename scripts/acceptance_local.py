#!/usr/bin/env python3
"""Resource-backed release checks; run with the control environment interpreter."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(os.environ.get("CEREFOLD_ROOT", Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(ROOT / "src"))
from cerefold.common import file_hash, write_json
from cerefold.cli import MODELS

CLI_BOOTSTRAP = (
    "import importlib,sys;sys.path.insert(0,sys.argv.pop(1));"
    "raise SystemExit(importlib.import_module(sys.argv.pop(1)).main())"
)


def snapshot(folder: Path) -> dict:
    return {
        str(p.relative_to(folder)): {"sha256": file_hash(p), "mtime_ns": p.stat().st_mtime_ns}
        for p in folder.rglob("*")
        if p.is_file() and p.suffix in (".cif", ".json")
    }


def run_checks(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    selected = os.environ.get("CUDA_VISIBLE_DEVICES")
    one = selected.split(",")[0] if selected else "0"
    base = [
        sys.executable, "-u", "-c", CLI_BOOTSTRAP, str(ROOT / "src"), "cerefold.cli",
        "run", "--config", str(args.config.resolve()), "--dataset", "foldbench_protein",
        "--complex-ids", args.complex_id,
    ]

    def command(folder, model, seeds, stage="all"):
        return [*base, "--model", model, "--seeds", seeds, "--stage", stage, "--output", str(folder)]

    def invoke(cmd, name, device=None, expected=0):
        env = dict(os.environ, CEREFOLD_ROOT=str(ROOT))
        if device is not None:
            env["CUDA_VISIBLE_DEVICES"] = device
        with (output / (name + ".log")).open("w") as log:
            result = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
        if result.returncode != expected:
            raise RuntimeError(f"{name}: exit {result.returncode}, expected {expected}; see its log")

    result = {
        "schema_version": 1,
        "physical_cuda_visible_devices": selected,
        "complex_id": args.complex_id,
        "checks": {},
    }
    if args.part in ("all", "reproducibility"):
        multi = output / "multi"
        single = output / "single"
        invoke(command(multi, "all", "42,66,101,2024,8888"), "multi")
        invoke(command(single, "all", "42"), "single", one)
        compared = {}
        for model in MODELS:
            a = multi / "predictions" / model / args.complex_id / "seed_42"
            b = single / "predictions" / model / args.complex_id / "seed_42"
            files = [p.relative_to(a) for p in (a / "predictions").iterdir() if p.is_file()]
            if not files or any(file_hash(a / p) != file_hash(b / p) for p in files):
                raise RuntimeError(f"{model}: single/multi GPU candidates differ")
            ra = json.loads((a / "receipt.json").read_text())["audit"]
            rb = json.loads((b / "receipt.json").read_text())["audit"]
            if ra != rb:
                raise RuntimeError(f"{model}: feature tensors or model-call audit differs")
            compared[model] = {"candidate_files": len(files), "byte_identical": True, "audit_identical": True}
        before = snapshot(multi / "predictions")
        invoke(command(multi, "all", "42,66,101,2024,8888"), "resume-complete", "")
        if snapshot(multi / "predictions") != before:
            raise RuntimeError("A completed resume rewrote prediction files")
        result["checks"]["single_multi_gpu"] = compared
        result["checks"]["completed_resume_without_gpu"] = True

    if args.part in ("all", "recovery"):
        folder = output / "recovery"
        cmd = command(folder, "mol-1-rsi", "42,66,101,2024,8888")
        env = dict(os.environ, CEREFOLD_ROOT=str(ROOT), CUDA_VISIBLE_DEVICES=one)
        with (output / "interrupt.log").open("w") as log:
            process = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 900
                while time.monotonic() < deadline:
                    state_file = folder / "tasks.json"
                    if state_file.is_file():
                        from collections import Counter
                        rows = json.loads(state_file.read_text())
                        counts = Counter(r["state"] for r in rows)
                        if counts.get("done") and sum(v for k, v in counts.items() if k != "done"):
                            process.send_signal(signal.SIGTERM)
                            break
                    if process.poll() is not None:
                        raise RuntimeError("Recovery workload exited before it could be interrupted")
                    time.sleep(0.2)
                else:
                    raise TimeoutError("No completed seed appeared within the recovery timeout")
                if process.wait(timeout=90) != 130:
                    raise RuntimeError("SIGTERM did not produce the resumable interruption exit code")
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=90)
        completed = {str(p.relative_to(folder)): file_hash(p) for p in folder.glob("predictions/**/receipt.json")}
        if not completed:
            raise RuntimeError("No completed seed was retained after interruption")
        invoke(cmd, "resume-interrupted")
        if any(file_hash(folder / p) != sha for p, sha in completed.items()):
            raise RuntimeError("An interrupted resume replaced a completed seed")
        if (folder / "error.json").exists() or not list((folder / "provenance/errors").glob("*.json")):
            raise RuntimeError("Recovery did not preserve error history and clear its active error")
        predictions = folder / "predictions"
        before = snapshot(predictions)
        damaged = next(predictions.glob("**/predictions/*.cif"))
        damaged.write_text(damaged.read_text() + "\n# acceptance corruption\n")
        invoke(cmd, "repair-corruption")
        after = snapshot(predictions)
        if {p: v["sha256"] for p, v in before.items()} != {p: v["sha256"] for p, v in after.items()}:
            raise RuntimeError("Repair did not recover identical prediction content")
        repaired_seed = damaged.parent.parent
        if any(v != after[p] for p, v in before.items() if not (predictions / p).is_relative_to(repaired_seed)):
            raise RuntimeError("Corruption repair rewrote another seed")
        original = file_hash(folder / "run.json")
        invoke(command(folder, "mol-1-rsi", "43"), "reject-changed-protocol", expected=1)
        if file_hash(folder / "run.json") != original:
            raise RuntimeError("Rejected protocol change rewrote the frozen run settings")
        result["checks"].update(
            sigterm_resume=True,
            corrupt_seed_repaired=True,
            completed_seeds_preserved=True,
            protocol_change_rejected=True,
        )
    write_json(output / "acceptance.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--complex-id", default="8woj-assembly1")
    parser.add_argument("--part", choices=("all", "reproducibility", "recovery"), default="all")
    run_checks(parser.parse_args())
