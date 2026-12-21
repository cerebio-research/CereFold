"""Launch CPU scoring in the dedicated evaluation environment."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess

from .cli import release_root
from .common import write_json
from .config import seeds_for_model
from .predictions import candidates
from .runtime import BOOTSTRAP, child_environment


def evaluate(run_dir: Path, settings: dict, queue):
    targets = list(csv.DictReader((Path(settings["bundle"]) / "targets.csv").open()))
    by_id = {}
    for row in targets:
        by_id.setdefault(row["pdb_id"], []).append(row)
    for model in settings["models"]:
        seeds = seeds_for_model(settings["seeds"], model)
        states = queue.rows(model)
        if any(r["state"] not in ("done", "oom") for r in states):
            raise RuntimeError("Prediction is incomplete; scoring cannot produce a success rate")
        excluded = {r["complex_id"] for r in states if r["state"] == "oom"}
        jobs = []
        for cid in settings["complex_ids"]:
            if cid in excluded:
                continue
            for seed in seeds:
                for candidate in candidates(run_dir / "predictions" / model, cid, seed, settings["n_sample"]):
                    jobs.append({**candidate, "interfaces": by_id[cid]})
        folder = run_dir / "evaluation" / model
        folder.mkdir(parents=True, exist_ok=True)
        request = folder / "request.json"
        write_json(request, {"settings": settings, "model": model, "jobs": jobs})
        prefix, env = child_environment(settings["local"], "cerefold-eval")
        env["CUDA_VISIBLE_DEVICES"] = ""
        command = [
            str(prefix / "bin/python"),
            "-u",
            "-c",
            BOOTSTRAP,
            str(release_root() / "src"),
            "cerefold.score_worker",
            str(request),
        ]
        with (run_dir / "logs" / f"{model}-evaluation.log").open("a") as log:
            result = subprocess.run(command, env=env, cwd=release_root(), stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"{model}: evaluation failed; see logs/{model}-evaluation.log")
        score_path = folder / "scores.json"
        score = json.loads(score_path.read_text())
        expected = (
            sum(len(by_id[cid]) for cid in settings["complex_ids"] if cid not in excluded)
            * len(seeds)
            * settings["n_sample"]
        )
        if score["fingerprint"] != settings["fingerprint"] or len(score["rows"]) != expected:
            raise RuntimeError(f"{model}: score coverage mismatch")
        print(f"[{model}] scored {len(score['rows'])} candidate interfaces", flush=True)
