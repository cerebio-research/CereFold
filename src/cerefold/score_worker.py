"""Native OST / tinyprot scoring with strict per-candidate coverage."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from .common import digest, file_hash, write_json


def execute_ost(model, reference, output, ligand):
    module = "cerefold.ost_ligand_runtime" if ligand else "cerefold.ost_runtime"
    source = str(Path(os.environ["CEREFOLD_ROOT"]) / "src")
    bootstrap = (
        "import runpy,sys;sys.path.insert(0,sys.argv.pop(1));"
        'runpy.run_module(sys.argv.pop(1),run_name="__main__")'
    )
    command = [
        sys.executable, "-c", bootstrap, source, module,
        "-m", str(model), "-r", str(reference), "-o", str(output), "--fault-tolerant",
    ]
    command += ["--lddt-pli", "--rmsd"] if ligand else ["--min-pep-length", "4", "--min-nuc-length", "4", "--dockq"]
    process = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if process.returncode or not output.is_file():
        raise RuntimeError(f"OST failed ({process.returncode}): {process.stdout[-6000:]}")
    value = json.loads(output.read_text())
    if value.get("status") != "SUCCESS":
        raise RuntimeError(f'OST did not succeed: {value.get("exception", value)}')
    return value


def score_one(job, context):
    folder = Path(context["folder"])
    cid = job["complex_id"]
    base = f"{cid}_{job['seed']}_{job['sample']}"
    detail = folder / "detail" / (base + ".json")
    receipt = folder / "detail" / (base + ".receipt.json")
    cache_key = digest({"job": job, "fingerprint": context["fingerprint"]})
    if detail.is_file() and receipt.is_file():
        old = json.loads(receipt.read_text())
        if old.get("cache_key") == cache_key and old.get("detail_sha256") == file_hash(detail):
            return old["rows"]
    reference = Path(context["reference"]) / (cid + ".cif")
    if context["dataset"] == "cofold_arena":
        from .tinyprot_score import score_abag_dockq

        value = score_abag_dockq(
            reference, Path(job["prediction_path"]), complex_id=cid, cif_cache_dir=folder / "tinyprot_cif" / base
        )
        if value["status"] != "ok" or value.get("dockq") is None:
            raise RuntimeError(f"Tinyprot failed for {base}: {value}")
        write_json(detail, value)
        rows = [
            {
                **{k: job[k] for k in ("complex_id", "seed", "sample", "ranking_score", "ptm", "iptm")},
                "chain1": "Ab",
                "chain2": "Ag",
                "dockq": float(value["dockq"]),
            }
        ]
    else:
        ligand = context["dataset"] == "foldbench_ligand"
        value = execute_ost(job["prediction_path"], reference, detail, ligand)
        sys.path.insert(0, str(Path(os.environ["CEREFOLD_ROOT"]) / "third_party/foldbench"))
        from evaluation.eval_by_ost import get_ligand_value, get_structure_value

        rows = []
        for interface in job["interfaces"]:
            a, b = interface["interface_chain_id_1"], interface["interface_chain_id_2"]
            row = {
                **{k: job[k] for k in ("complex_id", "seed", "sample", "ranking_score", "ptm", "iptm")},
                "chain1": a,
                "chain2": b,
            }
            if ligand:
                rmsd, lddt_lp, lddt_pli = get_ligand_value(str(detail), a, b)
                reasons = {}
                for field, metric in [("lrmsd", "rmsd"), ("lddt_pli", "lddt_pli")]:
                    score = rmsd if field == "lrmsd" else lddt_pli
                    if score is None:
                        evidence = [
                            reason
                            for name, reason in value.get(metric, {}).get("reference_ligand_unassigned_reason", {}).items()
                            if name.split(".")[0] == b
                        ]
                        if not evidence or any(
                            not isinstance(e, list) or not e or e[0] not in ("no_iso", "binding_site", "identity")
                            for e in evidence
                        ):
                            raise RuntimeError(f"Missing {field} without explicit unassignment: {base}/{b}")
                        reasons[metric] = evidence
                        row[field] = None if field == "lrmsd" else 0.0
                    elif not math.isfinite(float(score)) or score < 0 or (field != "lrmsd" and score > 1):
                        raise RuntimeError(f"Invalid ligand score: {base}/{field}")
                    else:
                        row[field] = float(score)
                if reasons:
                    row["unassigned_reasons"] = reasons
            else:
                dockq = get_structure_value(str(detail), a, b)[0]
                if dockq is None or not math.isfinite(float(dockq)) or not 0 <= dockq <= 1:
                    raise RuntimeError(f"Missing or invalid interface DockQ: {base}/{a}/{b}")
                row["dockq"] = float(dockq)
            rows.append(row)
    write_json(receipt, {"cache_key": cache_key, "detail_sha256": file_hash(detail), "rows": rows})
    return rows


def main():
    request_path = Path(sys.argv[1])
    request = json.loads(request_path.read_text())
    settings = request["settings"]
    folder = request_path.parent
    (folder / "detail").mkdir(exist_ok=True)
    reference = Path(settings["bundle"]) / "ground_truth"
    if settings["dataset"] in ("af3_ab", "pxmeter_ab"):
        from .reference_cif import normalize_reference_charges

        reference = normalize_reference_charges(reference, folder / "reference_cif", settings["complex_ids"])
    context = {
        "dataset": settings["dataset"],
        "reference": str(reference),
        "folder": str(folder),
        "fingerprint": settings["fingerprint"],
    }
    rows = []
    with ProcessPoolExecutor(max_workers=settings["local"]["cpu_workers"]) as pool:
        pending = [pool.submit(score_one, job, context) for job in request["jobs"]]
        for index, future in enumerate(as_completed(pending), 1):
            rows.extend(future.result())
            if index % 10 == 0 or index == len(pending):
                print(f"Scored {index}/{len(pending)} candidates", flush=True)
    rows.sort(key=lambda r: (r["complex_id"], r["chain1"], r["chain2"], r["seed"], r["sample"]))
    write_json(folder / "scores.json", {"schema_version": 1, "fingerprint": settings["fingerprint"], "rows": rows})
    fields = ["complex_id", "chain1", "chain2", "seed", "sample", "ranking_score", "ptm", "iptm"]
    fields += ["lrmsd", "lddt_pli"] if settings["dataset"] == "foldbench_ligand" else ["dockq"]
    with (folder / "scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
