"""Coverage-gated benchmark summaries and a compact human-readable report."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import random

from .common import now, write_json
from .config import seeds_for_model


def select_candidates(rows, ligand=False, arena=False):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["complex_id"], row["chain1"], row["chain2"])].append(row)
    selected = []
    for key, items in sorted(groups.items()):
        confidence = lambda r: 0.8 * r["iptm"] + 0.2 * r["ptm"] if arena else r["ranking_score"]
        rank = min(items, key=lambda r: (-confidence(r), r["seed"], r["sample"]))
        if ligand:
            best = min(items, key=lambda r: (math.inf if r["lrmsd"] is None else r["lrmsd"], r["seed"], r["sample"]))
            success = lambda r: r["lrmsd"] is not None and r["lrmsd"] < 2 and r["lddt_pli"] > 0.8
        else:
            best = min(items, key=lambda r: (-r["dockq"], r["seed"], r["sample"]))
            success = lambda r: r["dockq"] >= 0.23
        selected.append(
            {
                "complex_id": key[0],
                "chain1": key[1],
                "chain2": key[2],
                "rank": rank,
                "best": best,
                "rank_success": success(rank),
                "best_success": success(best),
            }
        )
    return selected


def arena_rates(values):
    if not values:
        return {key: None for key in ("mean_dockq", "acceptable_rate", "medium_rate", "high_rate")}
    return {
        "mean_dockq": sum(values) / len(values),
        **{
            name + "_rate": sum(v >= threshold for v in values) / len(values)
            for name, threshold in [("acceptable", 0.23), ("medium", 0.49), ("high", 0.8)]
        },
    }


def arena_statistics(selected):
    values = [r["rank"]["dockq"] for r in selected]
    rates = arena_rates(values)
    bins = Counter("incorrect" if v < 0.23 else "acceptable" if v < 0.49 else "medium" if v < 0.8 else "high" for v in values)
    buckets = {key: [] for key in rates}
    rng = random.Random(20260731)
    if values:
        for _ in range(1000):
            sample = [values[rng.randrange(len(values))] for _ in values]
            for key, value in arena_rates(sample).items():
                buckets[key].append(value)

    def quantile(vals, q):
        vals = sorted(vals)
        position = (len(vals) - 1) * q
        lo = int(position)
        hi = math.ceil(position)
        return vals[lo] + (vals[hi] - vals[lo]) * (position - lo)

    return {
        **rates,
        "quality_bins": {k: bins[k] for k in ("incorrect", "acceptable", "medium", "high")},
        "bootstrap": {
            "unit": "target",
            "resamples": 1000,
            "seed": 20260731,
            "ci95": {k: [quantile(v, 0.025), quantile(v, 0.975)] if v else None for k, v in buckets.items()},
        },
    }


def metrics(rows, dataset):
    selected = select_candidates(rows, ligand=dataset == "foldbench_ligand", arena=dataset == "cofold_arena")
    n = len(selected)
    rank = sum(r["rank_success"] for r in selected)
    best = sum(r["best_success"] for r in selected)
    result = {
        "unit": "target" if dataset == "cofold_arena" else "interface",
        "count": n,
        "rank_successes": rank,
        "rank_success_rate": rank / n if n else None,
        "best_successes": best,
        "best_success_rate": best / n if n else None,
    }
    if dataset == "cofold_arena":
        result["cofold_arena"] = arena_statistics(selected)
        result["aggregation"] = (
            "Arena panel/tinyprot scoring with precomputed paired/unpaired MSA and model-specific cycles; "
            "differs from official leaderboard inference settings"
        )
    if dataset in ("af3_ab", "pxmeter_ab"):
        result["aggregation"] = "unweighted FoldBench-style interfaces; not the official cluster-weighted score"
    return result, selected


def validated_scores(run_dir, settings, model, excluded, targets):
    value = json.loads((run_dir / "evaluation" / model / "scores.json").read_text())
    if value["fingerprint"] != settings["fingerprint"]:
        raise ValueError("Scoring fingerprint differs from run")
    seeds = seeds_for_model(settings["seeds"], model)
    expected = {
        (r["pdb_id"], r["interface_chain_id_1"], r["interface_chain_id_2"], seed, sample)
        for r in targets
        if r["pdb_id"] in settings["complex_ids"] and r["pdb_id"] not in excluded
        for seed in seeds
        for sample in range(settings["n_sample"])
    }
    if settings["dataset"] == "cofold_arena":
        expected = {
            (cid, "Ab", "Ag", seed, sample)
            for cid in settings["complex_ids"]
            if cid not in excluded
            for seed in seeds
            for sample in range(settings["n_sample"])
        }
    actual = [(r["complex_id"], r["chain1"], r["chain2"], r["seed"], r["sample"]) for r in value["rows"]]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("Candidate/interface score coverage is incomplete or duplicated")
    return value["rows"]


def summarize(run_dir, settings, queue, error=None, requested_stage="all"):
    rows = queue.rows()
    targets = list(csv.DictReader((Path(settings["bundle"]) / "targets.csv").open()))
    summary = {
        "schema_version": 1,
        "dataset": settings["dataset"],
        "created_at": settings["created_at"],
        "updated_at": now(),
        "fingerprint": settings["fingerprint"],
        "subset": settings["subset"],
        "standard_sampling": settings["standard_sampling"],
        "seeds": settings["seeds"],
        "samples_per_seed": settings["n_sample"],
        "full_dataset_complexes": settings["full_dataset_complexes"],
        "protocol_exclusions": settings.get("protocol_exclusions", []),
        "selected_complexes": len(settings["complex_ids"]),
        "task_counts": dict(Counter(r["state"] for r in rows)),
        "status": "incomplete",
        "models": {},
    }
    if error:
        summary["error"] = error
    prediction_complete = bool(rows) and all(r["state"] in ("done", "oom") for r in rows)
    exclusions = {
        model: sorted({r["complex_id"] for r in rows if r["model"] == model and r["state"] == "oom"})
        for model in settings["models"]
    }
    scores = {}
    for model in settings["models"]:
        states = [r for r in rows if r["model"] == model]
        summary["models"][model] = {
            "tasks": dict(Counter(r["state"] for r in states)),
            "oom_excluded_complexes": exclusions[model],
            "eligible_complexes": len(settings["complex_ids"]) - len(exclusions[model]),
            "preset": settings["presets"][model],
        }
    if prediction_complete and not error:
        summary["status"] = "predictions_complete"
        try:
            scores = {
                model: validated_scores(run_dir, settings, model, set(exclusions[model]), targets)
                for model in settings["models"]
            }
        except (OSError, ValueError, KeyError) as exc:
            if requested_stage != "predict":
                summary["score_error"] = str(exc)
                summary["status"] = "incomplete"
        else:
            summary["status"] = "complete"
            for model, score_rows in scores.items():
                result, selected = metrics(score_rows, settings["dataset"])
                summary["models"][model]["metrics"] = result
                write_json(run_dir / "evaluation" / model / "selected.json", selected)
            if len(scores) > 1:
                common_excluded = set().union(*(set(v) for v in exclusions.values()))
                summary["common_comparison"] = {
                    "excluded_complexes": sorted(common_excluded),
                    "models": {
                        model: metrics([r for r in rs if r["complex_id"] not in common_excluded], settings["dataset"])[0]
                        for model, rs in scores.items()
                    },
                }
    write_json(run_dir / "summary.json", summary)
    lines = [
        "# CereFold benchmark report",
        "",
        f"Dataset: `{settings['dataset']}` · Status: **{summary['status']}**",
        "",
        f"Selected complexes: {len(settings['complex_ids'])}/{settings['full_dataset_complexes']}; "
        f"seeds: {settings['seeds']}; samples per seed: {settings['n_sample']}.",
        "",
    ]
    if settings["subset"] or not settings["standard_sampling"]:
        lines += ["This is a subset or uses nonstandard sampling. It is not a full benchmark result.", ""]
    if settings["dataset"] in ("af3_ab", "pxmeter_ab"):
        lines += ["Metrics use unweighted FoldBench-style interfaces, not official cluster-weighted benchmark scores.", ""]
    if settings["dataset"] == "cofold_arena":
        lines += [
            "The Arena panel and tinyprot metric use precomputed paired/unpaired MSA/templates and model-specific cycles, "
            "which differ from official Arena inference settings.",
            "",
        ]
    for exclusion in settings.get("protocol_exclusions", []):
        lines += [f"Protocol exclusion (all models): `{exclusion['complex_id']}` — {exclusion['reason']}", ""]
    if summary["status"] == "complete":
        lines += [
            "| Model | Eligible complexes | Interfaces / targets | Rank | Best | OOM complexes |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]

        def rate(value):
            return "N/A" if value is None else f"{value:.2%}"

        for model, result in summary["models"].items():
            m = result["metrics"]
            lines.append(
                f"| {model} | {result['eligible_complexes']} | {m['count']} | "
                f"{m['rank_successes']} ({rate(m['rank_success_rate'])}) | "
                f"{m['best_successes']} ({rate(m['best_success_rate'])}) | {len(exclusions[model])} |"
            )
        lines += [
            "",
            "Rank selects the highest confidence candidate. Best selects maximum DockQ, or minimum ligand RMSD before applying the joint ligand success threshold.",
            "",
        ]
        if settings["dataset"] == "cofold_arena":
            lines += [
                "Arena TOP-1 uses 0.8 × ipTM + 0.2 × pTM. Target-level DockQ, quality bins, and bootstrap intervals are in `summary.json`.",
                "",
            ]
    else:
        lines += ["Formal success rates are withheld until every eligible candidate has valid scores.", ""]
    for model, excluded in exclusions.items():
        if excluded:
            lines.append(f"- {model} whole-complex CUDA OOM exclusions: {', '.join(excluded)}.")
    if error or summary.get("score_error"):
        lines += ["", f"Error: {error or summary['score_error']}", ""]
    lines += [
        "",
        "Reproducibility: `run.json`, `provenance/`, task state, and per-seed receipts. "
        "Raw predictions are retained, including outputs from subsequently excluded OOM complexes.",
        "",
        f"Run fingerprint: `{settings['fingerprint']}`.",
        "",
    ]
    (run_dir / "REPORT.md").write_text("\n".join(lines))
    return summary
