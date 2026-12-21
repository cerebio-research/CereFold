"""Model presets, checkpoint digests, and local configuration loading."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import yaml

from .cli import MODELS, release_root, env_root

BACKEND_ENV = {
    "mol-1-rsi": "cerefold-mol1",
    "protenix-v2-rsi": "cerefold-mol1",
}

BACKEND_DIR = {
    "mol-1-rsi": "mol-1-rsi",
    "protenix-v2-rsi": "protenix-v2-rsi",
}

MOL1_ACCELERATION_ENV = {
    "MOL_ACCEL": "safe",
    "MOL_ACCEL_FP32_PRODUCT": "tf32rn",
    "MOL_ACCEL_FP32_CUBLAS": "1",
    "MOL_ACCEL_LAYERNORM": "1",
    "MOL_ACCEL_FUSION": "1",
    "MOL_ACCEL_FP32_MATMUL": "1",
    "MOL_ACCEL_FP32_TRUNK": "1",
    "MOL_ACCEL_CUEQ_TILES": "1",
    "MOL_ACCEL_APB_TILES": "1",
    "MOL_ACCEL_OPM": "1",
    "MOL_ACCEL_APB": "1",
    "MOL_ACCEL_APB_PRODUCT": "tf32x3",
    "MOL_ACCEL_TRIATT_PRODUCT": "tf32x3",
    "MOL_ACCEL_GRAPH": "1",
    "MOL_ACCEL_GRAPH_RECLAIM": "1",
    "MOL_ACCEL_GRAPH_MAX_TOKENS": "1200",
    "MOL_ACCEL_DEADSKIP": "1",
    "MOL_ACCEL_BLOCK": "0",
    "MOL_ACCEL_VERIFY": "0",
    "MOL_ACCEL_GRAPH_VERIFY": "0",
    "MOL_ACCEL_GRAPH_VERIFY_EXACT": "0",
}

PRESETS = {
    "mol-1-rsi": {
        "mode": "diffusion",
        "n_step": 200,
        "n_cycle": 10,
        "use_template": True,
        "dtype": "fp32",
        "acceleration": "accelerated",
    },
    "protenix-v2-rsi": {
        "mode": "diffusion",
        "n_step": 200,
        "n_cycle": 10,
        "use_template": True,
        "dtype": "bf16",
        "acceleration": "accelerated",
    },
}

SAMPLING_DEFAULTS = {
    "sampler_mode": "edm",
    "fks_enable": False,
    "fks_strength": 4.0,
    "fks_ess_threshold": 0.6,
    "fks_reward_steps": [150, 175, 190],
    "fks_rejuvenation_scale": 0.0,
    "perturb_mode": "both",
    "perturb_scale": 0.1,
    "perturb_single_scale": 1.0,
    "perturb_pair_scale": 1.0,
    "perturb_t_min": 0.2,
    "perturb_t_max": 0.8,
}

SEEDS = [42, 66, 101, 2024, 8888]
MOL1_FOLDBENCH_SEEDS = [42, 2021, 333, 69, 1221]

CHECKPOINT_SHA256 = {
    "mol-1-rsi-v1": "b1eebcbdc9d0ee8532c58f3659ea6ca38eb700c750a61e4cfa5d255e13816690",
    "mol-1-rsi-v2": "729405891f55c668224b8f24474006260158b7aac154da1abf0a974ab8052e58",
}

MODEL_CHECKPOINT_SHA256 = {
    "mol-1-rsi": frozenset(CHECKPOINT_SHA256.values()),
}

DATASETS = (
    "foldbench_abag",
    "foldbench_protein",
    "foldbench_ligand",
    "cofold_arena",
    "af3_ab",
    "pxmeter_ab",
)


def default_seeds(dataset: str, models: list[str]) -> list[int] | dict[str, list[int]]:
    """Keep the shared list format unless the selected models use different seeds."""
    if dataset == "cofold_arena":
        return [42]
    if not dataset.startswith("foldbench_"):
        return SEEDS
    by_model = {m: MOL1_FOLDBENCH_SEEDS if m == "mol-1-rsi" else SEEDS for m in models}
    first = by_model[models[0]]
    return first if all(seeds == first for seeds in by_model.values()) else by_model


def seeds_for_model(seeds: list[int] | dict[str, list[int]], model: str) -> list[int]:
    return seeds[model] if isinstance(seeds, dict) else seeds


def load_config(path: Path) -> dict:
    path = path.resolve()
    config = yaml.safe_load(path.read_text())
    allowed = {
        "data_root",
        "weights_root",
        "cache_root",
        "envs_root",
        "cpu_workers",
        "threads_per_gpu",
        "assets",
        "tinyprot_cache",
    }
    if not isinstance(config, dict) or set(config) - allowed:
        raise ValueError("Unknown or invalid local configuration fields")

    def absolute(raw):
        value = Path(os.path.expandvars(str(raw))).expanduser()
        return str((path.parent / value).resolve())

    root = release_root()
    for key, default in [
        ("data_root", root / "data"),
        ("weights_root", root / "weights"),
        ("cache_root", root / ".cache"),
        ("envs_root", env_root(root)),
        ("tinyprot_cache", root / "weights/tinyprot"),
    ]:
        config[key] = absolute(config.get(key, default))

    assets = config.setdefault("assets", {})
    weights = Path(config["weights_root"])
    if set(assets) - set(MODELS):
        raise ValueError("Unknown model in assets")
    for model in MODELS:
        entry = assets.setdefault(model, {})
        if set(entry) - {"root", "checkpoint"}:
            raise ValueError(f"Unknown assets for {model}")
        default_root = weights / "mol1"
        default_ckpt = weights / ("protenix-v2.pt" if model == "protenix-v2-rsi" else "mol-1-rsi-v2.pt")
        entry["root"] = absolute(entry.get("root", default_root))
        entry["checkpoint"] = absolute(entry.get("checkpoint", default_ckpt))

    for key, default in [("cpu_workers", 8), ("threads_per_gpu", 4)]:
        config[key] = int(config.get(key, default))
        if config[key] < 1:
            raise ValueError(f"{key} must be positive")
    return config


def sampling_controls_enabled(sampling: dict | None) -> bool:
    if not sampling:
        return False
    mode = sampling.get("sampler_mode", "edm")
    sampler = sampling.get("sampler", sampling)
    return mode != "edm" or bool(sampler.get("fks_enable", False))


def resolve_sampling(
    *,
    sampler_mode: str = "edm",
    fks: bool = False,
    fks_strength: float = 4.0,
    fks_ess_threshold: float = 0.6,
    fks_reward_steps: str | list[int] | None = None,
    fks_rejuvenation_scale: float = 0.0,
    perturb_mode: str = "both",
    perturb_scale: float = 0.1,
    perturb_single_scale: float = 1.0,
    perturb_pair_scale: float = 1.0,
    perturb_t_min: float = 0.2,
    perturb_t_max: float = 0.8,
    n_step: int = 200,
    n_sample: int = 5,
) -> dict:
    if sampler_mode not in ("edm", "boltz_perturb"):
        raise ValueError("Sampler must be 'edm' or 'boltz_perturb'")
    if fks_reward_steps is None:
        reward_steps = sorted({max(1, round(n_step * fraction)) for fraction in (0.75, 0.875, 0.95)})
    elif isinstance(fks_reward_steps, str):
        parts = [item.strip() for item in fks_reward_steps.split(",") if item.strip()]
        if not parts:
            raise ValueError("FKS reward steps must be distinct 1-based diffusion step indices")
        try:
            reward_steps = [int(item) for item in parts]
        except ValueError as exc:
            raise ValueError("FKS reward steps must be distinct 1-based diffusion step indices") from exc
    else:
        reward_steps = list(fks_reward_steps)

    sampler = {
        "fks_enable": bool(fks),
        "fks_strength": float(fks_strength),
        "fks_ess_threshold": float(fks_ess_threshold),
        "fks_reward_steps": reward_steps,
        "fks_rejuvenation_scale": float(fks_rejuvenation_scale),
        "perturb_mode": str(perturb_mode),
        "perturb_scale": float(perturb_scale),
        "perturb_single_scale": float(perturb_single_scale),
        "perturb_pair_scale": float(perturb_pair_scale),
        "perturb_t_min": float(perturb_t_min),
        "perturb_t_max": float(perturb_t_max),
    }

    for key in (
        "fks_strength",
        "fks_rejuvenation_scale",
        "perturb_scale",
        "perturb_single_scale",
        "perturb_pair_scale",
    ):
        value = sampler[key]
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if sampler["fks_enable"]:
        if n_sample < 2 or sampler["fks_strength"] <= 0:
            raise ValueError("FKS needs at least two samples and positive strength")
        if not 0 < sampler["fks_ess_threshold"] <= 1:
            raise ValueError("FKS ESS threshold must be in (0, 1]")
        if (
            not reward_steps
            or len(set(reward_steps)) != len(reward_steps)
            or any(type(x) is not int or not 1 <= x <= n_step for x in reward_steps)
        ):
            raise ValueError("FKS reward steps must be distinct 1-based diffusion step indices")
    if sampler["perturb_mode"] not in ("single", "pair", "both"):
        raise ValueError("Perturbation mode must be single, pair or both")
    if not 0 <= sampler["perturb_t_min"] < sampler["perturb_t_max"] <= 1:
        raise ValueError("Perturbation window must satisfy 0 <= min < max <= 1")
    return {"sampler_mode": sampler_mode, "sampler": sampler}


def preset(
    model: str,
    *,
    mol_acceleration: str | None = None,
    sampling: dict | None = None,
    n_sample: int = 5,
) -> dict:
    spec = {
        **PRESETS[model],
        "use_msa": True,
        "msa_pair_as_unpair": True,
        "taxonomy_policy": "ncbi_taxid",
        "deterministic": True,
        "triangle_kernel": "cuequivariance",
    }
    if model in ("mol-1-rsi", "protenix-v2-rsi"):
        if mol_acceleration is not None:
            if mol_acceleration not in ("accelerated", "off"):
                raise ValueError("mol_acceleration must be 'accelerated' or 'off'")
            spec["acceleration"] = mol_acceleration
        resolved = (
            resolve_sampling(n_step=spec["n_step"], n_sample=n_sample)
            if sampling is None
            else resolve_sampling(
                sampler_mode=sampling.get("sampler_mode", "edm"),
                fks=sampling.get("sampler", sampling).get("fks_enable", False),
                fks_strength=sampling.get("sampler", sampling).get("fks_strength", 4.0),
                fks_ess_threshold=sampling.get("sampler", sampling).get("fks_ess_threshold", 0.6),
                fks_reward_steps=sampling.get("sampler", sampling).get("fks_reward_steps"),
                fks_rejuvenation_scale=sampling.get("sampler", sampling).get("fks_rejuvenation_scale", 0.0),
                perturb_mode=sampling.get("sampler", sampling).get("perturb_mode", "both"),
                perturb_scale=sampling.get("sampler", sampling).get("perturb_scale", 0.1),
                perturb_single_scale=sampling.get("sampler", sampling).get("perturb_single_scale", 1.0),
                perturb_pair_scale=sampling.get("sampler", sampling).get("perturb_pair_scale", 1.0),
                perturb_t_min=sampling.get("sampler", sampling).get("perturb_t_min", 0.2),
                perturb_t_max=sampling.get("sampler", sampling).get("perturb_t_max", 0.8),
                n_step=spec["n_step"],
                n_sample=n_sample,
            )
        )
        spec.update(resolved)
        if sampling_controls_enabled(resolved):
            spec["acceleration"] = "off"
    return json.loads(json.dumps(spec))
