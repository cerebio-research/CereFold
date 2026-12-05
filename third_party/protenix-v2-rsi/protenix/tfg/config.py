import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping
import torch
from protenix.tfg import potentials

class Schedule:

    def __call__(self, t: float) -> float:
        raise NotImplementedError

@dataclass(frozen=True)
class Constant(Schedule):
    value: float

    def __call__(self, t: float) -> float:
        return float(self.value)

@dataclass(frozen=True)
class ExponentialInterpolation(Schedule):
    start: float
    end: float
    alpha: float = 0.0

    def __call__(self, t: float) -> float:
        if self.alpha == 0.0:
            return float(self.start + (self.end - self.start) * t)
        num = math.exp(self.alpha * t) - 1.0
        den = math.exp(self.alpha) - 1.0
        return float(self.start + (self.end - self.start) * (num / den))

def schedule_from_cfg(obj: Any) -> Schedule:
    if isinstance(obj, Schedule):
        return obj
    if isinstance(obj, (int, float)):
        return Constant(float(obj))
    if isinstance(obj, Mapping):
        cfg = dict(obj)
        if 'type' not in cfg:
            raise KeyError("Schedule config must contain key 'type'. Examples: {'type': 'const', 'value': 1.0}")
        t = str(cfg['type']).lower()
        if t == 'const':
            return Constant(float(cfg['value']))
        if t == 'exp_interpolation':
            return ExponentialInterpolation(start=float(cfg['start']), end=float(cfg['end']), alpha=float(cfg.get('alpha', 0.0)))
        raise ValueError(f'Unknown schedule type: {t}')
    raise TypeError(f'Unsupported schedule config type: {type(obj)}')
_REQUIRED_FEATURES: dict[str, set[str]] = {'PairwiseDistancePotential': {'pairwise_distance_index', 'pairwise_distance_is_bond', 'pairwise_distance_is_angle', 'pairwise_distance_upper_bound', 'pairwise_distance_lower_bound', 'ref_element'}, 'InterchainBondPotential': {'interchain_bond_index'}, 'VinaStericPotential': {'asym_id', 'atom_to_token_idx', 'ref_element', 'interchain_bond_index'}, 'SymmetricChainPotential': {'asym_id', 'atom_to_token_idx', 'symmetric_chain_index'}, 'StereoBondPotential': {'stereo_bond_index', 'stereo_bond_orientation'}, 'ChiralAtomPotential': {'chiral_index', 'chiral_orientation', 'asym_id', 'atom_to_token_idx'}, 'PlanarImproperPotential': {'planar_improper_index', 'planar_improper_is_carbonyl'}, 'LinearBondPotential': {'linear_triple_bond_index'}, 'ExperimentalTorsionPotential': {'experimental_torsion_index', 'experimental_torsion_force_constant', 'experimental_torsion_sign'}}

@dataclass
class Term:
    name: str
    interval: int
    weight: Schedule
    param_templates: dict[str, Any]
    _potential: Any
    enable_projection: bool = True

    def required_features(self) -> set[str]:
        return set(_REQUIRED_FEATURES.get(self.name, set()))

    def active(self, step_i: int) -> bool:
        return self.interval > 0 and step_i % self.interval == 0

    def _params_at(self, t: float) -> dict[str, Any]:
        out = {}
        for (k, v) in self.param_templates.items():
            out[k] = v(t) if isinstance(v, Schedule) else v
        return out

    def energy(self, coords: torch.Tensor, feats: Mapping[str, Any], t: float) -> torch.Tensor:
        w = float(self.weight(t))
        if w == 0.0:
            return torch.zeros(coords.shape[:-2], device=coords.device, dtype=coords.dtype)
        e = self._potential.energy(coords, feats, self._params_at(t))
        return e * w

    def energy_and_grad(self, coords: torch.Tensor, feats: Mapping[str, Any], t: float) -> tuple[torch.Tensor, torch.Tensor]:
        w = float(self.weight(t))
        if w == 0.0:
            zero_e = torch.zeros(coords.shape[:-2], device=coords.device, dtype=coords.dtype)
            return (zero_e, torch.zeros_like(coords))
        (e, g) = self._potential.energy_and_grad(coords, feats, self._params_at(t))
        return (e * w, g * w)

    def project(self, coords: torch.Tensor, feats: Mapping[str, Any], t: float) -> torch.Tensor:
        if not hasattr(self._potential, 'project'):
            return torch.zeros_like(coords)
        return self._potential.project(coords, feats, self._params_at(t))

def _build_terms(term_cfg: Mapping[str, Any] | None) -> list[Term]:
    terms = []
    if term_cfg is None:
        return terms
    if not isinstance(term_cfg, Mapping):
        raise TypeError(f'terms must be a mapping of term_name -> term_config, got {type(term_cfg)}')
    items = term_cfg.items()
    for (name, raw) in items:
        if raw is None:
            raw = {}
        raw = dict(raw)
        interval = int(raw.pop('interval', 1))
        weight_cfg = raw.pop('weight', 0.0)
        enable_projection = bool(raw.pop('enable_projection', True))
        weight = schedule_from_cfg(weight_cfg)
        param_templates = {}
        for (k, v) in raw.items():
            if isinstance(v, dict) and 'type' in v:
                try:
                    param_templates[k] = schedule_from_cfg(v)
                    continue
                except Exception:
                    pass
            param_templates[k] = v
        if name not in potentials.CLASS_REGISTRY:
            raise KeyError(f"Unknown potential '{name}'. Available: {sorted(potentials.CLASS_REGISTRY.keys())}")
        pot_cls = potentials.CLASS_REGISTRY[name]
        pot = pot_cls()
        terms.append(Term(name=name, interval=interval, weight=weight, param_templates=param_templates, _potential=pot, enable_projection=enable_projection))
    return terms

def validate_features(feats: Mapping[str, Any], terms: Iterable[Term]) -> None:
    missing: dict[str, list[str]] = {}
    for term in terms:
        need = term.required_features()
        if not need:
            continue
        miss = [k for k in need if k not in feats]
        if miss:
            missing[term.name] = miss
    if missing:
        lines = ['TFG is missing required input features:']
        for (name, miss) in missing.items():
            lines.append(f'- {name}: {miss}')
        raise KeyError('\n'.join(lines))

@dataclass(frozen=True)
class TFGConfig:
    enable: bool
    rho: float
    mu: float
    eps_std: float
    eps_batch: int
    outer_steps: int
    inner_steps: int
    projection_outer_steps: int
    projection_inner_steps: int
    terms: tuple[Term, ...]
    log_last_step_energy: bool = False

def parse_tfg_config(guidance_cfg: Mapping[str, Any] | None) -> TFGConfig:
    if guidance_cfg is None:
        return TFGConfig(enable=False, rho=0.0, mu=0.0, eps_std=0.0, eps_batch=1, outer_steps=1, inner_steps=0, projection_outer_steps=0, projection_inner_steps=0, terms=())
    cfg = dict(guidance_cfg)
    allowed_top = {'enable', 'rho', 'mu', 'mc', 'steps', 'terms', 'log_last_step_energy'}
    extra = set(cfg.keys()) - allowed_top
    if extra:
        raise KeyError(f'Unsupported keys in TFG config: {sorted(extra)}')
    enable = bool(cfg.get('enable', False))
    rho = float(cfg.get('rho', 0.0))
    mu = float(cfg.get('mu', 0.0))
    mc = dict(cfg.get('mc', {}))
    eps_std = float(mc.get('std', 0.0))
    eps_batch = int(mc.get('batch', 1))
    eps_batch = max(1, eps_batch)
    steps = dict(cfg.get('steps', {}))
    outer_steps = max(1, int(steps.get('tfg_outer', 1)))
    inner_steps = max(0, int(steps.get('tfg_inner', 10)))
    projection_outer_steps = max(0, int(steps.get('projection_outer', 2)))
    projection_inner_steps = max(0, int(steps.get('projection_inner', 10)))
    term_cfg = cfg.get('terms', {})
    terms = tuple(_build_terms(term_cfg))
    if enable and len(terms) == 0:
        raise ValueError('TFG is enabled but no terms are configured')
    return TFGConfig(enable=enable, rho=rho, mu=mu, eps_std=eps_std, eps_batch=eps_batch, outer_steps=outer_steps, inner_steps=inner_steps, projection_inner_steps=projection_inner_steps, projection_outer_steps=projection_outer_steps, terms=terms, log_last_step_energy=bool(cfg.get('log_last_step_energy', False)))
