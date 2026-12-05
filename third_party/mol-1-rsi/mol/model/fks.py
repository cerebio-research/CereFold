from __future__ import annotations
from typing import Optional
import torch


def difference_log_potential(reward: torch.Tensor, previous: Optional[torch.Tensor], strength: float) -> torch.Tensor:
    reward = reward.float()
    if not torch.isfinite(reward).all():
        raise FloatingPointError('FKS reward contains NaN or Inf')
    if previous is None:
        delta = reward - reward.mean(dim=-1, keepdim=True)
    else:
        if previous.shape != reward.shape:
            raise ValueError('FKS previous reward does not match particle shape')
        delta = reward - previous.float()
    out = float(strength) * delta
    if not torch.isfinite(out).all():
        raise FloatingPointError('FKS log potential contains NaN or Inf')
    return out


def effective_sample_size(log_weight: torch.Tensor) -> torch.Tensor:
    lw = log_weight.float()
    if not torch.isfinite(lw).all():
        raise FloatingPointError('FKS log weight contains NaN or Inf')
    weights = torch.softmax(lw - lw.amax(dim=-1, keepdim=True), dim=-1)
    return 1.0 / weights.square().sum(dim=-1).clamp_min(1e-12)


def systematic_resample(log_weight: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    lw = log_weight.float()
    weights = torch.softmax(lw - lw.amax(dim=-1, keepdim=True), dim=-1)
    count = weights.shape[-1]
    u0 = torch.rand(*weights.shape[:-1], 1, device=weights.device, generator=generator, dtype=weights.dtype) / count
    positions = u0 + torch.arange(count, device=weights.device, dtype=weights.dtype) / count
    return torch.searchsorted(weights.cumsum(dim=-1).contiguous(), positions.contiguous()).clamp_max(count - 1)


def gather_particles(value: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    shape = indices.shape + value.shape[-2:]
    gather = indices.unsqueeze(-1).unsqueeze(-1).expand(shape)
    return value.gather(-3, gather)


def resample_particles(coordinates: torch.Tensor, log_weight: torch.Tensor, threshold: float = 0.6, rejuvenation_scale: float = 0.0, sigma: Optional[torch.Tensor] = None, generator: Optional[torch.Generator] = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if coordinates.ndim < 3 or log_weight.shape != coordinates.shape[:-2]:
        raise ValueError('FKS coordinates/log_weight particle shapes are incompatible')
    count = coordinates.shape[-3]
    ess = effective_sample_size(log_weight)
    trigger = ess < float(threshold) * count
    indices = systematic_resample(log_weight, generator=generator)
    identity = torch.arange(count, device=coordinates.device).expand_as(indices)
    indices = torch.where(trigger[..., None], indices, identity)
    proposed = gather_particles(coordinates, indices)
    rejuvenation_rms = torch.zeros_like(ess)
    if rejuvenation_scale > 0 and bool(trigger.any()):
        amp = torch.as_tensor(rejuvenation_scale, device=coordinates.device, dtype=coordinates.dtype)
        if sigma is not None:
            amp = amp * sigma.to(dtype=coordinates.dtype)
        noise = torch.randn(proposed.shape, device=proposed.device, dtype=proposed.dtype, generator=generator)
        displacement = amp[..., None, None, None] * noise
        proposed = proposed + displacement
        rejuvenation_rms = displacement.float().square().mean(dim=(-3, -2, -1)).sqrt()
    mask = trigger[..., None, None, None]
    out = torch.where(mask, proposed, coordinates)
    new_weight = torch.where(trigger[..., None], torch.zeros_like(log_weight), log_weight)
    return (out, new_weight, indices, ess, trigger, rejuvenation_rms)
