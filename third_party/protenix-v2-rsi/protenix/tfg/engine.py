import math
from typing import Any, Callable, Mapping
import torch
from protenix.tfg.config import TFGConfig, validate_features
from protenix.tfg.potentials import Potential
from protenix.utils.logger import get_logger
logger = get_logger(__name__)

def _sample_eps(std: float, shape: torch.Size, *, k: int, device, dtype) -> torch.Tensor:
    if std == 0.0:
        return torch.zeros((1, *shape), device=device, dtype=dtype)
    return std * torch.randn((k, *shape), device=device, dtype=dtype)

def _logmeanexp(x: torch.Tensor, dim: int) -> torch.Tensor:
    return torch.logsumexp(x, dim=dim) - math.log(x.shape[dim])

class TFGEngine:

    def __init__(self, cfg: TFGConfig, *, device: torch.device, dtype: torch.dtype):
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self._projection_terms_sorted = sorted(self.cfg.terms, key=lambda x: 0 if x.name == 'ChiralAtomPotential' else 1 if x.name == 'PairwiseDistancePotential' else 2)

    def _energy_and_grad(self, coords: torch.Tensor, feats: Mapping[str, Any], *, t: float, step_i: int) -> tuple[torch.Tensor, torch.Tensor]:
        energy = torch.zeros(coords.shape[:-2], device=coords.device, dtype=coords.dtype)
        grad = torch.zeros_like(coords)
        for term in self.cfg.terms:
            if not term.active(step_i):
                continue
            (e, g) = term.energy_and_grad(coords, feats, t)
            energy = energy + e
            grad = grad + g
        return (energy, grad)

    def _energy(self, coords: torch.Tensor, feats: Mapping[str, Any], *, t: float, step_i: int) -> torch.Tensor:
        energy = torch.zeros(coords.shape[:-2], device=coords.device, dtype=coords.dtype)
        for term in self.cfg.terms:
            if not term.active(step_i):
                continue
            energy = energy + term.energy(coords, feats, t)
        return energy

    def _logp_x0(self, x0: torch.Tensor, eps: torch.Tensor, feats: Mapping[str, Any], *, t: float, step_i: int) -> torch.Tensor:
        k = eps.shape[0]
        x0_eps = (x0.unsqueeze(0) + eps).reshape(-1, *x0.shape[-2:])
        e = self._energy(x0_eps, feats, t=t, step_i=step_i)
        e = e.reshape(k, *x0.shape[:-2])
        logp = -e
        if k == 1:
            return logp.squeeze(0)
        return _logmeanexp(logp, dim=0)

    def _logp_and_grad_x0(self, x0: torch.Tensor, eps: torch.Tensor, feats: Mapping[str, Any], *, t: float, step_i: int, log_components: bool=False) -> tuple[torch.Tensor, torch.Tensor]:
        k = eps.shape[0]
        x0_eps = (x0.unsqueeze(0) + eps).reshape(-1, *x0.shape[-2:])
        (e, g) = self._energy_and_grad(x0_eps, feats, t=t, step_i=step_i)
        e = e.reshape(k, *x0.shape[:-2])
        g = g.reshape(k, *x0.shape)
        logp = -e
        if k == 1:
            avg_logp = logp.squeeze(0)
            grad = (-g).squeeze(0)
        else:
            avg_logp = _logmeanexp(logp, dim=0)
            w = torch.softmax(logp, dim=0)
            dlogp = -g
            grad = (w.unsqueeze(-1).unsqueeze(-1) * dlogp).sum(dim=0)
        if log_components:
            with torch.no_grad():
                for term in self.cfg.terms:
                    if not term.active(step_i):
                        continue
                    e_t = term.energy(x0, feats, t)
                    logger.info(f'TFG last-step energy {term.name}: {e_t.detach().cpu().tolist()}')
        return (avg_logp, grad)

    def _project(self, coords: torch.Tensor, feats: Mapping[str, Any], *, t: float, step_i: int) -> torch.Tensor:
        if not self.cfg.enable or self.cfg.projection_outer_steps <= 0 or self.cfg.projection_inner_steps <= 0:
            return torch.zeros_like(coords)
        delta = torch.zeros_like(coords)
        sorted_terms = [term for term in self._projection_terms_sorted if type(term._potential)._project is not Potential._project]
        for _ in range(self.cfg.projection_outer_steps):
            for term in sorted_terms:
                if not term.active(step_i) or not term.enable_projection:
                    continue
                for _ in range(self.cfg.projection_inner_steps):
                    d = term.project(coords + delta, feats, t)
                    if d is not None:
                        delta = delta + d
        return delta

    def project(self, coords: torch.Tensor, feats: Mapping[str, Any], *, step_i: int, num_diffusion_steps: int) -> torch.Tensor:
        t = 1.0 - float(step_i) / float(max(1, num_diffusion_steps))
        return self._project(coords, feats, t=t, step_i=step_i)

    def step(self, denoise_net: Callable, *, x: torch.Tensor, t_hat: torch.Tensor, c_tau: torch.Tensor, step_scale_eta: float, step_i: int, num_diffusion_steps: int, input_feature_dict: Mapping[str, Any], s_inputs: torch.Tensor, s_trunk: torch.Tensor, z_trunk: torch.Tensor, pair_z: torch.Tensor, p_lm: torch.Tensor, c_l: torch.Tensor, chunk_size: int | None, inplace_safe: bool, enable_efficient_fusion: bool) -> torch.Tensor:
        if step_i == 0:
            validate_features(input_feature_dict, self.cfg.terms)
        t = 1.0 - float(step_i) / float(max(1, num_diffusion_steps))
        eps = _sample_eps(self.cfg.eps_std, x.shape, k=self.cfg.eps_batch, device=self.device, dtype=self.dtype)
        x_work = x
        for outer in range(self.cfg.outer_steps):
            if self.cfg.rho != 0.0:
                with torch.enable_grad():
                    x_var = x_work.detach().requires_grad_(True)
                    x0_pred = denoise_net(x_noisy=x_var, t_hat_noise_level=t_hat, input_feature_dict=input_feature_dict, s_inputs=s_inputs, s_trunk=s_trunk, z_trunk=z_trunk, pair_z=pair_z, p_lm=p_lm, c_l=c_l, chunk_size=chunk_size, inplace_safe=inplace_safe, enable_efficient_fusion=enable_efficient_fusion)
                    avg_logp = self._logp_x0(x0_pred, eps, input_feature_dict, t=t, step_i=step_i)
                    grad_xt = torch.autograd.grad(avg_logp.sum(), x_var, retain_graph=False, create_graph=False, allow_unused=True)[0]
                    if grad_xt is None:
                        grad_xt = torch.zeros_like(x_var)
                xt_shift = grad_xt.detach() * float(self.cfg.rho)
            else:
                xt_shift = torch.zeros_like(x_work)
            with torch.no_grad():
                x0 = denoise_net(x_noisy=x_work + xt_shift, t_hat_noise_level=t_hat, input_feature_dict=input_feature_dict, s_inputs=s_inputs, s_trunk=s_trunk, z_trunk=z_trunk, pair_z=pair_z, p_lm=p_lm, c_l=c_l, chunk_size=chunk_size, inplace_safe=inplace_safe, enable_efficient_fusion=enable_efficient_fusion)
            x0_ref = x0.detach()
            x0_ref = x0_ref + self._project(x0_ref, input_feature_dict, t=t, step_i=step_i)
            for inner in range(self.cfg.inner_steps):
                if self.cfg.mu == 0.0:
                    break
                log_components = self.cfg.log_last_step_energy and step_i == num_diffusion_steps - 1 and (outer == self.cfg.outer_steps - 1) and (inner == self.cfg.inner_steps - 1)
                (_, grad_x0) = self._logp_and_grad_x0(x0_ref, eps, input_feature_dict, t=t, step_i=step_i, log_components=log_components)
                x0_ref = x0_ref + grad_x0 * float(self.cfg.mu)
            direction = (x_work + xt_shift - x0_ref) / t_hat[..., None, None]
            dt = c_tau - t_hat
            x_next = x_work + xt_shift + float(step_scale_eta) * dt[..., None, None] * direction
            sigma = torch.sqrt(t_hat ** 2 - c_tau ** 2)
            x_work = x_next + sigma[..., None, None] * torch.randn_like(x_next)
        return x_next
