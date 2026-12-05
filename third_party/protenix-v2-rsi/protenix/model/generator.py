from typing import Any, Callable, Optional
import torch
from protenix.model.utils import centre_random_augmentation
from protenix.tfg import parse_tfg_config, TFGEngine
from protenix.utils.logger import get_logger
logger = get_logger(__name__)

class InferenceNoiseScheduler:

    def __init__(self, s_max: float=160.0, s_min: float=0.0004, rho: float=7, sigma_data: float=16.0) -> None:
        self.sigma_data = sigma_data
        self.s_max = s_max
        self.s_min = s_min
        self.rho = rho
        print(f'inference scheduler {self.sigma_data}')

    def __call__(self, N_step: int=200, device: torch.device=torch.device('cpu'), dtype: torch.dtype=torch.float32) -> torch.Tensor:
        step_size = 1 / N_step
        step_indices = torch.arange(N_step + 1, device=device, dtype=dtype)
        t_step_list = self.sigma_data * (self.s_max ** (1 / self.rho) + step_indices * step_size * (self.s_min ** (1 / self.rho) - self.s_max ** (1 / self.rho))) ** self.rho
        t_step_list[..., -1] = 0
        return t_step_list

def sample_diffusion(denoise_net: Callable, input_feature_dict: dict[str, Any], s_inputs: torch.Tensor, s_trunk: torch.Tensor, z_trunk: torch.Tensor, pair_z: torch.Tensor, p_lm: torch.Tensor, c_l: torch.Tensor, noise_schedule: torch.Tensor, N_sample: int=1, gamma0: float=0.8, gamma_min: float=1.0, noise_scale_lambda: float=1.003, step_scale_eta: float=1.5, diffusion_chunk_size: Optional[int]=None, inplace_safe: bool=False, attn_chunk_size: Optional[int]=None, enable_efficient_fusion: bool=False, guidance_configs: Optional[dict[str, Any]]=None, fixed_grid: bool=False, sampler_mode: str='edm', sampler_settings=None, fks_reward_fn=None, fks_generator=None) -> torch.Tensor:
    from protenix.model.sampling_options import validate_sampling, perturb_conditioning, DEFAULT_SETTINGS
    settings = {**DEFAULT_SETTINGS, **dict(sampler_settings or {})}
    validate_sampling(sampler_mode, settings, fixed_grid, N_sample, len(noise_schedule)-1)
    fks_enabled = bool(settings.get('fks_enable', False))
    if (fks_enabled or sampler_mode != 'edm') and any(x is not None for x in (pair_z, p_lm, c_l)):
        raise ValueError('Sampling controls require uncached conditioning')
    if fks_enabled:
        if fks_reward_fn is None: raise ValueError('FKS requires a confidence reward')
        if diffusion_chunk_size is not None and diffusion_chunk_size < N_sample:
            raise ValueError('FKS requires all particles in one diffusion chunk')
        from protenix.model.fks import difference_log_potential, resample_particles
    N_atom = input_feature_dict['atom_to_token_idx'].size(-1)
    batch_shape = s_inputs.shape[:-2]
    device = s_inputs.device
    dtype = s_inputs.dtype
    tfg_cfg = parse_tfg_config(guidance_configs)
    if tfg_cfg.enable and (fks_enabled or sampler_mode != 'edm'):
        raise ValueError('Sampling controls cannot be combined with guidance')
    if tfg_cfg.enable:
        logger.info('Guidance is enabled.')
        tfg = TFGEngine(tfg_cfg, device=device, dtype=dtype)

    def _chunk_sample_diffusion(chunk_n_sample, inplace_safe):
        x_l = noise_schedule[0] * torch.randn(size=(*batch_shape, chunk_n_sample, N_atom, 3), device=device, dtype=dtype)
        previous_reward = None
        if fks_enabled:
            log_weight = torch.zeros((*batch_shape, chunk_n_sample), device=device, dtype=torch.float32)
        for (step_i, (c_tau_last, c_tau)) in enumerate(zip(noise_schedule[:-1], noise_schedule[1:])):
            x_l = centre_random_augmentation(x_input_coords=x_l, N_sample=1).squeeze(dim=-3).to(dtype)
            gamma = float(gamma0) if not fixed_grid and c_tau > gamma_min else 0
            t_hat = c_tau_last * (gamma + 1)
            delta_noise_level = torch.sqrt(t_hat ** 2 - c_tau_last ** 2)
            if fixed_grid:
                x_noisy = x_l
            else:
                x_noisy = x_l + noise_scale_lambda * delta_noise_level * torch.randn(size=x_l.shape, device=device, dtype=dtype)
            t_hat = t_hat.reshape((1,) * (len(batch_shape) + 1)).expand(*batch_shape, chunk_n_sample).to(dtype)
            if tfg_cfg.enable:
                x_l = tfg.step(denoise_net, x=x_noisy, t_hat=t_hat, input_feature_dict=input_feature_dict, s_inputs=s_inputs, s_trunk=s_trunk, z_trunk=z_trunk, pair_z=pair_z, p_lm=p_lm, c_l=c_l, chunk_size=attn_chunk_size, inplace_safe=inplace_safe, enable_efficient_fusion=enable_efficient_fusion, c_tau=c_tau, step_i=step_i, num_diffusion_steps=len(noise_schedule) - 1, step_scale_eta=step_scale_eta)
            else:
                si, st, zt = perturb_conditioning(s_inputs, s_trunk, z_trunk, t_hat, noise_schedule, sampler_mode, settings)
                x_denoised = denoise_net(x_noisy=x_noisy, t_hat_noise_level=t_hat, input_feature_dict=input_feature_dict, s_inputs=si, s_trunk=st, z_trunk=zt, pair_z=pair_z, p_lm=p_lm, c_l=c_l, chunk_size=attn_chunk_size, inplace_safe=inplace_safe, enable_efficient_fusion=enable_efficient_fusion)
                delta = (x_noisy - x_denoised) / t_hat[..., None, None]
                dt = c_tau - t_hat
                x_l = x_noisy + step_scale_eta * dt[..., None, None] * delta
            if fks_enabled and step_i + 1 in settings['fks_reward_steps']:
                reward = fks_reward_fn(x_denoised, input_feature_dict, s_inputs, s_trunk, z_trunk)
                if reward.shape != log_weight.shape: raise ValueError('Invalid FKS reward shape')
                log_weight = log_weight + difference_log_potential(reward, previous_reward, settings['fks_strength'])
                x_l, log_weight, indices, _, _, _ = resample_particles(x_l, log_weight, threshold=settings['fks_ess_threshold'], rejuvenation_scale=settings['fks_rejuvenation_scale'], sigma=c_tau, generator=fks_generator)
                previous_reward = reward.gather(-1, indices).detach()
        return x_l
    if diffusion_chunk_size is None:
        x_l = _chunk_sample_diffusion(N_sample, inplace_safe=inplace_safe)
    else:
        x_l = []
        no_chunks = N_sample // diffusion_chunk_size + (N_sample % diffusion_chunk_size != 0)
        for i in range(no_chunks):
            chunk_n_sample = diffusion_chunk_size if i < no_chunks - 1 else N_sample - i * diffusion_chunk_size
            chunk_x_l = _chunk_sample_diffusion(chunk_n_sample, inplace_safe=inplace_safe)
            x_l.append(chunk_x_l)
        x_l = torch.cat(x_l, -3)
    return x_l
