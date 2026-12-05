import math

DEFAULT_SETTINGS = dict(
    fks_enable=False,
    fks_strength=4.0,
    fks_ess_threshold=0.6,
    fks_reward_steps=[150, 175, 190],
    fks_rejuvenation_scale=0.0,
    perturb_mode='both',
    perturb_scale=0.1,
    perturb_pair_scale=1.0,
    perturb_single_scale=1.0,
    perturb_t_min=0.2,
    perturb_t_max=0.8,
)


def validate_sampling(mode, settings, fixed_grid, samples, steps):
    if mode not in {'edm', 'boltz_perturb'}:
        raise ValueError('Sampler must be edm or boltz_perturb')
    for key in ('fks_strength', 'fks_rejuvenation_scale', 'perturb_scale', 'perturb_single_scale', 'perturb_pair_scale'):
        value = float(settings.get(key, 0))
        if not math.isfinite(value) or value < 0:
            raise ValueError(key + ' must be finite and nonnegative')
    if settings.get('fks_enable', False):
        if samples < 2 or settings['fks_strength'] <= 0:
            raise ValueError('FKS needs at least two samples and positive strength')
        if not 0 < settings['fks_ess_threshold'] <= 1:
            raise ValueError('FKS ESS threshold must be in (0, 1]')
        reward_steps = settings['fks_reward_steps']
        if not reward_steps or len(set(reward_steps)) != len(reward_steps) or any(type(x) is not int or not 1 <= x <= steps for x in reward_steps):
            raise ValueError('FKS reward steps must be distinct 1-based diffusion step indices')
    if settings.get('perturb_mode', 'both') not in {'single', 'pair', 'both'}:
        raise ValueError('Perturbation mode must be single, pair or both')
    if not 0 <= settings.get('perturb_t_min', .2) < settings.get('perturb_t_max', .8) <= 1:
        raise ValueError('Perturbation window must satisfy 0 <= min < max <= 1')


def perturb_conditioning(s_inputs, s_trunk, z_trunk, sigma, schedule, mode, settings):
    if mode != 'boltz_perturb' or settings['perturb_scale'] == 0:
        return s_inputs, s_trunk, z_trunk
    import torch
    lo, hi = settings['perturb_t_min'], settings['perturb_t_max']
    t = ((schedule[0].float() - sigma.float()) / (schedule[0].float() - schedule[-2].float()).clamp_min(1e-6)).clamp(0, 1)
    amplitude = torch.where((t > lo) & (t < hi), torch.sin((t - lo) / (hi - lo) * torch.pi), 0).mean() * settings['perturb_scale']
    if not bool(amplitude > 0):
        return s_inputs, s_trunk, z_trunk

    def perturb(x, multiplier):
        if x is None or multiplier == 0:
            return x
        return x + amplitude.to(x.dtype) * multiplier * torch.randn_like(x)

    if settings['perturb_mode'] in {'single', 'both'}:
        s_inputs = perturb(s_inputs, settings['perturb_single_scale'])
        s_trunk = perturb(s_trunk, settings['perturb_single_scale'])
    if settings['perturb_mode'] in {'pair', 'both'}:
        z_trunk = perturb(z_trunk, settings['perturb_pair_scale'])
    return s_inputs, s_trunk, z_trunk


def sampling_controls_enabled(configs):
    sd = getattr(configs, 'sample_diffusion', {})
    return sd.get('sampler_mode', 'edm') != 'edm' or sd.get('sampler', {}).get('fks_enable', False)
