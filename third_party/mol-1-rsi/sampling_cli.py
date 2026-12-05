from mol.model.sampling_options import validate_sampling


def add_sampling_arguments(parser):
    parser.add_argument('--sampler', choices=['edm', 'boltz_perturb'], default='edm')
    parser.add_argument('--fks', action='store_true')
    parser.add_argument('--fks-strength', type=float, default=4.0)
    parser.add_argument('--fks-ess-threshold', type=float, default=0.6)
    parser.add_argument('--fks-reward-steps', help='Comma-separated 1-based steps; defaults follow the model sampling schedule')
    parser.add_argument('--fks-rejuvenation-scale', type=float, default=0.0)
    parser.add_argument('--perturb-mode', choices=['single', 'pair', 'both'], default='both')
    parser.add_argument('--perturb-scale', type=float, default=0.1)
    parser.add_argument('--perturb-single-scale', type=float, default=1.0)
    parser.add_argument('--perturb-pair-scale', type=float, default=1.0)
    parser.add_argument('--perturb-t-min', type=float, default=0.2)
    parser.add_argument('--perturb-t-max', type=float, default=0.8)


def sampling_settings(args, profile, samples):
    settings = {key: getattr(args, key) for key in ('fks_strength', 'fks_ess_threshold', 'fks_rejuvenation_scale', 'perturb_mode', 'perturb_scale', 'perturb_single_scale', 'perturb_pair_scale', 'perturb_t_min', 'perturb_t_max')}
    settings['fks_enable'] = args.fks
    if args.fks_reward_steps is not None:
        settings['fks_reward_steps'] = [int(x) for x in args.fks_reward_steps.split(',')]
    elif profile.get('mode', 'edm') == 'edm':
        settings['fks_reward_steps'] = sorted({max(1, round(profile['steps'] * fraction)) for fraction in (.75, .875, .95)})
    else:
        settings['fks_reward_steps'] = sorted({max(1, profile['steps'] - 2), max(1, profile['steps'] - 1)})
    validate_sampling(args.sampler, settings, profile.get('mode', 'edm') != 'edm', samples, profile['steps'])
    return settings


def runner_arguments(args, settings):
    result = ['--sample_diffusion.sampler_mode', args.sampler]
    for key, value in settings.items():
        if isinstance(value, bool):
            value = str(value).lower()
        elif isinstance(value, list):
            value = ','.join(map(str, value))
        result += ['--sample_diffusion.sampler.' + key, str(value)]
    return result


def forwarded_arguments(args):
    result = ['--sampler', args.sampler]
    if args.fks:
        result.append('--fks')
    for key in ('fks_strength', 'fks_ess_threshold', 'fks_reward_steps', 'fks_rejuvenation_scale', 'perturb_mode', 'perturb_scale', 'perturb_single_scale', 'perturb_pair_scale', 'perturb_t_min', 'perturb_t_max'):
        if getattr(args, key) is not None:
            result += ['--' + key.replace('_', '-'), str(getattr(args, key))]
    return result
