import argparse
import json
import os
from pathlib import Path
import sys
from sampling_cli import add_sampling_arguments, sampling_settings, runner_arguments

ROOT = Path(__file__).resolve().parent

def main():
    profiles = json.loads((ROOT / 'profiles.json').read_text())
    p = argparse.ArgumentParser(description='Structure inference')
    p.add_argument('--model', required=True, choices=profiles)
    p.add_argument('--input', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--data-root', type=Path, default=ROOT / 'resources')
    p.add_argument('--weights', type=Path)
    p.add_argument('--seeds', help='Comma-separated seed IDs')
    p.add_argument('--samples', type=int, default=5)
    p.add_argument('--dtype', choices=['bf16','fp32'], default='bf16')
    p.add_argument('--templates', choices=['true','false'], default='true')
    p.add_argument('--msa', choices=['true','false'], default='true')
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--validate-only', action='store_true')
    add_sampling_arguments(p)
    args = p.parse_args()
    if args.shards < 1 or not 0 <= args.shard_index < args.shards or args.samples < 1:
        p.error('Invalid sharding or sample count')
    profile = profiles[args.model]
    try: settings = sampling_settings(args, profile, args.samples)
    except ValueError as exc: p.error(str(exc))
    seeds = [int(x) for x in args.seeds.split(',')] if args.seeds else profile['seeds']
    os.environ['PROTENIX_ROOT_DIR'] = str(args.data_root.resolve())
    os.environ['RSI_WEIGHTS'] = str((args.weights or ROOT / 'weights' / (args.model+'.pt')).resolve())
    os.environ['LAYERNORM_TYPE'] = 'torch'
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    import torch
    artifact = torch.load(os.environ['RSI_WEIGHTS'], map_location='cpu', weights_only=True, mmap=True)
    spec = artifact.get('inference')
    if spec is None:
        if profile['mode'] != 'edm' or artifact.get('flow_map'):
            raise ValueError('Weights without inference metadata must be ordinary diffusion weights')
        spec = {key: profile[key] for key in ('mode', 'cycles', 'steps')}
    try: settings = sampling_settings(args, spec, args.samples)
    except ValueError as exc: p.error(str(exc))
    if spec['mode'] != profile['mode']:
        raise ValueError('Weights and model profile mismatch')
    del artifact
    batch = json.loads(args.input.read_text())
    if not isinstance(batch, list): raise ValueError('Input must be a list')
    batch = batch[args.shard_index::args.shards]
    if not batch: return
    for item in batch:
        item['modelSeeds'] = seeds
        item.pop('seeds', None)
        item.pop('featureProvenance', None)
        for seq in item['sequences']:
            chain = next(iter(seq.values()))
            for key in ('unpairedMsaPath','pairedMsaPath','templatesPath'):
                if chain.get(key):
                    path = Path(chain[key])
                    if not path.is_absolute():path = args.input.resolve().parent / path
                    chain[key] = str(path.resolve())
                    if not path.is_file():raise FileNotFoundError(path)
    args.output.mkdir(parents=True,exist_ok=True)
    work = args.output / 'inputs' / str(args.shard_index)
    work.mkdir(parents=True,exist_ok=True)
    input_path = work / 'batch.json'
    input_path.write_text(json.dumps(batch))
    from msa_species import apply
    apply('ncbi_taxid')
    import runner.inference as runner
    argv = ['--model_name','protenix-v2','--input_json_path',str(input_path),'--dump_dir',str(args.output),
            '--seeds',','.join(map(str,seeds)),'--use_seeds_in_json','true','--dtype',args.dtype,
            '--model.N_cycle',str(spec['cycles']),'--sample_diffusion.N_step',str(spec['steps']),
            '--sample_diffusion.N_sample',str(args.samples),'--use_msa',args.msa,'--use_template',args.templates,
            '--msa_pair_as_unpair','true','--num_workers','0','--triangle_attention','cuequivariance',
            '--triangle_multiplicative','cuequivariance','--enable_diffusion_shared_vars_cache','false',
            '--enable_efficient_fusion','true','--enable_tf32','true' if args.dtype=='bf16' else 'false',
            '--mc_dropout_apply_rate','0','--need_atom_confidence','false']
    argv += runner_arguments(args, settings)
    if spec['mode']=='flow_map':
        argv += ['--sample_diffusion.fixed_grid','true','--sample_diffusion.grid_size',str(spec['grid_size']),
                 '--sample_diffusion.step_scale_eta',str(spec['eta'])]
    if args.validate_only:
        original = runner.main
        def validate(config):
            model = runner.Protenix(config).eval()
            state = torch.load(os.environ['RSI_WEIGHTS'],map_location='cpu',weights_only=True,mmap=True)['model']
            state = {key.removeprefix('module.'): value for key, value in state.items()}
            model.load_state_dict(state,strict=True)
            print(json.dumps({'model':args.model,'strict_load':True,'tensor_count':len(state),'sampling':spec}))
        runner.main = validate
    sys.argv = ['inference.py',*argv]
    runner.run()
    if args.validate_only:return
    missing=[]
    for item in batch:
        for seed in seeds:
            base=args.output/item['name']/f'seed_{seed}'/'predictions'
            for sample in range(args.samples):
                for name in (f"{item['name']}_sample_{sample}.cif",f"{item['name']}_summary_confidence_sample_{sample}.json"):
                    if not (base/name).is_file():missing.append(str(base/name))
    if missing:raise RuntimeError(f'Incomplete predictions: {missing}')

if __name__=='__main__':main()
