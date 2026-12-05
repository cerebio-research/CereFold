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
    p.add_argument('--model', default='mol-1-rsi', choices=profiles)
    p.add_argument('--input', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--data-root', type=Path, default=ROOT / 'resources')
    p.add_argument('--weights', type=Path)
    p.add_argument('--seeds', help='Comma-separated seed IDs')
    p.add_argument('--samples', type=int, default=5)
    p.add_argument('--dtype', choices=['fp32'], default='fp32')
    p.add_argument('--acceleration', choices=['accelerated','off'], default='accelerated')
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
    try:
        settings = sampling_settings(args, profile, args.samples)
    except ValueError as exc:
        p.error(str(exc))
    if args.fks or args.sampler != 'edm':
        args.acceleration = 'off'
        print('Sampling controls enabled: acceleration and conditioning caches are disabled')
    seeds = [int(x) for x in args.seeds.split(',')] if args.seeds else profile['seeds']
    os.environ['MOL_ROOT_DIR'] = str(args.data_root.resolve())
    default_weights = next(
        (ROOT / 'weights' / name for name in (f'{args.model}-v2.pt', f'{args.model}-v1.pt', f'{args.model}.pt') if (ROOT / 'weights' / name).is_file()),
        ROOT / 'weights' / f'{args.model}-v2.pt',
    )
    os.environ['MOL_RSI_WEIGHTS'] = str((args.weights or default_weights).resolve())
    os.environ['LAYERNORM_TYPE'] = 'torch'
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    for key in list(os.environ):
        if key.startswith('MOL_ACCEL'):os.environ.pop(key)
    if args.acceleration == 'accelerated':
        os.environ.update({str(k):str(v) for k,v in profile['acceleration'].items()})
    else:os.environ['MOL_ACCEL']='off'
    os.environ['MOL_ACCEL_VENDOR']=str(ROOT/'accel_vendor')
    os.environ['MOL_ACCEL_REPORT']=str(args.output.resolve()/f'acceleration-{args.shard_index}.json')
    os.environ['TRITON_CACHE_DIR']=str(args.output.resolve()/'cache'/'triton')
    os.environ['TORCH_EXTENSIONS_DIR']=str(args.output.resolve()/'cache'/'torch')
    import torch
    artifact = torch.load(os.environ['MOL_RSI_WEIGHTS'], map_location='cpu', weights_only=True, mmap=True)
    if 'model' not in artifact:
        raise ValueError('Checkpoint missing model state_dict')
    spec = artifact.get('inference')
    if spec is None:
        spec = {
            'model': args.model,
            'mode': profile.get('mode', 'edm'),
            'cycles': profile['cycles'],
            'steps': profile['steps'],
        }
    elif spec.get('model') != args.model:
        raise ValueError('Weights and model profile mismatch')
    try:
        settings = sampling_settings(args, spec, args.samples)
    except ValueError as exc:
        p.error(str(exc))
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
    from runtime.mol_feature_runtime import install
    install()
    from runtime.msa_species import apply
    apply('ncbi_taxid')
    import mol.runner.inference as runner
    argv = ['--model_name','mol-1-rsi','--input_json_path',str(input_path),'--dump_dir',str(args.output),
            '--load_checkpoint_path',os.environ['MOL_RSI_WEIGHTS'],
            '--seeds',','.join(map(str,seeds)),'--use_seeds_in_json','true','--dtype',args.dtype,
            '--model.N_cycle',str(spec['cycles']),'--sample_diffusion.N_step',str(spec['steps']),
            '--sample_diffusion.N_sample',str(args.samples),'--use_msa',args.msa,'--use_template',args.templates,
            '--msa_pair_as_unpair','true','--num_workers','0','--enable_tf32','false']
    argv += runner_arguments(args, settings)
    if args.validate_only:
        original = runner.main
        def validate(config):
            from mol.acceleration import strict_initialization
            with strict_initialization(config):
                model = runner.Mol(config).eval()
            state = torch.load(os.environ['MOL_RSI_WEIGHTS'],map_location='cpu',weights_only=True,mmap=True)['model']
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
