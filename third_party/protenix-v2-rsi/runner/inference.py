import json
import logging
import os
import time
import traceback
import urllib.request
from argparse import Namespace
from contextlib import nullcontext
from os.path import exists as opexists, join as opjoin
from typing import Any, Mapping
import torch
import torch.distributed as dist
from configs.configs_base import configs as configs_base
from configs.configs_data import data_configs
from configs.configs_inference import inference_configs
from configs.configs_model_type import model_configs
from protenix.config.config import parse_configs, parse_sys_args
from protenix.data.inference.infer_dataloader import get_inference_dataloader
from protenix.model.protenix import Protenix
from protenix.utils.distributed import DIST_WRAPPER
from protenix.utils.seed import seed_everything
from protenix.utils.torch_utils import to_device
from runner.dumper import DataDumper
logger = logging.getLogger(__name__)
torch.serialization.add_safe_globals([Namespace])

class InferenceRunner(object):

    def __init__(self, configs: Any) -> None:
        self.configs = configs
        self.init_env()
        self.init_basics()
        self.init_model()
        self.load_checkpoint()
        self.init_dumper(need_atom_confidence=configs.need_atom_confidence, sorted_by_ranking_score=configs.sorted_by_ranking_score)

    def init_env(self) -> None:
        self.print(f'Distributed environment: world size: {DIST_WRAPPER.world_size}, global rank: {DIST_WRAPPER.rank}, local rank: {DIST_WRAPPER.local_rank}')
        self.use_cuda = torch.cuda.device_count() > 0
        if self.use_cuda:
            self.device = torch.device(f'cuda:{DIST_WRAPPER.local_rank}')
            os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
            all_gpu_ids = ','.join((str(x) for x in range(torch.cuda.device_count())))
            devices = os.getenv('CUDA_VISIBLE_DEVICES', all_gpu_ids)
            logging.info(f'LOCAL_RANK: {DIST_WRAPPER.local_rank} - CUDA_VISIBLE_DEVICES: [{devices}]')
            torch.cuda.set_device(self.device)
        else:
            self.device = torch.device('cpu')
        if DIST_WRAPPER.world_size > 1:
            dist.init_process_group(backend='nccl')
        if self.configs.triangle_attention == 'deepspeed':
            env = os.getenv('CUTLASS_PATH', None)
            self.print(f'env: {env}')
            assert env is not None, 'If use deepspeed (ds4sci), set CUTLASS_PATH environment variable per instructions at https://www.deepspeed.ai/tutorials/ds4sci_evoformerattention/'
            logging.info('Kernels will be compiled when DS4Sci_EvoformerAttention is first called.')
        use_fastlayernorm = os.getenv('LAYERNORM_TYPE', 'fast_layernorm')
        if use_fastlayernorm == 'fast_layernorm':
            logging.info('Kernels will be compiled when fast_layernorm is first called.')
        logging.info('Finished environment initialization.')

    def init_basics(self) -> None:
        self.dump_dir = self.configs.dump_dir
        self.error_dir = opjoin(self.dump_dir, 'ERR')
        os.makedirs(self.dump_dir, exist_ok=True)
        os.makedirs(self.error_dir, exist_ok=True)

    def init_model(self) -> None:
        if self.configs.load_strict:
            import sys
            from pathlib import Path
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'accel_vendor'))
            from ptx_lazy_init import skip_random_init
            with skip_random_init():
                self.model = Protenix(self.configs).to(self.device)
        else:
            self.model = Protenix(self.configs).to(self.device)

    def load_checkpoint(self) -> None:
        checkpoint_path = os.environ['RSI_WEIGHTS']
        if not opexists(checkpoint_path):
            raise FileNotFoundError(f'Given checkpoint path not exist [{checkpoint_path}]')
        self.print(f'Loading from {checkpoint_path}, strict: {self.configs.load_strict}')
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        sample_key = list(checkpoint['model'].keys())[0]
        self.print(f'Sampled key: {sample_key}')
        if sample_key.startswith('module.'):
            checkpoint['model'] = {k[len('module.'):]: v for (k, v) in checkpoint['model'].items()}
        self.model.load_state_dict(state_dict=checkpoint['model'], strict=self.configs.load_strict)
        self.model.eval()
        from inference_accel import install
        install(self.model)
        self.print('Finish loading checkpoint.')

        def count_parameters(model: torch.nn.Module) -> float:
            total_params = sum((p.numel() for p in model.parameters()))
            return total_params / 1000000.0
        self.print(f'Model parameters: {count_parameters(self.model):.2f}M')

    def init_dumper(self, need_atom_confidence: bool=False, sorted_by_ranking_score: bool=True) -> None:
        self.dumper = DataDumper(base_dir=self.dump_dir, need_atom_confidence=need_atom_confidence, sorted_by_ranking_score=sorted_by_ranking_score)

    @torch.no_grad()
    def predict(self, data: Mapping[str, Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        eval_precision = {'fp32': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}[self.configs.dtype]
        enable_amp = torch.autocast(device_type='cuda', dtype=eval_precision) if torch.cuda.is_available() else nullcontext()
        data = to_device(data, self.device)
        with enable_amp:
            (prediction, _, _) = self.model(input_feature_dict=data['input_feature_dict'], label_full_dict=None, label_dict=None, mode='inference', mc_dropout_apply_rate=self.configs.mc_dropout_apply_rate)
        return prediction

    def print(self, msg: str) -> None:
        if DIST_WRAPPER.rank == 0:
            logger.info(msg)

    def update_model_configs(self, new_configs: Any) -> None:
        self.model.configs = new_configs

def progress_callback(block_num: int, block_size: int, total_size: int) -> None:
    downloaded = block_num * block_size
    percent = min(100, downloaded * 100 / total_size)
    bar_length = 30
    filled_length = int(bar_length * percent // 100)
    bar = '=' * filled_length + '-' * (bar_length - filled_length)
    status = f'\r[{bar}] {percent:.1f}%'
    print(status, end='', flush=True)
    if downloaded >= total_size:
        print()

def update_inference_configs(configs: Any, n_token: int) -> Any:
    if n_token > 2560 and configs.model_name in ['protenix-v2']:
        raise AssertionError('protenix-v2 model does not support n_token > 2560. It might cause OOM.')
    if n_token > 3840:
        configs.skip_amp.confidence_head = False
        configs.skip_amp.sample_diffusion = False
    elif n_token > 2560:
        configs.skip_amp.confidence_head = False
        configs.skip_amp.sample_diffusion = True
    else:
        if configs.model_name in ['protenix-v2']:
            configs.skip_amp.confidence_head = False
        else:
            configs.skip_amp.confidence_head = True
        configs.skip_amp.sample_diffusion = True
    return configs

def infer_predict(runner: InferenceRunner, configs: Any) -> None:
    logger.info(f'Loading data from {configs.input_json_path}')
    with open(configs.input_json_path, 'r', encoding='utf-8') as f:
        json_data = json.load(f)
    if not isinstance(json_data, list) or len(json_data) == 0:
        raise ValueError(f'Input JSON must be a non-empty top-level list, got {type(json_data).__name__} from {configs.input_json_path}')
    seed_in_json = json_data[0].get('modelSeeds')
    if seed_in_json and configs.use_seeds_in_json:
        seeds = [int(i) for i in seed_in_json]
        logger.info(f'Using seeds from JSON: {seeds}')
    else:
        seeds = configs.seeds
    try:
        dataloader = get_inference_dataloader(configs=configs)
    except Exception as e:
        error_message = f'Dataloader initialization failed: {e}\n{traceback.format_exc()}'
        logger.error(error_message)
        with open(opjoin(runner.error_dir, 'error.txt'), 'a', encoding='utf-8') as f:
            f.write(error_message)
        return
    num_data = len(dataloader.dataset)
    t0_start = time.time()
    for seed in seeds:
        seed_everything(seed=seed, deterministic=configs.deterministic)
        t1_start = time.time()
        for batch in dataloader:
            sample_name = 'unknown'
            try:
                t2_start = time.time()
                (data, atom_array, data_error_message) = batch[0]
                sample_name = data['sample_name']
                if len(data_error_message) > 0:
                    logger.error(f'Data error for {sample_name}: {data_error_message}')
                    with open(opjoin(runner.error_dir, f'{sample_name}.txt'), 'a', encoding='utf-8') as f:
                        f.write(data_error_message)
                    continue
                logger.info(f"[Rank {DIST_WRAPPER.rank} ({data['sample_index'] + 1}/{num_data})] {sample_name} [seed:{seed}]: N_asym {data['N_asym'].item()}, N_token {data['N_token'].item()}, N_atom {data['N_atom'].item()}, N_msa {data['N_msa'].item()}")
                new_configs = update_inference_configs(configs, data['N_token'].item())
                runner.update_model_configs(new_configs)
                prediction = runner.predict(data)
                runner.dumper.dump(dataset_name='', pdb_id=sample_name, seed=seed, pred_dict=prediction, atom_array=atom_array, entity_poly_type={k: v for (k, v) in data['entity_poly_type'].items() if v != 'non-polymer'})
                t2_end = time.time()
                logger.info(f'[Rank {DIST_WRAPPER.rank}] {sample_name} [seed:{seed}] succeeded. Model forward time: {t2_end - t2_start:.2f}s. Results saved to {configs.dump_dir}')
                torch.cuda.empty_cache()
            except Exception as e:
                error_message = f'[Rank {DIST_WRAPPER.rank}] {sample_name} failed: {e}\n{traceback.format_exc()}'
                logger.error(error_message)
                with open(opjoin(runner.error_dir, f'{sample_name}.txt'), 'a', encoding='utf-8') as f:
                    f.write(error_message)
                torch.cuda.empty_cache()
        t1_end = time.time()
        logger.info(f'[Rank {DIST_WRAPPER.rank}] Seed {seed} completed in {t1_end - t1_start:.2f}s.')
    if opexists(runner.error_dir):
        try:
            if not os.listdir(runner.error_dir):
                os.rmdir(runner.error_dir)
        except Exception:
            pass
    t0_end = time.time()
    logger.info(f'[Rank {DIST_WRAPPER.rank}] Job completed in {t0_end - t0_start:.2f}s.')

def main(configs: Any) -> None:
    runner = InferenceRunner(configs)
    infer_predict(runner, configs)

def update_gpu_compatible_configs(configs: Any) -> Any:

    def is_gpu_capability_between_7_and_8() -> bool:
        if not torch.cuda.is_available():
            return False
        capability = torch.cuda.get_device_capability()
        (major, minor) = capability
        cc = major + minor / 10.0
        return 7.0 <= cc < 8.0
    if is_gpu_capability_between_7_and_8():
        configs.dtype = 'fp32'
        configs.triangle_attention = 'torch'
        configs.triangle_multiplicative = 'torch'
        logger.info('Enforcing FP32 and torch kernels for compatibility with detected GPU (Compute Capability 7.x).')
    return configs

def run() -> None:
    log_format = '%(asctime)s,%(msecs)-3d %(levelname)-8s [%(filename)s:%(lineno)s %(funcName)s] %(message)s'
    logging.basicConfig(format=log_format, level=logging.INFO, datefmt='%Y-%m-%d %H:%M:%S', filemode='w')
    arg_str = parse_sys_args()
    configs = {**configs_base, **{'data': data_configs}, **inference_configs}
    configs = parse_configs(configs=configs, arg_str=arg_str, fill_required_with_null=True)
    model_name = configs.model_name
    base_configs = {**configs_base, **{'data': data_configs}, **inference_configs}
    model_specfics_configs = model_configs[model_name]

    def deep_update(d, u):
        for (k, v) in u.items():
            if isinstance(v, Mapping) and k in d and isinstance(d[k], Mapping):
                deep_update(d[k], v)
            else:
                d[k] = v
        return d
    deep_update(base_configs, model_specfics_configs)
    configs = parse_configs(configs=base_configs, arg_str=arg_str, fill_required_with_null=True)
    logger.info(f'Using params for model {model_name}: cycle={configs.model.N_cycle}, step={configs.sample_diffusion.N_step}')
    model_name_parts = model_name.split('_', 3)
    if len(model_name_parts) == 4:
        (_, model_size, model_feature, model_version) = model_name_parts
    elif model_name == 'protenix-v2':
        model_size = '464M'
        model_feature = 'default'
        model_version = 'v2'
    else:
        model_size = 'unknown'
        model_feature = 'unknown'
        model_version = 'unknown'
        logger.warning("Unexpected model_name format '%s'; expected protenix_<size>_<feature>_<version>.", model_name)
    logger.info(f"Inference by Protenix: model_size: {model_size}, with_feature: {model_feature.replace('-', ', ')}, model_version: {model_version}, dtype: {configs.dtype}")
    configs = update_gpu_compatible_configs(configs)
    logger.info(f'Triangle kernels: multiplicative={configs.triangle_multiplicative}, attention={configs.triangle_attention}')
    logger.info(f'Optimization: shared_vars_cache={configs.enable_diffusion_shared_vars_cache}, efficient_fusion={configs.enable_efficient_fusion}, tf32={configs.enable_tf32}')
    main(configs)
if __name__ == '__main__':
    run()
