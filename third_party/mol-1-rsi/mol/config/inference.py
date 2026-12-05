import os
from pathlib import Path
from mol.config.base import model_configs as base_model_configs
from mol.config.types import ListValue, RequiredValue, ValueMaybeNone
MOL_ROOT_DIR = os.environ.get('MOL_ROOT_DIR', str(Path.home()))
inference_configs = {'model_name': 'mol-1-rsi', 'acceleration': 'off', 'device': 'auto', 'seeds': ListValue([101]), 'dump_dir': './output', 'need_atom_confidence': False, 'sorted_by_ranking_score': True, 'input_json_path': RequiredValue(str), 'load_checkpoint_dir': os.path.join(MOL_ROOT_DIR, 'checkpoint'), 'num_workers': 0, 'use_msa': True, 'enable_tf32': False, 'enable_efficient_fusion': True, 'enable_diffusion_shared_vars_cache': True, 'diffusion_cache_mode': 'full', 'msa_pair_as_unpair': True, 'use_template': False, 'use_rna_msa': False, 'use_seeds_in_json': False, 'mc_dropout_apply_rate': 0.0, 'mc_dropout_rate': 0.0, 'infer_setting': {**base_model_configs['infer_setting'], 'sample_diffusion_chunk_size': ValueMaybeNone(1)}}
