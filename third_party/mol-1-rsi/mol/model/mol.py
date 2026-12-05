import copy
import random
import time
from typing import Any, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mol.model import sample_confidence
from mol.model.generator import InferenceNoiseScheduler, sample_diffusion
from mol.model.modules.confidence import ConfidenceHead
from mol.model.modules.diffusion import DiffusionModule
from mol.model.modules.embedders import InputFeatureEmbedder, RelativePositionEncoding
from mol.model.modules.head import DistogramHead
from mol.model.modules.pairformer import MSAModule, PairformerStack, TemplateEmbedder
from mol.model.modules.primitives import LinearNoBias
from mol.model.modules.transformer import ProjectedPairBiases
from mol.model.triangular.layers import LayerNorm, resolve_auto_kernel
from mol.model.utils import simple_merge_dict_list
from mol.utils.logger import get_logger
from mol.utils.torch_utils import autocasting_disable_decorator
logger = get_logger(__name__)

def update_input_feature_dict(input_feature_dict: dict[str, Any]) -> dict[str, Any]:
    from mol.model.modules.transformer import rearrange_qk_to_dense_trunk
    with torch.no_grad():
        (q_trunked_list, k_trunked_list, pad_info) = rearrange_qk_to_dense_trunk(q=[input_feature_dict['ref_pos'], input_feature_dict['ref_space_uid']], k=[input_feature_dict['ref_pos'], input_feature_dict['ref_space_uid']], dim_q=[-2, -1], dim_k=[-2, -1], n_queries=32, n_keys=128, compute_mask=True)
        d_lm = q_trunked_list[0][..., None, :] - k_trunked_list[0][..., None, :, :]
        v_lm = (q_trunked_list[1][..., None].int() == k_trunked_list[1][..., None, :].int()).unsqueeze(dim=-1)
        input_feature_dict['d_lm'] = d_lm
        input_feature_dict['v_lm'] = v_lm
        input_feature_dict['pad_info'] = pad_info
        return input_feature_dict

class Mol(nn.Module):

    def __init__(self, configs: Any) -> None:
        super(Mol, self).__init__()
        self.configs = configs
        torch.backends.cuda.matmul.allow_tf32 = self.configs.enable_tf32
        self.enable_diffusion_shared_vars_cache = self.configs.enable_diffusion_shared_vars_cache
        self.enable_efficient_fusion = self.configs.enable_efficient_fusion
        self.N_cycle = self.configs.model.N_cycle
        self.N_model_seed = self.configs.model.N_model_seed
        self.inference_noise_scheduler = InferenceNoiseScheduler(**configs.inference_noise_scheduler)
        self.input_embedder = InputFeatureEmbedder(**configs.model.input_embedder)
        self.relative_position_encoding = RelativePositionEncoding(**configs.model.relative_position_encoding)
        self.template_embedder = TemplateEmbedder(**configs.model.template_embedder)
        self.msa_module = MSAModule(**configs.model.msa_module, msa_configs=configs.data.get('msa', {}))
        self.pairformer_stack = PairformerStack(**configs.model.pairformer)
        self.diffusion_module = DiffusionModule(**configs.model.diffusion_module)
        self.distogram_head = DistogramHead(**configs.model.distogram_head)
        self.confidence_head = ConfidenceHead(**configs.model.confidence_head)
        (self.c_s, self.c_z, self.c_s_inputs) = (configs.c_s, configs.c_z, configs.c_s_inputs)
        self.linear_no_bias_sinit = LinearNoBias(in_features=self.c_s_inputs, out_features=self.c_s)
        self.linear_no_bias_zinit1 = LinearNoBias(in_features=self.c_s, out_features=self.c_z)
        self.linear_no_bias_zinit2 = LinearNoBias(in_features=self.c_s, out_features=self.c_z)
        self.linear_no_bias_token_bond = LinearNoBias(in_features=1, out_features=self.c_z)
        self.linear_no_bias_z_cycle = LinearNoBias(in_features=self.c_z, out_features=self.c_z)
        self.linear_no_bias_s = LinearNoBias(in_features=self.c_s, out_features=self.c_s)
        self.layernorm_z_cycle = LayerNorm(self.c_z)
        self.layernorm_s = LayerNorm(self.c_s)
        nn.init.zeros_(self.linear_no_bias_z_cycle.weight)
        nn.init.zeros_(self.linear_no_bias_s.weight)

    def _triangle_multiplicative_backend(self) -> str:
        backend = self.configs.triangle_multiplicative
        allowed = ('auto', 'torch', 'cuequivariance')
        if not self.training:
            allowed += ('flashpairformer',)
        if backend not in allowed:
            entry = 'training' if self.training else 'inference'
            raise ValueError(f'triangle_multiplicative={backend!r} is unsupported for {entry}; choose from {allowed}. FlashPairformer TMK3 supports inference only.')
        if backend == 'auto':
            return resolve_auto_kernel('triangle_multiplicative', self._device())
        return backend

    def _triangle_attention_backend(self) -> str:
        backend = self.configs.triangle_attention
        allowed = ('auto', 'torch', 'cuequivariance', 'triattention')
        if backend not in allowed:
            raise ValueError(f'triangle_attention={backend!r} is unsupported; choose from {allowed}')
        if backend == 'auto':
            return resolve_auto_kernel('triangle_attention', self._device())
        return backend

    def _device(self) -> torch.device:
        try:
            return next(self.parameters()).device
        except StopIteration:
            return torch.device('cpu')

    def _pair_transition_chunk_size(self, config_name: str, fallback: Optional[int]) -> Optional[int]:
        configured = getattr(self.configs.infer_setting, config_name, None)
        if configured is None:
            return fallback
        return configured

    def get_pairformer_output(self, input_feature_dict: dict[str, Any], N_cycle: int, inplace_safe: bool=False, chunk_size: Optional[int]=None, mc_dropout: bool=False, mc_dropout_rate: float=0.4) -> tuple[torch.Tensor, ...]:
        msa_pair_transition_chunk_size = self._pair_transition_chunk_size('msa_pair_transition_chunk_size', chunk_size)
        pairmixer_transition_chunk_size = self._pair_transition_chunk_size('trunk_pairmixer_transition_chunk_size', chunk_size)
        pairformer_transition_chunk_size = self._pair_transition_chunk_size('trunk_pairformer_transition_chunk_size', chunk_size)
        s_inputs = self.input_embedder(input_feature_dict, inplace_safe=False, chunk_size=chunk_size)
        s_init = self.linear_no_bias_sinit(s_inputs)
        z_init = self.linear_no_bias_zinit1(s_init)[..., None, :] + self.linear_no_bias_zinit2(s_init)[..., None, :, :]
        if inplace_safe:
            z_init += self.relative_position_encoding(input_feature_dict['relp'])
            z_init += self.linear_no_bias_token_bond(input_feature_dict['token_bonds'].unsqueeze(dim=-1))
        else:
            z_init = z_init + self.relative_position_encoding(input_feature_dict['relp'])
            z_init = z_init + self.linear_no_bias_token_bond(input_feature_dict['token_bonds'].unsqueeze(dim=-1))
        z = torch.zeros_like(z_init)
        s = torch.zeros_like(s_init)
        for cycle_no in range(N_cycle):
            with torch.set_grad_enabled(self.training and (not False) and (cycle_no == N_cycle - 1)):
                if mc_dropout:
                    z = z_init + F.dropout(self.linear_no_bias_z_cycle(self.layernorm_z_cycle(z)), p=self.configs.mc_dropout_rate)
                else:
                    z = z_init + self.linear_no_bias_z_cycle(self.layernorm_z_cycle(z))
                if inplace_safe:
                    if self.template_embedder.n_blocks > 0:
                        z += self.template_embedder(input_feature_dict, z, triangle_multiplicative=self._triangle_multiplicative_backend(), triangle_attention=self._triangle_attention_backend(), inplace_safe=inplace_safe, chunk_size=chunk_size)
                    z = self.msa_module(input_feature_dict, z, s_inputs, pair_mask=None, triangle_multiplicative=self._triangle_multiplicative_backend(), triangle_attention=self._triangle_attention_backend(), inplace_safe=inplace_safe, chunk_size=chunk_size, pair_transition_chunk_size=msa_pair_transition_chunk_size)
                else:
                    if self.template_embedder.n_blocks > 0:
                        z = z + self.template_embedder(input_feature_dict, z, triangle_multiplicative=self._triangle_multiplicative_backend(), triangle_attention=self._triangle_attention_backend(), inplace_safe=inplace_safe, chunk_size=chunk_size)
                    z = self.msa_module(input_feature_dict, z, s_inputs, pair_mask=None, triangle_multiplicative=self._triangle_multiplicative_backend(), triangle_attention=self._triangle_attention_backend(), inplace_safe=inplace_safe, chunk_size=chunk_size, pair_transition_chunk_size=msa_pair_transition_chunk_size)
                s = s_init + self.linear_no_bias_s(self.layernorm_s(s))
                (s, z) = self.pairformer_stack(s, z, pair_mask=None, triangle_multiplicative=self._triangle_multiplicative_backend(), triangle_attention=self._triangle_attention_backend(), inplace_safe=inplace_safe, chunk_size=chunk_size, pairmixer_transition_chunk_size=pairmixer_transition_chunk_size, pairformer_transition_chunk_size=pairformer_transition_chunk_size)
        return (s_inputs, s, z)

    def sample_diffusion(self, **kwargs: Any) -> torch.Tensor:
        _configs = {key: self.configs.sample_diffusion.get(key) for key in ['gamma0', 'gamma_min', 'noise_scale_lambda', 'step_scale_eta']}
        _configs.update({'attn_chunk_size': self.configs.infer_setting.chunk_size if not self.training else None, 'diffusion_chunk_size': self.configs.infer_setting.sample_diffusion_chunk_size if not self.training else None})
        settings = self.configs.sample_diffusion.to_dict().get('sampler', {})
        _configs.update(sampler_mode=self.configs.sample_diffusion.get('sampler_mode', 'edm'), sampler_settings=settings)
        if settings.get('fks_enable', False):
            if self.training:
                raise ValueError('FKS requires eval mode')
            generator = torch.Generator(device=kwargs['s_inputs'].device)
            generator.manual_seed((torch.initial_seed() + 0x5F3759DF) % (2**63 - 1))
            _configs.update(fks_reward_fn=self._fks_reward, fks_generator=generator, diffusion_chunk_size=kwargs['N_sample'])
        return autocasting_disable_decorator(self.configs.skip_amp.sample_diffusion)(sample_diffusion)(**_configs, **kwargs)

    def _inference_diffusion_cache_mode(self) -> str:
        from mol.model.sampling_options import sampling_controls_enabled
        if sampling_controls_enabled(self.configs):
            return 'off'
        cache_mode = getattr(self.configs, 'diffusion_cache_mode', 'full')
        if cache_mode not in {'full', 'shared', 'off'}:
            raise ValueError(f'Invalid inference diffusion cache mode: {cache_mode}')
        return cache_mode

    def _prepare_projected_pair_biases(self, pair_z: Optional[torch.Tensor]) -> Optional[ProjectedPairBiases]:
        cache_mode = self._inference_diffusion_cache_mode()
        if cache_mode != 'full' or self.diffusion_module.training or torch.is_grad_enabled() or (pair_z is None):
            return None
        return autocasting_disable_decorator(self.configs.skip_amp.sample_diffusion)(self.diffusion_module.prepare_projected_pair_biases)(pair_z=pair_z, enable_efficient_fusion=self.enable_efficient_fusion)

    def _fks_reward(self, coordinates, features, s_inputs, s_trunk, z_trunk):
        rewards = []
        bins = sample_confidence.get_bin_params(self.configs.confidence_bins.pae)
        if torch.unique(features['asym_id']).numel() < 2:
            raise ValueError('FKS ipTM reward requires at least two chains')
        for i in range(coordinates.shape[-3]):
            _, pae, _, _ = self.run_confidence_head(input_feature_dict=features, s_inputs=s_inputs, s_trunk=s_trunk, z_trunk=z_trunk, pair_mask=None, x_pred_coords=coordinates[..., i:i+1, :, :], triangle_multiplicative=self._triangle_multiplicative_backend(), triangle_attention=self._triangle_attention_backend(), inplace_safe=False, chunk_size=self.configs.infer_setting.chunk_size, pair_transition_chunk_size=self._pair_transition_chunk_size('confidence_pair_transition_chunk_size', self.configs.infer_setting.chunk_size))
            _, prob = sample_confidence.logits_to_score(pae.float(), **bins, return_prob=True)
            rewards.append(sample_confidence.calculate_iptm(prob, has_frame=features['has_frame'], asym_id=features['asym_id'], **bins).float())
        return torch.cat(rewards, dim=-1)

    def run_confidence_head(self, *args: Any, **kwargs: Any) -> Any:
        return autocasting_disable_decorator(self.configs.skip_amp.confidence_head)(self.confidence_head)(*args, **kwargs)

    def main_inference_loop(self, input_feature_dict: dict[str, Any], label_dict: dict[str, Any], N_cycle: int, mode: str, inplace_safe: bool=True, chunk_size: Optional[int]=4, N_model_seed: int=1, symmetric_permutation: Any=None, mc_dropout_apply_rate: float=0.4) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
        if N_model_seed > 1 and mode in ['inference']:
            pred_dicts = []
            log_dicts = []
            time_trackers = []
            for _ in range(N_model_seed):
                (pred_dict, log_dict, time_tracker) = self._main_inference_loop(input_feature_dict=copy.deepcopy(input_feature_dict) if N_model_seed > 1 and mode == 'inference' else input_feature_dict, label_dict=label_dict, N_cycle=N_cycle, mode=mode, inplace_safe=inplace_safe, chunk_size=chunk_size, symmetric_permutation=symmetric_permutation, mc_dropout=random.random() < mc_dropout_apply_rate)
                pred_dicts.append(pred_dict)
                log_dicts.append(log_dict)
                time_trackers.append(time_tracker)

            def _cat(dict_list, key):
                return torch.cat([x[key] for x in dict_list], dim=0)

            def _list_join(dict_list, key):
                return sum([x[key] for x in dict_list], [])
            all_pred_dict = {'coordinate': _cat(pred_dicts, 'coordinate'), 'summary_confidence': _list_join(pred_dicts, 'summary_confidence'), 'full_data': _list_join(pred_dicts, 'full_data'), 'plddt': _cat(pred_dicts, 'plddt'), 'pae': _cat(pred_dicts, 'pae'), 'pde': _cat(pred_dicts, 'pde'), 'resolved': _cat(pred_dicts, 'resolved')}
            all_log_dict = simple_merge_dict_list(log_dicts)
            all_time_dict = simple_merge_dict_list(time_trackers)
            return (all_pred_dict, all_log_dict, all_time_dict)
        else:
            return self._main_inference_loop(input_feature_dict=input_feature_dict, label_dict=label_dict, N_cycle=N_cycle, mode=mode, inplace_safe=inplace_safe, chunk_size=chunk_size, symmetric_permutation=symmetric_permutation, mc_dropout=random.random() < mc_dropout_apply_rate)

    def _get_dynamic_chunk_size(self, N_token: int) -> Optional[int]:
        if not hasattr(self.configs.infer_setting, 'chunk_size_thresholds'):
            return self.configs.infer_setting.chunk_size
        thresholds = self.configs.infer_setting.chunk_size_thresholds
        threshold_pairs = [(int(k), v) for (k, v) in thresholds.items()]
        sorted_thresholds = sorted(threshold_pairs, key=lambda x: x[0])
        for (threshold, chunk_size) in sorted_thresholds:
            if N_token <= threshold:
                return None if chunk_size == -1 else chunk_size
        return 32

    def _main_inference_loop(self, input_feature_dict: dict[str, Any], label_dict: dict[str, Any], N_cycle: int, mode: str, inplace_safe: bool=True, chunk_size: Optional[int]=4, symmetric_permutation: Any=None, mc_dropout: bool=False) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
        step_st = time.time()
        N_token = input_feature_dict['residue_index'].shape[-1]
        if hasattr(self.configs.infer_setting, 'dynamic_chunk_size') and self.configs.infer_setting.dynamic_chunk_size:
            chunk_size = self._get_dynamic_chunk_size(N_token)
        log_dict = {}
        pred_dict = {}
        time_tracker = {}
        (s_inputs, s, z) = self.get_pairformer_output(input_feature_dict=input_feature_dict, N_cycle=N_cycle, inplace_safe=inplace_safe, chunk_size=chunk_size, mc_dropout=mc_dropout)
        keys_to_delete = []
        for key in input_feature_dict.keys():
            if 'template_' in key or key in ['msa', 'has_deletion', 'deletion_value', 'profile', 'deletion_mean']:
                keys_to_delete.append(key)
        for key in keys_to_delete:
            del input_feature_dict[key]
        step_trunk = time.time()
        time_tracker.update({'pairformer': step_trunk - step_st})
        N_sample = self.configs.sample_diffusion['N_sample']
        N_step = self.configs.sample_diffusion['N_step']
        noise_schedule = self.inference_noise_scheduler(N_step=N_step, device=s_inputs.device, dtype=s_inputs.dtype)
        cache = dict()
        cache_mode = self._inference_diffusion_cache_mode()
        conditioning_row_chunk = getattr(self.configs.infer_setting, 'diffusion_conditioning_row_chunk_size', None)
        if cache_mode in {'full', 'shared'}:
            if conditioning_row_chunk is None:
                cache['pair_z'] = autocasting_disable_decorator(self.configs.skip_amp.sample_diffusion)(self.diffusion_module.diffusion_conditioning.prepare_cache)(input_feature_dict['relp'], z, False)
            else:
                cache['pair_z'] = self.diffusion_module.diffusion_conditioning.prepare_cache(input_feature_dict['relp'], z, False, row_chunk_size=int(conditioning_row_chunk))
            cache['p_lm/c_l'] = autocasting_disable_decorator(self.configs.skip_amp.sample_diffusion)(self.diffusion_module.atom_attention_encoder.prepare_cache)(ref_pos=input_feature_dict['ref_pos'], ref_charge=input_feature_dict['ref_charge'], ref_mask=input_feature_dict['ref_mask'], ref_element=input_feature_dict['ref_element'], ref_atom_name_chars=input_feature_dict['ref_atom_name_chars'], atom_to_token_idx=input_feature_dict['atom_to_token_idx'], d_lm=input_feature_dict['d_lm'], v_lm=input_feature_dict['v_lm'], pad_info=input_feature_dict['pad_info'], r_l=True, z=cache['pair_z'], inplace_safe=False)
        else:
            cache['pair_z'] = None
            cache['p_lm/c_l'] = [None, None]
        cache['projected_pair_biases'] = self._prepare_projected_pair_biases(cache['pair_z'])
        pred_dict['coordinate'] = self.sample_diffusion(denoise_net=self.diffusion_module, input_feature_dict=input_feature_dict, s_inputs=s_inputs, s_trunk=s, z_trunk=None if cache['pair_z'] is not None else z, pair_z=cache['pair_z'], p_lm=cache['p_lm/c_l'][0], c_l=cache['p_lm/c_l'][1], N_sample=N_sample, noise_schedule=noise_schedule, inplace_safe=inplace_safe, enable_efficient_fusion=self.enable_efficient_fusion, projected_pair_biases=cache['projected_pair_biases'])
        del cache['projected_pair_biases']
        del cache['pair_z']
        del cache['p_lm/c_l']
        step_diffusion = time.time()
        time_tracker.update({'diffusion': step_diffusion - step_trunk})
        pred_dict['contact_probs'] = autocasting_disable_decorator(True)(sample_confidence.compute_contact_prob)(distogram_logits=self.distogram_head(z), **sample_confidence.get_bin_params(self.configs.confidence_bins.distogram))
        (pred_dict['plddt'], pred_dict['pae'], pred_dict['pde'], pred_dict['resolved']) = self.run_confidence_head(input_feature_dict=input_feature_dict, s_inputs=s_inputs, s_trunk=s, z_trunk=z, pair_mask=None, x_pred_coords=pred_dict['coordinate'], triangle_multiplicative=self._triangle_multiplicative_backend(), triangle_attention=self._triangle_attention_backend(), inplace_safe=inplace_safe, chunk_size=chunk_size, pair_transition_chunk_size=self._pair_transition_chunk_size('confidence_pair_transition_chunk_size', chunk_size))
        step_confidence = time.time()
        time_tracker.update({'confidence': step_confidence - step_diffusion})
        time_tracker.update({'model_forward': time.time() - step_st})
        if label_dict is None:
            interested_atom_mask = None
        else:
            interested_atom_mask = label_dict.get('interested_ligand_mask', None)
        (pred_dict['summary_confidence'], pred_dict['full_data']) = autocasting_disable_decorator(True)(sample_confidence.compute_full_data_and_summary)(configs=self.configs, pae_logits=pred_dict['pae'], plddt_logits=pred_dict['plddt'], pde_logits=pred_dict['pde'], contact_probs=pred_dict.get('per_sample_contact_probs', pred_dict['contact_probs']), token_asym_id=input_feature_dict['asym_id'], token_has_frame=input_feature_dict['has_frame'], atom_coordinate=pred_dict['coordinate'], atom_to_token_idx=input_feature_dict['atom_to_token_idx'], atom_is_polymer=1 - input_feature_dict['is_ligand'], N_recycle=N_cycle, interested_atom_mask=interested_atom_mask, return_full_data=True, mol_id=input_feature_dict['mol_id'] if mode != 'inference' else None, elements_one_hot=input_feature_dict['ref_element'] if mode != 'inference' else None)
        return (pred_dict, log_dict, time_tracker)

    def forward(self, input_feature_dict, label_full_dict=None, label_dict=None, mode='inference', disable_inplace=False, mc_dropout_apply_rate=0.0, **kwargs):
        if mode != 'inference':
            raise ValueError('Only inference is supported')
        inplace_safe = not (self.training or torch.is_grad_enabled()) and (not disable_inplace)
        input_feature_dict = self.relative_position_encoding.generate_relp(input_feature_dict)
        input_feature_dict = update_input_feature_dict(input_feature_dict)
        (pred_dict, log_dict, time_tracker) = self.main_inference_loop(input_feature_dict=input_feature_dict, label_dict=None, N_cycle=self.N_cycle, mode='inference', inplace_safe=inplace_safe, chunk_size=self.configs.infer_setting.chunk_size, N_model_seed=self.N_model_seed, symmetric_permutation=None, mc_dropout_apply_rate=mc_dropout_apply_rate)
        log_dict.update({'time': time_tracker})
        return (pred_dict, None, log_dict)
