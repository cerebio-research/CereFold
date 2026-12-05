import os
from pathlib import Path
from typing import List, Optional
import numpy as np
import torch
from biotite.structure import AtomArray
from protenix.data.utils import save_structure_cif
from protenix.utils.file_io import save_json
from protenix.utils.torch_utils import round_values

def get_clean_full_confidence(full_confidence_dict: dict) -> dict:
    full_confidence_dict.pop('atom_coordinate')
    full_confidence_dict.pop('atom_is_polymer')
    full_confidence_dict = round_values(full_confidence_dict)
    return full_confidence_dict

class DataDumper:

    def __init__(self, base_dir: str, need_atom_confidence: bool=False, sorted_by_ranking_score: bool=True) -> None:
        self.base_dir = base_dir
        self.need_atom_confidence = need_atom_confidence
        self.sorted_by_ranking_score = sorted_by_ranking_score

    def dump(self, dataset_name: str, pdb_id: str, seed: int, pred_dict: dict, atom_array: AtomArray, entity_poly_type: dict[str, str]):
        dump_dir = self._get_dump_dir(dataset_name, pdb_id, seed)
        Path(dump_dir).mkdir(parents=True, exist_ok=True)
        self.dump_predictions(pred_dict=pred_dict, dump_dir=dump_dir, pdb_id=pdb_id, atom_array=atom_array, entity_poly_type=entity_poly_type, seed=seed)

    def _get_dump_dir(self, dataset_name: str, sample_name: str, seed: int) -> str:
        dump_dir = os.path.join(self.base_dir, dataset_name, sample_name, f'seed_{seed}')
        return dump_dir

    def dump_predictions(self, pred_dict: dict, dump_dir: str, pdb_id: str, atom_array: AtomArray, entity_poly_type: dict[str, str], seed: int):
        prediction_save_dir = os.path.join(dump_dir, 'predictions')
        os.makedirs(prediction_save_dir, exist_ok=True)
        b_factor = None
        if 'full_data' in pred_dict:
            all_atom_plddt = []
            for each_sample_dict in pred_dict['full_data']:
                if 'atom_plddt' in each_sample_dict:
                    atom_plddt = each_sample_dict['atom_plddt']
                    if atom_plddt.dtype == torch.bfloat16:
                        atom_plddt = atom_plddt.to(torch.float32)
                    all_atom_plddt.append(atom_plddt.cpu().numpy() * 100.0)
            if len(all_atom_plddt) == len(pred_dict['full_data']):
                b_factor = all_atom_plddt
        sorted_indices = self._get_ranker_indices(data=pred_dict)
        self._save_structure(pred_coordinates=pred_dict['coordinate'], prediction_save_dir=prediction_save_dir, sample_name=pdb_id, atom_array=atom_array, entity_poly_type=entity_poly_type, seed=seed, sorted_indices=sorted_indices, b_factor=b_factor)
        self._save_confidence(data=pred_dict, prediction_save_dir=prediction_save_dir, sample_name=pdb_id, seed=seed, sorted_indices=sorted_indices)

    def _save_structure(self, pred_coordinates: torch.Tensor, prediction_save_dir: str, sample_name: str, atom_array: AtomArray, entity_poly_type: dict[str, str], seed: int, sorted_indices: Optional[List[int]], b_factor: Optional[List[np.ndarray]]=None):
        assert atom_array is not None
        N_sample = pred_coordinates.shape[0]
        if sorted_indices is None:
            sorted_indices = range(N_sample)
        for (idx, rank) in enumerate(sorted_indices):
            output_fpath = os.path.join(prediction_save_dir, f'{sample_name}_sample_{rank}.cif')
            if b_factor is not None:
                atom_array.set_annotation('b_factor', np.round(b_factor[idx], 2))
            save_structure_cif(atom_array=atom_array, pred_coordinate=pred_coordinates[idx], output_fpath=output_fpath, entity_poly_type=entity_poly_type, pdb_id=sample_name)

    def _get_ranker_indices(self, data: dict) -> List[int]:
        N_sample = len(data['summary_confidence'])
        if self.sorted_by_ranking_score:
            value = torch.tensor([data['summary_confidence'][i]['ranking_score'] for i in range(N_sample)])
            sorted_indices = [i for i in torch.argsort(torch.argsort(value, descending=True))]
        else:
            sorted_indices = [i for i in range(N_sample)]
        return sorted_indices

    def _save_confidence(self, data: dict, prediction_save_dir: str, sample_name: str, seed: int, sorted_indices: Optional[List[int]]):
        N_sample = len(data['summary_confidence'])
        for idx in range(N_sample):
            if self.need_atom_confidence:
                data['full_data'][idx] = get_clean_full_confidence(data['full_data'][idx])
        if sorted_indices is None:
            sorted_indices = range(N_sample)
        for (idx, rank) in enumerate(sorted_indices):
            output_fpath = os.path.join(prediction_save_dir, f'{sample_name}_summary_confidence_sample_{rank}.json')
            save_json(data['summary_confidence'][idx], output_fpath, indent=4)
            if self.need_atom_confidence:
                output_fpath = os.path.join(prediction_save_dir, f'{sample_name}_full_data_sample_{rank}.json')
                save_json(data['full_data'][idx], output_fpath, indent=None)
