import dataclasses
import time
from datetime import datetime, timedelta
from os.path import exists as opexists, join as opjoin
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import numpy as np
from biotite.structure import AtomArray
from typing_extensions import Self, TypeAlias
from protenix.data.constants import DNA_CHAIN, LIGAND_CHAIN_TYPES, PROTEIN_CHAIN, RNA_CHAIN
from protenix.data.msa.msa_utils import map_to_standard
from protenix.data.template.template_parser import HHRParser, HmmsearchA3MParser
from protenix.data.template.template_utils import DAYS_BEFORE_QUERY_DATE, DistogramFeaturesConfig, TEMPLATE_FEATURES, TemplateFeatures, TemplateHitFeaturizer
from protenix.data.utils import pad_to
from protenix.utils.file_io import load_json_cached
from protenix.utils.logger import get_logger
logger = get_logger(__name__)
BatchDict: TypeAlias = dict[str, np.ndarray]
FeatureDict: TypeAlias = Mapping[str, np.ndarray]

class TemplateSourceManager:

    def __init__(self, raw_paths: Sequence[str], indexing_methods: Sequence[str], mappings: Dict[int, Dict[str, Any]], enabled: bool=True) -> None:
        self.raw_paths = raw_paths
        self.indexing_methods = indexing_methods
        self.mappings = mappings
        self.enabled = enabled

    def fetch_template_paths(self, pdb_id: str, query_sequence: str, chain_entity_type: str) -> List[str]:
        if not self.enabled or chain_entity_type != PROTEIN_CHAIN:
            return []
        template_paths = []
        for (i, (path, method)) in enumerate(zip(self.raw_paths, self.indexing_methods)):
            mapping = self.mappings.get(i, {})
            key = pdb_id if method == 'pdb_id' else query_sequence
            if key not in mapping:
                continue
            dir_path = opjoin(path, str(mapping[key]))
            possible_subpaths = ['hmmsearch.a3m', 'concat.hhr']
            for subpath in possible_subpaths:
                full_path = opjoin(dir_path, subpath)
                if opexists(full_path):
                    template_paths.append(full_path)
        return template_paths

class TemplateFeatureAssemblyLine:

    def __init__(self, max_templates: int=4) -> None:
        self.max_templates = max_templates

    def assemble(self, bioassembly: Mapping[int, Mapping[str, Any]], standard_token_idxs: np.ndarray) -> 'Templates':
        np_chains_list = []
        polymer_entity_features = {True: {}, False: {}}
        safe_entity_ids = get_safe_entity_id_for_template_copy(bioassembly)
        for (asym_id, info) in bioassembly.items():
            chain_id = info['chain_id']
            entity_id = info['entity_id']
            chain_type = info['chain_entity_type']
            num_tokens = len(info['sequence'])
            skip_chain = chain_type != PROTEIN_CHAIN or num_tokens <= 4
            if entity_id not in polymer_entity_features[skip_chain] or entity_id not in safe_entity_ids:
                templates = info['templates']
                if skip_chain or not templates:
                    template_features = TemplateFeatures.empty_template_features(num_tokens)
                else:
                    template_features = TemplateFeatures.package_template_features(hit_features=templates)
                    template_features = TemplateFeatures.fix_template_features(template_features=template_features, num_res=num_tokens)
                template_features = _reduce_template_features(template_features, self.max_templates)
                if entity_id in safe_entity_ids:
                    polymer_entity_features[skip_chain][entity_id] = template_features
            if entity_id in safe_entity_ids:
                feats = polymer_entity_features[skip_chain][entity_id].copy()
            else:
                feats = template_features
            feats['chain_id'] = chain_id
            np_chains_list.append(feats)
        for chain in np_chains_list:
            chain['template_aatype'] = pad_to(chain['template_aatype'], (self.max_templates, None))
            chain['template_atom_positions'] = pad_to(chain['template_atom_positions'], (self.max_templates, None, None, None))
            chain['template_atom_mask'] = pad_to(chain['template_atom_mask'], (self.max_templates, None, None))
        merged_example = {ft: np.concatenate([c[ft] for c in np_chains_list], axis=1) for ft in np_chains_list[0] if ft in TEMPLATE_FEATURES}
        for (feature_name, v) in merged_example.items():
            merged_example[feature_name] = v[:self.max_templates, standard_token_idxs, ...]
        return Templates(aatype=merged_example['template_aatype'], atom_positions=merged_example['template_atom_positions'], atom_mask=merged_example['template_atom_mask'].astype(bool))

@dataclasses.dataclass(frozen=True)
class Templates:
    aatype: np.ndarray
    atom_positions: np.ndarray
    atom_mask: np.ndarray

    @classmethod
    def from_data_dict(cls, batch: BatchDict) -> Self:
        return cls(aatype=batch['template_aatype'], atom_positions=batch['template_atom_positions'], atom_mask=batch['template_atom_mask'])

    def as_data_dict(self) -> BatchDict:
        return {'template_aatype': self.aatype, 'template_atom_positions': self.atom_positions, 'template_atom_mask': self.atom_mask}
    _DGRAM_CONFIG = DistogramFeaturesConfig(min_bin=3.25, max_bin=50.75, num_bins=39)

    def as_protenix_dict(self) -> BatchDict:
        features = self.as_data_dict()
        num_templates = self.aatype.shape[0]
        num_res = self.aatype.shape[1]
        all_pb_masks = np.empty((num_templates, num_res, num_res), dtype=np.float32)
        all_dgrams = np.empty((num_templates, num_res, num_res, 39), dtype=np.float32)
        all_unit_vectors = np.empty((num_templates, num_res, num_res, 3), dtype=np.float32)
        all_bb_masks = np.empty((num_templates, num_res, num_res), dtype=np.float32)
        config = Templates._DGRAM_CONFIG
        is_lig = getattr(self, 'is_ligand', None)
        for i in range(num_templates):
            aatype = self.aatype[i]
            mask = self.atom_mask[i]
            pos = self.atom_positions[i] * mask[..., None]
            (pb_pos, pb_mask) = TemplateFeatures.pseudo_beta_fn(aatype, pos, mask, is_ligand=is_lig)
            pb_mask_2d = pb_mask[:, None] * pb_mask[None, :]
            dgram = TemplateFeatures.dgram_from_positions(pb_pos, config=config)
            all_dgrams[i] = dgram * pb_mask_2d[..., None]
            all_pb_masks[i] = pb_mask_2d
            (uv, bb_mask_2d) = TemplateFeatures.compute_template_unit_vector(aatype, pos, mask)
            all_unit_vectors[i] = uv * bb_mask_2d[..., None]
            all_bb_masks[i] = bb_mask_2d
        features.update({'template_pseudo_beta_mask': all_pb_masks, 'template_distogram': all_dgrams, 'template_unit_vector': all_unit_vectors, 'template_backbone_frame_mask': all_bb_masks})
        return features

def _reduce_template_features(template_features: FeatureDict, max_templates: int) -> FeatureDict:
    num_t = template_features['template_aatype'].shape[0]
    keep_mask = np.arange(num_t) < max_templates
    fields = TEMPLATE_FEATURES + ('template_release_timestamp',)
    return {k: v[keep_mask] for (k, v) in template_features.items() if k in fields}

def get_safe_entity_id_for_template_copy(bioassembly: Mapping[int, Mapping[str, Any]]) -> List[str]:
    eid_to_seqs = {}
    for (aid, info) in bioassembly.items():
        eid = info['entity_id']
        seq = info['sequence']
        binding = tuple((id(t) for t in info.get('templates', [])))
        eid_to_seqs.setdefault(eid, set()).add((seq, binding))
    return [eid for (eid, seqs) in eid_to_seqs.items() if len(seqs) == 1]

class InferenceTemplateFeaturizer:

    @staticmethod
    def make_template_feature(bioassembly: Sequence[Mapping[str, Any]], atom_array: AtomArray, use_template: bool=True, online_template_featurizer: Optional[TemplateHitFeaturizer]=None) -> Dict[str, np.ndarray]:
        logger.info('Calling InferenceTemplateFeaturizer.make_template_feature')
        InferenceTemplateFeaturizer.last_audit = []
        template_meta_infos = {}
        curr_asym_id = 0
        for (eid, info) in enumerate(bioassembly):
            (seq, count, ctype, t_path) = ('', 0, LIGAND_CHAIN_TYPES, '')
            if 'proteinChain' in info:
                c = info['proteinChain']
                (seq, count, ctype, t_path) = (c['sequence'], c['count'], PROTEIN_CHAIN, c.get('templatesPath', ''))
            elif 'rnaSequence' in info:
                c = info['rnaSequence']
                (seq, count, ctype) = (c['sequence'], c['count'], RNA_CHAIN)
            elif 'dnaSequence' in info:
                c = info['dnaSequence']
                (seq, count, ctype) = (c['sequence'], c['count'], DNA_CHAIN)
            elif 'ligand' in info:
                (count, ctype) = (info['ligand']['count'], LIGAND_CHAIN_TYPES)
                seq = 'X' * (atom_array.asym_id_int == curr_asym_id).sum()
            templates = []
            if t_path and use_template and online_template_featurizer:
                assert ctype == PROTEIN_CHAIN, 'Only protein templates are supported.'
                if t_path.endswith('.json'):
                    json_list = load_json_cached(t_path)
                    if json_list and len(seq) <= 4:
                        raise ValueError('Protenix-v2 cannot consume templates for protein length <= 4')
                    results = online_template_featurizer.parse_json_templates(json_list, seq)
                    if results.errors or len(results.features) != len(json_list):
                        raise ValueError(f'Failed to consume JSON templates {t_path}: {results.errors}')
                    templates = results.features
                    for (feature, audit) in zip(templates, online_template_featurizer.last_json_template_audit):
                        fixed = TemplateFeatures.fix_template_features(TemplateFeatures.package_template_features(hit_features=[feature]), len(seq))
                        (_, pb_mask) = TemplateFeatures.pseudo_beta_fn(fixed['template_aatype'][0], fixed['template_atom_positions'][0], fixed['template_atom_mask'][0])
                        (_, backbone_mask) = TemplateFeatures.compute_template_unit_vector(fixed['template_aatype'][0], fixed['template_atom_positions'][0], fixed['template_atom_mask'][0])
                        if not np.any(pb_mask) and (not np.any(backbone_mask)):
                            raise ValueError(f"Template {t_path}/{audit['template_index']}: no effective pseudo-beta or backbone geometry")
                        InferenceTemplateFeaturizer.last_audit.append({**audit, 'entity_id': eid + 1, 'chain_ids': c.get('id'), 'copies': count, 'templates_path': t_path, 'pseudo_beta_residues': int(np.count_nonzero(pb_mask)), 'backbone_pairs': int(np.count_nonzero(backbone_mask)), 'state': 'featurized'})
                else:
                    with open(t_path, 'r') as f:
                        content = f.read()
                    if t_path.endswith('.hhr'):
                        hits = HHRParser.parse(hhr_string=content)
                    elif t_path.endswith('.a3m'):
                        hits = HmmsearchA3MParser.parse(query_seq=seq, a3m_str=content, skip_first=False)
                    else:
                        raise ValueError(f'Unsupported template format: {t_path}')
                    (result, _) = online_template_featurizer.get_templates(sequence_uid=seq, query_sequence=seq, hits=hits, max_template_date=None)
                    templates = result.features
                logger.info(f'Found {len(templates)} templates for sequence {seq}')
            for i in range(count):
                aid = curr_asym_id + i
                template_meta_infos[aid] = {'entity_id': eid, 'chain_id': atom_array.chain_id[atom_array.asym_id_int == aid][0], 'sequence': seq, 'chain_entity_type': ctype, 'templates': templates}
            curr_asym_id += count
        ca = atom_array[atom_array.centre_atom_mask.astype(bool)]
        std_idxs = map_to_standard(ca.asym_id_int, ca.res_id, template_meta_infos)
        return TemplateFeatureAssemblyLine(max_templates=4).assemble(template_meta_infos, std_idxs).as_protenix_dict()
