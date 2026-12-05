from __future__ import annotations
from mol.data.template.template_utils import *
from mol.data.template.template_featurizer import *
from .mol_template_parser import TemplateParser

def parse_json_templates(self, template_list: List[Dict], query_sequence: str) -> TemplateSearchResult:
    features_list = []
    hits = []
    errors = []
    warnings = []
    self.last_json_template_audit = []
    num_query = len(query_sequence)
    if not isinstance(template_list, list):
        raise ValueError('JSON templates must be a list')
    if len(template_list) > 4:
        raise ValueError('Mol-1 accepts at most 4 provided templates; silent truncation is forbidden')
    for (idx, template_info) in enumerate(template_list):
        if not isinstance(template_info, dict):
            raise ValueError(f'Template {idx}: expected an object')
        mmcif_str = template_info.get('mmcif', '')
        q_indices = template_info.get('queryIndices', [])
        t_indices = template_info.get('templateIndices', [])
        if not isinstance(mmcif_str, str) or not mmcif_str.strip() or (not isinstance(q_indices, list)) or (not isinstance(t_indices, list)) or (not q_indices) or (len(q_indices) != len(t_indices)):
            raise ValueError(f'Template {idx}: missing mmcif or unequal/empty index lists')
        if any((type(q) is not int or not 0 <= q < num_query for q in q_indices)):
            raise ValueError(f'Template {idx}: queryIndices must be integers in [0, {num_query})')
        if any((type(t) is not int or t < -1 for t in t_indices)):
            raise ValueError(f'Template {idx}: invalid templateIndices')
        if len(set(q_indices)) != len(q_indices):
            raise ValueError(f'Template {idx}: duplicate queryIndices')
        mapped = [t for t in t_indices if t >= 0]
        if len(set(mapped)) != len(mapped):
            raise ValueError(f'Template {idx}: duplicate templateIndices')
        mapping = {q: t for (q, t) in zip(q_indices, t_indices)}
        try:
            res = TemplateParser.parse_simple_cif(file_id=f'temp_{idx}', mmcif_string=mmcif_str, auth_chain_id=template_info.get('authChainId'), label_chain_id=template_info.get('labelChainId'), model_id=template_info.get('modelId'), index_space=template_info.get('indexSpace'))
            if not res.mmcif_object:
                raise ValueError(f'No mmcif object generated: {res.errors}')
            chain_ids = list(res.mmcif_object.chain_to_seqres.keys())
            if len(chain_ids) != 1:
                raise ValueError('JSON templates require exactly one protein chain')
            chain_id = chain_ids[0]
            template_seq = res.mmcif_object.chain_to_seqres[chain_id]
            (all_pos, all_mask) = self._hit_processor._get_atom_positions(res.mmcif_object, chain_id, 150.0, self._zero_center_positions)
            if any((t >= len(template_seq) for t in t_indices)):
                raise ValueError(f'templateIndices exceed polymer length {len(template_seq)}')
        except Exception as e:
            raise ValueError(f'Failed to parse JSON template {idx}: {e}') from e
        out_pos = np.zeros((num_query, ATOM37_NUM, 3), dtype=np.float32)
        out_mask = np.zeros((num_query, ATOM37_NUM), dtype=np.float32)
        out_seq = ['-'] * num_query
        for (q_idx, t_idx) in mapping.items():
            if t_idx != -1 and t_idx < len(all_pos) and (q_idx < num_query):
                out_pos[q_idx] = all_pos[t_idx]
                out_mask[q_idx] = all_mask[t_idx]
                out_seq[q_idx] = template_seq[t_idx] if t_idx < len(template_seq) else '-'
        if not np.any(out_mask):
            raise ValueError(f'Template {idx}: mapping has no observed atoms (all-zero effective mask)')
        if not np.all(np.isfinite(out_pos)):
            raise ValueError(f'Template {idx}: nonfinite mapped coordinates')
        release_date = res.mmcif_object.header.get('release_date', '')
        if release_date:
            datetime.fromisoformat(release_date)
        import hashlib
        cif_hash = hashlib.sha256(mmcif_str.encode()).hexdigest()
        if template_info.get('sourceSha256', cif_hash) != cif_hash:
            raise ValueError(f'Template {idx}: CIF checksum mismatch')
        cutoff = template_info.get('maxTemplateDate')
        if cutoff and (not release_date or datetime.fromisoformat(release_date) > datetime.fromisoformat(cutoff)):
            raise ValueError(f'Template {idx}: release date does not satisfy explicit maxTemplateDate {cutoff}')
        self.last_json_template_audit.append({'template_index': idx, 'source_sha256': cif_hash, 'auth_chain_id': chain_id, 'label_chain_id': template_info.get('labelChainId'), 'model_id': str(res.mmcif_object.structure.serial_num), 'index_space': template_info.get('indexSpace') or ('polymer_seqres' if '_entity_poly_seq.num' in res.mmcif_object.raw_string else 'observed_residue_order'), 'release_date': release_date or None, 'date_source': 'cif_revision_history' if release_date else 'unknown', 'date_policy': 'explicit_cutoff' if cutoff else 'provided_preselected_no_refilter', 'max_template_date': cutoff, 'mapped_residues': int(np.count_nonzero(np.any(out_mask, axis=1))), 'mapped_atoms': int(np.count_nonzero(out_mask)), 'mapping_sha256': hashlib.sha256(repr((q_indices, t_indices)).encode()).hexdigest(), 'state': 'mapped'})
        out_seq_str = ''.join(out_seq)
        aatype = encode_template_restype(PROTEIN_CHAIN, out_seq_str)
        features = {'template_all_atom_positions': out_pos, 'template_all_atom_masks': out_mask, 'template_sequence': out_seq_str.encode(), 'template_aatype': np.array(aatype, dtype=np.int32), 'template_domain_names': np.array(f'temp_{idx}'.encode(), dtype=object), 'template_sum_probs': [1.0], 'template_release_date': np.array(release_date.encode(), dtype=object)}
        features_list.append(features)
        q_indices_hit = list(range(num_query))
        h_indices_hit = [-1] * num_query
        for (q, t) in mapping.items():
            if q < num_query:
                h_indices_hit[q] = t
        hit = TemplateHit(index=idx, name=f'temp_{idx}', aligned_cols=len(mapping), sum_probs=1.0, query=query_sequence, hit_sequence=template_seq, indices_query=q_indices_hit, indices_hit=h_indices_hit)
        hits.append(hit)
    return TemplateSearchResult(features=features_list, hits=hits, errors=errors, warnings=warnings)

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
                    raise ValueError('Mol-1 cannot consume templates for protein length <= 4')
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
    return TemplateFeatureAssemblyLine(max_templates=4).assemble(template_meta_infos, std_idxs).as_mol_dict()
