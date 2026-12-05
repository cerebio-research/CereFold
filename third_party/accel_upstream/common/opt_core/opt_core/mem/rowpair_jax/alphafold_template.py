from __future__ import annotations
import threading
from typing import Any, Callable, Dict, List, Optional
from .. import MemLeverRefused
from . import LEVER as FAMILY_LEVER
from . import _lazy
from . import haiku as _hk
from . import shard as _shard
from . import triatt as _triatt
from .alphafold import PIN_FILES, _site_norm, check_pin, file_sha
TEMPL_PIN: Dict[str, str] = {**PIN_FILES['modules'], **PIN_FILES['modules_multimer']}
TEMPL_HAZARDS = ('monomer_template_keys(one_draw_outside_region,split_per_template;inference_dropout_off)', 'masks_replicated(sliced_per_device)', 'module_state_trace_flag(template_rows;thread_local)', 'caller_in_region_checked_inside_region(refused_by_name)')
TEMPL_BODIES = {'TemplateEmbedding.__call__': ('moves_bytes', 'cf modules.py:2215-2280 / dl modules.py:2044-2109 (the region; pointwise attention on local points)'), 'SingleTemplateEmbedding.__call__': ('row_local', 'cf modules.py:2108-2200 / dl modules.py:1941-2029 (feature rows; nested TemplatePairStack)'), 'multimer.TemplateEmbedding.__call__': ('moves_bytes', 'modules_multimer.py:783-852 (the region; template scan-sum, relu, output_linear on rows)'), 'multimer.SingleTemplateEmbedding.__call__': ('row_local', 'modules_multimer.py:863-1001 (construct_input rows; nested TemplateEmbeddingIteration stack)'), 'dgram_rows': ('row_local', 'cf modules.py:1677-1706 = dl modules.py:1517-1546 dgram_from_positions, the i operand sliced to my rows')}
MONOMER_TEMPLATE_FIELDS = ('template_mask', 'template_aatype', 'template_pseudo_beta', 'template_pseudo_beta_mask', 'template_all_atom_positions', 'template_all_atom_masks')
MULTIMER_TEMPLATE_FIELDS = ('template_aatype', 'template_all_atom_positions', 'template_all_atom_mask')
TEMPLATE_KEY_FIELD = 'template_rowpair_key'
_EMPTY: Dict[str, Any] = {'patches': None, 'modules': None, 'multimer': None, 'rmesh': None, 'axis': None, 'n_gpu': 1, 'lever': FAMILY_LEVER, 'active': None, 'in_region': None, 'region': None, 'stock': {}, 'bound': {}, 'sites': [], 'shas': {}, 'facts': {}, 'regions_built': 0}
_TPLAN: Dict[str, Any] = dict(_EMPTY)

class _TraceState(threading.local):

    def __init__(self):
        super().__init__()
        self.rows = 0
_T = _TraceState()

def template_rows() -> bool:
    return int(_T.rows) > 0

class _RowsFlag:

    def __enter__(self):
        _T.rows = int(_T.rows) + 1

    def __exit__(self, *exc):
        _T.rows = int(_T.rows) - 1
        return False

def installed() -> bool:
    (M, bound) = (_TPLAN['modules'], _TPLAN['bound'])
    return M is not None and bool(bound) and (getattr(M.TemplateEmbedding, '__call__', None) is bound.get('TemplateEmbedding'))

def describe() -> Dict[str, Any]:
    return {'template': 'rows' if installed() else 'replicated', 'template_sites': ','.join(_TPLAN['sites']) if installed() else 'none', 'template_masks': 'replicated', 'template_regions_built': int(_TPLAN['regions_built']), 'template_library': ','.join((f"{k.rsplit('.', 1)[-1]}:{v[:8]}" for (k, v) in sorted(_TPLAN['shas'].items()))) or 'none', 'template_hazards': ','.join(TEMPL_HAZARDS)}

def tree_facts(modules: Any) -> Dict[str, Any]:
    import inspect
    src = inspect.getsource(_hk.stock_body(modules.SingleTemplateEmbedding, '__call__'))
    return {'bf16_cast': 'raw_atom_pos = raw_atom_pos.astype(jnp.float32)' in src, 'output_norm_common': "common_modules.LayerNorm([-1], True, True, name='output_layer_norm')" in src}

def dgram_rows(positions_rows: Any, positions_all: Any, num_bins: Any, min_bin: Any, max_bin: Any, lever: str=FAMILY_LEVER):
    jnp = _lazy.jnp(lever)
    lower_breaks = jnp.linspace(min_bin, max_bin, num_bins)
    lower_breaks = jnp.square(lower_breaks)
    upper_breaks = jnp.concatenate([lower_breaks[1:], jnp.array([100000000.0], dtype=jnp.float32)], axis=-1)
    dist2 = jnp.sum(jnp.square(jnp.expand_dims(positions_rows, axis=-2) - jnp.expand_dims(positions_all, axis=-3)), axis=-1, keepdims=True)
    dgram = (dist2 > lower_breaks).astype(jnp.float32) * (dist2 < upper_breaks).astype(jnp.float32)
    return dgram

def install_template(patches: Any, modules: Any, multimer: Any=None, *, lever: Optional[str]=None, rmesh: Any, axis: str, n_gpu: int, active: Callable[[], bool], in_region: Callable[[], bool], region: Optional[Callable[..., Any]]=None, pin: Optional[Dict[str, str]]=None, _test_single_device_mesh: bool=False) -> List[str]:
    lv = str(lever or FAMILY_LEVER)
    n = int(n_gpu or 0)
    shas = check_pin(modules, multimer, TEMPL_PIN if pin is None else pin, lv)
    facts = tree_facts(modules)
    reg = region if region is not None else lambda body, rmesh_, in_specs, out_specs: _hk.region(body, rmesh_, in_specs, out_specs, lever=lv)
    stock: Dict[str, Any] = {}
    sites: List[str] = []
    stock['TemplateEmbedding'] = _hk.rebind(patches, modules.TemplateEmbedding, '__call__', _template_embedding_call, lv)
    sites.append('TemplateEmbedding.__call__')
    stock['SingleTemplateEmbedding'] = _hk.rebind(patches, modules.SingleTemplateEmbedding, '__call__', _single_template_call, lv)
    sites.append('SingleTemplateEmbedding.__call__')
    if multimer is not None:
        stock['multimer.TemplateEmbedding'] = _hk.rebind(patches, multimer.TemplateEmbedding, '__call__', _template_embedding_multimer_call, lv)
        sites.append('multimer.TemplateEmbedding.__call__')
        stock['multimer.SingleTemplateEmbedding'] = _hk.rebind(patches, multimer.SingleTemplateEmbedding, '__call__', _single_template_multimer_call, lv)
        sites.append('multimer.SingleTemplateEmbedding.__call__')
    bound = {'TemplateEmbedding': getattr(modules.TemplateEmbedding, '__call__')}
    _T.rows = 0
    _TPLAN.update(patches=patches, modules=modules, multimer=multimer, rmesh=rmesh, axis=str(axis), n_gpu=n, lever=lv, active=active, in_region=in_region, region=reg, stock=stock, bound=bound, sites=sites, shas=shas, facts=facts, regions_built=0)
    return list(sites)

def forget() -> None:
    _TPLAN.clear()
    _TPLAN.update(dict(_EMPTY))
    _T.rows = 0

def _refuse_unless_in_region(where: str):
    if not _TPLAN['in_region']():
        raise MemLeverRefused(_TPLAN['lever'], f"install_template: the caller's in_region() is False inside the template region ({where}) — pass region= (the caller's region builder that raises its trace state); a nested shard_map is never built")

def _template_embedding_call(self, query_embedding, template_batch, mask_2d, is_training):
    P = _TPLAN
    stock = P['stock']['TemplateEmbedding']
    if not (P['active']() and (not P['in_region']())):
        return stock(self, query_embedding, template_batch, mask_2d, is_training)
    (M, rmesh, axis, lv) = (P['modules'], P['rmesh'], P['axis'], P['lever'])
    (jax, jnp) = (_lazy.jax(lv), _lazy.jnp(lv))
    missing = [k for k in MONOMER_TEMPLATE_FIELDS if k not in template_batch]
    if missing:
        raise MemLeverRefused(lv, f"install_template: template_batch lacks {','.join(missing)} (the monomer template fields the row bodies read)")
    num_templates = template_batch['template_mask'].shape[0]
    num_channels = self.config.template_pair_stack.triangle_attention_ending_node.value_dim
    num_res = query_embedding.shape[0]
    n_loc = _shard.local_extent(int(num_res), int(P['n_gpu']), lv)
    query_num_channels = query_embedding.shape[-1]
    key = M.hk.next_rng_key()
    fields = {k: template_batch[k] for k in MONOMER_TEMPLATE_FIELDS}
    (rows, rep) = (_shard.rows_spec(axis, 3, 0), _shard.replicated_spec())
    query_rows = _shard.constrain(query_embedding, rmesh)

    def body(q_rows, mask_full, tb, key_b):
        _refuse_unless_in_region('TemplateEmbedding')
        dtype = q_rows.dtype
        template_mask = tb['template_mask'].astype(dtype)
        mask_rows = _triatt.mask_rows(mask_full, axis, n_loc)
        tb = dict(tb)
        tb[TEMPLATE_KEY_FIELD] = jax.random.split(key_b, num_templates)
        template_embedder = M.SingleTemplateEmbedding(self.config, self.global_config)

        def map_fn(batch):
            return template_embedder(q_rows, batch, mask_rows, is_training)
        with _RowsFlag():
            template_pair_representation = M.mapping.sharded_map(map_fn, in_axes=0)(tb)
        flat_query = jnp.reshape(q_rows, [n_loc * num_res, 1, query_num_channels])
        flat_templates = jnp.reshape(jnp.transpose(template_pair_representation, [1, 2, 0, 3]), [n_loc * num_res, num_templates, num_channels])
        bias = 1000000000.0 * (template_mask[None, None, None, :] - 1.0)
        template_pointwise_attention_module = M.Attention(self.config.attention, self.global_config, query_num_channels)
        nonbatched_args = [bias]
        batched_args = [flat_query, flat_templates]
        embedding = M.mapping.inference_subbatch(template_pointwise_attention_module, self.config.subbatch_size, batched_args=batched_args, nonbatched_args=nonbatched_args, low_memory=not is_training)
        embedding = jnp.reshape(embedding, [n_loc, num_res, query_num_channels])
        embedding *= (jnp.sum(template_mask) > 0.0).astype(embedding.dtype)
        return embedding
    mapped = P['region'](body, rmesh, (rows, rep, {k: rep for k in fields}, rep), rows)
    P['regions_built'] += 1
    out = mapped(query_rows, mask_2d, fields, key)
    return _shard.constrain(out, rmesh)

def _single_template_call(self, query_embedding, batch, mask_2d, is_training):
    P = _TPLAN
    stock = P['stock']['SingleTemplateEmbedding']
    if not template_rows():
        return stock(self, query_embedding, batch, mask_2d, is_training)
    (M, axis, lv) = (P['modules'], P['axis'], P['lever'])
    (jax, jnp) = (_lazy.jax(lv), _lazy.jnp(lv))
    (quat_affine, residue_constants, common_modules) = (M.quat_affine, M.residue_constants, M.common_modules)
    assert mask_2d.dtype == query_embedding.dtype
    dtype = query_embedding.dtype
    num_res = batch['template_aatype'].shape[0]
    n_loc = int(query_embedding.shape[0])
    assert int(mask_2d.shape[0]) == n_loc and int(mask_2d.shape[1]) == int(num_res), (mask_2d.shape, query_embedding.shape, num_res)

    def rows_of(x, dim=0):
        return _shard.local_block(x, axis, n_loc, dim)
    num_channels = self.config.template_pair_stack.triangle_attention_ending_node.value_dim
    template_mask = batch['template_pseudo_beta_mask']
    template_mask_2d = rows_of(template_mask)[:, None] * template_mask[None, :]
    template_mask_2d = template_mask_2d.astype(dtype)
    template_dgram = dgram_rows(rows_of(batch['template_pseudo_beta']), batch['template_pseudo_beta'], lever=lv, **self.config.dgram_features)
    template_dgram = template_dgram.astype(dtype)
    to_concat = [template_dgram, template_mask_2d[:, :, None]]
    aatype = jax.nn.one_hot(batch['template_aatype'], 22, axis=-1, dtype=dtype)
    to_concat.append(jnp.tile(aatype[None, :, :], [n_loc, 1, 1]))
    to_concat.append(jnp.tile(rows_of(aatype)[:, None, :], [1, num_res, 1]))
    (n, ca, c) = [residue_constants.atom_order[a] for a in ('N', 'CA', 'C')]
    raw_atom_pos = batch['template_all_atom_positions']
    if P['facts'].get('bf16_cast') and self.global_config.bfloat16:
        raw_atom_pos = raw_atom_pos.astype(jnp.float32)
    (rot, trans) = quat_affine.make_transform_from_reference(n_xyz=raw_atom_pos[:, n], ca_xyz=raw_atom_pos[:, ca], c_xyz=raw_atom_pos[:, c])
    points = [jnp.expand_dims(x, axis=-2) for x in jnp.moveaxis(trans, -1, 0)]
    (rot_rows, trans_rows) = (rows_of(rot), rows_of(trans))
    affines = quat_affine.QuatAffine(quaternion=quat_affine.rot_to_quat(rot_rows, unstack_inputs=True), translation=trans_rows, rotation=rot_rows, unstack_inputs=True)
    affine_vec = affines.invert_point(points, extra_dims=1)
    inv_distance_scalar = jax.lax.rsqrt(1e-06 + sum([jnp.square(x) for x in affine_vec]))
    template_mask = batch['template_all_atom_masks'][..., n] * batch['template_all_atom_masks'][..., ca] * batch['template_all_atom_masks'][..., c]
    template_mask_2d = rows_of(template_mask)[:, None] * template_mask[None, :]
    inv_distance_scalar *= template_mask_2d.astype(inv_distance_scalar.dtype)
    unit_vector = [(x * inv_distance_scalar)[..., None] for x in affine_vec]
    unit_vector = [x.astype(dtype) for x in unit_vector]
    template_mask_2d = template_mask_2d.astype(dtype)
    if not self.config.use_template_unit_vector:
        unit_vector = [jnp.zeros_like(x) for x in unit_vector]
    to_concat.extend(unit_vector)
    to_concat.append(template_mask_2d[..., None])
    act = jnp.concatenate(to_concat, axis=-1)
    act *= template_mask_2d[..., None]
    act = common_modules.Linear(num_channels, initializer='relu', name='embedding2d')(act)
    act = M.TemplatePairStack(self.config.template_pair_stack, self.global_config)(act, mask_2d, is_training, safe_key=M.prng.SafeKey(batch[TEMPLATE_KEY_FIELD]))
    act = _site_norm(M, 'output_layer_norm')(act)
    return act

def _template_embedding_multimer_call(self, query_embedding, template_batch, padding_mask_2d, multichain_mask_2d, is_training, safe_key=None):
    P = _TPLAN
    stock = P['stock']['multimer.TemplateEmbedding']
    if not (P['active']() and (not P['in_region']())):
        return stock(self, query_embedding, template_batch, padding_mask_2d, multichain_mask_2d, is_training, safe_key=safe_key)
    (MM, rmesh, axis, lv) = (P['multimer'], P['rmesh'], P['axis'], P['lever'])
    (jax, jnp) = (_lazy.jax(lv), _lazy.jnp(lv))
    missing = [k for k in MULTIMER_TEMPLATE_FIELDS if k not in template_batch]
    if missing:
        raise MemLeverRefused(lv, f"install_template: template_batch lacks {','.join(missing)} (the multimer template fields the row bodies read)")
    c = self.config
    if safe_key is None:
        safe_key = MM.prng.SafeKey(MM.hk.next_rng_key())
    num_templates = template_batch['template_aatype'].shape[0]
    (num_res, _, query_num_channels) = query_embedding.shape
    n_loc = _shard.local_extent(int(num_res), int(P['n_gpu']), lv)
    (safe_key, unsafe_key) = safe_key.split()
    unsafe_keys = jax.random.split(unsafe_key._key, num_templates)
    fields = {k: template_batch[k] for k in MULTIMER_TEMPLATE_FIELDS}
    (rows, rep) = (_shard.rows_spec(axis, 3, 0), _shard.replicated_spec())
    query_rows = _shard.constrain(query_embedding, rmesh)

    def body(q_rows, pad_full, multi_full, tb, ukeys):
        _refuse_unless_in_region('multimer.TemplateEmbedding')
        pad_rows = _triatt.mask_rows(pad_full, axis, n_loc)
        multi_rows = _triatt.mask_rows(multi_full, axis, n_loc)
        template_embedder = MM.SingleTemplateEmbedding(self.config, self.global_config)

        def partial_template_embedder(template_aatype, template_all_atom_positions, template_all_atom_mask, unsafe_key):
            safe_key = MM.prng.SafeKey(unsafe_key)
            return template_embedder(q_rows, template_aatype, template_all_atom_positions, template_all_atom_mask, pad_rows, multi_rows, is_training, safe_key)

        def scan_fn(carry, x):
            return (carry + partial_template_embedder(*x), None)
        scan_init = jnp.zeros((n_loc, num_res, c.num_channels), dtype=q_rows.dtype)
        with _RowsFlag():
            (summed_template_embeddings, _) = MM.hk.scan(scan_fn, scan_init, (tb['template_aatype'], tb['template_all_atom_positions'], tb['template_all_atom_mask'], ukeys))
        embedding = summed_template_embeddings / num_templates
        embedding = jax.nn.relu(embedding)
        embedding = MM.common_modules.Linear(query_num_channels, initializer='relu', name='output_linear')(embedding)
        return embedding
    mapped = P['region'](body, rmesh, (rows, rep, rep, {k: rep for k in fields}, rep), rows)
    P['regions_built'] += 1
    out = mapped(query_rows, padding_mask_2d, multichain_mask_2d, fields, unsafe_keys)
    return _shard.constrain(out, rmesh)

def _single_template_multimer_call(self, query_embedding, template_aatype, template_all_atom_positions, template_all_atom_mask, padding_mask_2d, multichain_mask_2d, is_training, safe_key):
    P = _TPLAN
    stock = P['stock']['multimer.SingleTemplateEmbedding']
    if not template_rows():
        return stock(self, query_embedding, template_aatype, template_all_atom_positions, template_all_atom_mask, padding_mask_2d, multichain_mask_2d, is_training, safe_key)
    (MM, axis, lv) = (P['multimer'], P['axis'], P['lever'])
    (jax, jnp) = (_lazy.jax(lv), _lazy.jnp(lv))
    (modules, common_modules, geometry, folding_multimer) = (MM.modules, MM.common_modules, MM.geometry, MM.folding_multimer)
    gc = self.global_config
    c = self.config
    assert padding_mask_2d.dtype == query_embedding.dtype
    dtype = query_embedding.dtype
    num_channels = self.config.num_channels
    n_loc = int(query_embedding.shape[0])

    def rows_of(x, dim=0):
        return _shard.local_block(x, axis, n_loc, dim)

    def construct_input(query_embedding, template_aatype, template_all_atom_positions, template_all_atom_mask, multichain_mask_2d):
        (template_positions, pseudo_beta_mask) = modules.pseudo_beta_fn(template_aatype, template_all_atom_positions, template_all_atom_mask)
        pseudo_beta_mask_2d = rows_of(pseudo_beta_mask)[:, None] * pseudo_beta_mask[None, :]
        pseudo_beta_mask_2d *= multichain_mask_2d
        template_dgram = dgram_rows(rows_of(template_positions), template_positions, lever=lv, **self.config.dgram_features)
        template_dgram *= pseudo_beta_mask_2d[..., None]
        template_dgram = template_dgram.astype(dtype)
        pseudo_beta_mask_2d = pseudo_beta_mask_2d.astype(dtype)
        to_concat = [(template_dgram, 1), (pseudo_beta_mask_2d, 0)]
        aatype = jax.nn.one_hot(template_aatype, 22, axis=-1, dtype=dtype)
        to_concat.append((aatype[None, :, :], 1))
        to_concat.append((rows_of(aatype)[:, None, :], 1))
        raw_atom_pos = template_all_atom_positions
        if gc.bfloat16:
            raw_atom_pos = raw_atom_pos.astype(jnp.float32)
        atom_pos = geometry.Vec3Array.from_array(raw_atom_pos)
        (rigid, backbone_mask) = folding_multimer.make_backbone_affine(atom_pos, template_all_atom_mask, template_aatype)
        points = rigid.translation
        rigid_rows = jax.tree_util.tree_map(rows_of, rigid)
        rigid_vec = rigid_rows[:, None].inverse().apply_to_point(points)
        unit_vector = rigid_vec.normalized()
        unit_vector = [unit_vector.x, unit_vector.y, unit_vector.z]
        if gc.bfloat16:
            unit_vector = [x.astype(jnp.bfloat16) for x in unit_vector]
            backbone_mask = backbone_mask.astype(jnp.bfloat16)
        backbone_mask_2d = rows_of(backbone_mask)[:, None] * backbone_mask[None, :]
        backbone_mask_2d *= multichain_mask_2d
        unit_vector = [x * backbone_mask_2d for x in unit_vector]
        to_concat.extend([(x, 0) for x in unit_vector])
        to_concat.append((backbone_mask_2d, 0))
        query_embedding = common_modules.LayerNorm(axis=[-1], create_scale=True, create_offset=True, name='query_embedding_norm')(query_embedding)
        to_concat.append((query_embedding, 1))
        act = 0
        for (i, (x, n_input_dims)) in enumerate(to_concat):
            act += common_modules.Linear(num_channels, num_input_dims=n_input_dims, initializer='relu', name=f'template_pair_embedding_{i}')(x)
        return act
    act = construct_input(query_embedding, template_aatype, template_all_atom_positions, template_all_atom_mask, multichain_mask_2d)
    template_iteration = MM.TemplateEmbeddingIteration(c.template_pair_stack, gc, name='template_embedding_iteration')

    def template_iteration_fn(x):
        (act, safe_key) = x
        (safe_key, safe_subkey) = safe_key.split()
        act = template_iteration(act=act, pair_mask=padding_mask_2d, is_training=is_training, safe_key=safe_subkey)
        return (act, safe_key)
    if gc.use_remat:
        template_iteration_fn = MM.hk.remat(template_iteration_fn)
    (safe_key, safe_subkey) = safe_key.split()
    template_stack = MM.layer_stack.layer_stack(c.template_pair_stack.num_block)(template_iteration_fn)
    (act, safe_key) = template_stack((act, safe_subkey))
    act = common_modules.LayerNorm(axis=[-1], create_scale=True, create_offset=True, name='output_layer_norm')(act)
    return act
