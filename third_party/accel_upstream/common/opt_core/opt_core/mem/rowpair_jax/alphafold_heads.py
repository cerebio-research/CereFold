from __future__ import annotations
import importlib
from typing import Any, Callable, Dict, List, Tuple
from .. import MemLeverRefused
from . import LEVER as FAMILY_LEVER
from . import _lazy
from . import haiku as _hk
from . import shard as _shard
from . import transition as _tr
from .alphafold import PIN_FILES, PIN_TREE, TREE_CF, TREE_DL, file_sha
__all__ = ['install_heads', 'confidence_module', 'file_sha', 'rows_gate', 'describe_heads', 'HEADS_PIN', 'PIN_MODULES', 'PIN_CONFIDENCE', 'CONFIDENCE_IN_GRAPH', 'HEADS_BODIES', 'HEADS_HAZARDS', 'REQUIRED', 'REQUIRED_CONFIDENCE', 'OUTPUTS_ROWS', 'SITES']
(TREE_A, TREE_B) = (TREE_CF, TREE_DL)
PIN_MODULES: Dict[str, str] = PIN_FILES['modules']
PIN_CONFIDENCE: Dict[str, str] = PIN_FILES['confidence']
HEADS_PIN: Dict[str, str] = {**PIN_MODULES, **PIN_CONFIDENCE}
CONFIDENCE_IN_GRAPH: Dict[str, bool] = {sha: PIN_TREE[sha] == TREE_CF for sha in PIN_MODULES}
REQUIRED = ('DistogramHead', 'PredictedAlignedErrorHead', 'MaskedMsaHead', 'PredictedLDDTHead', 'ExperimentallyResolvedHead', 'common_modules', 'utils')
REQUIRED_CONFIDENCE = ('get_confidence_metrics', 'compute_predicted_aligned_error', 'predicted_tm_score', 'compute_plddt', '_calculate_bin_centers')
MODULES_SUFFIX = '.model.modules'
SITES = ('DistogramHead.__call__', 'PredictedAlignedErrorHead.__call__', 'confidence.compute_predicted_aligned_error', 'confidence.predicted_tm_score')
HEADS_BODIES: Dict[str, Tuple[str, str]] = {'DistogramHead.__call__': ('row_local+moves_bytes(symmetrize:all_to_all)', '2.3.x modules.py:1526-1549 = dl_binder_design modules.py:1367-1391 (the same statements): half_logits Linear on the row block; logits = transition.symmetrize(half_logits) = the stock `half_logits + jnp.swapaxes(half_logits, -2, -3)` (:1545 / :1387); no gather'), 'PredictedAlignedErrorHead.__call__': ('row_local(stock_body,rows_gate)', '2.3.x modules.py:1225-1250 = dl_binder_design modules.py:1138-1163: the STOCK body (Linear per (i, j)) on the row block; no gather'), 'confidence.compute_predicted_aligned_error': ('row_local(stock_body,rows_gate)', '2.3.x confidence.py:89-112: the STOCK body (softmax + expectation per (i, j)) on the logits rows; in-program trees only'), 'confidence.predicted_tm_score': ('row_local+moves_bytes(gather:[N])', '2.3.x confidence.py:114-170: per-(i, j) TM term and the per-row normalised sum on my rows (residue_weights / asym_id sliced to my rows where they index i, whole where they index j); per_alignment [N/P] all-gathered to [N]; the stock max over residues; in-program trees only'), 'MaskedMsaHead/PredictedLDDTHead/ExperimentallyResolvedHead/confidence.compute_plddt': ('replicated_by_design(stock,untouched)', "read msa [S,N,c_m] / the structure module's single act [N,c_s] / pLDDT logits [N,bins] — not pair-shaped: the stated floor of the AF2 recipe")}
HEADS_HAZARDS = ('dispatch_on_rows_flag_only(caller_raises_it_inside_its_region;never_under_hk_init)', 'rows_gate(n_loc*P==N_at_trace;whole_pair_under_flag_refused)', 'ptm_default_residue_weights_over_keys(N=logits.shape[1])', 'host_confidence_untouched(use_jnp=False_is_stock)', 'confidence_rebound_on_module_object(modules.confidence_name_is_the_callers)', 'closure_state_per_install(patches.restore()_is_the_uninstall)')
OUTPUTS_ROWS: Dict[str, Tuple[str, ...]] = {'in_graph': ('distogram/logits', 'aligned_confidence_probs', 'predicted_aligned_error', 'pae_matrix_with_logits/logits'), 'host': ('distogram/logits', 'predicted_aligned_error/logits')}
_MARK = '_rowpair_af2_heads_body'
_LAST: Dict[str, Any] = {'sites': [], 'confidence': 'not_installed', 'library': {}, 'n_gpu': 1, 'axis': None}

def confidence_module(modules: Any, lever: str=FAMILY_LEVER) -> Any:
    name = str(getattr(modules, '__name__', ''))
    if not name.endswith(MODULES_SUFFIX):
        raise MemLeverRefused(lever, f"install_heads: {name or modules!r} is not a '<package>{MODULES_SUFFIX}' module — cannot locate its common.confidence")
    target = name[:-len(MODULES_SUFFIX)] + '.common.confidence'
    try:
        mod = importlib.import_module(target)
    except ImportError as e:
        raise MemLeverRefused(lever, f'install_heads: {target} not importable ({e})') from None
    bound = vars(modules).get('confidence')
    if bound is not None and str(getattr(bound, '__name__', target)) != target:
        raise MemLeverRefused(lever, f"install_heads: {name}.confidence names {getattr(bound, '__name__', bound)!s}, not {target} — the tree differs from the pin's")
    return mod

def rows_gate(block: Any, n_gpu: int, lever: str, site: str) -> int:
    shp = tuple((int(s) for s in getattr(block, 'shape', ())))
    if len(shp) < 2 or shp[0] * int(n_gpu) != shp[1]:
        raise MemLeverRefused(lever, f'{site}: rows are active but the pair block {shp} is not [N/P, N, ...] for n_gpu={int(n_gpu)} (a whole pair under the rows flag would run replicated — refused)')
    return shp[0]

def describe_heads() -> Dict[str, Any]:
    where = _LAST['confidence']
    return {'conf_sites': ','.join(_LAST['sites']) or 'none', 'confidence': where, 'outputs_rows': ','.join(OUTPUTS_ROWS.get(where, ())) or 'none', 'heads_library': ','.join((f'{k}:{v[:8]}' for (k, v) in sorted(_LAST['library'].items()))) or 'none'}

def install_heads(patches: Any, modules: Any, *, lever: str, rows_active: Callable[[], bool], axis: str, n_gpu: int) -> List[str]:
    lv = str(lever or FAMILY_LEVER)
    n = int(n_gpu)
    ax = str(axis)
    if n < 1:
        raise MemLeverRefused(lv, f'install_heads: n_gpu={n} — must be >= 1')
    if not callable(rows_active):
        raise MemLeverRefused(lv, "install_heads: rows_active must be a callable returning the caller's rows flag")
    mname = str(getattr(modules, '__name__', modules))
    missing = [nm for nm in REQUIRED if not hasattr(modules, nm)]
    if missing:
        raise MemLeverRefused(lv, f"install_heads: {mname} lacks {','.join(missing)}")
    sha = file_sha(modules, lv)
    if sha not in PIN_MODULES:
        raise MemLeverRefused(lv, f"install_heads: {mname} sha256 {sha[:12]} is not a transcribed tree ({'; '.join(sorted(set(PIN_MODULES.values())))})")
    if getattr(_hk.stock_body(modules.DistogramHead, '__call__'), _MARK, False):
        raise MemLeverRefused(lv, f'install_heads: {mname} heads are already rebound to the row bodies (restore the PatchSet that installed them first)')
    in_graph = bool(CONFIDENCE_IN_GRAPH[sha])
    imports_confidence = 'confidence' in vars(modules)
    if imports_confidence != in_graph:
        raise MemLeverRefused(lv, f"install_heads: {mname} ({sha[:12]}) {('binds' if imports_confidence else 'does not bind')} the name 'confidence' but the pin table says confidence is computed {('in the program' if in_graph else 'on the host')} — the tree differs from the pin's")
    library = {'modules': sha}
    conf_mod = None
    if in_graph:
        conf_mod = confidence_module(modules, lv)
        csha = file_sha(conf_mod, lv)
        if csha not in PIN_CONFIDENCE:
            raise MemLeverRefused(lv, f"install_heads: {conf_mod.__name__} sha256 {csha[:12]} is not a transcribed tree ({'; '.join(sorted(set(PIN_CONFIDENCE.values())))})")
        cmissing = [nm for nm in REQUIRED_CONFIDENCE if not hasattr(conf_mod, nm)]
        if cmissing:
            raise MemLeverRefused(lv, f"install_heads: {conf_mod.__name__} lacks {','.join(cmissing)}")
        library['confidence'] = csha
    M = modules
    stock: Dict[str, Any] = {}
    sites: List[str] = []

    def distogram_call(self, representations, batch, is_training):
        if not rows_active():
            return stock['DistogramHead'](self, representations, batch, is_training)
        jnp = _lazy.jnp(lv)
        pair = representations['pair']
        rows_gate(pair, n, lv, 'DistogramHead.__call__')
        half_logits = M.common_modules.Linear(self.config.num_bins, initializer=M.utils.final_init(self.global_config), name='half_logits')(pair)
        logits = _tr.symmetrize(half_logits, ax)
        breaks = jnp.linspace(self.config.first_break, self.config.last_break, self.config.num_bins - 1)
        return dict(logits=logits, bin_edges=breaks)
    setattr(distogram_call, _MARK, True)

    def aligned_error_call(self, representations, batch, is_training):
        if rows_active():
            rows_gate(representations['pair'], n, lv, 'PredictedAlignedErrorHead.__call__')
        return stock['PredictedAlignedErrorHead'](self, representations, batch, is_training)
    setattr(aligned_error_call, _MARK, True)
    try:
        stock['DistogramHead'] = _hk.rebind(patches, M.DistogramHead, '__call__', distogram_call, lv)
        sites.append('DistogramHead.__call__')
        stock['PredictedAlignedErrorHead'] = _hk.rebind(patches, M.PredictedAlignedErrorHead, '__call__', aligned_error_call, lv)
        sites.append('PredictedAlignedErrorHead.__call__')
        if conf_mod is not None:
            C = conf_mod
            stock_cpae = C.compute_predicted_aligned_error
            stock_ptm = C.predicted_tm_score

            def compute_predicted_aligned_error(logits, breaks, use_jnp=False):
                if use_jnp and rows_active():
                    rows_gate(logits, n, lv, 'confidence.compute_predicted_aligned_error')
                return stock_cpae(logits, breaks, use_jnp=use_jnp)
            setattr(compute_predicted_aligned_error, _MARK, True)

            def predicted_tm_score(logits, breaks, residue_weights=None, asym_id=None, use_jnp=False):
                if not (use_jnp and rows_active()):
                    return stock_ptm(logits, breaks, residue_weights=residue_weights, asym_id=asym_id, use_jnp=use_jnp)
                jax = _lazy.jax(lv)
                jnp = _lazy.jnp(lv)
                n_loc = rows_gate(logits, n, lv, 'confidence.predicted_tm_score')
                num_keys = int(logits.shape[1])
                if residue_weights is None:
                    residue_weights = jnp.ones(num_keys)
                if int(residue_weights.shape[0]) != num_keys:
                    raise MemLeverRefused(lv, f'confidence.predicted_tm_score: residue_weights has {int(residue_weights.shape[0])} entries for N={num_keys} keys')
                mine = _shard.local_block(residue_weights, ax, n_loc, dim=0)
                bin_centers = C._calculate_bin_centers(breaks, use_jnp=True)
                clipped_num_res = jnp.maximum(residue_weights.sum(), 19)
                d0 = 1.24 * (clipped_num_res - 15) ** (1.0 / 3) - 1.8
                probs = jax.nn.softmax(logits, axis=-1)
                tm_per_bin = 1.0 / (1 + jnp.square(bin_centers) / jnp.square(d0))
                predicted_tm_term = (probs * tm_per_bin).sum(-1)
                if asym_id is None:
                    pair_mask = jnp.full((n_loc, num_keys), True)
                else:
                    if int(asym_id.shape[0]) != num_keys:
                        raise MemLeverRefused(lv, f'confidence.predicted_tm_score: asym_id has {int(asym_id.shape[0])} entries for N={num_keys} keys')
                    pair_mask = _shard.local_block(asym_id, ax, n_loc, dim=0)[:, None] != asym_id[None, :]
                predicted_tm_term *= pair_mask
                pair_residue_weights = pair_mask * (residue_weights[None, :] * mine[:, None])
                normed_residue_mask = pair_residue_weights / (1e-08 + pair_residue_weights.sum(-1, keepdims=True))
                per_alignment = (predicted_tm_term * normed_residue_mask).sum(-1)
                per_alignment = _shard.gather(per_alignment, ax, dim=0)
                return (per_alignment * residue_weights).max()
            setattr(predicted_tm_score, _MARK, True)
            patches.replace(C, 'compute_predicted_aligned_error', compute_predicted_aligned_error)
            sites.append('confidence.compute_predicted_aligned_error')
            patches.replace(C, 'predicted_tm_score', predicted_tm_score)
            sites.append('confidence.predicted_tm_score')
    except Exception:
        patches.restore()
        raise
    _LAST.update(sites=list(sites), confidence='in_graph' if in_graph else 'host', library=library, n_gpu=n, axis=ax)
    return sites
