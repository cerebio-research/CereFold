from __future__ import annotations
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from .. import ngpu as _ngpu
from . import LEVER, SHARDING, _lazy
IMPL = 'opt_core.mem.rowpair_jax'
(CLASS_MOVES_BYTES, CLASS_ROW_LOCAL, CLASS_COMPLETE, CLASS_REORDERED) = ('moves_bytes', 'row_local', 'complete_contraction', 'reordered')
CLASSES = {CLASS_MOVES_BYTES: 'collectives, constraints, re-layouts: values are moved between devices, never combined — exact', CLASS_ROW_LOCAL: 'the same per-element arithmetic on a subset of rows; library code generation (GEMM blocking, LayerNorm fusion) depends on the row extent: a stated tolerance class — bitwise is REPORTED per stack, never asserted', CLASS_COMPLETE: "every output element's reduction has the dense length over the dense operands; the GEMM shape differs (M=N/P), so the accumulation order inside the library kernel may differ: stated tolerance (tier-2)", CLASS_REORDERED: "cross-device psum: P partial sums added in the collective's order: stated tolerance"}
SITES: Dict[str, Tuple[str, str, str]] = {'trimul_outgoing': ('row block; projections/gates row-local', 'all_gather(partner operand) [gather] | P x ppermute(block) [ring]', CLASS_COMPLETE), 'trimul_incoming': ('row block', 'all_gather(a) + all_to_all(b) [gather] | 2 x all_to_all + P x ppermute [ring]', CLASS_COMPLETE), 'triatt_starting': ('row-local given the gathered bias', 'all_gather(bias [N/P,N,H])', CLASS_ROW_LOCAL), 'triatt_ending': ('row block of x^T', 'all_to_all in + all_to_all out + all_gather(bias)', CLASS_ROW_LOCAL), 'pair_transition': ('row-local', 'none', CLASS_ROW_LOCAL), 'outer_product_mean': ('output rows local; left operand sliced to my rows; MSA replicated', 'none', CLASS_ROW_LOCAL), 'msa_pair_bias': ('projection row-local', 'all_gather(logits [N/P,N,H])', CLASS_MOVES_BYTES), 'single_pair_logits': ('projection row-local', 'all_gather(logits [N/P,N,H])', CLASS_MOVES_BYTES), 'prologue_pair_embeddings': ('row-local under the row constraint', 'none', CLASS_ROW_LOCAL), 'template_pair_stack': ('the same sub-layers on [N,N,c_t]: as above', 'as the trunk sub-layers', CLASS_COMPLETE), 'recycle_carry': ('pair leaves constrained to rows at the loop boundary', 'none', CLASS_MOVES_BYTES), 'heads_symmetrize': ('left + left^T per row block', 'all_to_all', CLASS_MOVES_BYTES), 'heads_masked_mean': ('scalar over the whole map', '2 x psum', CLASS_REORDERED), 'heads_full_maps': ('[N,N] outputs assembled for the writer', 'all_gather', CLASS_MOVES_BYTES), 'confidence_pairformer': ("the trunk's sub-layers on the local block", 'as the trunk sub-layers', CLASS_COMPLETE), 'diffusion_pair_conditioning': ('row block (query rows local; keys over all tokens)', 'all_gather(attention output rows) per block', CLASS_ROW_LOCAL)}
TP_LEVER_ID = 'F7.tensor_parallel'
SCHEMES = _ngpu.SCHEMES

def card_fields(rmesh: Any, lever_id: str=TP_LEVER_ID, strict: bool=False) -> Dict[str, Any]:
    from ... import arch
    sm = rmesh.facts[0].get('sm') if getattr(rmesh, 'facts', None) else None
    st = arch.lever_state(lever_id, sm, strict=strict)
    out: Dict[str, Any] = {'card_state': st['state']}
    out.update({k: v for (k, v) in (st.get('evidence') or {}).items() if k != 'sm'})
    if st.get('reason'):
        out['card_reason'] = st['reason']
    return out

def active_fields(n_gpu: int, scheme: str=SHARDING) -> List[Tuple[str, Any]]:
    return _ngpu.active_pairs(n_gpu, scheme)

def active_text(n_gpu: int, scheme: str=SHARDING) -> str:
    return _ngpu.active_fields(n_gpu, scheme)

def impl_label() -> str:
    from ... import __version__
    return f'{IMPL}@{__version__}'
PEAK_SCOPE = 'xla_allocator'

def device_peaks(rmesh_or_devices: Any) -> List[Dict[str, Any]]:
    from .mesh import device_facts
    devs = getattr(rmesh_or_devices, 'devices', rmesh_or_devices)
    return [{k: f[k] for k in ('id', 'kind', 'peak_bytes_in_use', 'bytes_in_use', 'bytes_limit', 'total_bytes')} for f in device_facts(list(devs))]

def peak_fields(peaks: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    import os
    have = [p for p in peaks if p.get('peak_bytes_in_use') is not None]
    positive = [p for p in have if int(p['peak_bytes_in_use']) > 0]
    out: Dict[str, Any] = {}
    out['xla_peak_bytes'] = ','.join((f"d{p['id']}:{int(p['peak_bytes_in_use'])}" for p in have)) if have else 'unavailable'
    out['xla_peak_gb_max'] = f"{max((int(p['peak_bytes_in_use']) for p in positive)) / 1000000000.0:.3f}" if positive else 'unavailable'
    if not positive:
        alloc = (os.environ.get('XLA_PYTHON_CLIENT_ALLOCATOR') or '').lower()
        out['xla_peak_unavailable'] = 'platform_allocator' if alloc == 'platform' else 'no_memory_stats' if not have else 'backend_reports_zero'
    out['peak_scope'] = PEAK_SCOPE
    return out
ON_REQUIRED = ('schedule', 'kernel', 'kernel_reason', 'sites')

def line(tag: str, state: str, n_gpu: int, *pairs, lever: str=LEVER, reason: Optional[str]=None, strategy: Optional[str]=None, rmesh: Any=None, environ: Optional[Mapping[str, str]]=None, peaks: Optional[Sequence[Mapping[str, Any]]]=None, **evidence) -> str:
    from ...report import lever_line
    from .mesh import xla_memory_env
    from .shard import shard_map_flavour
    if state == 'on':
        missing = [k for k in ON_REQUIRED if k not in evidence]
        if missing or rmesh is None:
            raise ValueError(f"evidence.line state=on requires rmesh and {', '.join(ON_REQUIRED)} (missing: {', '.join(missing) or 'rmesh'})")
    if 'sites' in evidence and (not isinstance(evidence['sites'], str)):
        evidence['sites'] = ','.join((str(x) for x in evidence['sites']))
    fields: List[Tuple[str, Any]] = list(active_fields(n_gpu))
    if rmesh is not None:
        d = rmesh.describe()
        fields += [(k, d[k]) for k in ('axis', 'visible', 'platform', 'devices', 'device_kind', 'sm', 'xla_pool_limit', 'device_total_bytes', 'xla_pool_fraction')]
        fields.append(('shard_map', shard_map_flavour()))
    fields += list(xla_memory_env(environ).items())
    if peaks is not None:
        pf = peak_fields(peaks)
        fields += [(k, pf[k]) for k in ('xla_peak_bytes', 'xla_peak_gb_max', 'xla_peak_unavailable', 'peak_scope') if k in pf]
    if state == 'on' and 'a2a_split' not in evidence:
        from .shard import a2a_fields
        fields += list(a2a_fields().items())
    fields += list(pairs)
    ordered = [(k, evidence.pop(k)) for k in ON_REQUIRED if k in evidence]
    return lever_line(tag, lever, state, *fields + ordered, reason=reason, impl=impl_label(), origin='core', strategy=strategy, **evidence)

def plan_rows() -> List[Tuple[str, str, str, str]]:
    return [(k, v[0], v[1], v[2]) for (k, v) in SITES.items()]
