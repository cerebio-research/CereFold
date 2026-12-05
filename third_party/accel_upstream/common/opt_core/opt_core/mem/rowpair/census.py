from __future__ import annotations
import gc
import json
import os
import sys
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence
__all__ = ['ENV_ON', 'ENV_FILE', 'ENV_RESET', 'STAGES', 'TOP_MIN_BYTES', 'TOP_K', 'enabled', 'mark', 'reset', 'parse', 'peaks_by_rank', 'fit_peak_vs_P', 'scaling_verdict', 'MARKER', 'A_GROWTH_MAX', 'B_RATIO_TARGET', 'B_RATIO_TOL', 'REACH_RATIO_MIN']
ENV_ON = 'OPT_CORE_TP_CENSUS'
ENV_FILE = 'OPT_CORE_TP_CENSUS_FILE'
ENV_RESET = 'OPT_CORE_TP_CENSUS_RESET'
MARKER = 'TPCENSUS'
STAGES = ('trunk_entry', 'after_template', 'after_msa', 'after_pairstack', 'after_gather', 'no_gather', 'distogram', 'confidence', 'diffusion_start', 'diffusion_peak', 'done')
TOP_MIN_BYTES = 64 * 1000 * 1000
TOP_K = 8
GB = 1000000000.0
RANK_ENVS = ('ROWPAIR_RANK', 'RANK')
WORLD_ENVS = ('ROWPAIR_WORLD', 'WORLD_SIZE')
_state: Dict[str, Any] = {'t0': None, 'last_peak': {}, 'n': 0}

def enabled() -> bool:
    return os.environ.get(ENV_ON, '') == '1'

def _rank_world() -> tuple:
    try:
        from opt_core.mem.rowpair import launch as _launch
        return (int(_launch.rank()), int(_launch.world_size()), 'opt_core.mem.rowpair.launch')
    except Exception:
        pass
    for (rn, wn) in zip(RANK_ENVS, WORLD_ENVS):
        if os.environ.get(rn) is not None:
            try:
                return (int(os.environ[rn]), int(os.environ.get(wn) or 1), 'env:' + rn)
            except ValueError:
                continue
    return (0, 1, 'default')

def _top_storages(torch, min_bytes: int=TOP_MIN_BYTES, k: int=TOP_K) -> List[list]:
    seen: Dict[int, list] = {}
    try:
        objs = gc.get_objects()
    except Exception:
        return []
    for o in objs:
        try:
            if not isinstance(o, torch.Tensor) or not o.is_cuda:
                continue
            st = o.untyped_storage()
            nb = int(st.nbytes())
            if nb < min_bytes:
                continue
            ptr = int(st.data_ptr())
            cur = seen.get(ptr)
            if cur is None or o.numel() > cur[3]:
                seen[ptr] = [list(o.shape), str(o.dtype).replace('torch.', ''), round(nb / GB, 3), int(o.numel())]
        except Exception:
            continue
    top = sorted(seen.values(), key=lambda r: -r[2])[:k]
    return [r[:3] for r in top]

def mark(stage: str, **extra: Any) -> Optional[dict]:
    if not enabled():
        return None
    (rank, world, src) = _rank_world()
    now = time.time()
    if _state['t0'] is None:
        _state['t0'] = now
    rec: Dict[str, Any] = {'rank': rank, 'world': world, 'stage': str(stage), 'known': str(stage) in STAGES, 'n': _state['n'], 't': round(now - _state['t0'], 2), 'rank_source': src}
    _state['n'] += 1
    try:
        import torch
    except Exception as e:
        rec.update({'cuda': False, 'why': f'torch not importable ({type(e).__name__})'})
        _emit(rec, rank)
        return rec
    if not torch.cuda.is_available():
        rec.update({'cuda': False, 'why': 'torch.cuda.is_available() is False'})
        _emit(rec, rank)
        return rec
    try:
        dev = torch.cuda.current_device()
        torch.cuda.synchronize(dev)
        alloc = torch.cuda.memory_allocated(dev)
        peak = torch.cuda.max_memory_allocated(dev)
        reserved = torch.cuda.memory_reserved(dev)
        (free_b, total_b) = torch.cuda.mem_get_info(dev)
        last = _state['last_peak'].get(rank, 0)
        rec.update({'cuda': True, 'device': int(dev), 'alloc_gb': round(alloc / GB, 3), 'peak_gb': round(peak / GB, 3), 'peak_delta_gb': round((peak - last) / GB, 3), 'reserved_gb': round(reserved / GB, 3), 'device_used_gb': round((total_b - free_b) / GB, 3), 'device_total_gb': round(total_b / GB, 3), 'top': _top_storages(torch)})
        _state['last_peak'][rank] = peak
        if os.environ.get(ENV_RESET, '') == '1':
            torch.cuda.reset_peak_memory_stats(dev)
            rec['peak_reset'] = True
            _state['last_peak'][rank] = torch.cuda.memory_allocated(dev)
    except Exception as e:
        rec.update({'cuda': None, 'why': f'{type(e).__name__}: {str(e)[:160]}'})
    if extra:
        rec['extra'] = {k: v if isinstance(v, (int, float, str, bool)) or v is None else str(v) for (k, v) in extra.items()}
    _emit(rec, rank)
    return rec

def reset() -> None:
    _state.update({'t0': None, 'last_peak': {}, 'n': 0})

def _emit(rec: Mapping[str, Any], rank: int) -> None:
    line = MARKER + ' ' + json.dumps(rec, sort_keys=True, default=str)
    try:
        print(line, file=sys.stderr, flush=True)
    except Exception:
        pass
    base = os.environ.get(ENV_FILE)
    if base:
        try:
            d = os.path.dirname(base)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(f'{base}.rank{rank}.jsonl', 'a', encoding='utf-8') as fh:
                fh.write(line + '\n')
        except Exception as e:
            print(f'{MARKER}_FILE_ERROR {type(e).__name__}: {str(e)[:160]}', file=sys.stderr, flush=True)

def parse(lines: Iterable[str]) -> List[dict]:
    out = []
    for ln in lines:
        i = ln.find(MARKER + ' ')
        if i < 0 or ln[i + len(MARKER) + 1:i + len(MARKER) + 2] != '{':
            continue
        txt = ln[i + len(MARKER) + 1:].strip()
        try:
            out.append(json.loads(txt))
        except ValueError:
            out.append({'unparsed': txt[:400]})
    return out

def peaks_by_rank(records: Sequence[Mapping[str, Any]]) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for r in records:
        if 'rank' not in r:
            continue
        k = str(r['rank'])
        e = out.setdefault(k, {'peak_gb': None, 'device_used_gb': None, 'reserved_gb': None, 'last_stage': None, 'n_lines': 0, 'stages': {}})
        e['n_lines'] += 1
        e['last_stage'] = r.get('stage')
        for f in ('peak_gb', 'device_used_gb', 'reserved_gb'):
            v = r.get(f)
            if isinstance(v, (int, float)) and (e[f] is None or v > e[f]):
                e[f] = v
        if isinstance(r.get('peak_gb'), (int, float)):
            e['stages'][str(r.get('stage'))] = r['peak_gb']
    return out

def fit_peak_vs_P(points: Mapping[Any, float]) -> dict:
    pts = {int(p): float(v) for (p, v) in points.items() if v is not None}
    if len(pts) < 2:
        raise ValueError(f'fit_peak_vs_P: needs peaks at >= 2 distinct P, got {sorted(pts)} — refused by name')
    xs = [1.0 / p for p in sorted(pts)]
    ys = [pts[p] for p in sorted(pts)]
    n = len(xs)
    (mx, my) = (sum(xs) / n, sum(ys) / n)
    vx = sum(((x - mx) ** 2 for x in xs))
    if vx == 0:
        raise ValueError('fit_peak_vs_P: all P equal — refused by name')
    b = sum(((x - mx) * (y - my) for (x, y) in zip(xs, ys))) / vx
    a = my - b * mx
    fitted = {p: a + b / p for p in sorted(pts)}
    res = {p: round(pts[p] - fitted[p], 3) for p in sorted(pts)}
    ss_res = sum((v ** 2 for v in res.values()))
    ss_tot = sum(((y - my) ** 2 for y in ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return {'a': round(a, 3), 'b': round(b, 3), 'n': n, 'residuals': res, 'r2': round(r2, 4), 'points': {p: pts[p] for p in sorted(pts)}}
A_GROWTH_MAX = 1.5
B_RATIO_TARGET = 4.0
B_RATIO_TOL = 0.15
REACH_RATIO_MIN = 2.5

def scaling_verdict(fit_n: Mapping[str, Any], fit_2n: Mapping[str, Any], n_tokens: int, reach_p1: Optional[int]=None, reach_p8: Optional[int]=None, reference_b_per_n2: Optional[float]=None) -> dict:
    (a1, a2, b1, b2) = (float(fit_n['a']), float(fit_2n['a']), float(fit_n['b']), float(fit_2n['b']))
    checks: Dict[str, Any] = {}
    checks['a_growth'] = {'value': round(a2 / a1, 3) if a1 > 0 else None, 'max': A_GROWTH_MAX, 'pass': a1 > 0 and a2 / a1 <= A_GROWTH_MAX or (a1 <= 0 and a2 <= 0)}
    br = b2 / b1 if b1 != 0 else None
    checks['b_ratio'] = {'value': round(br, 3) if br is not None else None, 'target': B_RATIO_TARGET, 'tol': B_RATIO_TOL, 'pass': br is not None and abs(br - B_RATIO_TARGET) <= B_RATIO_TOL * B_RATIO_TARGET}
    if reach_p1 and reach_p8:
        rr = reach_p8 / float(reach_p1)
        checks['reach'] = {'value': round(rr, 3), 'min': REACH_RATIO_MIN, 'pass': rr >= REACH_RATIO_MIN}
    else:
        checks['reach'] = {'value': None, 'min': REACH_RATIO_MIN, 'pass': None, 'why': 'unjudged: N_max(P=1) and N_max(P=8) not both measured'}
    b_per_n2 = {'N': round(b1 / float(n_tokens) ** 2 * 1000000000.0, 4), '2N': round(b2 / float(2 * n_tokens) ** 2 * 1000000000.0, 4), 'unit': 'bytes per token^2 (b in GB, x P ranks)'}
    if reference_b_per_n2:
        b_per_n2['ratio_to_reference'] = round(b1 / float(n_tokens) ** 2 * 1000000000.0 / reference_b_per_n2, 3)
    decided = [c['pass'] for c in checks.values() if c['pass'] is not None]
    if decided and all(decided) and (checks['reach']['pass'] is None):
        word = 'PROVISIONAL (reach unjudged)'
    elif decided and all(decided):
        word = 'PASS'
    else:
        word = 'FAIL (' + ', '.join((k for (k, c) in checks.items() if c['pass'] is False)) + ')'
    return {'word': word, 'checks': checks, 'b_per_n2': b_per_n2, 'fits': {'N': dict(fit_n), '2N': dict(fit_2n)}, 'n_tokens': int(n_tokens)}

def _main(argv: Sequence[str]) -> int:
    if len(argv) >= 2 and argv[0] == 'parse':
        recs: List[dict] = []
        for p in argv[1:]:
            with open(p, encoding='utf-8', errors='replace') as fh:
                recs += parse(fh)
        print(json.dumps({'n_records': len(recs), 'by_rank': peaks_by_rank(recs), 'unparsed': sum((1 for r in recs if 'unparsed' in r))}, indent=1, sort_keys=True))
        return 0
    if len(argv) == 2 and argv[0] == 'fit':
        print(json.dumps(fit_peak_vs_P(json.loads(argv[1])), indent=1, sort_keys=True))
        return 0
    print(__doc__, file=sys.stderr)
    return 2
if __name__ == '__main__':
    sys.exit(_main(sys.argv[1:]))
