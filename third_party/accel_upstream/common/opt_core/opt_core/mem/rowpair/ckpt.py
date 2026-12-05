from __future__ import annotations
import hashlib
import json
import os
import random
import shutil
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from . import RowpairRefused
from ._torch import torch
from .dist import comm, env_int, world
__all__ = ['FORMAT', 'save_tag', 'load', 'list_complete', 'latest', 'save_cycle', 'load_cycle', 'latest_complete_cycle', 'rng_state', 'set_rng_state', 'sha256_file', 'feature_hash', 'cycle_tag', 'TrunkCheckpointer', 'precision_tag', 'ENV_RESUME_ALLOW_FEATS', 'REFUSED_FEATURES', 'REFUSED_PRECISION', 'REFUSED_DTYPE', 'HASH_CHUNK_BYTES']
FORMAT = 'rowpair.ckpt/v2'
TRUNK_FINAL = 'trunk_final'
ENV_RESUME_ALLOW_FEATS = 'ROWPAIR_RESUME_ALLOW_FEATS'
REFUSED_FEATURES = 'resume_refused:features_differ'
REFUSED_PRECISION = 'resume_refused:precision_differs'
REFUSED_DTYPE = 'resume_refused:dtype_differs'

def cycle_tag(cycle: int) -> str:
    return f'cycle_{int(cycle):03d}'

def _record(**facts) -> None:
    from .evidence import record_schedule
    record_schedule(**facts)

def sha256_file(path: str, block: int=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def _to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().to('cpu').contiguous()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for (k, v) in obj.items()}
    if isinstance(obj, (list, tuple)):
        seq = [_to_cpu(v) for v in obj]
        return seq if isinstance(obj, list) else tuple(seq)
    return obj
HASH_CHUNK_BYTES = 64 << 20

def _hash_tensor_bytes(h, t) -> None:
    if t.numel() == 0:
        return
    if t.dtype == torch.bool:
        t = t.view(torch.uint8)
    elif t.dtype == torch.bfloat16:
        t = t.view(torch.int16)
    mv = memoryview(t.numpy().reshape(-1)).cast('B')
    n = len(mv)
    step = max(1, int(HASH_CHUNK_BYTES))
    for i in range(0, n, step):
        h.update(mv[i:i + step])

def hash_tensor_leaf(h, path: str, o) -> None:
    t = o.detach()
    if t.is_cuda or not t.is_contiguous():
        t = t.to('cpu').contiguous()
    h.update(f'{path}|{t.dtype}|{tuple(t.shape)}|'.encode())
    _hash_tensor_bytes(h, t)

def feature_hash(obj) -> str:
    h = hashlib.sha256()

    def rec(o, path):
        if isinstance(o, torch.Tensor):
            hash_tensor_leaf(h, path, o)
        elif isinstance(o, dict):
            for k in sorted(o.keys(), key=str):
                rec(o[k], f'{path}/{k}')
        elif isinstance(o, (list, tuple)):
            for (i, v) in enumerate(o):
                rec(v, f'{path}/{i}')
        else:
            h.update(f'{path}|{o!r}'.encode())
    rec(obj, '')
    return h.hexdigest()

def rng_state() -> Dict[str, Any]:
    st = {'python': random.getstate(), 'torch_cpu': torch.get_rng_state()}
    try:
        import numpy as np
        st['numpy'] = np.random.get_state()
    except Exception:
        pass
    if torch.cuda.is_available():
        st['torch_cuda'] = torch.cuda.get_rng_state()
    return st

def set_rng_state(st: Dict[str, Any]) -> None:
    if 'python' in st:
        random.setstate(st['python'])
    if 'numpy' in st:
        try:
            import numpy as np
            np.random.set_state(st['numpy'])
        except Exception:
            pass
    if 'torch_cpu' in st:
        torch.set_rng_state(st['torch_cpu'].cpu() if isinstance(st['torch_cpu'], torch.Tensor) else st['torch_cpu'])
    if 'torch_cuda' in st and torch.cuda.is_available():
        torch.cuda.set_rng_state(st['torch_cuda'].cpu() if isinstance(st['torch_cuda'], torch.Tensor) else st['torch_cuda'])

class _HashingWriter(object):

    def __init__(self, path):
        self.f = os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 420), 'wb')
        self.h = hashlib.sha256()
        self.n = 0

    def write(self, b):
        self.h.update(b)
        self.n += len(b)
        return self.f.write(b)

    def flush(self):
        self.f.flush()

    def close(self):
        self.f.flush()
        os.fsync(self.f.fileno())
        self.f.close()

def _save_hashed(obj, path: str) -> Tuple[str, int]:
    w = _HashingWriter(path + '.tmp')
    try:
        torch.save(obj, w)
    finally:
        w.close()
    os.replace(path + '.tmp', path)
    return (w.h.hexdigest(), w.n)

def _write_json_atomic(obj, path: str) -> None:
    with os.fdopen(os.open(path + '.tmp', os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 420), 'w') as f:
        json.dump(obj, f, indent=1, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + '.tmp', path)

def precision_tag(word: Optional[str]=None, **tensors) -> Dict[str, Any]:
    tag: Dict[str, Any] = {'word': str(word) if word is not None else None}
    for (k, v) in tensors.items():
        if isinstance(v, torch.Tensor):
            tag[f'{k}_dtype'] = str(v.dtype).replace('torch.', '')
    return tag

def save_tag(root: str, tag: str, *, rank: int, P: int, shards: Optional[dict], replicated: Optional[dict]=None, meta: Optional[dict]=None, step=None, rng: bool=True, rng_state_override: Optional[dict]=None, poll_s: float=0.5, timeout_s: float=3600.0, log=None, features: Optional[str]=None) -> Optional[dict]:
    d = os.path.join(root, tag)
    os.makedirs(d, mode=493, exist_ok=True)
    t0 = time.time()
    mine = os.path.join(d, f'rank{rank}.pt')
    (sha, nb) = _save_hashed(_to_cpu(shards or {}), mine)
    _write_json_atomic({f'rank{rank}.pt': {'sha256': sha, 'bytes': nb, 'features': str(features) if features is not None else None}}, os.path.join(d, f'rank{rank}.json'))
    if int(rank) != 0:
        return None
    rp = os.path.join(d, 'replicated.pt')
    rst = rng_state_override if rng_state_override is not None else rng_state() if rng else None
    rep = {'tensors': _to_cpu(replicated or {}), 'rng': rst, 'meta': meta or {}}
    (rsha, rnb) = _save_hashed(rep, rp)
    files = {'replicated.pt': {'sha256': rsha, 'bytes': rnb}}
    deadline = time.time() + float(timeout_s)
    missing = list(range(int(P)))
    while True:
        still = []
        for r in missing:
            fp = os.path.join(d, f'rank{r}.json')
            if os.path.exists(fp):
                try:
                    with open(fp) as f:
                        files.update(json.load(f))
                except Exception:
                    still.append(r)
            else:
                still.append(r)
        missing = still
        if not missing:
            break
        if time.time() > deadline:
            raise TimeoutError(f'checkpoint {tag}: fragments from ranks {missing} did not appear within {timeout_s}s')
        time.sleep(poll_s)
    manifest = {'tag': tag, 'P': int(P), 'step': step, 'meta': meta or {}, 'files': files, 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'format': FORMAT}
    _write_json_atomic(manifest, os.path.join(d, 'manifest.json'))
    if log:
        tot = sum((v['bytes'] for v in files.values()))
        log(f'[ckpt] wrote {tag} ranks {P} bytes {tot} in {time.time() - t0:.1f}s (files={len(files)}, {tot / 2 ** 30:.2f} GiB)')
    return manifest

def _refusal(*paths: str) -> Optional[str]:
    uid = os.geteuid()
    for p in (os.path.dirname(os.path.abspath(paths[0])),) + paths:
        st = os.stat(p)
        why = None
        if st.st_mode & 18:
            why = f'{p} is writable by group or other (mode {st.st_mode & 4095:04o}); fix: chmod go-w {p}'
        elif uid != 0 and st.st_uid not in (uid, 0):
            why = f'{p} belongs to uid {st.st_uid}, not to this process (uid {uid}) or root; fix: name a ROWPAIR_CKPT_DIR of your own, or chown {p}'
        if why is not None:
            if why not in _REFUSALS_SAID:
                _REFUSALS_SAID.add(why)
                print(f'[opt_core.rowpair.ckpt] REFUSED checkpoint {os.path.dirname(os.path.abspath(paths[0]))}: {why} — not loaded, treated as absent', file=sys.stderr, flush=True)
            return why
    return None
_REFUSALS_SAID: set = set()

def list_complete(root: str) -> List[Tuple[str, dict]]:
    out = []
    if not root or not os.path.isdir(root):
        return out
    for tag in os.listdir(root):
        mp = os.path.join(root, tag, 'manifest.json')
        if os.path.exists(mp):
            try:
                with open(mp) as f:
                    out.append((tag, json.load(f)))
            except Exception:
                continue
    out.sort(key=lambda tm: (tm[1].get('step') if isinstance(tm[1].get('step'), (int, float)) else -1, os.path.getmtime(os.path.join(root, tm[0], 'manifest.json'))))
    return out

def latest(root: str, prefix: str='') -> Optional[str]:
    c = [t for (t, _) in list_complete(root) if t.startswith(prefix)]
    return c[-1] if c else None

def load(root: str, tag: str, *, rank: int, P: Optional[int]=None, map_location='cpu', verify: bool=True) -> dict:
    d = os.path.join(root, tag)
    mp = os.path.join(d, 'manifest.json')
    if not os.path.exists(mp):
        raise FileNotFoundError(f'checkpoint {tag} incomplete (no manifest.json) in {root}')
    with open(mp) as f:
        manifest = json.load(f)
    if manifest.get('format') != FORMAT:
        raise RowpairRefused(f"checkpoint {tag}: format {manifest.get('format')!r} is not {FORMAT!r}")
    if P is not None and int(manifest.get('P', -1)) != int(P):
        raise RowpairRefused(f"checkpoint {tag} was written with P={manifest.get('P')}, cannot load with P={P}")
    mine = os.path.join(d, f'rank{rank}.pt')
    rp = os.path.join(d, 'replicated.pt')
    why = _refusal(mp, mine, rp)
    if why is not None:
        raise FileNotFoundError(f'checkpoint {tag} in {root} refused, treated as absent: {why}')
    for p in (mine, rp):
        exp = manifest['files'][os.path.basename(p)]['sha256']
        got = sha256_file(p)
        if exp != got:
            raise IOError(f'sha256 mismatch for {p}: manifest {exp[:16]} != file {got[:16]}')
    shards = torch.load(mine, map_location=map_location, weights_only=False)
    rep = torch.load(rp, map_location=map_location, weights_only=False)
    return {'shards': shards, 'replicated': rep.get('tensors', {}), 'rng': rep.get('rng'), 'meta': rep.get('meta', {}), 'manifest': manifest}

def save_cycle(directory: str, cycle: int, rank: int, shards: dict, replicated: dict, rng_state_: Optional[dict]=None, *, meta: Optional[dict]=None, P: Optional[int]=None) -> str:
    P = world()[0] if P is None else int(P)
    tag = cycle_tag(cycle)
    m = dict(meta or {})
    m.setdefault('cycle', int(cycle))
    m.setdefault('kind', 'cycle')
    save_tag(directory, tag, rank=int(rank), P=P, shards=shards, replicated=replicated, meta=m, step=int(cycle), rng_state_override=rng_state_)
    return os.path.join(directory, tag, 'manifest.json')

def load_cycle(directory: str, cycle: int, rank: int, *, P: Optional[int]=None, map_location='cpu'):
    st = load(directory, cycle_tag(cycle), rank=int(rank), P=P, map_location=map_location, verify=True)
    return (st['shards'], st['replicated'], st['rng'])

def latest_complete_cycle(directory: str, world_: int) -> Optional[int]:
    best = None
    for (tag, man) in list_complete(directory):
        if not tag.startswith('cycle_') or int(man.get('P', -1)) != int(world_):
            continue
        files = man.get('files', {})
        if not all((f'rank{r}.pt' in files for r in range(int(world_)))):
            continue
        try:
            k = int(tag[len('cycle_'):])
        except ValueError:
            continue
        best = k if best is None else max(best, k)
    return best

def _owned(t):
    from .shard import storage_resizable
    return t if storage_resizable(t) else t.clone()

def _pinned_cpu_copy(t):
    if not isinstance(t, torch.Tensor):
        return t
    if t.is_cuda:
        h = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
        h.copy_(t)
        return h
    return t.detach().clone()

class TrunkCheckpointer(object):

    def __init__(self, query_id: str, seed, N: int, root: Optional[str]=None, every: Optional[int]=None, resume=None, keep: Optional[int]=None, log=None, phase_log=None, *, features=None, precision: Optional[str]=None, dtype=None, allow_features: Optional[bool]=None):
        self.root_base = root if root is not None else os.environ.get('ROWPAIR_CKPT_DIR', '')
        self.enabled = bool(self.root_base)
        self.query = f'{query_id}_{seed}'
        self.root = os.path.join(self.root_base, self.query) if self.enabled else ''
        self.N = int(N)
        dflt_every = 1 if self.N >= 8000 else 0
        self.every = env_int('ROWPAIR_CKPT_EVERY', dflt_every) if every is None else int(every)
        rmode = os.environ.get('ROWPAIR_RESUME', '1') if resume is None else resume if isinstance(resume, str) else '1' if resume else '0'
        self.resume = rmode not in ('0', '', 'false', 'no')
        self.require_final = rmode == TRUNK_FINAL
        self.restore_rng = os.environ.get('ROWPAIR_RESUME_RNG', '1') == '1'
        self.keep = env_int('ROWPAIR_CKPT_KEEP', 1) if keep is None else int(keep)
        self.async_ = os.environ.get('ROWPAIR_CKPT_ASYNC', '0') == '1'
        self.fatal = os.environ.get('ROWPAIR_CKPT_FATAL', '0') == '1'
        self.log = log if log is not None else comm().log
        self.phase_log = phase_log
        self._thread = None
        self._thread_err = None
        (self._features_obj, self._features_digest, self._features_done) = (None, None, True)
        if isinstance(features, str) and len(features) == 64:
            self._features_digest = features.lower()
        elif features is not None:
            if self.enabled:
                (self._features_obj, self._features_done) = (features, False)
        self.precision = str(precision) if precision is not None else None
        self.dtype = str(dtype).replace('torch.', '') if dtype is not None else None
        self.allow_features = os.environ.get(ENV_RESUME_ALLOW_FEATS, '0').strip() not in ('', '0', 'false', 'no', 'off') if allow_features is None else bool(allow_features)
        self.last_written = None
        self.resumed_from = None

    @property
    def features(self) -> Optional[str]:
        return self.digest_features()

    def digest_features(self) -> Optional[str]:
        if not self._features_done:
            t0 = time.time()
            self._features_digest = feature_hash(self._features_obj)
            (self._features_obj, self._features_done) = (None, True)
            self.log(f'[ckpt] feature digest {self._features_digest[:12]} ({time.time() - t0:.1f}s)')
        return self._features_digest

    def phase(self, name: str) -> None:
        if self.phase_log is not None:
            try:
                self.phase_log(name)
            except Exception:
                pass
        elif torch.cuda.is_available():
            self.log(f'phase {name}: max_alloc={torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB reserved={torch.cuda.memory_reserved() / 2 ** 30:.2f} GiB')

    def _meta(self, layout, cycle: int, kind: str, tensors: Optional[dict]=None) -> dict:
        return {'kind': kind, 'cycle': int(cycle), 'N': int(layout.N), 'P': int(layout.P), 'parts': [list(p) for p in layout.parts], 'align': layout.align, 'B': int(layout.B), 'policy': layout.policy, 'query': self.query, 'precision': precision_tag(self.precision, **tensors or {}), 'features_rank0': self.features}

    def _join(self) -> None:
        if self._thread is not None:
            self._thread.join()
            self._thread = None
            if self._thread_err is not None:
                e = self._thread_err
                self._thread_err = None
                if self.fatal:
                    raise RuntimeError(f'async checkpoint write failed: {e}')
                self.log(f'[ckpt] WRITE FAILED (non-fatal; tag incomplete, retried at the next boundary): {type(e).__name__}: {e}')

    def _do_save(self, tag, layout, shards, replicated, meta, step, rank, rng_st):
        man = save_tag(self.root, tag, rank=rank, P=layout.P, shards=shards, replicated=replicated, meta=meta, step=step, rng_state_override=rng_st, log=self.log, features=self.features)
        self.last_written = tag
        _record(ckpt_wrote=tag)
        if rank == 0 and self.keep > 0 and tag.startswith('cycle_'):
            self._prune()
        return man

    def _save(self, tag, layout, shards, replicated, meta, step):
        self._join()
        rank = comm().rank
        rng_st = rng_state()
        if self.async_:
            hs = {k: _pinned_cpu_copy(v) for (k, v) in shards.items()}
            hr = {k: _pinned_cpu_copy(v) for (k, v) in replicated.items()}

            def body():
                try:
                    self._do_save(tag, layout, hs, hr, meta, step, rank, rng_st)
                except BaseException as e:
                    self._thread_err = e
            self._thread = threading.Thread(target=body, name=f'rowpair-ckpt-{tag}-r{rank}', daemon=True)
            self._thread.start()
            return None
        try:
            return self._do_save(tag, layout, shards, replicated, meta, step, rank, rng_st)
        except Exception as e:
            if self.fatal:
                raise
            self.log(f'[ckpt] WRITE FAILED (non-fatal; tag incomplete): {type(e).__name__}: {e}')
            return None

    def maybe_save_cycle(self, cycle: int, *, layout, s, z_loc):
        if not self.enabled or self.every <= 0 or (int(cycle) + 1) % self.every != 0:
            return None
        return self._save(cycle_tag(cycle), layout, {'z_loc': z_loc}, {'s': s}, self._meta(layout, cycle, 'cycle', {'z': z_loc, 's': s}), int(cycle))

    def save_trunk_final(self, *, layout, s_input, s, z_loc, cycle: int):
        if not self.enabled:
            return None
        return self._save(TRUNK_FINAL, layout, {'z_loc': z_loc}, {'s': s, 's_input': s_input}, self._meta(layout, cycle, TRUNK_FINAL, {'z': z_loc, 's': s, 's_input': s_input}), int(cycle))

    def finalize(self) -> None:
        self._join()

    def _prune(self) -> None:
        tags = [t for (t, m) in list_complete(self.root) if t.startswith('cycle_')]
        for t in tags[:-self.keep]:
            shutil.rmtree(os.path.join(self.root, t), ignore_errors=True)

    def compatible(self, man: dict, layout) -> bool:
        m = man.get('meta', {})
        return man.get('format') == FORMAT and int(man.get('P', -1)) == layout.P and (int(m.get('N', -1)) == layout.N) and ([list(p) for p in m.get('parts', [])] == [list(p) for p in layout.parts])

    def why_incompatible(self, man: dict, layout) -> str:
        m = man.get('meta', {})
        if man.get('format') != FORMAT:
            return f"format {man.get('format')} != {FORMAT}"
        if int(man.get('P', -1)) != layout.P:
            return f"P {man.get('P')} != {layout.P}"
        if int(m.get('N', -1)) != layout.N:
            return f"N {m.get('N')} != {layout.N}"
        return 'row partition differs'

    def check_identity(self, tag: str, man: dict, rank: int) -> str:
        theirs = (man.get('files', {}).get(f'rank{rank}.pt') or {}).get('features')
        mine = self.features
        if theirs != mine:
            detail = f"{tag}: rank {rank} feature digest {(str(theirs)[:12] if theirs else 'unrecorded')} (checkpoint) != {(str(mine)[:12] if mine else 'unrecorded')} (this run) — the checkpoint was written for other inputs"
            if not self.allow_features:
                _record(ckpt_resume=f'{REFUSED_FEATURES}:{tag}')
                raise RowpairRefused(f'{REFUSED_FEATURES}: {detail}; {ENV_RESUME_ALLOW_FEATS}=1 resumes anyway (named)')
            self.log(f'[ckpt] resume from {tag}: features DIFFER — ALLOWED by {ENV_RESUME_ALLOW_FEATS}=1 ({detail})')
            word = f'digest DIFFERS (allowed: {ENV_RESUME_ALLOW_FEATS}=1)'
        else:
            word = 'digest ok' if mine is not None else 'digest unrecorded'
        prec = (man.get('meta', {}).get('precision') or {}).get('word')
        if prec != self.precision:
            _record(ckpt_resume=f'{REFUSED_PRECISION}:{tag}')
            raise RowpairRefused(f"{REFUSED_PRECISION}: {tag} was written by a '{prec}' line; this line is '{self.precision}' (a shard resumed into another precision continues different arithmetic)")
        return word

    @property
    def read_root(self) -> str:
        rd = os.environ.get('ROWPAIR_CKPT_READ_DIR')
        if not rd:
            return self.root
        key = os.path.basename(os.path.normpath(self.root))
        cand = os.path.join(rd, key)
        return cand if os.path.isdir(cand) else rd

    def find_resume(self, layout):
        if not (self.enabled and self.resume) or not os.path.isdir(self.read_root):
            return (None, None)
        complete = dict(list_complete(self.read_root))
        for t in sorted(complete):
            try:
                why = _refusal(*(os.path.join(self.read_root, t, n) for n in ('manifest.json', f'rank{comm().rank}.pt', 'replicated.pt')))
            except OSError:
                why = None
            if why is not None:
                del complete[t]
        for t in sorted(complete):
            if not self.compatible(complete[t], layout):
                self.log(f'[ckpt] {t} passed over: {self.why_incompatible(complete[t], layout)}')
        want = os.environ.get('ROWPAIR_RESUME_TAG', '').strip()
        if want:
            if want in complete and self.compatible(complete[want], layout):
                return (want, complete[want])
            raise RowpairRefused(f'ROWPAIR_RESUME_TAG={want} not complete/compatible under {self.read_root} (complete: {sorted(complete)})')
        if TRUNK_FINAL in complete and self.compatible(complete[TRUNK_FINAL], layout):
            return (TRUNK_FINAL, complete[TRUNK_FINAL])
        cyc = sorted((t for t in complete if t.startswith('cycle_') and self.compatible(complete[t], layout)))
        if cyc:
            return (cyc[-1], complete[cyc[-1]])
        return (None, None)

    def try_resume(self, *, layout, device, num_cycles: Optional[int]=None):
        if self.enabled:
            self.digest_features()
        (tag, man) = self.find_resume(layout)
        if self.require_final and tag != TRUNK_FINAL:
            raise RowpairRefused(f'ROWPAIR_RESUME=trunk_final but no complete/compatible trunk_final checkpoint under {self.read_root} (N={layout.N}, P={layout.P})')
        if tag is None:
            _record(ckpt_resume='none')
            return None
        rank = comm().rank
        digest_word = self.check_identity(tag, man, rank)
        st = load(self.read_root, tag, rank=rank, P=layout.P, map_location='cpu', verify=True)
        z_loc = _owned(st['shards']['z_loc'].to(device))
        if self.dtype is not None and str(z_loc.dtype).replace('torch.', '') != self.dtype:
            _record(ckpt_resume=f'{REFUSED_DTYPE}:{tag}')
            raise RowpairRefused(f"{REFUSED_DTYPE}: {tag} holds a {z_loc.dtype} pair shard; this line's trunk produces {self.dtype}")
        rep = st['replicated']
        if st.get('rng') is not None and self.restore_rng:
            set_rng_state(st['rng'])
        out = {'tag': tag, 'cycle': int(st['meta']['cycle']), 'z_loc': z_loc, 's': _owned(rep['s'].to(device))}
        if tag == TRUNK_FINAL:
            out['s_input'] = _owned(rep['s_input'].to(device))
        if int(z_loc.shape[-3]) != layout.n_loc or int(z_loc.shape[-2]) != layout.N:
            raise RowpairRefused(f'resume {tag}: shard shape {tuple(z_loc.shape)} does not match layout rows {layout.r0}:{layout.r1} of N={layout.N}')
        self.resumed_from = tag
        _record(ckpt_resume=tag)
        prec = (st.get('manifest', {}).get('meta', {}).get('precision') or man.get('meta', {}).get('precision') or {}).get('word')
        self.log(f"[ckpt] resume from {tag} (cycle {out['cycle']}) {digest_word} (sha256 verified; precision {prec}; read_root={('own' if self.read_root == self.root else self.read_root)})")
        return out
