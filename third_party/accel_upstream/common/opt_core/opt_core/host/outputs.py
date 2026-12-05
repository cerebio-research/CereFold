from __future__ import annotations
import atexit
import collections
import copy
import os
import pickle
import sys
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from typing import Any, Callable, Dict, List, Optional, Tuple
from .. import report
from .events import HostEvent, HostRefused, require
LEVER = 'host.outputs'
MODES = ('thread', 'fork', 'spawn')
EXIT_UNDRAINED_LOSS = 70
GUARD_TIMEOUT_S = 120.0
GUARD_TAG = 'opt_core.host'
_LIVE = weakref.WeakSet()

def _kind(x: Any) -> str:
    mod = type(x).__module__
    if mod == 'torch' or mod.startswith('torch.'):
        torch = sys.modules.get('torch')
        if torch is not None and isinstance(x, torch.Tensor):
            return 'torch'
    if mod.startswith('jax') or mod.startswith('jaxlib'):
        return 'jax'
    return 'other'

def _leaves(tree: Any, path: Tuple=()) -> List[Tuple[Tuple, Any]]:
    if isinstance(tree, dict):
        out = []
        for k in tree:
            out.extend(_leaves(tree[k], path + (k,)))
        return out
    if isinstance(tree, (list, tuple)):
        out = []
        for (i, v) in enumerate(tree):
            out.extend(_leaves(v, path + (i,)))
        return out
    return [(path, tree)]

def _rebuild(tree: Any, repl: Dict[Tuple, Any], path: Tuple=()) -> Any:
    if isinstance(tree, dict):
        items = [(k, _rebuild(v, repl, path + (k,))) for (k, v) in tree.items()]
        try:
            return type(tree)(items)
        except Exception:
            return dict(items)
    if isinstance(tree, tuple) and hasattr(tree, '_fields'):
        return type(tree)(*[_rebuild(v, repl, path + (i,)) for (i, v) in enumerate(tree)])
    if isinstance(tree, (list, tuple)):
        seq = [_rebuild(v, repl, path + (i,)) for (i, v) in enumerate(tree)]
        return seq if isinstance(tree, list) else tuple(seq)
    return repl.get(path, tree)

def snapshot(item: Any) -> Any:
    if isinstance(item, dict):
        items = [(k, snapshot(v)) for (k, v) in item.items()]
        try:
            return type(item)(items)
        except Exception:
            return dict(items)
    if isinstance(item, tuple) and hasattr(item, '_fields'):
        return type(item)(*[snapshot(v) for v in item])
    if isinstance(item, (list, tuple)):
        seq = [snapshot(v) for v in item]
        return seq if isinstance(item, list) else tuple(seq)
    if item is None or isinstance(item, (str, bytes, int, float, bool)):
        return item
    if isinstance(item, (bytearray, memoryview)):
        return bytes(item)
    kind = _kind(item)
    if kind == 'torch':
        return item.detach().clone()
    if kind == 'jax':
        return item
    mod = type(item).__module__
    if (mod == 'numpy' or mod.startswith('numpy.')) and hasattr(item, 'copy'):
        return item.copy()
    return copy.deepcopy(item)

class PinnedPool:

    def __init__(self, max_bytes: int, *, name: str='pool') -> None:
        torch = require(LEVER, 'torch')
        if not torch.cuda.is_available():
            raise HostRefused(LEVER, 'no_cuda', part='pool')
        self._torch = torch
        (self.name, self.max_bytes) = (str(name), int(max_bytes))
        from ..mem.torch_hostpair import PinPool
        self._pool = PinPool(self.max_bytes, pageable=True, lever=LEVER)
        self._free: Dict[int, List[Any]] = collections.defaultdict(list)
        self._lock = threading.Lock()
        self._t = {'leases': 0, 'reuses': 0, 'allocations': 0, 'unpinned': 0}
        self._seen: set = set()
        self.events: List[HostEvent] = []

    @staticmethod
    def _bucket(nbytes: int) -> int:
        b = 1 << 12
        while b < nbytes:
            b <<= 1
        return b
    _REASON_OF_KIND = {'pin_budget_exceeded': 'over_budget', 'pin_alloc_failed': 'pin_failed'}

    def lease(self, nbytes: int):
        size = self._bucket(max(1, int(nbytes)))
        with self._lock:
            self._t['leases'] += 1
            if self._free[size]:
                self._t['reuses'] += 1
                return self._free[size].pop()
        (buf, denied) = self._pool.alloc_counted((size,), self._torch.uint8, tag=self.name)
        with self._lock:
            if denied is None:
                self._t['allocations'] += 1
            else:
                self._t['unpinned'] += 1
                reason = self._REASON_OF_KIND.get(denied, denied)
                if reason not in self._seen:
                    self._seen.add(reason)
                    self.events.append(HostEvent(LEVER, 'FALLBACK', reason, {'part': 'pool', 'max_bytes': self.max_bytes}))
        return buf

    def release(self, buf) -> None:
        if buf.is_pinned():
            with self._lock:
                self._free[buf.numel()].append(buf)

    def evidence(self) -> dict:
        return {'lever': LEVER, 'part': 'pool', 'pool': self.name, 'max_mib': self.max_bytes >> 20}

    def active_line(self, tag: str, name: str='F6.output_overlap', origin: str='core') -> str:
        ev = self.evidence()
        return HostEvent(LEVER, 'ACTIVE', '', {k: v for (k, v) in ev.items() if k != 'lever'}).lever_line(tag, name, origin)

    def tally(self) -> dict:
        with self._lock:
            out = dict(self._t)
        out.update(name=self.name, pinned_mib=self._pool.bytes_now >> 20)
        return out

    def tally_line(self, tag: str) -> str:
        t = self.tally()
        fields = collections.OrderedDict(((k, t[k]) for k in ('name', 'leases', 'reuses', 'allocations', 'unpinned', 'pinned_mib')))
        fields['part'] = 'pool'
        fields.move_to_end('part', last=False)
        return HostEvent(LEVER, 'TALLY', '', fields).line(tag)

def to_host(tree: Any, *, pool: Optional[PinnedPool]=None, leases: Optional[list]=None, stats: Optional[dict]=None) -> Any:
    leaves = _leaves(tree)
    repl: Dict[Tuple, Any] = {}
    census = {'leaves': 0, 'bytes': 0, 'pinned': 0, 'unpinned': 0, 'jax_leaves': 0}
    torch_leaves = [(p, x) for (p, x) in leaves if _kind(x) == 'torch' and x.device.type != 'cpu']
    jax_leaves = [(p, x) for (p, x) in leaves if _kind(x) == 'jax']
    if torch_leaves:
        torch = sys.modules['torch']
        pending = []
        for (path, x) in torch_leaves:
            src = x.detach().contiguous()
            nbytes = src.numel() * src.element_size()
            buf = pool.lease(nbytes) if pool is not None and nbytes else None
            if buf is not None:
                dst = buf[:nbytes].view(src.dtype).view(src.shape)
                census['pinned' if buf.is_pinned() else 'unpinned'] += 1
            else:
                dst = torch.empty(src.shape, dtype=src.dtype)
                census['unpinned'] += 1
            dst.copy_(src, non_blocking=src.device.type == 'cuda')
            pending.append((path, dst, buf))
            census['leaves'] += 1
            census['bytes'] += nbytes
        for dev in {x.device for (_, x) in torch_leaves}:
            if dev.type == 'cuda':
                torch.cuda.current_stream(dev).synchronize()
        for (path, dst, buf) in pending:
            if buf is not None and leases is None:
                repl[path] = dst.clone()
                pool.release(buf)
            else:
                repl[path] = dst
                if buf is not None:
                    leases.append(buf)
    if jax_leaves:
        jax = require(LEVER, 'jax')
        host_vals = jax.device_get([x for (_, x) in jax_leaves])
        for ((path, _), hv) in zip(jax_leaves, host_vals):
            repl[path] = hv
        census['jax_leaves'] = len(jax_leaves)
        census['leaves'] += len(jax_leaves)
    if stats is not None:
        stats.update(census)
    if not repl:
        return tree
    if not isinstance(tree, (dict, list, tuple)):
        return repl.get((), tree)
    return _rebuild(tree, repl)

def _call_pickled(blob: bytes) -> None:
    (write, item) = pickle.loads(blob)
    write(item)

def _label(item: Any, seq: int) -> str:
    if isinstance(item, dict):
        for k in ('path', 'name', 'file', 'id'):
            if k in item:
                return '#%d %s' % (seq, item[k])
    if isinstance(item, (tuple, list)) and item and isinstance(item[0], (str, bytes, os.PathLike)):
        return '#%d %s' % (seq, item[0])
    return '#%d %s' % (seq, type(item).__name__)

def _done(handle: Any) -> bool:
    return handle.done() if hasattr(handle, 'done') else handle.ready()

class AsyncWriter:

    def __init__(self, write: Callable[[Any], Any], *, workers: int=1, max_pending: int=4, name: str='writer', copy_on_submit: bool=True, mode: str='thread') -> None:
        if mode not in MODES:
            raise ValueError(f"unknown AsyncWriter mode {mode!r} (known: {'|'.join(MODES)})")
        if workers < 1 or max_pending < 1:
            raise ValueError('workers and max_pending must be >= 1')
        if mode != 'thread' and (not copy_on_submit):
            raise ValueError('copy_on_submit=False (the by-reference hand-off) exists in thread mode only: a fork/spawn worker receives the bytes pickled at submit')
        (self.write, self.name, self.workers, self.max_pending, self.mode) = (write, str(name), int(workers), int(max_pending), mode)
        self.copy_on_submit = bool(copy_on_submit)
        self._pool: Any = None
        self._slots = threading.BoundedSemaphore(self.max_pending)
        self._lock = threading.Lock()
        self._futures: List[Tuple[Any, Any]] = []
        self.failures: List[Tuple[Any, BaseException]] = []
        self._t = {'submitted': 0, 'written': 0, 'failed': 0}
        self._closed = False
        self._guarded = False
        self._tag = GUARD_TAG

    def submit(self, item: Any) -> Any:
        self._slots.acquire()
        try:
            with self._lock:
                if self._closed:
                    raise RuntimeError('AsyncWriter is closed')
                seq = self._t['submitted']
            if self.mode == 'thread':
                if self.copy_on_submit:
                    try:
                        payload = snapshot(item)
                    except Exception as e:
                        raise TypeError(f'HOST {LEVER} writer {self.name!r}: cannot snapshot item #{seq} ({type(e).__name__}: {e}); submit plain containers / arrays / bytes, or construct with copy_on_submit=False when the item is given up') from e
                else:
                    payload = item
                keep = payload
            else:
                try:
                    payload = pickle.dumps((self.write, item), protocol=pickle.HIGHEST_PROTOCOL)
                except Exception as e:
                    raise TypeError(f'HOST {LEVER} writer {self.name!r}: cannot pickle (write, item #{seq}) for a {self.mode} worker ({type(e).__name__}: {e}); `write` must be a module-level function and the item picklable') from e
                keep = _label(item, seq)
            pool = self._ensure_pool()
            with self._lock:
                if self._closed:
                    raise RuntimeError('AsyncWriter is closed')
                self._futures[:] = [(k, h) for (k, h) in self._futures if not _done(h)]
                self._t['submitted'] += 1
                if self.mode == 'thread':
                    handle = pool.submit(self._run, payload)
                else:
                    handle = pool.apply_async(_call_pickled, (payload,), callback=lambda _r: self._record(None, None), error_callback=lambda exc, k=keep: self._record(k, exc))
                self._futures.append((keep, handle))
        except BaseException:
            self._slots.release()
            raise
        return handle

    def _run(self, item: Any) -> Any:
        try:
            out = self.write(item)
            with self._lock:
                self._t['written'] += 1
            return out
        except BaseException as exc:
            with self._lock:
                self._t['failed'] += 1
                self.failures.append((item, exc))
            raise
        finally:
            self._slots.release()

    def _record(self, keep: Any, exc: Optional[BaseException]) -> None:
        try:
            with self._lock:
                if exc is None:
                    self._t['written'] += 1
                else:
                    self._t['failed'] += 1
                    self.failures.append((keep, exc))
        finally:
            self._slots.release()

    def _ensure_pool(self) -> Any:
        global _GUARD_REGISTERED, _GUARD_AFTER_MP
        if self._pool is None:
            if self.mode == 'thread':
                self._pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix=f'opt-core-{self.name}')
            else:
                import multiprocessing
                sys.stdout.flush()
                sys.stderr.flush()
                self._pool = multiprocessing.get_context(self.mode).Pool(self.workers)
            _LIVE.add(self)
            if not _GUARD_REGISTERED or (self.mode != 'thread' and (not _GUARD_AFTER_MP)):
                atexit.register(_exit_guard)
                _GUARD_REGISTERED = True
                _GUARD_AFTER_MP = _GUARD_AFTER_MP or self.mode != 'thread'
        return self._pool

    def pending(self) -> int:
        with self._lock:
            return sum((1 for (_, h) in self._futures if not _done(h)))

    def _wait(self, handle: Any, timeout: Optional[float]) -> bool:
        if self.mode == 'thread':
            try:
                handle.result(timeout=timeout)
            except FuturesTimeout:
                return handle.done()
            except Exception:
                return True
            return True
        handle.wait(timeout)
        return handle.ready()

    def _wait_all(self, timeout: Optional[float]=None) -> int:
        given_up: List[Any] = []
        while True:
            with self._lock:
                entries = [(k, h) for (k, h) in self._futures if not _done(h) and (not any((h is g for g in given_up)))]
            if not entries:
                return len(given_up)
            for (keep, h) in entries:
                if not self._wait(h, timeout):
                    given_up.append(h)
                    with self._lock:
                        self._t['failed'] += 1
                        self.failures.append((keep, TimeoutError(f'write still running after {timeout}s at exit')))

    def drain(self) -> None:
        self._wait_all()
        if self.failures:
            (item, exc) = self.failures[0]
            raise RuntimeError(f'HOST {LEVER} writer {self.name!r}: {len(self.failures)} write(s) failed; first item {item!r}') from exc

    def _shutdown_pool(self, *, terminate: bool=False) -> None:
        (pool, self._pool) = (self._pool, None)
        if pool is None:
            return
        if self.mode == 'thread':
            pool.shutdown(wait=not terminate)
        elif terminate:
            pool.terminate()
            pool.join()
        else:
            pool.close()
            pool.join()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        try:
            self.drain()
        finally:
            self._shutdown_pool()

    def __enter__(self) -> 'AsyncWriter':
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
            return
        try:
            self.close()
        except RuntimeError:
            pass

    def __del__(self) -> None:
        try:
            if self._undrained():
                self._guard()
        except Exception:
            pass

    def _undrained(self) -> bool:
        if self._closed or self._guarded or self._pool is None:
            return False
        with self._lock:
            failed = self._t['failed']
        return self.pending() > 0 or failed > 0

    def _guard(self) -> dict:
        self._guarded = True
        found = self.pending()
        try:
            hung = self._wait_all(timeout=GUARD_TIMEOUT_S)
            self._shutdown_pool(terminate=hung > 0)
        except Exception as e:
            with self._lock:
                for (keep, h) in self._futures:
                    if not _done(h):
                        self._t['failed'] += 1
                        self.failures.append((keep, e))
            self._pool = None
        self._closed = True
        t = self.tally()
        fields = collections.OrderedDict([('part', 'writer'), ('name', self.name), ('mode', self.mode), ('pending_at_exit', found), ('submitted', t['submitted']), ('written', t['written']), ('failed', t['failed'])])
        print(HostEvent(LEVER, 'TALLY', 'undrained_at_exit', fields).line(self._tag), file=sys.stderr, flush=True)
        if t['failed']:
            global _LOST_BEFORE_EXIT
            with _LOST_LOCK:
                _LOST_BEFORE_EXIT += int(t['failed'])
        return t

    def evidence(self) -> dict:
        return {'lever': LEVER, 'part': 'writer', 'writer': self.name, 'mode': self.mode, 'workers': self.workers, 'max_pending': self.max_pending, 'copy_on_submit': 'on' if self.copy_on_submit else 'off'}

    def active_line(self, tag: str, name: str='F6.output_overlap', origin: str='core') -> str:
        ev = self.evidence()
        return HostEvent(LEVER, 'ACTIVE', '', {k: v for (k, v) in ev.items() if k != 'lever'}).lever_line(tag, name, origin)

    def tally(self) -> dict:
        with self._lock:
            out = dict(self._t)
        out.update(name=self.name, mode=self.mode, pending=self.pending())
        return out

    def tally_line(self, tag: str) -> str:
        t = self.tally()
        fields = collections.OrderedDict([('part', 'writer')] + [(k, t[k]) for k in ('name', 'mode', 'submitted', 'written', 'failed', 'pending')])
        return HostEvent(LEVER, 'TALLY', '', fields).line(tag)

    def register_exit_tally(self, tag: str) -> bool:
        self._tag = str(tag)
        return report.register_exit_tally(tag + ':' + LEVER + ':' + self.name, lambda : self.tally_line(tag))
_GUARD_REGISTERED = False
_LOST_BEFORE_EXIT = 0
_LOST_LOCK = threading.Lock()
_GUARD_AFTER_MP = False

def _exit_guard() -> None:
    lost = 0
    for w in list(_LIVE):
        try:
            if w._undrained():
                w._guard()
        except Exception:
            lost += 1
    lost += _LOST_BEFORE_EXIT
    if lost:
        report.forced_exit(EXIT_UNDRAINED_LOSS)
