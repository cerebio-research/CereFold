import contextlib
import hashlib
import importlib.util
import json
import os
import sys
import threading
ACTIVE_PKG = 'v6.1'
ARCH = 'sm_90a'
KERNEL = 'k3v6'
C = 256
N_MIN = 16
TRITON_MIN = (3, 6)
LOADCHECK = {'regs': 168, 'local_bytes': 0}
ZERO_TILE_RESIDUAL = True
FACE_MODULE = 'opt_core_kernels_trimul_esm_v61_face'
GATE_MODULE = 'opt_core_kernels_trimul_esm_v61_gate'
NOT_CARRIED = ('README.md', 'src/SOURCES.json')
RESTATED = {'python/face.py': '21', 'tests/vectors/vectors.json': '1306', 'src/ef2_trimul_v6.py': '520-523', 'bin/manifest.json': '15'}
DIGESTS = {'CELLS.json': '33a56ace48e5a502d4311e7a0bad7c638f5200c04b3c8e360e61f9061ee7cb7e', 'SHA256SUMS': 'd1a0d844844728fd7050ad59ca028a0d458e634c59733f72fe7d450a7dd54c43', 'VERSION': 'aca65051611b86150b1acec60d4e959818d21332e20328a35f986329cc144f41', 'bin/k3v6.1_fastsig0_lnfold1.sm_90a.cubin': 'ef4b5b2f3ef0d24c7550ffe7c294d5f31537c2070499b0431263ec2c6e2881ce', 'bin/k3v6.1_fastsig1_lnfold1.sm_90a.cubin': '7fb328f9bff9ea39f9d32f3c81844b118f7c0cde7baa304ee471443abdc332af', 'bin/manifest.json': '59742cdf114a90ce1f225c2e9a205f23fecc86ed82f21fc72a0126431e1a8998', 'python/face.py': '8d2378c015ca2b311d67e674508ad8f4a89a669cd97ab3f66e3d848699dbec2e', 'src/PATCHES/k3v6_release_ordering_fix.diff': '10f4ed4d4e4a4f10012d389deb6377ff50f6db186597391406e2fd9cba6cae79', 'src/ef2_trimul_v5.py': 'a96d57bf7a294828835ef1e694b975f28076f4d15ce6ac0803637abaea5d296a', 'src/ef2_trimul_v6.py': '943a98bc7b58c705b911aafc7ebf70b9c4cb1da8f2bdd8444970deabf568dd2b', 'src/ef2_w4_fpf_trimul_v4_cells.json': 'ea6f9639180ea896aaeff125d0b6de111a10e0c043e045ae924a2c63fd611bd9', 'src/k3v6.cu': '92156718392b7ec09d58ab000c6ec9d9ce80685981680a4a32c6eb97a26e423c', 'tests/test_vectors.py': 'c267d5573a347525a59b94bbc652762e15467425f06ccb2ae7313b1335807047', 'tests/vectors/vectors.json': '8d57a79354a0bc17b6adba0811768ec0ec387c94221b823e2fbe314e6f416245', 'tests/vectors/vectors.pt': 'f74c061cea469d128727c687e7eec14d422971cd6c351e03de1ab2ac938e1c7c'}
K3_SRC_SHA256 = '558a71ac1cc047bfe3301d9d603ed56b44478b990dd4d6d585a86533b516ca1f'
HERE = os.path.dirname(os.path.abspath(__file__))
_LOCK = threading.Lock()
_BIND_LOCK = threading.RLock()
_STATE = {}
__all__ = ['ACTIVE_PKG', 'foreign_check', 'foreign_digests', 'foreign_modules', 'carried_binding', 'carried_module', 'PKG_MODULE_NAMES', 'ARCH', 'C', 'N_MIN', 'DIGESTS', 'Unavailable', 'pkg_dir', 'verify_digests', 'manifest', 'face', 'install', 'report', 'pack', 'check', 'forward', 'describe']

class Unavailable(RuntimeError):

    def __init__(self, kind, detail=''):
        RuntimeError.__init__(self, 'esm_v61@%s: %s%s' % (ACTIVE_PKG, kind, ' (%s)' % detail if detail else ''))
        self.kind = kind
        self.reason = kind

def pkg_dir(pkg=''):
    return os.path.join(HERE, 'pkg', pkg or ACTIVE_PKG)

def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda : f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def verify_digests(pkg=''):
    root = pkg_dir(pkg)
    if not os.path.isdir(root):
        raise Unavailable('digest:pkg/%s(absent)' % (pkg or ACTIVE_PKG))
    for rel in sorted(DIGESTS):
        p = os.path.join(root, rel)
        if not os.path.isfile(p):
            raise Unavailable('digest:%s(absent)' % rel)
        if _sha256(p) != DIGESTS[rel]:
            raise Unavailable('digest:%s' % rel)
        if rel.endswith('.cubin'):
            from opt_core.gates import binary_refusal
            why = binary_refusal(p)
            if why:
                raise Unavailable('digest:%s(%s)' % (rel, why))
    for rel in NOT_CARRIED:
        if os.path.exists(os.path.join(root, rel)):
            raise Unavailable('digest:%s(not part of the carried payload)' % rel)
    return dict(DIGESTS)

def manifest(pkg=''):
    with open(os.path.join(pkg_dir(pkg), 'bin', 'manifest.json'), encoding='utf-8') as f:
        return json.load(f)

def cubins(pkg=''):
    out = {}
    for ent in manifest(pkg).get('kernels', []):
        if ent.get('kernel') == KERNEL:
            out[int(ent['fastsig']), int(ent['lnfold'])] = dict(cubin=ent['cubin'], cubin_sha256=ent['cubin_sha256'], cubin_bytes=ent['cubin_bytes'], arch=ent['arch'], regs=ent.get('regs'), lmem=ent.get('lmem'))
    return out

def _load_by_path(name, path):
    m = sys.modules.get(name)
    if m is not None and os.path.abspath(getattr(m, '__file__', '') or '') == os.path.abspath(path):
        return m
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m

def face(pkg=''):
    return _load_by_path(FACE_MODULE + ('_' + pkg.replace('.', '_') if pkg else ''), os.path.join(pkg_dir(pkg), 'python', 'face.py'))
PKG_MODULE_NAMES = ('ef2_trimul_v6', 'ef2_trimul_v5')

def _is_carried(m):
    f = os.path.abspath(getattr(m, '__file__', '') or '')
    return bool(f) and f.startswith(os.path.abspath(pkg_dir()) + os.sep)

def foreign_modules():
    return {n: m for n in PKG_MODULE_NAMES for m in (sys.modules.get(n),) if m is not None and (not _is_carried(m))}

@contextlib.contextmanager
def carried_binding(F=None):
    F = F if F is not None else face()
    (parked, placed) = ({}, {})
    with _BIND_LOCK:
        for name in PKG_MODULE_NAMES:
            m = sys.modules.get(name)
            if m is not None and (not _is_carried(m)):
                parked[name] = sys.modules.pop(name)
            ours = (getattr(F, '_MODS', None) or {}).get(name)
            if ours is not None and _is_carried(ours) and (sys.modules.get(name) is not ours):
                placed[name] = ours
                sys.modules[name] = ours
        try:
            yield parked
        finally:
            for (name, ours) in placed.items():
                if sys.modules.get(name) is ours:
                    del sys.modules[name]
            for (name, m) in parked.items():
                sys.modules[name] = m
_CACHE_DIRS: dict = {}

def _private_cache_dir(path: str, tag: str, own_only: bool=False) -> str:
    import stat
    if path in _CACHE_DIRS:
        return _CACHE_DIRS[path]
    os.makedirs(path, mode=448, exist_ok=True)
    (uid, why) = (os.geteuid(), None)
    names = [''] + (sorted(os.listdir(path)) if os.stat(path).st_mode & 9 else [])
    for name in names:
        p = os.path.join(path, name) if name else path
        st = os.lstat(p) if own_only else os.stat(p)
        if own_only and (not name) and (os.path.islink(p) or st.st_uid != uid):
            why = f'{p} is a symbolic link or belongs to uid {st.st_uid}, not to this process (uid {uid}); fix: remove it, or name a directory of your own'
        elif st.st_mode & 18 and (not stat.S_ISLNK(st.st_mode)):
            why = f'{p} is writable by group or other (mode {st.st_mode & 4095:04o}); fix: chmod go-w {p}'
        elif uid != 0 and st.st_uid not in (uid, 0):
            why = f'{p} belongs to uid {st.st_uid}, not to this process (uid {uid}) or root; fix: name a cache directory of your own, or chown {p}'
        if why is not None:
            break
    out = path
    if why is not None:
        import tempfile
        out = tempfile.mkdtemp(prefix=tag + '-')
        print(f'[opt_core] {tag}: REFUSED cache directory {path}: {why} — nothing in it is loaded; this process compiles again, privately, in {out}', file=sys.stderr, flush=True)
    _CACHE_DIRS[path] = out
    return out

def _jit_dir_private(carried_jit_dir):
    import tempfile
    d = carried_jit_dir()
    shared = os.path.join(tempfile.gettempdir(), 'esmfold2_opt_nvrtc')
    own = d == shared
    try:
        return _private_cache_dir('%s-uid%d' % (shared, os.getuid()) if own else d, 'esm_v61_nvrtc', own_only=own)
    except OSError:
        return d

def carried_module(name='ef2_trimul_v6'):
    F = sys.modules.get(FACE_MODULE)
    m = (getattr(F, '_MODS', None) or {}).get(name) if F is not None else None
    return m if m is not None and _is_carried(m) else None

def _triton_word():
    try:
        import triton
        import triton.language as tl
    except ImportError as e:
        raise Unavailable('import:triton(%s)' % str(e).split('\n')[0][:60].replace(' ', '_'))
    v = str(getattr(triton, '__version__', '0.0'))
    mm = tuple((int(x) for x in (v.split('.') + ['0'])[:2] if x.isdigit()))
    if len(mm) < 2 or mm < TRITON_MIN or (not hasattr(tl, 'make_tensor_descriptor')) or (not hasattr(triton, 'set_allocator')):
        raise Unavailable('triton:%s<3.6(tl.make_tensor_descriptor)' % v)
    return v

def foreign_digests(m):
    src = getattr(m, 'K3_SRC', None)
    k3 = hashlib.sha256(src.encode()).hexdigest() if isinstance(src, str) else None
    cub = {}
    f = getattr(m, '__file__', None)
    if f:
        man = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(f))), 'bin', 'manifest.json')
        try:
            with open(man, encoding='utf-8') as fh:
                j = json.load(fh)
            for ent in j.get('kernels') or j.get('cubins') or []:
                if isinstance(ent, dict) and ent.get('cubin') and ent.get('cubin_sha256'):
                    cub[str(ent['cubin'])] = str(ent['cubin_sha256'])
        except (OSError, ValueError, AttributeError):
            pass
    return (k3, cub)

def foreign_check(name, m):
    if name != 'ef2_trimul_v6':
        return None
    (k3, cub) = foreign_digests(m)
    if k3 is None:
        raise Unavailable('foreign_module_digest_unknown:%s' % name, getattr(m, '__file__', '?'))
    if k3 != K3_SRC_SHA256:
        raise Unavailable('foreign_module_digest_mismatch:%s:kit_%s!=core_%s' % (name, k3[:8], K3_SRC_SHA256[:8]), getattr(m, '__file__', '?'))
    ours = {str(e.get('cubin_sha256')) for e in manifest().get('kernels') or manifest().get('cubins') or [] if isinstance(e, dict) and e.get('cubin_sha256')}
    bad = sorted((v for v in cub.values() if ours and v not in ours))
    if bad:
        raise Unavailable('foreign_module_digest_mismatch:%s:cubin_kit_%s!=core_%s' % (name, bad[0][:8], sorted(ours)[0][:8]), getattr(m, '__file__', '?'))
    return k3

def install(binding=None, gate=True, device=None):
    with _LOCK:
        rep = _STATE.get('report')
        if rep is not None:
            return rep
        err = _STATE.get('error')
        if err is not None:
            raise Unavailable(err[0], err[1])
        try:
            rep = _install(binding, gate, device)
        except Unavailable as e:
            _STATE['error'] = (e.kind, str(e))
            raise
        except Exception as e:
            from ....oom import is_oom
            if is_oom(e):
                raise
            err = Unavailable('load_failed:%s' % type(e).__name__, str(e).split('\n')[0][:200])
            _STATE['error'] = (err.kind, str(err))
            raise err from e
        _STATE['report'] = rep
        return rep

def _install(binding, gate, device):
    verify_digests()
    from . import cudrv
    try:
        word = cudrv.ensure(binding)
    except cudrv.Unresolvable as e:
        raise Unavailable('driver:%s' % str(e).replace(' ', '_')[:100])
    try:
        import torch
    except ImportError as e:
        raise Unavailable('import:torch(%s)' % str(e).split('\n')[0][:60].replace(' ', '_'))
    if not torch.cuda.is_available():
        raise Unavailable('device:none(cuda only)')
    dev = torch.device(device) if device is not None else torch.device('cuda', torch.cuda.current_device())
    cc = torch.cuda.get_device_capability(dev)
    if tuple(cc) != (9, 0):
        raise Unavailable('cc:%d.%d!=9.0(sm_90a cubin)' % (cc[0], cc[1]))
    tv = _triton_word()
    F = face()
    foreign = foreign_modules()
    for (name, m) in foreign.items():
        foreign_check(name, m)
    try:
        with carried_binding(F):
            v6m = F._import('ef2_trimul_v6', 'ef2_trimul_v6.py')
            v6m._drv = cudrv.modules
            v6m._jit_dir = lambda _carried=v6m._jit_dir: _jit_dir_private(_carried)
            with torch.cuda.device(dev):
                (v5, v6) = F.load(prebuilt=True)
        for name in PKG_MODULE_NAMES:
            ours = (getattr(F, '_MODS', None) or {}).get(name)
            if ours is None or not _is_carried(ours):
                raise Unavailable('foreign_module_bound:%s' % name, getattr(ours, '__file__', '?'))
        if v6 is not carried_module('ef2_trimul_v6') or not hasattr(v6, '_Kernel') or (not hasattr(v6, '_STATE')):
            raise Unavailable('foreign_module_bound:ef2_trimul_v6', getattr(v6, '__file__', '?'))
    except ImportError as e:
        raise Unavailable('import:%s(%s)' % (getattr(e, 'name', None) or 'module', str(e).split('\n')[0][:60].replace(' ', '_')))
    except RuntimeError as e:
        raise Unavailable('prebuilt:%s' % str(e).split('\n')[0][:160].replace(' ', '_'))
    if hashlib.sha256(v6.K3_SRC.encode()).hexdigest() != K3_SRC_SHA256:
        raise Unavailable('digest:K3_SRC')
    want = cubins()
    have = getattr(v6, '_STATE', {}).get('kernels', {})
    kern_facts = {}
    for (key, ent) in sorted(want.items()):
        kern = have.get(key)
        if kern is None:
            raise Unavailable('prebuilt:%s(not loaded)' % ent['cubin'])
        attrs = cudrv.func_attrs(kern.func)
        if attrs.get('regs') != LOADCHECK['regs'] or attrs.get('local_bytes') != LOADCHECK['local_bytes']:
            raise Unavailable('loadcheck:%s(regs=%s,local=%s;want %d,%d)' % (ent['cubin'], attrs.get('regs'), attrs.get('local_bytes'), LOADCHECK['regs'], LOADCHECK['local_bytes']))
        kern_facts['fastsig%d_lnfold%d' % key] = dict(cubin=ent['cubin'], sha256=ent['cubin_sha256'], bytes=ent['cubin_bytes'], regs=attrs['regs'], local_bytes=attrs['local_bytes'], binary_version=attrs.get('binary_version'), smem_bytes=int(kern.smem))
    gate_word = 'skipped'
    gate_lines = []
    if gate:
        (rc, gate_lines) = run_gate(verbose=False)
        fails = [l for l in gate_lines if l.startswith('FAIL')]
        if rc != 0 or fails:
            raise Unavailable('gate:%d_fail(rc=%s)' % (len(fails), rc), '; '.join(fails[:3]))
        gate_word = 'pass(%d bitwise, %d tolerance, %d lines)' % (sum((l.startswith('BITWISE') for l in gate_lines)), sum((l.startswith('TOLERANCE') for l in gate_lines)), len(gate_lines))
    try:
        cell = F.cell(dev)[1]
    except Exception as e:
        cell = 'unresolved(%s)' % str(e)[:60]
    props = torch.cuda.get_device_properties(dev)
    return dict(pkg=ACTIVE_PKG, arch=ARCH, binding=word, driver=cudrv.driver_version(), torch=str(torch.__version__), triton=tv, device=str(props.name), cc='%d.%d' % tuple(cc), kernels=kern_facts, gate=gate_word, cell=cell, foreign_modules=dict(F.describe().get('foreign_modules') or {}), zero_tile_residual=bool(ZERO_TILE_RESIDUAL))

def run_gate(verbose=False):
    G = _load_by_path(GATE_MODULE, os.path.join(pkg_dir(), 'tests', 'test_vectors.py'))
    import io
    buf = io.StringIO()
    with carried_binding(), contextlib.redirect_stdout(buf):
        rc = G.main(verbose=True)
    lines = [l.strip() for l in buf.getvalue().split('\n') if l.strip()]
    if verbose:
        sys.stdout.write('\n'.join(lines) + '\n')
    verdicts = [l for l in lines if l.split(' ', 1)[0] in ('BITWISE', 'TOLERANCE', 'FAIL', 'N/A', 'differs')]
    return (rc, verdicts)

def report():
    return _STATE.get('report')

def pack(weights):
    import torch
    w = weights
    F = face()
    try:
        return F.pack_weights(w['ln_in_w'], w['ln_in_b'], torch.cat([w['w_ap'], w['w_bp']], 0), torch.cat([w['w_ag'], w['w_bg']], 0), w['ln_out_w'], w['ln_out_b'], w['w_o'], w['w_og'])
    except ValueError as e:
        raise Unavailable('shape:%s' % str(e).split('\n')[0][:100].replace(' ', '_'))

def check(z, wp):
    import torch
    if not z.is_cuda:
        raise Unavailable('device:%s(cuda only)' % z.device.type)
    if z.dtype != torch.bfloat16:
        raise Unavailable('dtype:%s!=bf16' % str(z.dtype).replace('torch.', ''))
    if z.dim() not in (3, 4) or z.shape[-2] != z.shape[-3]:
        raise Unavailable('shape:%s(z must be [N,N,C] or [B,N,N,C])' % (tuple(z.shape),))
    (Cz, N) = (int(z.shape[-1]), int(z.shape[-2]))
    if Cz != C or int(wp['C']) != C or int(wp['CH']) != C:
        raise Unavailable('c_z=%d,c_hidden=%d!=%d' % (Cz, int(wp['CH']), C))
    if N < N_MIN:
        raise Unavailable('n<%d' % N_MIN)

def forward(z, outgoing, mask, wp, *, residual=True, out=None, eps=1e-05, fastsig=True):
    import torch
    install()
    check(z, wp)
    if not residual and (not ZERO_TILE_RESIDUAL):
        raise Unavailable('needs_residual')
    F = face()
    zs = z if z.dim() == 4 else z[None]
    zs = zs if zs.is_contiguous() else zs.contiguous()
    (B, N) = (int(zs.shape[0]), int(zs.shape[1]))
    ms = None
    if mask is not None:
        ms = mask if mask.dim() == 3 else mask[None]
        if ms.dtype == torch.bool:
            ms = ms.to(torch.float32)
        if tuple(ms.shape[-2:]) != (N, N):
            raise Unavailable('mask:%s(expected [..,%d,%d])' % (tuple(mask.shape), N, N))
    o4 = out if out is not None else torch.empty_like(zs)
    o4 = o4 if o4.dim() == 4 else o4[None]
    direction = 'outgoing' if outgoing else 'incoming'
    levers = dict(F.DEFAULT_V6)
    levers['sigmoid'] = bool(fastsig)
    v6 = carried_module('ef2_trimul_v6')
    if v6 is None:
        raise Unavailable('load_failed:carried_module_unbound(ef2_trimul_v6)')
    V6U = getattr(v6, 'V6Unavailable', RuntimeError)
    try:
        with carried_binding(F):
            for b in range(B):
                mb = None if ms is None else ms[min(b, ms.shape[0] - 1)].contiguous()
                if residual:
                    F.forward(zs[b], direction, mb, wp, kernel='v6', out=o4[b], levers=levers, eps=eps, prebuilt=True)
                else:
                    (x, n, n_pad) = F.planes(zs[b], direction, mb, wp, levers=levers, eps=eps)
                    _launch_k3_update(v6, x, zs[b], wp, o4[b], n, n_pad, eps, bool(fastsig))
    except V6U as e:
        raise Unavailable('unsupported:%s' % str(e).split('\n')[0][:160].replace(' ', '_'))
    except (AttributeError, ImportError, KeyError) as e:
        raise Unavailable('load_failed:%s' % type(e).__name__, str(e).split('\n')[0][:160])
    return o4 if z.dim() == 4 else o4[0]
_ZERO = {}

def _zero_tile(device, rows, cols):
    import torch
    key = (str(device), rows, cols)
    t = _ZERO.get(key)
    if t is None:
        t = _ZERO[key] = torch.zeros((rows, cols), dtype=torch.bfloat16, device=device)
    return t

def _launch_k3_update(v6, x, z3, w, out, N, Np, eps, fastsig):
    import ctypes
    import torch
    Cz = int(z3.shape[-1])
    CH = int(x.shape[0])
    if Cz != 256 or CH != 256 or int(x.shape[1]) != Np or (int(x.shape[2]) != Np) or Np % 8:
        raise v6.V6Unavailable('ef2_trimul_v6: unsupported shapes x %s z %s Np %d' % (tuple(x.shape), tuple(z3.shape), Np))
    if not (x.is_contiguous() and z3.is_contiguous() and out.is_contiguous()):
        raise v6.V6Unavailable('ef2_trimul_v6: x, z, out must be contiguous')
    if x.dtype != torch.bfloat16 or z3.dtype != torch.bfloat16 or out.dtype != torch.bfloat16:
        raise v6.V6Unavailable('ef2_trimul_v6: x/z/out must be bf16')
    kern = v6.build(fastsig, True)
    v6.fold_weights(w)
    (wo, wg) = (w['v6_wo'], w['v6_wg'])
    (BT, BNO) = (v6._CFG['BT'], v6._CFG['BNO'])
    T = v6._TensorMap
    zt = _zero_tile(z3.device, 64, BNO)
    tm_x = T(x, dims=[Np, Np, CH], strides_bytes=[Np * 2, Np * Np * 2], box=[64, 1, CH], swizzle=128)
    tm_z = T(z3, dims=[Cz, N, N], strides_bytes=[Cz * 2, N * Cz * 2], box=[64, BT, 1], swizzle=128)
    tm_wo = T(wo, dims=[CH, Cz], strides_bytes=[CH * 2], box=[64, BNO], swizzle=128)
    tm_wg = T(wg, dims=[Cz, Cz], strides_bytes=[Cz * 2], box=[64, BNO], swizzle=128)
    tm_res = T(zt, dims=[BNO, 64, 1], strides_bytes=[BNO * 2, 64 * BNO * 2], box=[BNO, 64, 1], swizzle=64)
    tm_out = T(out, dims=[Cz, N, N], strides_bytes=[Cz * 2, N * Cz * 2], box=[BNO, 16, 1], swizzle=64)
    nJ = (N + BT - 1) // BT
    n_tiles = N * nJ
    sms = torch.cuda.get_device_properties(z3.device).multi_processor_count
    grid = (min(sms, n_tiles), 1, 1)
    stream = torch.cuda.current_stream(z3.device).cuda_stream
    kern(grid, (384, 1, 1), [tm_x, tm_z, tm_wo, tm_wg, tm_res, tm_out, w['ln_out_w'], w['ln_out_b'], w['ln_in_w'], w['ln_in_b'], w['v6_bp'], w['v6_bg'], int(N), int(Np), int(nJ), int(n_tiles), float(eps), ctypes.c_uint64(0)], stream)
    return out

def describe(device=None):
    rep = _STATE.get('report')
    err = _STATE.get('error')
    d = dict(row='esm_v61', pkg=ACTIVE_PKG, arch=ARCH, c=C, installed=rep is not None, error=None if err is None else err[0], zero_tile_residual=bool(ZERO_TILE_RESIDUAL))
    if rep is not None:
        d.update(binding=rep['binding'], kernels=sorted(rep['kernels']), gate=rep['gate'], cell=rep['cell'], device=rep['device'])
    return d
