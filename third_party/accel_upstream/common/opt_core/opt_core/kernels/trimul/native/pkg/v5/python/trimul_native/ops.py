import os
import torch
from . import kernel as K
WEIGHT_KEYS = ('ln_in_w', 'ln_in_b', 'w_ag', 'w_ap', 'w_bg', 'w_bp', 'ln_out_w', 'ln_out_b', 'w_o', 'w_og')
_KERNELS = {'obj': None}
_LNM = {'ref': (2, 1), 'tx': (4, 4)}
_CACHE = {}

class Unsupported(RuntimeError):

    def __init__(self, msg, kind=None):
        super().__init__(msg)
        self.kind = kind or str(msg).split(' ')[0].split(':')[0]

def ceil16(n):
    return (n + 15) // 16 * 16

def kernels(build_dir=None):
    if _KERNELS['obj'] is None:
        _KERNELS['obj'] = K.Kernels(build_dir=build_dir)
    return _KERNELS['obj']

def _get(w, k):
    return w[k] if isinstance(w, dict) else getattr(w, k)

def pack_weights(weights, device=None):
    with torch.no_grad():
        (w_ag, w_ap, w_bg, w_bp) = (_get(weights, k) for k in ('w_ag', 'w_ap', 'w_bg', 'w_bp'))
        (ch, cz) = w_ag.shape
        dev = device or w_ag.device
        gate = torch.cat([w_ag, w_bg], 0).float()
        proj = torch.cat([w_ap, w_bp], 0).float()
        blocks = []
        for b in range(2 * ch // 32):
            blocks.append(gate[32 * b:32 * b + 32])
            blocks.append(proj[32 * b:32 * b + 32])
        f32 = lambda k: _get(weights, k).detach().to(dev, torch.float32).contiguous()
        return dict(cz=int(cz), ch=int(ch), w1=torch.cat(blocks, 0).to(dev, torch.bfloat16).contiguous(), wg=_get(weights, 'w_og').detach().to(dev, torch.bfloat16).contiguous(), wo=_get(weights, 'w_o').detach().to(dev, torch.bfloat16).contiguous(), ln_in_w=f32('ln_in_w'), ln_in_b=f32('ln_in_b'), ln_out_w=f32('ln_out_w'), ln_out_b=f32('ln_out_b'))

def _packed(weights, cache, device):
    if isinstance(weights, dict) and 'w1' in weights:
        return weights
    src = tuple((weights[k] for k in WEIGHT_KEYS))
    key = ('tmn_pack',) + tuple(((t.data_ptr(), tuple(t.shape), t.dtype, str(t.device)) for t in src))
    if cache is not None:
        ent = cache.get(key)
        if ent is not None and all((a is b for (a, b) in zip(ent[1], src))):
            return ent[0]
    p = pack_weights(weights, device)
    if cache is not None:
        packs = cache.setdefault(('tmn_pack', 'keys'), [])
        if len(packs) >= 64:
            for k in packs:
                cache.pop(k, None)
            del packs[:]
        packs.append(key)
        cache[key] = (p, src)
    return p
WORKSPACE_PAIR_KEEP_BYTES = 256 << 20
_KEEP_FRACTION = {'ab': 4.0 / 6.0, 'x': 2.0 / 6.0, 'zcast': 2.0 / 6.0, 'xz': 2.0 / 6.0}

def workspace_kept(kind, nbytes):
    return nbytes <= _KEEP_FRACTION.get(kind, 2.0 / 6.0) * WORKSPACE_PAIR_KEEP_BYTES

def _buf(cache, key, shape, dtype, device):
    nbytes = int(torch.Size(shape).numel()) * torch.empty((), dtype=dtype).element_size()
    if cache is None or not workspace_kept(str(key[0]), nbytes):
        return torch.empty(shape, dtype=dtype, device=device)
    key = key + (torch.is_inference_mode_enabled(),)
    t = cache.get(key)
    if t is None or t.shape != torch.Size(shape) or t.dtype != dtype or (t.device != device):
        t = torch.empty(shape, dtype=dtype, device=device)
        cache[key] = t
    return t

def planes(z3, mask2, w, *, transpose=False, lnm=1, Np=None, cfg=None, cache=None, stats=None, eps=1e-05):
    if cache is None:
        cache = _CACHE
    N = z3.shape[0]
    Np = ceil16(N) if Np is None else Np
    kk = kernels()
    ab = _buf(cache, ('ab', Np, w['ch']), (2 * w['ch'], Np, Np), torch.bfloat16, z3.device)
    kk.k1(z3, mask2, w, ab, N=N, Np=Np, cz=w['cz'], ch=w['ch'], cfg=cfg, lnm=lnm, transpose=transpose, stats=stats, eps=eps, cache=cache)
    return ab

def contract(ab, ch, outgoing, planes_transposed=False, out=None):
    (a, b) = (ab[:ch], ab[ch:])
    if outgoing or planes_transposed:
        return torch.bmm(a, b.transpose(1, 2), out=out) if out is not None else torch.bmm(a, b.transpose(1, 2))
    return torch.bmm(a.transpose(1, 2), b, out=out) if out is not None else torch.bmm(a.transpose(1, 2), b)

def epilogue(x, z3, w, *, residual, lnm=1, cfg=None, cache=None, out=None, eps=1e-05):
    if cache is None:
        cache = _CACHE
    N = z3.shape[0]
    kk = kernels()
    out = torch.empty((N, N, w['cz']), dtype=z3.dtype, device=z3.device) if out is None else out
    kk.k3(x, z3, w, out, N=N, Np=x.shape[-1], cz=w['cz'], ch=w['ch'], residual=residual, cfg=cfg, lnm=lnm, eps=eps, cache=cache)
    return out

def _check(z3, w):
    if not z3.is_cuda or z3.dim() != 3 or z3.shape[0] != z3.shape[1] or (z3.shape[2] != w['cz']):
        raise Unsupported('shape %s (want [N, N, %d])' % (tuple(z3.shape), w['cz']), 'shape')
    if z3.dtype not in (torch.bfloat16, torch.float32):
        raise Unsupported('dtype %s (bf16 | fp32-resident z)' % z3.dtype, 'dtype')
    if not kernels().has_unit(w['cz'], w['ch']):
        raise Unsupported('no cubin for (c_z=%d, c_hidden=%d)' % (w['cz'], w['ch']), 'no_cubin')
    form = 'f' if z3.dtype == torch.float32 else 'b'
    if K.lookup(kernels().arch, w['cz'], w['ch'], form) is None:
        raise Unsupported('no tile-table entry for (c_z=%d, c_hidden=%d, %s z) on %s' % (w['cz'], w['ch'], 'fp32' if form == 'f' else 'bf16', kernels().arch), 'no_table')

def trimul_plane(z3, mask2, w, *, outgoing, residual=False, incoming_mode='kt', k1_cfg=None, k3_cfg=None, cache=None, eps=1e-05, lnm=(2, 1)):
    if cache is None:
        cache = _CACHE
    _check(z3, w)
    N = z3.shape[0]
    Np = ceil16(N)
    ch = w['ch']
    cz = w['cz']
    transpose = not outgoing and incoming_mode == 'kt'
    kk = kernels()
    stream = kk.stream_handle()
    ab = _buf(cache, ('ab', Np, ch), (2 * ch, Np, Np), torch.bfloat16, z3.device)
    xz = zb = None
    (lnm1, lnm3) = (lnm, lnm) if isinstance(lnm, int) else lnm
    form = 'f' if z3.dtype == torch.float32 else 'b'
    ent = K.lookup(kk.arch, cz, ch, form, N, 'outgoing' if outgoing else 'incoming', residual)
    f32mode = ent['k3_mode'] if form == 'f' else None
    if f32mode == 'c':
        entb = K.lookup(kk.arch, cz, ch, 'b', N, 'outgoing' if outgoing else 'incoming', residual)
        k1_cfg = k1_cfg or entb['k1']
        k3b_cfg = k3_cfg or entb['k3']
        k3_cfg = k3_cfg or ent['k3']
    else:
        k1_cfg = k1_cfg or ent['k1']
        k3_cfg = k3_cfg or ent['k3']
    if f32mode in ('f', 'p') and lnm1 == 2:
        lnm1 = 1
    if f32mode == 'c':
        zb = _buf(cache, ('zcast', N, cz), (N, N, cz), torch.bfloat16, z3.device)
        zb.copy_(z3)
        kk.k1(zb, mask2, w, ab, N=N, Np=Np, cz=cz, ch=ch, cfg=k1_cfg, lnm=lnm1, transpose=transpose, eps=eps, cache=cache, stream=stream)
    else:
        if f32mode == 'p':
            xz = _buf(cache, ('xz', N, cz), (N, N, cz), torch.bfloat16, z3.device)
        kk.k1(z3, mask2, w, ab, N=N, Np=Np, cz=cz, ch=ch, cfg=k1_cfg, lnm=lnm1, transpose=transpose, xz=xz, eps=eps, cache=cache, stream=stream)
    x = _buf(cache, ('x', Np, ch), (ch, Np, Np), torch.bfloat16, z3.device)
    torch.bmm(ab[:ch], ab[ch:].transpose(1, 2), out=x) if outgoing or transpose else torch.bmm(ab[:ch].transpose(1, 2), ab[ch:], out=x)
    if f32mode == 'c' and (not residual):
        out = torch.empty((N, N, cz), dtype=torch.bfloat16, device=z3.device)
        kk.k3(x, zb, w, out, N=N, Np=Np, cz=cz, ch=ch, residual=False, cfg=k3b_cfg, lnm=lnm3, eps=eps, cache=cache, stream=stream)
        return out
    if f32mode == 'f' and (not residual):
        out = torch.empty((N, N, cz), dtype=torch.bfloat16, device=z3.device)
        kk.k3(x, z3, w, out, N=N, Np=Np, cz=cz, ch=ch, residual=False, cfg=k3_cfg, lnm=lnm3, eps=eps, cache=cache, stream=stream)
        return out
    out = torch.empty((N, N, cz), dtype=z3.dtype, device=z3.device)
    if f32mode == 'c':
        kk.k3(x, zb, w, out, N=N, Np=Np, cz=cz, ch=ch, residual=residual, cfg=k3_cfg, lnm=lnm3, eps=eps, cache=cache, stream=stream, zres=z3, prenorm=False)
    elif xz is not None:
        kk.k3(x, xz, w, out, N=N, Np=Np, cz=cz, ch=ch, residual=residual, cfg=k3_cfg, lnm=lnm3, eps=eps, cache=cache, stream=stream, zres=z3)
    else:
        kk.k3(x, z3, w, out, N=N, Np=Np, cz=cz, ch=ch, residual=residual, cfg=k3_cfg, lnm=lnm3, eps=eps, cache=cache, stream=stream)
    return out

def trimul_plane_exact(z3, mask2, w, *, outgoing, residual=False, cache=None, eps=1e-05):
    if cache is None:
        cache = _CACHE
    _check(z3, w)
    if z3.dtype != torch.bfloat16:
        raise Unsupported('exact variant serves bf16 z', 'exact_dtype')
    N = z3.shape[0]
    (ch, cz) = (w['ch'], w['cz'])
    if N % 8 == 0:
        ab = planes(z3, mask2, w, lnm=2, Np=N, cache=cache, eps=eps)
    else:
        ab = planes(z3, mask2, w, lnm=2, cache=cache, eps=eps)[:, :N, :N].contiguous()
    (a, b) = torch.chunk(ab.reshape(2 * ch, 1, N, N), 2, dim=0)
    x = torch.einsum('dbik,dbjk->dbij', a, b) if outgoing else torch.einsum('dbki,dbkj->dbij', a, b)
    x = x.reshape(ch, N, N)
    if N % 8:
        Np8 = (N + 7) // 8 * 8
        xp = torch.zeros((ch, Np8, Np8), dtype=torch.bfloat16, device=z3.device)
        xp[:, :N, :N].copy_(x)
        x = xp
    return epilogue(x, z3, w, residual=residual, lnm=2 if N % 4 == 0 else 3, cache=cache, eps=eps)

def trimul(z, mask=None, *, direction, weights, residual=False, exact=False, eps=1e-05, cache=None, incoming_mode=None, k1_cfg=None, k3_cfg=None, numerics='ref'):
    outgoing = {'outgoing': True, 'incoming': False}[direction]
    if incoming_mode is None:
        incoming_mode = K.INCOMING_MODE
    if cache is None:
        cache = _CACHE
    w = _packed(weights, cache, z.device)
    if z.dim() == 3 and (mask is None or mask.dim() == 2):
        zb = z if z.is_contiguous() else z.contiguous()
        mb = None
        if mask is not None:
            mb = mask if mask.dtype == torch.float32 else mask.to(torch.float32)
            if not mb.is_contiguous():
                mb = mb.contiguous()
        if exact:
            return trimul_plane_exact(zb, mb, w, outgoing=outgoing, residual=residual, cache=cache, eps=eps)
        return trimul_plane(zb, mb, w, outgoing=outgoing, residual=residual, incoming_mode=incoming_mode, k1_cfg=k1_cfg, k3_cfg=k3_cfg, cache=cache, eps=eps, lnm=_LNM[numerics])
    z4 = z if z.dim() == 4 else z.unsqueeze(0)
    (B, N) = (z4.shape[0], z4.shape[1])
    m3 = None
    if mask is not None:
        m3 = mask.reshape(-1, N, N)
        if m3.dtype != torch.float32:
            m3 = m3.to(torch.float32)
    outs = []
    for bi in range(B):
        zb = z4[bi].contiguous()
        mb = None if m3 is None else m3[bi if m3.shape[0] == B else 0].contiguous()
        if exact:
            outs.append(trimul_plane_exact(zb, mb, w, outgoing=outgoing, residual=residual, cache=cache, eps=eps))
        else:
            outs.append(trimul_plane(zb, mb, w, outgoing=outgoing, residual=residual, incoming_mode=incoming_mode, k1_cfg=k1_cfg, k3_cfg=k3_cfg, cache=cache, eps=eps, lnm=_LNM[numerics]))
    out = outs[0].unsqueeze(0) if B == 1 else torch.stack(outs, 0)
    return out if z.dim() == 4 else out[0]
