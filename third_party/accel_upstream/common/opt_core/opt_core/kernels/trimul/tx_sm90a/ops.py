import hashlib, importlib.util, json, math, os, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
C = 256
_EXT = None
_STATE = {'loaded': None, 'loadcheck': None}

class TrimulTxUnavailable(RuntimeError):

    def __init__(self, reason):
        super().__init__('protenix_fpf_trimul_tx cannot run: ' + reason)
        self.reason = reason

def abi_tag():
    import sysconfig
    return 'torch%s-%s-sm90' % (torch.__version__, sysconfig.get_config_var('SOABI'))

def legacy_abi_tag():
    tv = torch.__version__.split('+')[0].split('.')
    return 'torch%s%s_cu%s_sm90' % (tv[0], tv[1], (torch.version.cuda or 'none').replace('.', ''))

def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda : f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def load():
    global _EXT
    if _EXT is not None:
        return _EXT
    man_path = os.path.join(HERE, 'prebuilt', 'manifest.json')
    if not os.path.exists(man_path):
        raise TrimulTxUnavailable('prebuilt/manifest.json missing')
    man = json.load(open(man_path))
    tag = abi_tag()
    ent = man.get('binaries', {}).get(tag)
    if ent is None and legacy_abi_tag() in man.get('binaries', {}):
        tag = legacy_abi_tag()
        ent = man['binaries'][tag]
    if ent is None:
        raise TrimulTxUnavailable('no prebuilt binary for ABI tag %s (have: %s)' % (tag, sorted(man.get('binaries', {}))))
    so = os.path.join(HERE, 'prebuilt', ent['file'])
    if not os.path.exists(so):
        raise TrimulTxUnavailable('binary %s listed in the manifest is absent' % ent['file'])
    from opt_core.gates import binary_refusal
    why = binary_refusal(so)
    if why:
        raise TrimulTxUnavailable('binary %s refused: %s' % (ent['file'], why))
    got = _sha256(so)
    if got != ent['sha256']:
        raise TrimulTxUnavailable('binary sha256 %s.. != manifest %s.. (%s)' % (got[:12], ent['sha256'][:12], ent['file']))
    for (rel, want) in man.get('sources', {}).items():
        p = os.path.join(HERE, rel)
        if not os.path.exists(p) or _sha256(p) != want:
            raise TrimulTxUnavailable('source %s does not match the manifest digest the binary was built from' % rel)
    spec = importlib.util.spec_from_file_location(ent['module'], so)
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    _EXT = ext
    _STATE['loaded'] = {'tag': tag, 'file': ent['file'], 'sha256': got[:16], 'toolchain': ent.get('toolchain')}
    _loadcheck(man)
    return _EXT

def _closed_form_inputs(N, dev):
    i = torch.arange(N, dtype=torch.float64, device=dev)
    c = torch.arange(C, dtype=torch.float64, device=dev)
    z = (torch.sin(0.37 * i[:, None, None] + 0.11 * c[None, None, :]) * 3.0 + torch.cos(0.23 * i[None, :, None] - 0.07 * c[None, None, :]) * 2.0 + 0.5 * torch.sin(0.013 * (i[:, None, None] * i[None, :, None]) + 0.5 * c[None, None, :])).to(torch.bfloat16).contiguous()
    mask = ((i[:, None] * 7 + i[None, :] * 3) % 11 != 0).to(torch.float32).contiguous()
    o = torch.arange(2 * C, dtype=torch.float64, device=dev)

    def mat(rows, a, b):
        r = torch.arange(rows, dtype=torch.float64, device=dev)
        return (torch.sin(a * r[:, None] + b * c[None, :]) * 0.0625).float()

    class M:
        pass
    m = M()
    lin = lambda rows, a, b: type('L', (), {'weight': mat(rows, a, b)})()
    (m.linear_a_g, m.linear_b_g) = (lin(C, 0.31, 0.17), lin(C, 0.29, 0.19))
    (m.linear_a_p, m.linear_b_p) = (lin(C, 0.23, 0.13), lin(C, 0.21, 0.11))
    (m.linear_z, m.linear_g) = (lin(C, 0.37, 0.07), lin(C, 0.41, 0.05))
    ln = lambda a: type('LN', (), {'weight': (1.0 + 0.25 * torch.sin(a * c)).float(), 'bias': (0.1 * torch.cos(a * c)).float()})()
    (m.layer_norm_in, m.layer_norm_out) = (ln(0.09), ln(0.07))
    return (z, mask, pack_weights(m))

def _digest(t):
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:32]

def _loadcheck(man):
    dev = torch.device('cuda', torch.cuda.current_device())
    N = 160
    (z, mask, w) = _closed_form_inputs(N, dev)
    ab = k1(z, mask, w)
    x_fixed = (ab[:C].float() * 0.5 + ab[C:].float().flip(0) * 0.25).to(torch.bfloat16).contiguous()
    out = k3(x_fixed, z, w, residual=True)
    x = bmm(ab, True)
    abs_ = k1_stock_order(z, mask, w)
    xs_fixed = x_fixed[:, :N, :N].contiguous()
    outs2 = k3(xs_fixed, z, w, residual=True, lnmode=2)
    outs3 = k3(xs_fixed, z, w, residual=True, lnmode=3)
    torch.cuda.synchronize(dev)
    got = {'k1': _digest(ab), 'k3': _digest(out), 'bmm': _digest(x), 'k1s': _digest(abs_), 'k3s2': _digest(outs2), 'k3s3': _digest(outs3)}
    want = man.get('loadcheck', {})
    _STATE['loadcheck'] = {'got': got, 'want': want}
    bad = [k for k in ('k1', 'k3', 'k1s', 'k3s2', 'k3s3') if want.get(k) is not None and want[k] != got[k]]
    if bad:
        raise TrimulTxUnavailable("load-time fingerprint mismatch for %s (binary does not reproduce the recorded kernels' output)" % ','.join(bad))
    if not want:
        sys.stderr.write('[protenix_fpf_trimul_tx] loadcheck: manifest carries no fingerprint; computed %s\n' % json.dumps(got))
    elif want.get('bmm') not in (None, got['bmm']):
        sys.stderr.write('[protenix_fpf_trimul_tx] loadcheck: kernels OK; the cuBLAS contraction digest differs from the recorded one on this stack (informational)\n')

def describe():
    st = _STATE['loaded']
    return 'protenix_fpf_trimul_tx %s [%s %s]' % (sys.modules[__package__].__version__ if __package__ in sys.modules else '?', st['tag'] if st else 'not loaded', st['sha256'] if st else '')

def pack_weights(m):
    with torch.no_grad():
        wg = torch.cat([m.linear_a_g.weight, m.linear_b_g.weight], 0).float()
        wp = torch.cat([m.linear_a_p.weight, m.linear_b_p.weight], 0).float()
        blocks = []
        for b in range(16):
            blocks.append(wg[32 * b:32 * b + 32])
            blocks.append(wp[32 * b:32 * b + 32])
        return dict(wgp=torch.cat(blocks, 0).to(torch.bfloat16).contiguous(), ln_in_w=m.layer_norm_in.weight.detach().float().contiguous(), ln_in_b=m.layer_norm_in.bias.detach().float().contiguous(), ln_out_w=m.layer_norm_out.weight.detach().float().contiguous(), ln_out_b=m.layer_norm_out.bias.detach().float().contiguous(), wgz=torch.cat([m.linear_g.weight, m.linear_z.weight], 0).detach().to(torch.bfloat16).contiguous())

def ceil16(n):
    return (n + 15) // 16 * 16

def k1(z, mask, w):
    N = z.shape[0]
    Np = ceil16(N)
    ab = torch.empty((2 * C, Np, Np), dtype=torch.bfloat16, device=z.device)
    load().k1_forward(z, mask, w['ln_in_w'], w['ln_in_b'], w['wgp'], ab, 1e-05, 0, 0, 1, 1)
    return ab

def bmm(ab, outgoing):
    (a, b) = (ab[:C], ab[C:])
    return torch.bmm(a, b.transpose(1, 2)) if outgoing else torch.bmm(a.transpose(1, 2), b)

def k3(x, z, w, residual=True, out=None, lnmode=1):
    out = torch.empty_like(z) if out is None else out
    load().k3_forward(x, z, w['ln_out_w'], w['ln_out_b'], w['ln_in_w'], w['ln_in_b'], w['wgz'], out, 1e-05, int(residual), 0, 0, lnmode)
    return out

def trimul(z, outgoing, mask, w, residual=True):
    ab = k1(z, mask, w)
    x = bmm(ab, outgoing)
    return k3(x, z, w, residual=residual)

def k1_stock_order(z, mask, w):
    N = z.shape[0]
    if N % 8 == 0:
        ab = torch.empty((2 * C, N, N), dtype=torch.bfloat16, device=z.device)
        load().k1_forward(z, mask, w['ln_in_w'], w['ln_in_b'], w['wgp'], ab, 1e-05, 0, 0, 1, 3)
        return ab
    Np = ceil16(N)
    ab = torch.empty((2 * C, Np, Np), dtype=torch.bfloat16, device=z.device)
    load().k1_forward(z, mask, w['ln_in_w'], w['ln_in_b'], w['wgp'], ab, 1e-05, 0, 0, 1, 3)
    return ab[:, :N, :N].contiguous()

def contract_stock(ab, outgoing):
    N = ab.shape[-1]
    (a, b) = torch.chunk(ab.reshape(2 * C, 1, N, N), 2, dim=0)
    x = torch.einsum('dbik,dbjk->dbij', a, b) if outgoing else torch.einsum('dbki,dbkj->dbij', a, b)
    return x.reshape(C, N, N)

def trimul_exact(z, outgoing, mask, w, residual=True):
    N = z.shape[0]
    x = contract_stock(k1_stock_order(z, mask, w), outgoing)
    if N % 8:
        Np = (N + 7) // 8 * 8
        xp = torch.empty((C, Np, Np), dtype=torch.bfloat16, device=z.device)
        xp[:, :N, :N].copy_(x)
        x = xp
    return k3(x, z, w, residual=residual, lnmode=2 if N % 4 == 0 else 3)
