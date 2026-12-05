from __future__ import annotations
import hashlib
import os
import sys
import urllib.request
from typing import Callable, List, Optional
PREFIX = '[protenix-opt install]'
(EXIT_OK, EXIT_FAIL, EXIT_USAGE) = (0, 1, 2)
ROOT_ENV = 'PROTENIX_ROOT_DIR'

def wanted(pins: dict) -> List[str]:
    return [pins['checkpoint']['file']] + list((pins.get('data_caches') or {}).get('files') or {})

def upstream_route(root: str) -> Callable[[], None]:
    os.environ[ROOT_ENV] = root
    from configs import configs_data, configs_inference
    for mod in (configs_data, configs_inference):
        if os.path.realpath(str(mod.PROTENIX_ROOT_DIR)) != os.path.realpath(root):
            raise RuntimeError(f'{mod.__name__} resolved {ROOT_ENV}={mod.PROTENIX_ROOT_DIR!r} before {root!r} was set (it was imported earlier in this interpreter); run this step in a fresh interpreter')
    from ml_collections.config_dict import ConfigDict
    from runner.inference import download_inference_cache
    from .manifest import CHECKPOINT_NAME
    import tempfile
    standin = tempfile.mkdtemp(prefix='protenix-opt-ckptdir-')
    open(os.path.join(standin, CHECKPOINT_NAME + '.pt'), 'wb').close()
    configs = ConfigDict({'data': configs_data.data_configs, 'use_template': True, 'load_checkpoint_dir': standin, 'model_name': CHECKPOINT_NAME})
    return lambda : download_inference_cache(configs)

def sha256_file(path: str, chunk: int=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda : fh.read(chunk), b''):
            h.update(block)
    return h.hexdigest()

def prefetch_checkpoint(root: str, pins: dict, retrieve: Optional[Callable[[str, str], object]]=None, url_for: Optional[Callable[[str], str]]=None, log=print) -> Optional[str]:
    rel = pins['checkpoint']['file']
    final = os.path.join(root, rel)
    if os.path.isfile(final):
        return None
    if url_for is None:
        from protenix.web_service.dependency_url import URL
        url_for = URL.__getitem__
    from .manifest import CHECKPOINT_NAME
    url = url_for(CHECKPOINT_NAME)
    part = final + '.part'
    os.makedirs(os.path.dirname(final), exist_ok=True)
    log(f"{PREFIX} {rel}: transferring {url} to {rel}.part — compared with the pin before it takes the checkpoint's name")
    (retrieve or urllib.request.urlretrieve)(url, part)
    found = sha256_file(part)
    if found != pins['checkpoint']['sha256']:
        return f"{rel}.part sha256 {found} is not the pin {pins['checkpoint']['sha256']} (stock/PINS.json checkpoint.sha256): the transfer from {url} is left at {part} for inspection and was never loaded — remove it and re-run this step"
    os.replace(part, final)
    log(f"{PREFIX} {rel}: sha256 {found[:12]} = the pin; in place before upstream's routine runs (it fetches the data caches and leaves a present checkpoint alone)")
    return None

def fetch(root: str, pins: dict, route: Optional[Callable[[], None]]=None, log=print, prefetch: Optional[Callable[..., Optional[str]]]=None) -> List[str]:
    os.makedirs(root, exist_ok=True)
    absent = []
    for rel in wanted(pins):
        if os.path.isfile(os.path.join(root, rel)):
            log(f'{PREFIX} {rel}: present — kept, checked below')
        else:
            absent.append(rel)
            log(f"{PREFIX} {rel}: absent — upstream's downloader fetches it")
    if absent:
        try:
            if route is None:
                route = upstream_route(root)
                prefetch = prefetch_checkpoint if prefetch is None else prefetch
            refused = None
            if prefetch is not None and pins['checkpoint']['file'] in absent:
                try:
                    refused = prefetch(root, pins, log=log)
                except Exception as e:
                    log(f"{PREFIX} {pins['checkpoint']['file']}: the transfer did not complete ({type(e).__name__}: {e}) — left absent (a partial .part file, if any, stays for inspection); place the file there yourself (README.md 'Setup'); the data caches are fetched regardless")
            if refused:
                log(f'{PREFIX} REFUSED: {refused}')
                return [rel for rel in wanted(pins) if not os.path.isfile(os.path.join(root, rel))]
            route()
        except Exception as e:
            log(f"{PREFIX} upstream's download FAILED: {type(e).__name__}: {e}")
    return [rel for rel in wanted(pins) if not os.path.isfile(os.path.join(root, rel))]

def check(root: str, pins: dict, log=print) -> List[str]:
    from . import _core
    from . import manifest
    from opt_core import gates
    bad = []
    ws = manifest.weights_status(pins['checkpoint']['sha256'], root_dir=root, refresh=True)
    log(f"{PREFIX} {ws['line']}")
    if ws.get('digest') != 'pinned':
        bad.append(pins['checkpoint']['file'])
    files = (pins.get('data_caches') or {}).get('files') or {}
    g = gates.verify_sums(root, {rel: e['sha256'] for (rel, e) in files.items()}, name='data_caches')
    for rel in g.details.get('missing', []):
        log(f'{PREFIX} {rel}: ABSENT')
        bad.append(rel)
    for (rel, d) in (g.details.get('mismatched') or {}).items():
        log(f"{PREFIX} {rel}: sha256 {d['found']} is NOT the pin {d['expected']} (stock/PINS.json data_caches) — left in place, not the tested file")
        bad.append(rel)
    if g.ok:
        log(f"{PREFIX} data caches pinned: {g.details['checked']}/{g.details['listed']} files under {os.path.join(root, 'common')} = stock/PINS.json data_caches")
    return bad

def main(argv: Optional[List[str]]=None, route: Optional[Callable[[], None]]=None, log=print, prefetch: Optional[Callable[..., Optional[str]]]=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0].startswith('-'):
        print(f'usage: python -m protenix_opt.weights DIR   (run.sh install --weights DIR): fetch the checkpoint and the stock data caches into DIR and check them against stock/PINS.json; DIR is then {ROOT_ENV}', file=sys.stderr)
        return EXIT_USAGE
    root = os.path.abspath(argv[0])
    from .stack import pins as read_pins
    pins = read_pins()
    n = len(wanted(pins))
    log(f"{PREFIX} weights root {root}: {n} files (stock/PINS.json checkpoint + data_caches), fetched by upstream's downloader when absent, then checked")
    missing = fetch(root, pins, route=route, log=log, prefetch=prefetch)
    bad = check(root, pins, log=log)
    if missing or bad:
        if missing:
            log(f"{PREFIX} FAILED: {len(missing)} of {n} files absent under {root} after upstream's download: {missing} — place them there yourself (README.md 'Install') and re-run this step: it keeps and checks what is present")
        off = [rel for rel in bad if rel not in missing]
        if off:
            log(f'{PREFIX} REFUSED: {len(off)} of {n} files under {root} are not the pinned files: {off}')
        return EXIT_FAIL
    log(f'{PREFIX} WEIGHTS OK: {n}/{n} files under {root} are the pinned files (stock/PINS.json checkpoint.sha256 + data_caches.files) — export {ROOT_ENV}={root}')
    return EXIT_OK
if __name__ == '__main__':
    sys.exit(main())
