"""Portable benchmark bundles and precomputed feature validation."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re
import tarfile

from .common import digest, file_hash, safe_path, write_json


def read_manifest(bundle: Path) -> dict:
    manifest = json.loads((bundle/'manifest.json').read_text())
    if manifest.get('schema_version') != 1:
        raise ValueError(f'Unsupported dataset manifest: {bundle}')
    ids = manifest['complex_ids']
    if not ids or len(ids) != len(set(ids)) or any(
            not re.fullmatch(r'[A-Za-z0-9_.-]+', x) or x in ('.', '..') for x in ids):
        raise ValueError(f'Invalid complex IDs in {bundle}')
    return manifest


def verify_entry(entry: Path, sha: str, sequence: str, cutoff: str,
                 *, geometry: bool = False) -> dict:
    meta = json.loads((entry/'metadata.json').read_text())
    if (hashlib.sha256(sequence.encode()).hexdigest() != sha
            or meta.get('sequence') != sequence or meta.get('sequence_sha256') != sha):
        raise ValueError(f'Sequence identity mismatch: {entry}')
    if meta.get('template_max_date') != cutoff:
        raise ValueError(f'Template date policy mismatch: {entry}')
    templates = meta.get('templates')
    if not isinstance(templates, list) or len(templates)>4 or meta.get('template_state') != ('hits' if templates else 'empty'):
        raise ValueError(f'Template search incomplete: {entry}')
    if geometry:
        from .features import _cached_protein_paths
        _cached_protein_paths(entry.parent.parent, sequence, True, True)
    for kind in ('paired', 'unpaired'):
        path = entry/(kind+'.a3m')
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f'Missing searched MSA: {path}')
        declared = meta.get('msa', {}).get(kind, {}).get('sha256')
        if declared and file_hash(path) != declared:
            raise ValueError(f'MSA checksum mismatch: {path}')
    for index, template in enumerate(templates):
        if template.get('mmcif_file') != f'template_{index:02d}.cif':
            raise ValueError(f'Unexpected template naming/order: {entry}')
        for field in ('queryIndices', 'templateIndices', 'authChainId', 'labelChainId',
                      'modelId', 'indexSpace', 'sourceSha256'):
            if field not in template:
                raise ValueError(f'Missing template mapping {field}: {entry}')
        cif = safe_path(entry/'templates', template['mmcif_file'])
        if file_hash(cif) != template['sourceSha256']:
            raise ValueError(f'Template checksum mismatch: {cif}')
    return meta


def verify_bundle(bundle: Path, *, geometry: bool = False) -> dict:
    bundle = bundle.resolve()
    manifest = read_manifest(bundle)
    files = manifest.get('files', {})
    if not files:
        raise ValueError('Dataset must contain a complete file hash inventory')
    actual=set()
    for path in bundle.rglob('*'):
        if path.is_symlink():
            raise ValueError(f'Portable bundles cannot contain symlinks: {path}')
        if path.is_file() and path!=bundle/'manifest.json':
            actual.add(path.relative_to(bundle).as_posix())
    if actual!=set(files):
        raise ValueError(f'Dataset inventory differs from actual files: extra={sorted(actual-set(files))[:5]}, missing={sorted(set(files)-actual)[:5]}')
    for name, record in files.items():
        path = safe_path(bundle, name)
        if not path.is_file() or path.stat().st_size != record['bytes'] or file_hash(path) != record['sha256']:
            raise ValueError(f'Dataset file changed or missing: {path}')
    sequences = {}
    for cid in manifest['complex_ids']:
        for relative in (f'input_json/{cid}.json', f'ground_truth/{cid}.cif'):
            if relative not in files:
                raise ValueError(f'Missing required file from manifest: {relative}')
        af3 = json.loads((bundle/'input_json'/(cid+'.json')).read_text())
        if af3.get('name') != cid:
            raise ValueError(f'Input name mismatch: {cid}')
        for entry in af3['sequences']:
            if 'protein' in entry:
                seq = entry['protein']['sequence']
                sequences[hashlib.sha256(seq.encode()).hexdigest()] = seq
    for sha, seq in sorted(sequences.items()):
        entry = bundle/'features/protein'/sha
        prefix = str(entry.relative_to(bundle))+'/'
        if not all(prefix+f in files for f in ('metadata.json', 'paired.a3m', 'unpaired.a3m')):
            raise ValueError(f'Incomplete feature inventory: {entry}')
        meta = verify_entry(entry, sha, seq, manifest['template_max_date'], geometry=geometry)
        for template in meta['templates']:
            if prefix+'templates/'+template['mmcif_file'] not in files:
                raise ValueError(f'Template missing from inventory: {entry}')
    targets = list(csv.DictReader((bundle/'targets.csv').open()))
    if len(targets) != manifest['interface_count'] or set(r['pdb_id'] for r in targets)-set(manifest['complex_ids']):
        raise ValueError('Target coverage differs from dataset manifest')
    return {'dataset': manifest['id'], 'complexes': len(manifest['complex_ids']),
            'interfaces':len(targets), 'protein_sequences':len(sequences),
            'manifest_sha256': file_hash(bundle/'manifest.json'), 'ok': True}


def inventory(bundle: Path, metadata: dict) -> dict:
    files = {}
    for path in sorted(bundle.rglob('*')):
        if path.name == 'manifest.json' or not path.is_file():
            continue
        if path.is_symlink():
            raise ValueError(f'Release bundles cannot contain symlinks: {path}')
        files[path.relative_to(bundle).as_posix()] = {'bytes':path.stat().st_size, 'sha256':file_hash(path)}
    value = {**metadata, 'schema_version':1, 'files':files}
    write_json(bundle/'manifest.json', value)
    return value


def pack_bundle(bundle: Path, output: Path) -> dict:
    if output.resolve().is_relative_to(bundle.resolve()):
        raise ValueError('Write dataset archives outside the input bundle')
    verify_bundle(bundle)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name('.'+output.name+'.tmp')
    # Stable metadata: redistributing an identical bundle yields identical bytes.
    with temporary.open('wb') as raw:
        import gzip
        with gzip.GzipFile(fileobj=raw, mode='wb', mtime=0, filename='', compresslevel=3) as compressed:
            with tarfile.open(fileobj=compressed, mode='w') as archive:
                for path in sorted(bundle.rglob('*')):
                    if not path.is_file():
                        continue
                    info = archive.gettarinfo(str(path), arcname=bundle.name+'/'+path.relative_to(bundle).as_posix())
                    info.uid=info.gid=info.mtime=0
                    info.uname=info.gname=''
                    info.mode=0o644
                    with path.open('rb') as handle:
                        archive.addfile(info, handle)
    temporary.replace(output)
    record = {'filename': output.name, 'bytes':output.stat().st_size,
              'sha256':file_hash(output), 'dataset':bundle.name}
    write_json(output.with_suffix(output.suffix+'.json'), record)
    return record
