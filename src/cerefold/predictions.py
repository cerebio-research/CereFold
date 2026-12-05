"""Validate actual candidate files; exit code alone is never sufficient."""
from __future__ import annotations

import json
import math
from pathlib import Path

from .common import file_hash


def candidates(dump: Path, cid: str, seed: int, n_sample: int,
               *, hashes: bool = True) -> list[dict]:
    folder = dump/cid/f'seed_{seed}'/'predictions'
    expected = {f'{cid}_sample_{index}.cif' for index in range(n_sample)}
    actual = {p.name for p in folder.glob('*.cif')}
    if actual != expected:
        raise RuntimeError(f'Incomplete candidates for {cid}/{seed}: {sorted(actual)} != {sorted(expected)}')
    rows = []
    for index in range(n_sample):
        cif = folder/f'{cid}_sample_{index}.cif'
        confidence = folder/f'{cid}_summary_confidence_sample_{index}.json'
        values = json.loads(confidence.read_text())
        for key in ('ranking_score', 'ptm', 'iptm'):
            if not isinstance(values.get(key), (int,float)) or not math.isfinite(values[key]):
                raise RuntimeError(f'Invalid {key}: {confidence}')
        if cif.stat().st_size < 100 or '_atom_site.' not in cif.read_text():
            raise RuntimeError(f'Invalid structure: {cif}')
        row = {'complex_id':cid,'seed':seed,'sample':index,
               'prediction_path':str(cif), 'confidence_path':str(confidence),
               **{k:values[k] for k in ('ranking_score','ptm','iptm')}}
        if hashes:
            row.update(cif_sha256=file_hash(cif), confidence_sha256=file_hash(confidence))
        rows.append(row)
    return rows
