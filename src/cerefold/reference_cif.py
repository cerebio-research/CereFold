"""OST-compatible reference copies; preserve numeric charges and all atom data."""
import hashlib
import json
import re
from pathlib import Path


def normalize_reference_charges(source_dir, output_dir, ids):
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    audit = []
    for name in ids:
        source = source_dir / (name + '.cif')
        target = output_dir / source.name
        text = source.read_text()
        lines = text.splitlines(keepends=True)
        # Imported benchmark references use one atom record per line. Normalize
        # only the named column, preserving every other byte; reject other layouts.
        tags = []
        active = False
        changed = 0
        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith('_atom_site.'):
                tags.append(stripped.split()[0])
                active = True
                continue
            if not active:
                continue
            if not stripped or stripped.startswith('#') or stripped == 'loop_' or stripped.startswith('_'):
                active = False
                continue
            if '_atom_site.pdbx_formal_charge' not in tags:
                continue
            tokens = list(re.finditer(r"'(?:[^']*)'|\"(?:[^\"]*)\"|\S+", line))
            if len(tokens) != len(tags):
                raise ValueError(f'Unsupported atom-row layout in {source}: {i+1}')
            token = tokens[tags.index('_atom_site.pdbx_formal_charge')]
            value = token.group()
            if re.fullmatch(r'\+\d+', value):
                lines[i] = line[:token.start()] + str(int(value)) + line[token.end():]
                changed += 1
        if target.exists() or target.is_symlink():
            target.unlink()
        if changed:
            target.write_text(''.join(lines))
        else:
            target.symlink_to(source.resolve())
        audit.append({'source':str(source), 'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                      'copy':str(target), 'normalized_charges':changed})
    (output_dir / 'manifest.json').write_text(json.dumps(audit, indent=2) + '\n')
    return output_dir
