from __future__ import annotations
import re
from collections.abc import Sequence
from typing import List
_UNIPROT_REGEX = re.compile('(?:tr|sp)\\|[A-Z0-9]{6,10}(?:-\\d+)?(?:_\\d+)?\\|(?:[A-Z0-9]{1,10}_)(?P<SpeciesId>[A-Z0-9]{1,5})')
_UNIREF_REGEX = re.compile('^UniRef100_[^_]+_([^_/]+)')
_NCBI_TAX_REGEX = re.compile('\\b(?:OX|TaxID)=(\\d+)\\b')

def get_species_ids(descriptions: Sequence[str]) -> List[str]:
    return [ncbi_species(d) for d in descriptions]
_NATIVE_UNIPROT_REGEX = re.compile('(?:tr|sp)\\|[A-Z0-9]{6,10}(?:_\\d+)?\\|(?:[A-Z0-9]{1,10}_)(?P<SpeciesId>[A-Z0-9]{1,5})')

def get_native_species_ids(descriptions: Sequence[str]) -> List[str]:
    ids = []
    for description in descriptions:
        description = description.strip()
        match = _NATIVE_UNIPROT_REGEX.match(description) or _UNIREF_REGEX.match(description)
        ids.append((match.group('SpeciesId') if 'SpeciesId' in match.groupdict() else match.group(1)) if match else '')
    return ids

def apply(policy: str='ncbi_taxid') -> None:
    from protenix.data.msa import msa_utils as mu
    parsers = {'ncbi_taxid': get_species_ids, 'protenix_native': get_native_species_ids}
    if policy not in parsers:
        raise ValueError(f'Unknown MSA taxonomy policy: {policy}')
    mu.MSAPairingEngine.get_species_ids = staticmethod(parsers[policy])

_TAX = re.compile(r"\b(?:OX|TaxID)=(\d+)\b")
_UNIREF_TAX = re.compile(r"^UniRef100_[^_]+_(\d+)(?:/|\s|$)")
def ncbi_species(description):
    values = {str(int(x)) for x in _TAX.findall(description) if int(x) > 0}
    suffix = _UNIREF_TAX.match(description.strip())
    if suffix and int(suffix[1]) > 0:
        values.add(str(int(suffix[1])))
    return next(iter(values)) if len(values) == 1 else ""
