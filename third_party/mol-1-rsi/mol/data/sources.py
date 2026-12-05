from typing import Iterable, Mapping

__all__ = ['RELATIVE_PATH', 'RELEASE_URL', 'ReferenceDataMissing', 'checkpoint_key', 'checkpoint_url', 'missing_reference_data']
RELEASE_URL = ''
RELATIVE_PATH: Mapping[str, str] = {
    'checkpoint_mol-1-rsi': 'checkpoint/mol-1-rsi.pt',
    'ccd_components_file': 'common/components.cif',
    'ccd_components_rdkit_mol_file': 'common/components.cif.rdkit_mol.pkl',
    'pdb_cluster_file': 'common/clusters-by-entity-40.txt',
    'obsolete_release_data_csv': 'common/obsolete_release_date.csv',
    'obsolete_pdbs_path': 'common/obsolete_to_successor.json',
    'release_dates_path': 'common/release_date_cache.json',
    'template_search_database': 'search_database/pdb_seqres_20261001.fasta',
    'rfam_search_database': 'search_database/rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta',
    'rnacentral_search_database': 'search_database/rnacentral_active_seq_id_90_cov_80_linclust.fasta',
    'nt_rna_search_database': 'search_database/nt_rna_2023_02_23_clust_seq_id_90_cov_80_rep_seq.fasta',
}


class ReferenceDataMissing(FileNotFoundError):
    pass


def missing_reference_data(paths: Iterable[str]) -> ReferenceDataMissing:
    listed = ''.join((f'  {path}\n' for path in paths))
    return ReferenceDataMissing(
        f'Reference data is missing:\n{listed}Place the offline reference assets under MOL_ROOT_DIR (see docs/assets.md).'
    )


def checkpoint_key(model_name: str) -> str:
    return f'checkpoint_{model_name}'


def checkpoint_url(model_name: str) -> str:
    raise KeyError(
        f'Offline inference requires a local checkpoint for {model_name!r}; pass --load_checkpoint_path.'
    )
