from .ccd import _std_aa, _std_rna, _std_dna
import numpy as np
from .chain import Chain
import os, gzip
from collections import defaultdict, deque
import hashlib
import lmdb

from .init import _tax_path, _cache_dir

_default_msa_dir = os.path.join(_cache_dir, "msa")

_TAX_TXN = None

try:
    _TAX_TXN = lmdb.open(_tax_path, readonly=True, lock=False).begin()
except lmdb.Error:
    raise RuntimeError(
        f"Taxonomy database not found at {_tax_path}. "
        "Run `python -m tinyprot.init` to download it."
    )


def _get_taxonomy(uniref_id):
    if _TAX_TXN is None:
        return -1
    val = _TAX_TXN.get(uniref_id.encode())
    return int(val.decode()) if val is not None else -1


# for purposes of encoding into a sequence for MSA search
def _rname_to_std_letter(rname, type_):
    if type_ == "polymer:polypeptide(L)":
        return _std_aa.get(rname, "X")
    elif type_ == "polymer:polyribonucleotide":
        return _std_rna.get(rname, "N")
    elif type_ == "polymer:polydeoxyribonucleotide":
        return _std_dna.get(rname, "N")
    else:
        return "X"


# for purposes of standardizing responses from the MSA
def _letter_to_std_letter(letter, type_):
    if letter == "-":
        return letter
    if type_ is None:
        return letter
    if type_ == "polymer:polypeptide(L)":
        return letter if letter in _std_aa.values() else "X"
    elif type_ == "polymer:polyribonucleotide":
        return letter if letter in _std_rna.values() else "N"
    elif type_ == "polymer:polydeoxyribonucleotide":
        return letter if letter in _std_dna.values() else "N"
    else:
        return "X"


def hash_sequence(seq):
    if seq.endswith("\n"):
        return hashlib.sha256(seq.encode()).hexdigest()
    else:
        return hashlib.sha256((seq + "\n").encode()).hexdigest()


def _get_seq_for_msa(chain):
    if not all(chain.ridx == np.arange(len(chain.ridx)) + 1):
        raise Exception("Chain indexing not monotonic")

    return "".join([_rname_to_std_letter(n, chain.type) for n in chain.rname])


def msa_exists_in_dir(path=None, seq=None):
    if path is None:
        path = _default_msa_dir
    key = hash_sequence(seq)
    if type(path) is str:
        path = [path]
    for p in path:
        if os.path.exists(f"{p}/{key}.a3m.gz"):
            return f"{p}/{key}.a3m.gz"
        if os.path.exists(f"{p}/{key}.a3m"):
            return f"{p}/{key}.a3m"
    return False


def load_msa_from_dir(path=None, seq=None, type_=None):
    if path is None:
        path = _default_msa_dir
    if type(seq) is dict:
        return {key: load_msa_from_dir(path, seq[key], type_) for key in seq}
    elif type(seq) is list:
        return [load_msa_from_dir(path, this_seq, type_) for this_seq in seq]

    elif type(seq) is Chain:
        type_ = seq.type
        if not hasattr(seq, "seq"):
            seq = _get_seq_for_msa(seq)
        else:
            seq = seq.seq

    assert type(seq) is str

    if msa_path := msa_exists_in_dir(path, seq):
        return MSA.from_a3m(msa_path, std_letter_type=type_)

    return make_dummy_msa(seq)


def make_dummy_msa(seq):
    msa = MSA()
    msa.seqs = np.array([list(seq)])
    msa.dels = np.array([[0] * len(seq)], dtype=int)
    msa.taxs = np.array([-1], dtype=int)
    msa.path = None
    return msa


# Adapted from https://github.com/jwohlwend/boltz/blob/main/src/boltz/data/parse/a3m.py
class MSA:
    def __repr__(self):
        return f"MSA({len(self.seqs)} sequences, {len(self.seqs[0])} residues)"

    def from_a3m(path, std_letter_type=None):

        if path.endswith(".a3m.gz"):
            with gzip.open(path, "rt") as f:
                lines = f.readlines()
        elif path.endswith(".a3m"):
            with open(path) as f:
                lines = f.readlines()

        visited = set()
        seqs = []
        dels = []
        taxs = []
        for line in lines:
            line = line.strip()  # noqa: PLW2901
            if not line or line.startswith("#"):
                continue

            # Get taxonomy, if annotated
            if line.startswith(">"):
                header = line.split()[0]
                if header.startswith(">UniRef100"):
                    taxonomy_id = _get_taxonomy(header[1:])  # strip leading ">"
                else:
                    taxonomy_id = -1
                continue

            # Skip if duplicate sequence
            str_seq = line.replace("-", "").upper()
            if str_seq not in visited:
                visited.add(str_seq)
            else:
                continue

            # Process sequence
            this_seq = []
            this_del = []
            count = 0
            res_idx = 0
            for c in line:
                if c != "-" and c.islower():
                    count += 1
                    continue
                this_seq.append(_letter_to_std_letter(c, std_letter_type))
                this_del.append(count)
                count = 0

            seqs.append(this_seq)
            taxs.append(taxonomy_id)
            dels.append(this_del)

        msa = MSA()
        msa.seqs = np.array(seqs)
        msa.dels = np.array(dels)
        msa.taxs = np.array(taxs)
        msa.path = path
        return msa

    def subsample(self, max_seqs):
        if max_seqs < len(self.seqs):
            indices = [0] + list(
                np.random.choice(
                    list(range(1, len(self.seqs))), size=max_seqs - 1, replace=False
                )
            )  # noqa: NPY002
            new = MSA()
            new.seqs = self.seqs[indices]
            new.dels = self.dels[indices]
            new.taxs = self.taxs[indices]
            new.path = self.path
            return new
        else:
            return self


# Adapted from https://github.com/jwohlwend/boltz/blob/main/src/boltz/data/feature/featurizer.py
def construct_paired_msa(
    msas,
    max_pairs=8192,
    max_total=16384,
    strategy="protenix",
    min_chains_paired_partial=2,
):
    """Build a paired MSA table for a multi-chain complex.

    Args:
        msas: dict mapping chain_id -> MSA object (with .taxs and .seqs).
        max_pairs: maximum number of paired rows (including the query row).
        max_total: maximum total rows including unpaired.
        strategy: pairing strategy — one of:
            "boltz"    — round-robin within species, fill missing chains with
                         the next available unpaired sequence (original behavior).
            "protenix" — log-rank sort within coverage tiers, missing chains
                         get a gap (-1).
            "openfold" — count-array approach iterating from fully-paired to
                         partially-paired, FIFO deque within species, sort by
                         row-index product within each tier.
        min_chains_paired_partial: (openfold only) minimum number of chains
            that must be covered for a row to be included. Rows shared by
            fewer chains are dropped.

    Returns:
        (pairing, is_paired): two parallel lists of dicts mapping chain_id to
        seq_idx (-1 = gap) and 0/1 paired indicator respectively.
    """
    if strategy not in ("boltz", "protenix", "openfold"):
        raise ValueError(
            f"Unknown strategy {strategy!r}; expected 'boltz', 'protenix', or 'openfold'"
        )

    # --- shared setup --------------------------------------------------------

    chain_ids = [key for key, val in msas.items() if val]

    # Map taxonomy id -> [(chain_id, seq_idx), ...]
    taxonomy_map = defaultdict(list)
    for key in chain_ids:
        msa = msas[key]
        for i, tax in enumerate(msa.taxs):
            if tax != -1:
                taxonomy_map[tax].append((key, i))

    # Keep only taxonomies with sequences from more than one chain, sorted by
    # descending number of distinct chains covered.
    taxonomy_map = {k: v for k, v in taxonomy_map.items() if len(v) > 1}
    taxonomy_map_sorted = sorted(
        taxonomy_map.items(),
        key=lambda x: len({c for c, _ in x[1]}),
        reverse=True,
    )

    # All strategies exclude paired sequences from available so the unpaired
    # block only contains genuinely unpaired sequences.  boltz differs from the
    # others only in the paired block: missing chains are filled with a real
    # unpaired sequence rather than a gap (-1).
    paired_set = {
        (chain_id, seq_idx)
        for _, pairs in taxonomy_map_sorted
        for chain_id, seq_idx in pairs
    }
    available = {
        c: deque(i for i in range(1, len(msas[c].seqs)) if (c, i) not in paired_set)
        for c in chain_ids
    }

    # Query row is always first
    pairing = [{c: 0 for c in chain_ids}]
    is_paired = [{c: 1 for c in chain_ids}]

    def _append_tier(tier_rows):
        for row_pairing, row_is_paired in tier_rows:
            pairing.append(row_pairing)
            is_paired.append(row_is_paired)
            if len(pairing) >= max_pairs:
                return True
        return False

    # --- strategy-specific paired block --------------------------------------

    if strategy == "boltz":
        for _, pairs in taxonomy_map_sorted:
            chain_occurences = {}
            for chain_id, seq_idx in pairs:
                chain_occurences.setdefault(chain_id, []).append(seq_idx)

            max_occurences = max(len(v) for v in chain_occurences.values())
            for i in range(max_occurences):
                row_pairing = {}
                row_is_paired = {}

                for chain_id, seq_idxs in chain_occurences.items():
                    row_pairing[chain_id] = seq_idxs[i % len(seq_idxs)]
                    row_is_paired[chain_id] = 1

                for chain_id in chain_ids:
                    if chain_id not in row_pairing:
                        row_is_paired[chain_id] = 0
                        row_pairing[chain_id] = (
                            available[chain_id].popleft() if available[chain_id] else -1
                        )

                pairing.append(row_pairing)
                is_paired.append(row_is_paired)
                if len(pairing) >= max_pairs:
                    break
            if len(pairing) >= max_pairs:
                break

    elif strategy == "protenix":
        # Group taxonomy entries by coverage tier, then within each tier sort
        # rows by ascending log-rank of seq indices (early-in-MSA rows first).
        # Missing chains receive a gap (-1) rather than a real sequence.
        coverage_tiers = defaultdict(list)
        for _, pairs in taxonomy_map_sorted:
            chain_occ = defaultdict(list)
            for chain_id, seq_idx in pairs:
                chain_occ[chain_id].append(seq_idx)
            coverage_tiers[len(chain_occ)].append(dict(chain_occ))

        for coverage in sorted(coverage_tiers.keys(), reverse=True):
            tier_rows = []
            for chain_occ in coverage_tiers[coverage]:
                # Use min occurrences across present chains (matches Protenix's
                # species_min_hits logic)
                min_occ = min(len(v) for v in chain_occ.values())
                for i in range(min_occ):
                    row_pairing = {}
                    row_is_paired = {}
                    for chain_id in chain_ids:
                        if chain_id in chain_occ:
                            row_pairing[chain_id] = chain_occ[chain_id][i]
                            row_is_paired[chain_id] = 1
                        else:
                            row_pairing[chain_id] = -1
                            row_is_paired[chain_id] = 0
                    tier_rows.append((row_pairing, row_is_paired))

            # Sort by sum(log(|seq_idx| + eps)) ascending — rows whose present
            # chains all have early (high-confidence) MSA hits come first.
            tier_rows.sort(
                key=lambda r: sum(np.log(abs(r[0][c]) + 1e-10) for c in chain_ids)
            )
            if _append_tier(tier_rows):
                break

    elif strategy == "openfold":
        # Build a count matrix (n_chains x n_taxonomies) and iterate from
        # fully-paired (n = n_chains) down to min_chains_paired_partial,
        # processing taxonomies shared by exactly n chains at each step.
        # Row assignment within each taxonomy uses a FIFO deque.
        # Within each coverage tier, rows are sorted by the product of their
        # sequence indices (ascending) to prefer early-in-MSA hits.

        tax_chain_seqs = {}  # tax -> {chain_id: [seq_idx, ...]}
        for tax, pairs in taxonomy_map_sorted:
            chain_occ = defaultdict(list)
            for chain_id, seq_idx in pairs:
                chain_occ[chain_id].append(seq_idx)
            tax_chain_seqs[tax] = dict(chain_occ)

        tax_list = list(tax_chain_seqs.keys())
        chain_id_to_ci = {c: i for i, c in enumerate(chain_ids)}
        n_chains = len(chain_ids)
        n_taxes = len(tax_list)

        # count_array[ci, tj] = number of seqs for (chain ci, taxonomy tj)
        count_array = np.zeros((n_chains, n_taxes), dtype=int)
        for tj, tax in enumerate(tax_list):
            for chain_id, seqs in tax_chain_seqs[tax].items():
                count_array[chain_id_to_ci[chain_id], tj] = len(seqs)

        # Per-(chain, taxonomy) FIFO deques for row assignment
        seq_deques = {
            (chain_id, tax): deque(seqs)
            for tax, chain_seqs in tax_chain_seqs.items()
            for chain_id, seqs in chain_seqs.items()
        }

        count_work = count_array.copy()
        min_cp = min(min_chains_paired_partial, n_chains)

        for n in range(n_chains, min_cp - 1, -1):
            # Taxonomies shared by exactly n chains in the remaining counts
            tax_indices = np.where(np.sum(count_work > 0, axis=0) == n)[0]
            if len(tax_indices) == 0:
                continue

            tier_rows = []
            for tj in tax_indices:
                tax = tax_list[tj]
                # min occurrences across the chains that still have seqs for
                # this taxonomy
                nonzero = count_work[count_work[:, tj] > 0, tj]
                min_count = int(nonzero.min())

                for _ in range(min_count):
                    row_pairing = {}
                    row_is_paired = {}
                    for chain_id in chain_ids:
                        key = (chain_id, tax)
                        if seq_deques.get(key):
                            row_pairing[chain_id] = seq_deques[key].popleft()
                            row_is_paired[chain_id] = 1
                        else:
                            row_pairing[chain_id] = -1
                            row_is_paired[chain_id] = 0
                    tier_rows.append((row_pairing, row_is_paired))

                # Consume min_count from every chain present in this taxonomy
                count_work[count_array[:, tj] > 0, tj] -= min_count

            # Sort by product of seq indices ascending (prefer early-in-MSA
            # rows; gaps (-1) map to abs value 1 via |x|+eps)
            def _row_product(r):
                vals = [abs(r[0][c]) for c in chain_ids if r[0][c] != -1]
                prod = 1
                for v in vals:
                    prod *= max(v, 1)
                return prod

            tier_rows.sort(key=_row_product)
            if _append_tier(tier_rows):
                break

    # --- shared unpaired block -----------------------------------------------

    max_left = max((len(v) for v in available.values()), default=0)
    for _ in range(min(max_total - len(pairing), max_left)):
        row_pairing = {}
        row_is_paired = {}
        for chain_id in chain_ids:
            row_is_paired[chain_id] = 0
            row_pairing[chain_id] = (
                available[chain_id].popleft() if available[chain_id] else -1
            )
        pairing.append(row_pairing)
        is_paired.append(row_is_paired)
        if len(pairing) >= max_total:
            break

    return pairing, is_paired
