import os, gzip, tempfile
import lmdb
import requests
from tqdm import tqdm

_cache_dir = os.environ.get("TINYPROT_CACHE", os.path.expanduser("~/.cache/tinyprot"))
_ccd_path = os.path.join(_cache_dir, "ccd.lmdb")
_tax_path = os.path.join(_cache_dir, "taxonomy.lmdb")


CCD_URL = "https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz"
TAX_URL = "https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/idmapping/idmapping_selected.tab.gz"


def _iter_blocks(fileobj):
    current = []
    for line in fileobj:
        if line.startswith("data_") and current:
            yield current
            current = [line]
        else:
            current.append(line)
    if current:
        yield current


def download_ccd(output=None):
    """Download the CCD and store each component's raw CIF block in LMDB."""
    if output is None:
        output = _ccd_path

    if os.path.exists(output):
        print(f"CCD already exists at {output}, skipping.")
        return

    print(f"Downloading {CCD_URL} ...")
    resp = requests.get(CCD_URL, stream=True)
    resp.raise_for_status()

    with tempfile.NamedTemporaryFile(suffix=".cif.gz", delete=False) as tmp:
        tmp_path = tmp.name
        total_bytes = int(resp.headers.get("content-length", 0)) or None
        with tqdm(
            desc="Downloading", unit="B", unit_scale=True, total=total_bytes
        ) as bar:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                tmp.write(chunk)
                bar.update(len(chunk))

    os.makedirs(os.path.abspath(output), exist_ok=True)
    env = lmdb.open(output, map_size=2 << 30, subdir=True)
    n = 0

    with gzip.open(tmp_path, "rt", encoding="utf-8") as f:
        with tqdm(desc="Storing", unit=" comp") as bar:
            with env.begin(write=True) as txn:
                for block_lines in _iter_blocks(f):
                    comp_id = block_lines[0][5:].strip()  # data_XXX → XXX
                    txn.put(
                        comp_id.encode(),
                        gzip.compress("".join(block_lines).encode("utf-8")),
                    )
                    n += 1
                    bar.update(1)

    env.close()
    os.unlink(tmp_path)
    print(f"Stored {n} components. Saved to {output}.")


def download_taxonomy(output=None):
    """Download UniProt idmapping and store UniRef100 ID → NCBI taxon ID in LMDB.

    idmapping_selected.tab columns (1-indexed):
      8  UniRef100
      13 NCBI-taxon
    """
    if output is None:
        output = _tax_path

    if os.path.exists(output):
        print(f"Taxonomy DB already exists at {output}, skipping.")
        return

    print(f"Downloading {TAX_URL} ...")
    resp = requests.get(TAX_URL, stream=True)
    resp.raise_for_status()

    with tempfile.NamedTemporaryFile(suffix=".tab.gz", delete=False) as tmp:
        tmp_path = tmp.name
        total_bytes = int(resp.headers.get("content-length", 0)) or None
        with tqdm(
            desc="Downloading", unit="B", unit_scale=True, total=total_bytes
        ) as bar:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                tmp.write(chunk)
                bar.update(len(chunk))

    os.makedirs(os.path.abspath(output), exist_ok=True)
    env = lmdb.open(output, map_size=8 << 32, subdir=True)
    n = 0

    with gzip.open(tmp_path, "rt", encoding="utf-8") as f:
        with tqdm(desc="Storing", unit=" entries", unit_scale=True) as bar:
            with env.begin(write=True) as txn:
                for line in f:
                    cols = line.split("\t")
                    uniref100 = cols[7].strip()
                    taxon = cols[12].strip()
                    if uniref100 and taxon:
                        txn.put(uniref100.encode(), taxon.encode())
                        n += 1
                    bar.update(1)

    env.close()
    os.unlink(tmp_path)
    print(f"Stored {n} entries. Saved to {output}.")


_HF_CCD_URL = (
    "https://huggingface.co/datasets/bjing-mit/tinyprot/resolve/main/ccd.lmdb/data.mdb"
)
_HF_TAX_URL = "https://huggingface.co/datasets/bjing-mit/tinyprot/resolve/main/taxonomy.lmdb/data.mdb"


def _download_file(url, dest_path, desc):
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    resp = requests.get(url, stream=True)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0)) or None
    with tqdm(desc=desc, unit="B", unit_scale=True, total=total) as bar:
        with open(dest_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                bar.update(len(chunk))


def download_pretrained(ccd_output=None, tax_output=None):
    """Download pre-built CCD and taxonomy LMDB databases from Hugging Face."""
    if ccd_output is None:
        ccd_output = _ccd_path
    if tax_output is None:
        tax_output = _tax_path
    _download_file(_HF_CCD_URL, os.path.join(ccd_output, "data.mdb"), "Downloading CCD")
    _download_file(
        _HF_TAX_URL, os.path.join(tax_output, "data.mdb"), "Downloading taxonomy"
    )
    print("Done.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download pre-built databases from Hugging Face",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Build databases from source (CCD + UniProt)",
    )
    args = parser.parse_args()

    if args.download:
        download_pretrained()
    elif args.build:
        download_ccd()
        download_taxonomy()
    else:
        parser.print_help()
