# Adapted from 
# https://github.com/sokrypton/ColabFold/blob/main/colabfold/colabfold.py
# https://github.com/sokrypton/ColabFold/blob/main/colabfold/mmseqs/search.py
import logging
import os
import random
import tarfile
import time
from typing import Optional, Union, Dict

import requests
from requests.auth import HTTPBasicAuth
from tqdm import tqdm
from pathlib import Path
from typing import List
import math
import shutil

logger = logging.getLogger(__name__)

TQDM_BAR_FORMAT = (
    "{l_bar}{bar}| {n_fmt}/{total_fmt} [elapsed: {elapsed} remaining: {remaining}]"
)


def run_mmseqs2(  # noqa: PLR0912, D103, C901, PLR0915
    x: Union[str, list[str]],
    prefix: str = "tmp",
    use_env: bool = True,
    use_filter: bool = True,
    use_pairing: bool = False,
    pairing_strategy: str = "greedy",
    host_url: str = "https://api.colabfold.com",
    msa_server_username: Optional[str] = None,
    msa_server_password: Optional[str] = None,
    auth_headers: Optional[Dict[str, str]] = None,
) -> tuple[list[str], list[str]]:
    submission_endpoint = "ticket/pair" if use_pairing else "ticket/msa"

    # Validate mutually exclusive authentication methods
    has_basic_auth = msa_server_username and msa_server_password
    has_header_auth = auth_headers is not None
    if has_basic_auth and (has_header_auth or auth_headers):
        raise ValueError(
            "Cannot use both basic authentication (username/password) and header/API key authentication. "
            "Please use only one authentication method."
        )

    headers = {}
    headers["User-Agent"] = "tinyprot"

    # Set up authentication
    auth = None
    if has_basic_auth:
        auth = HTTPBasicAuth(msa_server_username, msa_server_password)
        logger.debug(
            f"MMSeqs2 server authentication: using basic auth for user '{msa_server_username}'"
        )
    elif has_header_auth:
        headers.update(auth_headers)
        logger.debug("MMSeqs2 server authentication: using header-based authentication")
    else:
        logger.debug("MMSeqs2 server authentication: no credentials provided")

    logger.debug(f"Connecting to MMSeqs2 server at: {host_url}")
    logger.debug(f"Using endpoint: {submission_endpoint}")
    logger.debug(f"Pairing strategy: {pairing_strategy}")
    logger.debug(f"Use environment databases: {use_env}")
    logger.debug(f"Use filtering: {use_filter}")

    def submit(seqs, mode, N=101):
        n, query = N, ""
        for seq in seqs:
            query += f">{n}\n{seq}\n"
            n += 1

        error_count = 0
        while True:
            try:
                # https://requests.readthedocs.io/en/latest/user/advanced/#advanced
                # "good practice to set connect timeouts to slightly larger than a multiple of 3"
                logger.debug(
                    f"Submitting MSA request to {host_url}/{submission_endpoint}"
                )
                res = requests.post(
                    f"{host_url}/{submission_endpoint}",
                    data={"q": query, "mode": mode},
                    timeout=6.02,
                    headers=headers,
                    auth=auth,
                )
                logger.debug(f"MSA submission response status: {res.status_code}")
            except Exception as e:
                error_count += 1
                logger.warning(
                    f"Error while fetching result from MSA server. Retrying... ({error_count}/5)"
                )
                logger.warning(f"Error: {e}")
                if error_count > 5:
                    raise Exception(
                        "Too many failed attempts for the MSA generation request."
                    )
                time.sleep(5)
            else:
                break

        try:
            out = res.json()
        except ValueError:
            logger.error(f"Server didn't reply with json: {res.text}")
            out = {"status": "ERROR"}
        return out

    def status(ID):
        error_count = 0
        while True:
            try:
                logger.debug(f"Checking MSA job status for ID: {ID}")
                res = requests.get(
                    f"{host_url}/ticket/{ID}", timeout=6.02, headers=headers, auth=auth
                )
                logger.debug(f"MSA status check response status: {res.status_code}")
            except Exception as e:
                error_count += 1
                logger.warning(
                    f"Error while fetching result from MSA server. Retrying... ({error_count}/5)"
                )
                logger.warning(f"Error: {e}")
                if error_count > 5:
                    raise Exception(
                        "Too many failed attempts for the MSA generation request."
                    )
                time.sleep(5)
            else:
                break
        try:
            out = res.json()
        except ValueError:
            logger.error(f"Server didn't reply with json: {res.text}")
            out = {"status": "ERROR"}
        return out

    import tempfile

    def download(ID):

        temp = tempfile.NamedTemporaryFile(mode="wb", delete=False)

        error_count = 0
        while True:
            try:
                logger.debug(f"Downloading MSA results for ID: {ID}")
                res = requests.get(
                    f"{host_url}/result/download/{ID}",
                    timeout=6.02,
                    headers=headers,
                    auth=auth,
                )
                logger.debug(f"MSA download response status: {res.status_code}")
            except Exception as e:
                error_count += 1
                logger.warning(
                    f"Error while fetching result from MSA server. Retrying... ({error_count}/5)"
                )
                logger.warning(f"Error: {e}")
                if error_count > 5:
                    raise Exception(
                        "Too many failed attempts for the MSA generation request."
                    )
                time.sleep(5)
            else:
                break
        temp.write(res.content)
        return temp.name

    # process input x
    seqs = [x] if isinstance(x, str) else x

    # setup mode
    if use_filter:
        mode = "env" if use_env else "all"
    else:
        mode = "env-nofilter" if use_env else "nofilter"

    if use_pairing:
        mode = ""
        # greedy is default, complete was the previous behavior
        if pairing_strategy == "greedy":
            mode = "pairgreedy"
        elif pairing_strategy == "complete":
            mode = "paircomplete"
        if use_env:
            mode = mode + "-env"

    # call mmseqs2 api
    N, REDO = 101, True

    # deduplicate and keep track of order
    seqs_unique = []
    # TODO this might be slow for large sets
    [seqs_unique.append(x) for x in seqs if x not in seqs_unique]
    Ms = [N + seqs_unique.index(seq) for seq in seqs]
    # lets do it!
    TIME_ESTIMATE = 150 * len(seqs_unique)
    with tqdm(total=TIME_ESTIMATE, bar_format=TQDM_BAR_FORMAT) as pbar:
        while REDO:
            pbar.set_description("SUBMIT")

            # Resubmit job until it goes through
            out = submit(seqs_unique, mode, N)
            while out["status"] in ["UNKNOWN", "RATELIMIT"]:
                sleep_time = 5 + random.randint(0, 5)
                logger.error(f"Sleeping for {sleep_time}s. Reason: {out['status']}")
                # resubmit
                time.sleep(sleep_time)
                out = submit(seqs_unique, mode, N)

            if out["status"] == "ERROR":
                msg = (
                    "MMseqs2 API is giving errors. Please confirm your "
                    " input is a valid protein sequence. If error persists, "
                    "please try again an hour later."
                )
                raise Exception(msg)

            if out["status"] == "MAINTENANCE":
                msg = (
                    "MMseqs2 API is undergoing maintenance. "
                    "Please try again in a few minutes."
                )
                raise Exception(msg)

            # wait for job to finish
            ID, TIME = out["id"], 0
            logger.debug(f"MSA job submitted successfully with ID: {ID}")
            pbar.set_description(out["status"])
            while out["status"] in ["UNKNOWN", "RUNNING", "PENDING"]:
                t = 5 + random.randint(0, 5)
                logger.error(f"Sleeping for {t}s. Reason: {out['status']}")
                time.sleep(t)
                out = status(ID)
                pbar.set_description(out["status"])
                if out["status"] == "RUNNING":
                    TIME += t
                    pbar.update(n=t)

            if out["status"] == "COMPLETE":
                logger.debug(f"MSA job completed successfully for ID: {ID}")
                if TIME < TIME_ESTIMATE:
                    pbar.update(n=(TIME_ESTIMATE - TIME))
                REDO = False

            if out["status"] == "ERROR":
                REDO = False
                msg = (
                    "MMseqs2 API is giving errors. Please confirm your "
                    " input is a valid protein sequence. If error persists, "
                    "please try again an hour later."
                )
                raise Exception(msg)

        # Download results
        tar_gz_file = download(ID)
    # prep list of a3m files
    with tempfile.TemporaryDirectory() as tmpdir:

        if use_pairing:
            a3m_files = [f"{tmpdir}/pair.a3m"]
        else:
            a3m_files = [f"{tmpdir}/uniref.a3m"]
            if use_env:
                a3m_files.append(f"{tmpdir}/bfd.mgnify30.metaeuk30.smag30.a3m")

        # extract a3m files
        with tarfile.open(tar_gz_file) as tar_gz:
            tar_gz.extractall(tmpdir)
        os.remove(tar_gz_file)
        # gather a3m lines
        a3m_lines = {}
        for a3m_file in a3m_files:
            update_M, M = True, None
            for line in open(a3m_file, "r"):
                if len(line) > 0:
                    if "\x00" in line:
                        line = line.replace("\x00", "")
                        update_M = True
                    if line.startswith(">") and update_M:
                        M = int(line[1:].rstrip())
                        update_M = False
                        if M not in a3m_lines:
                            a3m_lines[M] = []
                    a3m_lines[M].append(line)

    a3m_lines = [a3m_lines[n] for n in Ms]
    return a3m_lines


def download_from_server(seqs, cache, host_url="https://api.colabfold.com/"):
    os.makedirs(cache, exist_ok=True)
    msas = run_mmseqs2(seqs, host_url=host_url)
    for msa in msas:
        path = hash_sequence(msa[1])
        with gzip.open(f"{cache}/{path}.a3m.gz", "wt") as f:
            f.write("\n".join(msa))


import hashlib
import gzip
import subprocess
import tempfile


def hash_sequence(seq):
    if seq.endswith("\n"):
        return hashlib.sha256(seq.encode()).hexdigest()
    else:
        return hashlib.sha256((seq + "\n").encode()).hexdigest()


def mmseqs_search_monomer(
    dbbase: Path,
    base: Path,
    uniref_db: Path = Path("uniref30_2302_db"),
    template_db: Path = Path(""),  # Unused by default
    metagenomic_db: Path = Path("colabfold_envdb_202108_db"),
    mmseqs: Path = Path("mmseqs"),
    use_env: bool = True,
    use_templates: bool = False,
    filter: int = 1,
    expand_eval: float = math.inf,
    align_eval: int = 10,
    diff: int = 3000,
    qsc: float = -20.0,
    max_accept: int = 1000000,
    s: float = 8,
    db_load_mode: int = 2,
    threads: int = 32,
):
    """Run mmseqs with a local colabfold database set

    db1: uniprot db (UniRef30)
    db2: Template (unused by default)
    db3: metagenomic db (colabfold_envdb_202108 or bfd_mgy_colabfold, the former is preferred)
    """
    if filter:
        # 0.1 was not used in benchmarks due to POSIX shell bug in line above
        #  EXPAND_EVAL=0.1
        align_eval = 10
        qsc = 0.8
        max_accept = 100000

    used_dbs = [uniref_db]
    if use_templates:
        used_dbs.append(template_db)
    if use_env:
        used_dbs.append(metagenomic_db)

    for db in used_dbs:
        if not dbbase.joinpath(f"{db}.dbtype").is_file():
            import pdb

            pdb.set_trace()
            raise FileNotFoundError(f"Database {db} does not exist")
        if (
            not dbbase.joinpath(f"{db}.idx").is_file()
            and not dbbase.joinpath(f"{db}.idx.index").is_file()
        ):
            logger.info("Search does not use index")
            db_load_mode = 0
            dbSuffix1 = "_seq"
            dbSuffix2 = "_aln"
        else:
            dbSuffix1 = ".idx"
            dbSuffix2 = ".idx"

    # fmt: off
    # @formatter:off
    search_param = ["--num-iterations", "3", "--db-load-mode", str(db_load_mode), "-a", "-s", str(s), "-e", "0.1", "--max-seqs", "10000",]
    filter_param = ["--filter-msa", str(filter), "--filter-min-enable", "1000", "--diff", str(diff), "--qid", "0.0,0.2,0.4,0.6,0.8,1.0", "--qsc", "0", "--max-seq-id", "0.95",]
    expand_param = ["--expansion-mode", "0", "-e", str(expand_eval), "--expand-filter-clusters", str(filter), "--max-seq-id", "0.95",]

    run_mmseqs(mmseqs, ["search", base.joinpath("qdb"), dbbase.joinpath(uniref_db), base.joinpath("res"), base.joinpath("tmp"), "--threads", str(threads)] + search_param)
    run_mmseqs(mmseqs, ["expandaln", base.joinpath("qdb"), dbbase.joinpath(f"{uniref_db}{dbSuffix1}"), base.joinpath("res"), dbbase.joinpath(f"{uniref_db}{dbSuffix2}"), base.joinpath("res_exp"), "--db-load-mode", str(db_load_mode), "--threads", str(threads)] + expand_param)
    run_mmseqs(mmseqs, ["mvdb", base.joinpath("tmp/latest/profile_1"), base.joinpath("prof_res")])
    run_mmseqs(mmseqs, ["lndb", base.joinpath("qdb_h"), base.joinpath("prof_res_h")])
    run_mmseqs(mmseqs, ["align", base.joinpath("prof_res"), dbbase.joinpath(f"{uniref_db}{dbSuffix1}"), base.joinpath("res_exp"), base.joinpath("res_exp_realign"), "--db-load-mode", str(db_load_mode), "-e", str(align_eval), "--max-accept", str(max_accept), "--threads", str(threads), "--alt-ali", "10", "-a"])
    run_mmseqs(mmseqs, ["filterresult", base.joinpath("qdb"), dbbase.joinpath(f"{uniref_db}{dbSuffix1}"),
                        base.joinpath("res_exp_realign"), base.joinpath("res_exp_realign_filter"), "--db-load-mode",
                        str(db_load_mode), "--qid", "0", "--qsc", str(qsc), "--diff", "0", "--threads",
                        str(threads), "--max-seq-id", "1.0", "--filter-min-enable", "100"])
    run_mmseqs(mmseqs, ["result2msa", base.joinpath("qdb"), dbbase.joinpath(f"{uniref_db}{dbSuffix1}"),
                        base.joinpath("res_exp_realign_filter"), base.joinpath("uniref.a3m"), "--msa-format-mode",
                        "6", "--db-load-mode", str(db_load_mode), "--threads", str(threads)] + filter_param)
    subprocess.run([mmseqs] + ["rmdb", base.joinpath("res_exp_realign")])
    subprocess.run([mmseqs] + ["rmdb", base.joinpath("res_exp")])
    subprocess.run([mmseqs] + ["rmdb", base.joinpath("res")])
    subprocess.run([mmseqs] + ["rmdb", base.joinpath("res_exp_realign_filter")])

    if use_templates:
        run_mmseqs(mmseqs, ["search", base.joinpath("prof_res"), dbbase.joinpath(template_db), base.joinpath("res_pdb"), base.joinpath("tmp"), "--db-load-mode", str(db_load_mode), "--threads", str(threads), "-s", "7.5", "-a", "-e", "0.1"])
        run_mmseqs(mmseqs, ["convertalis", base.joinpath("prof_res"), dbbase.joinpath(f"{template_db}{dbSuffix1}"), base.joinpath("res_pdb"), base.joinpath(f"{template_db}.m8"), "--format-output", "query,target,fident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits,cigar", "--db-load-mode", str(db_load_mode), "--threads", str(threads)])
        run_mmseqs(mmseqs, ["rmdb", base.joinpath("res_pdb")])
    if use_env:
        run_mmseqs(mmseqs, ["search", base.joinpath("prof_res"), dbbase.joinpath(metagenomic_db), base.joinpath("res_env"), base.joinpath("tmp"), "--threads", str(threads)] + search_param)
        run_mmseqs(mmseqs, ["expandaln", base.joinpath("prof_res"), dbbase.joinpath(f"{metagenomic_db}{dbSuffix1}"), base.joinpath("res_env"), dbbase.joinpath(f"{metagenomic_db}{dbSuffix2}"), base.joinpath("res_env_exp"), "-e", str(expand_eval), "--expansion-mode", "0", "--db-load-mode", str(db_load_mode), "--threads", str(threads)])
        run_mmseqs(mmseqs,
                   ["align", base.joinpath("tmp/latest/profile_1"), dbbase.joinpath(f"{metagenomic_db}{dbSuffix1}"),
                    base.joinpath("res_env_exp"), base.joinpath("res_env_exp_realign"), "--db-load-mode",
                    str(db_load_mode), "-e", str(align_eval), "--max-accept", str(max_accept), "--threads",
                    str(threads), "--alt-ali", "10", "-a"])
        run_mmseqs(mmseqs, ["filterresult", base.joinpath("qdb"), dbbase.joinpath(f"{metagenomic_db}{dbSuffix1}"),
                            base.joinpath("res_env_exp_realign"), base.joinpath("res_env_exp_realign_filter"),
                            "--db-load-mode", str(db_load_mode), "--qid", "0", "--qsc", str(qsc), "--diff", "0",
                            "--max-seq-id", "1.0", "--threads", str(threads), "--filter-min-enable", "100"])
        run_mmseqs(mmseqs, ["result2msa", base.joinpath("qdb"), dbbase.joinpath(f"{metagenomic_db}{dbSuffix1}"),
                            base.joinpath("res_env_exp_realign_filter"),
                            base.joinpath("bfd.mgnify30.metaeuk30.smag30.a3m"), "--msa-format-mode", "6",
                            "--db-load-mode", str(db_load_mode), "--threads", str(threads)] + filter_param)


        run_mmseqs(mmseqs, ["rmdb", base.joinpath("res_env_exp_realign_filter")])
        run_mmseqs(mmseqs, ["rmdb", base.joinpath("res_env_exp_realign")])
        run_mmseqs(mmseqs, ["rmdb", base.joinpath("res_env_exp")])
        run_mmseqs(mmseqs, ["rmdb", base.joinpath("res_env")])

    if use_env:
        run_mmseqs(mmseqs, ["mergedbs", base.joinpath("qdb"), base.joinpath("final.a3m"), base.joinpath("uniref.a3m"), base.joinpath("bfd.mgnify30.metaeuk30.smag30.a3m")])
        run_mmseqs(mmseqs, ["rmdb", base.joinpath("bfd.mgnify30.metaeuk30.smag30.a3m")])
    else:
        run_mmseqs(mmseqs, ["mvdb", base.joinpath("uniref.a3m"), base.joinpath("final.a3m")])

    run_mmseqs(mmseqs, ["unpackdb", base.joinpath("final.a3m"), base.joinpath("."), "--unpack-name-mode", "0", "--unpack-suffix", ".a3m"])
    run_mmseqs(mmseqs, ["rmdb", base.joinpath("final.a3m")])
    run_mmseqs(mmseqs, ["rmdb", base.joinpath("uniref.a3m")])
    run_mmseqs(mmseqs, ["rmdb", base.joinpath("res")])
    # @formatter:on
    # fmt: on

    for file in base.glob("prof_res*"):
        file.unlink()
    shutil.rmtree(base.joinpath("tmp"))


def read_fasta(f):
    name, seq = None, []
    for line in f:
        line = line.rstrip()
        if line.startswith(">"):
            if name:
                yield (name, "".join(seq))  # Yield the previous record
            name, seq = line[1:], []  # Start a new record
        else:
            seq.append(line)  # Accumulate sequence lines
    if name:
        yield (name, "".join(seq))  # Yield the last record


def run_mmseqs(mmseqs: Path, params: List[Union[str, Path]]):
    params_log = " ".join(str(i) for i in params)
    logger.info(f"Running {mmseqs} {params_log}")
    subprocess.check_call([mmseqs] + params)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--url", help="MSA server URL. Try http://api.colabfold.com/.")
    parser.add_argument("--db", help="Local path to MMseqs database")
    parser.add_argument(
        "--input",
        required=True,
        help="Path to a fasta file, directory of fasta files, or directory of schema JSON files.",
    )
    from .init import _cache_dir

    parser.add_argument(
        "--msa_dir",
        help="Path to output directory.",
        default=os.path.join(_cache_dir, "msa"),
    )
    parser.add_argument(
        "--mmseqs", help="Path to mmseqs binary, if not in PATH.", default="mmseqs"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute MSAs for sequences already present.",
    )
    args = parser.parse_args()

    if args.url and args.db:
        print("Cannot specify both a remote URL and local DB.")
        exit()

    if (not args.url) and (not args.db):
        print("Must specify a remote URL or local DB.")
        exit()

    seqs = []
    if os.path.isdir(args.input) and any(
        f.endswith(".json") for f in os.listdir(args.input)
    ):
        import json

        for fname in sorted(os.listdir(args.input)):
            if not fname.endswith(".json"):
                continue
            with open(os.path.join(args.input, fname)) as f:
                schema = json.load(f)
            for chain in schema.values():
                if isinstance(chain, dict) and chain.get("type") == "protein":
                    seq = chain.get("sequence", "")
                    if seq:
                        seqs.append(seq)

    elif os.path.isdir(args.input):
        for path in os.listdir(args.input):
            with open(f"{args.input}/{path}") as f:
                for _, seq in read_fasta(f):
                    seqs.append(seq)

    else:
        with open(args.input) as f:
            for _, seq in read_fasta(f):
                seqs.append(seq)

    if not args.overwrite:
        todo = []
        for seq in seqs:
            h = hash_sequence(seq)
            if not os.path.exists(f"{args.msa_dir}/{h}.a3m.gz"):
                todo.append(seq)
        seqs = todo

    if not seqs:
        print("No seqs to run, did you mean to --overwrite?")
        exit()

    print("Running MSAs for", len(seqs), "sequences")
    os.makedirs(args.msa_dir, exist_ok=True)
    if args.url:
        download_from_server(seqs, args.msa_dir, args.url)

    elif args.db:
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(f"{tmpdir}/input.fasta", "w") as f:
                for i, seq in enumerate(seqs):
                    f.write(f">{i}\n{seq}\n")

            run_mmseqs(
                args.mmseqs,
                [
                    "createdb",
                    f"{tmpdir}/input.fasta",
                    f"{tmpdir}/qdb",
                    "--shuffle",
                    "0",
                ],
            )
            with open(f"{tmpdir}/qdb.lookup", "w") as f:
                for i, seq in enumerate(seqs):
                    f.write(f"{i}\t{i}\t{i}\n")

            mmseqs_search_monomer(Path(args.db), Path(tmpdir), mmseqs=args.mmseqs)

            for i, seq in enumerate(seqs):
                h = hash_sequence(seq)
                with open(f"{tmpdir}/{i}.a3m") as inp:
                    s = inp.read()
                assert seq.strip() == s.split("\n")[1].strip()
                with gzip.open(f"{args.msa_dir}/{h}.a3m.gz", "wt") as out:
                    out.write(s)
