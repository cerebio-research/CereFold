import os
import shutil
import subprocess
import time
from contextlib import nullcontext
from typing import Sequence
from mol.data.tools.common import parse_kalign_a3m, tmpdir_manager, to_a3m
from mol.utils.logger import get_logger
logger = get_logger(__name__)

class KalignError(RuntimeError):
    pass

def find_kalign() -> str:
    path = shutil.which('kalign')
    if path is None:
        raise KalignError('Templates need the kalign binary, and none is on PATH. Install it with `apt-get install kalign` on Debian or Ubuntu, or with `conda install -c conda-forge -c bioconda kalign3=3.3.5` in a conda environment, or put an existing kalign on PATH.')
    return path

class Kalign:

    def __init__(self):
        self.binary_path = find_kalign()

    def align(self, sequences: Sequence[str]) -> Sequence[str]:
        for s in sequences:
            if len(s) < 6:
                raise ValueError(f'Kalign requires all sequences to be at least 6 residues long. Got {s} ({len(s)} residues).')
        with tmpdir_manager() as query_tmp_dir:
            input_fasta_path = os.path.join(query_tmp_dir, 'input.fasta')
            output_a3m_path = os.path.join(query_tmp_dir, 'output.a3m')
            logger.debug('Kalign tmpdir=%s input_fasta=%s output_a3m=%s', query_tmp_dir, input_fasta_path, output_a3m_path)
            write_st = time.perf_counter()
            with open(input_fasta_path, 'w') as f:
                f.write(to_a3m(sequences))
            write_seconds = time.perf_counter() - write_st
            cmd = [self.binary_path, '-i', input_fasta_path, '-o', output_a3m_path, '-format', 'fasta']
            popen_st = time.perf_counter()
            try:
                process = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            except OSError as error:
                raise KalignError(f'Could not run {self.binary_path}: {error}') from error
            with nullcontext():
                (_, stderr) = process.communicate()
                retcode = process.wait()
            popen_seconds = time.perf_counter() - popen_st
            if retcode:
                logger.debug('Kalign timings write=%.4fs run=%.4fs read=%.4fs', write_seconds, popen_seconds, 0.0)
                raise KalignError(f"{self.binary_path} exited with status {retcode}:\n{stderr.decode('utf-8', 'replace')}")
            read_st = time.perf_counter()
            with open(output_a3m_path) as f:
                a3m = f.read()
            read_seconds = time.perf_counter() - read_st
            logger.debug('Kalign timings write=%.4fs run=%.4fs read=%.4fs', write_seconds, popen_seconds, read_seconds)
            return parse_kalign_a3m(a3m)
