import os
import subprocess
import time
from contextlib import nullcontext
from typing import Sequence
from protenix.data.tools.common import parse_kalign_a3m, tmpdir_manager, to_a3m
from protenix.utils.logger import get_logger
logger = get_logger(__name__)

class Kalign:

    def __init__(self, *, binary_path: str):
        found_path = None
        try:
            result = subprocess.run(['which', 'kalign'], capture_output=True, text=True)
            if result.returncode == 0 and result.stdout.strip():
                kalign_in_path = result.stdout.strip()
                if os.path.exists(kalign_in_path) and os.access(kalign_in_path, os.X_OK):
                    found_path = kalign_in_path
        except (subprocess.CalledProcessError, FileNotFoundError):
            pass
        if found_path is None:
            if os.path.exists(binary_path) and os.access(binary_path, os.X_OK):
                found_path = binary_path
            else:
                raise RuntimeError(f'Kalign binary not found. Neither kalign in system PATH nor provided path ({binary_path}) exist and are executable.\nTo install kalign, you can use one of the following methods:\n1. Using conda: conda install -c bioconda kalign\n2. Using apt (Ubuntu/Debian): apt-get install kalign\n3. Download from: https://github.com/TimoLassmann/kalign\nAfter installation, make sure the binary is accessible either in PATH or at the specified location.')
        self.binary_path = found_path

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
            process = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            with nullcontext():
                (stdout, stderr) = process.communicate()
                retcode = process.wait()
            popen_seconds = time.perf_counter() - popen_st
            if retcode:
                logger.debug('Kalign timings write=%.4fs run=%.4fs read=%.4fs', write_seconds, popen_seconds, 0.0)
                raise RuntimeError(f"Kalign failed\nstdout:\n{stdout.decode('utf-8')}\n\nstderr:\n{stderr.decode('utf-8')}\n")
            read_st = time.perf_counter()
            with open(output_a3m_path) as f:
                a3m = f.read()
            read_seconds = time.perf_counter() - read_st
            logger.debug('Kalign timings write=%.4fs run=%.4fs read=%.4fs', write_seconds, popen_seconds, read_seconds)
            return parse_kalign_a3m(a3m)
