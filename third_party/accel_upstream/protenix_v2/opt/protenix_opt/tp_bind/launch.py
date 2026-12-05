from __future__ import annotations
import sys
from typing import List, Optional
__all__ = ['torchrun_cmd', 'free_port', 'LOCAL_ADDR', 'RANK_MODULE', 'NAME', 'EVIDENCE']
LOCAL_ADDR = '127.0.0.1'
RANK_MODULE = 'ptx_tp.launch_core'
NAME = 'torchrun_loopback'
EVIDENCE = f'TP-LAUNCH {NAME} rdzv=c10d@{LOCAL_ADDR} local_addr={LOCAL_ADDR}'

def free_port(host: str=LOCAL_ADDR) -> int:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sk:
        sk.bind((host, 0))
        return int(sk.getsockname()[1])

def torchrun_cmd(nproc: int, rank_args: List[str], python: Optional[str]=None, extra: Optional[List[str]]=None, port: Optional[int]=None, run_id: Optional[str]=None) -> List[str]:
    python = python or sys.executable
    if int(nproc) <= 1:
        return [python, '-m', RANK_MODULE, '--rank-side'] + list(rank_args)
    import uuid
    port = int(port or free_port())
    run_id = run_id or f'ptx2-{uuid.uuid4().hex[:12]}'
    sys.stderr.write(f'[protenix-opt] {EVIDENCE} port={port} run_id={run_id} nproc={int(nproc)}\n')
    sys.stderr.flush()
    return [python, '-m', 'torch.distributed.run', '--nnodes=1', f'--nproc_per_node={int(nproc)}', '--rdzv-backend=c10d', f'--rdzv-endpoint={LOCAL_ADDR}:{port}', f'--rdzv-id={run_id}', f'--local-addr={LOCAL_ADDR}', '--max-restarts=0'] + list(extra or []) + ['-m', RANK_MODULE, '--rank-side'] + list(rank_args)
