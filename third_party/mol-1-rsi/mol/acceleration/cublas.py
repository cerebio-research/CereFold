import ctypes
from functools import lru_cache
from pathlib import Path
import torch

@lru_cache(None)
def _library():
    paths = sorted((Path(torch.__file__).parent.parent / 'nvidia/cublas/lib').glob('libcublas.so.*'))
    lib = ctypes.CDLL(str(paths[0]) if paths else 'libcublas.so.12')
    (p, i, ll) = (ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong)
    gemm = lib.cublasGemmEx
    gemm.argtypes = [p, i, i, i, i, i, p, p, i, i, p, i, i, p, p, i, i, i, i]
    gemm.restype = i
    batched = lib.cublasGemmStridedBatchedEx
    batched.argtypes = [p, i, i, i, i, i, p, p, i, i, ll, p, i, i, ll, p, p, i, i, ll, i, i, i]
    batched.restype = i
    return (lib, gemm, batched)

def mm(a, b):
    if torch.is_grad_enabled():
        raise RuntimeError('cuBLAS acceleration is inference-only')
    if not a.is_cuda or a.device != b.device or a.dtype != torch.float32 or (b.dtype != torch.float32) or (a.ndim not in (2, 3)) or (a.ndim != b.ndim) or (a.shape[-1] != b.shape[-2]) or (a.ndim == 3 and a.shape[0] != b.shape[0]):
        raise ValueError('Expected compatible FP32 CUDA rank-2/3 GEMM operands')
    (m, k) = a.shape[-2:]
    n = b.shape[-1]
    y = torch.empty((*a.shape[:-1], n), device=a.device, dtype=torch.float32)
    if y.numel() == 0:
        return y
    if k == 0:
        return y.zero_()

    def layout(x):
        if x.stride(-1) == 1:
            return (x, 0, x.stride(-2))
        if x.stride(-2) == 1:
            return (x, 1, x.stride(-1))
        x = x.contiguous()
        return (x, 0, x.stride(-2))
    (a, ta, la) = layout(a)
    (b, tb, lb) = layout(b)
    (alpha, beta) = (ctypes.c_float(1), ctypes.c_float(0))
    (lib, gemm, batched) = _library()
    with torch.cuda.device(a.device):
        handle = torch.cuda.current_blas_handle()
        if a.ndim == 2:
            status = gemm(handle, tb, ta, n, m, k, ctypes.byref(alpha), b.data_ptr(), 0, lb, a.data_ptr(), 0, la, ctypes.byref(beta), y.data_ptr(), 0, n, 77, -1)
        else:
            status = batched(handle, tb, ta, n, m, k, ctypes.byref(alpha), b.data_ptr(), 0, lb, b.stride(0), a.data_ptr(), 0, la, a.stride(0), ctypes.byref(beta), y.data_ptr(), 0, n, m * n, a.shape[0], 77, -1)
    if status:
        raise RuntimeError(f'cuBLAS FAST_TF32 GEMM failed: status {status}')
    return y
