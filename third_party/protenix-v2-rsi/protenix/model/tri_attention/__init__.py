import warnings
from typing import Any, Optional
import torch
try:
    import triton
    from protenix.model.tri_attention.op import TriAttention, TriAttentionFunction
    TRITON_AVAILABLE = True
except (ImportError, RuntimeError) as e:
    TRITON_AVAILABLE = False
    triton_error = str(e)

    class TriAttentionFunction:

        @staticmethod
        def apply(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias1: Optional[torch.Tensor]=None, bias2: Optional[torch.Tensor]=None, deterministic: bool=False) -> torch.Tensor:
            (B, N, S, H, D) = q.shape
            q = q.permute(0, 1, 3, 2, 4).reshape(B * N * H, S, D)
            k = k.permute(0, 1, 3, 2, 4).reshape(B * N * H, S, D)
            v = v.permute(0, 1, 3, 2, 4).reshape(B * N * H, S, D)
            attn_mask = None
            if bias1 is not None or bias2 is not None:
                attn_mask = 0
                if bias1 is not None:
                    bias1_reshaped = bias1.reshape(B * N * H, 1, S)
                    attn_mask = attn_mask + bias1_reshaped
                if bias2 is not None:
                    bias2_reshaped = bias2.reshape(B * N * H, S, 1)
                    attn_mask = attn_mask + bias2_reshaped
            with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=True, enable_mem_efficient=True):
                out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0 if deterministic else 0.0, is_causal=False)
            out = out.reshape(B, N, H, S, D).permute(0, 1, 3, 2, 4)
            return out

    class TriAttention(torch.nn.Module):

        def __init__(self) -> None:
            super().__init__()
            warnings.warn(f'Triton not available ({triton_error}). Using PyTorch fallback for attention. This may impact performance but maintains functionality.', UserWarning, stacklevel=2)

        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias1: Optional[torch.Tensor]=None, bias2: Optional[torch.Tensor]=None, deterministic: bool=False) -> torch.Tensor:
            return TriAttentionFunction.apply(q, k, v, bias1, bias2, deterministic)
__all__ = ['TriAttention', 'TriAttentionFunction', 'TRITON_AVAILABLE']
