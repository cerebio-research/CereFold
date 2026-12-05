import os
import torch
try:
    import triton
    import triton.language as tl
    TRITON_FUSED_OPS_AVAILABLE = os.environ.get('FUSED_DROPOUT_RESIDUAL', 'False') == 'True'
except (ImportError, RuntimeError):
    TRITON_FUSED_OPS_AVAILABLE = False
if TRITON_FUSED_OPS_AVAILABLE:

    @triton.jit
    def _dropout_add_rowwise_fwd_kernel(RESIDUAL_ptr, X_ptr, OUT_ptr, N_total, CD, RCD, p_drop, seed, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offsets = pid * BLOCK + tl.arange(0, BLOCK)
        valid = offsets < N_total
        batch_idx = offsets // RCD
        cd_idx = offsets % CD
        mask_idx = batch_idx * CD + cd_idx
        r = tl.load(RESIDUAL_ptr + offsets, mask=valid, other=0.0)
        x = tl.load(X_ptr + offsets, mask=valid, other=0.0)
        rand_vals = tl.rand(seed, mask_idx)
        keep = rand_vals >= p_drop
        scale = 1.0 / (1.0 - p_drop)
        out = r + tl.where(keep, x * scale, tl.zeros_like(x))
        tl.store(OUT_ptr + offsets, out, mask=valid)

    @triton.jit
    def _dropout_add_rowwise_bwd_kernel(GRAD_OUT_ptr, GRAD_X_ptr, N_total, CD, RCD, p_drop, seed, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offsets = pid * BLOCK + tl.arange(0, BLOCK)
        valid = offsets < N_total
        batch_idx = offsets // RCD
        cd_idx = offsets % CD
        mask_idx = batch_idx * CD + cd_idx
        grad_out = tl.load(GRAD_OUT_ptr + offsets, mask=valid, other=0.0)
        rand_vals = tl.rand(seed, mask_idx)
        keep = rand_vals >= p_drop
        scale = 1.0 / (1.0 - p_drop)
        grad_x = tl.where(keep, grad_out * scale, tl.zeros_like(grad_out))
        tl.store(GRAD_X_ptr + offsets, grad_x, mask=valid)

    class _DropoutAddRowwise(torch.autograd.Function):

        @staticmethod
        def forward(ctx, residual: torch.Tensor, x: torch.Tensor, p_drop: float) -> torch.Tensor:
            assert x.ndim >= 3, 'Need at least 3 dims for rowwise dropout'
            assert residual.shape == x.shape
            residual = residual.contiguous()
            x = x.contiguous()
            (*batch_dims, R, C, D) = x.shape
            B = 1
            for s in batch_dims:
                B *= s
            N_total = B * R * C * D
            CD = C * D
            RCD = R * C * D
            seed = torch.randint(0, 2 ** 31 - 1, (1,), device='cpu').item()
            out = torch.empty_like(x)
            BLOCK = 1024
            grid = ((N_total + BLOCK - 1) // BLOCK,)
            _dropout_add_rowwise_fwd_kernel[grid](residual, x, out, N_total, CD, RCD, p_drop, seed, BLOCK=BLOCK)
            ctx.save_for_backward(torch.tensor([seed], dtype=torch.int64))
            ctx.p_drop = p_drop
            ctx.shape_info = (N_total, CD, RCD)
            return out

        @staticmethod
        def backward(ctx, grad_output):
            (seed_tensor,) = ctx.saved_tensors
            seed = seed_tensor.item()
            p_drop = ctx.p_drop
            (N_total, CD, RCD) = ctx.shape_info
            grad_residual = grad_output
            grad_output = grad_output.contiguous()
            grad_x = torch.empty_like(grad_output)
            BLOCK = 1024
            grid = ((N_total + BLOCK - 1) // BLOCK,)
            _dropout_add_rowwise_bwd_kernel[grid](grad_output, grad_x, N_total, CD, RCD, p_drop, seed, BLOCK=BLOCK)
            return (grad_residual, grad_x, None)

def dropout_add_rowwise(residual: torch.Tensor, x: torch.Tensor, p_drop: float, training: bool) -> torch.Tensor:
    if not training or p_drop == 0.0:
        return residual + x
    if TRITON_FUSED_OPS_AVAILABLE and x.is_cuda:
        return _DropoutAddRowwise.apply(residual, x, p_drop)
    shape = list(x.shape)
    shape[-3] = 1
    mask = x.new_ones(shape)
    mask = torch.nn.functional.dropout(mask, p=p_drop, training=True)
    return residual + x * mask
