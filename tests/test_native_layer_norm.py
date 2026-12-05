"""Numerical regression tests for row-preserving LayerNorm chunking."""
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None

from cerefold.native_layer_norm import row_chunked


def reference(module, value):
    dtype = value.dtype
    weight = module.weight.to(dtype) if module.weight is not None else None
    bias = module.bias.to(dtype) if module.bias is not None else None
    return F.layer_norm(value, module.c_in, weight, bias, module.eps)


@unittest.skipIf(torch is None, "Requires a model environment with PyTorch")
class LayerNormTests(unittest.TestCase):
    def test_ragged_chunks_preserve_learned_parameters_and_dtype(self):
        for dtype in (torch.float32, torch.bfloat16):
            value = torch.linspace(-3, 4, 7 * 13 * 128, dtype=dtype).reshape(7, 13, 128)
            original = value.clone()
            for scale, offset in ((True, True), (True, False), (False, True), (False, False)):
                layer = SimpleNamespace(
                    c_in=(128,),
                    eps=1e-5,
                    weight=torch.linspace(0.7, 1.3, 128) if scale else None,
                    bias=torch.linspace(-0.2, 0.3, 128) if offset else None,
                )
                actual = row_chunked(reference, layer, value, chunk_rows=11)
                self.assertTrue(torch.equal(actual, reference(layer, value)))
                self.assertTrue(torch.equal(value, original))
                self.assertEqual(actual.dtype, dtype)

    def test_noncontiguous_input_preserves_row_order(self):
        value = torch.arange(5 * 9 * 128, dtype=torch.float32).reshape(5, 9, 128).transpose(0, 1)
        self.assertFalse(value.is_contiguous())
        layer = SimpleNamespace(c_in=(128,), eps=1e-5, weight=None, bias=None)
        self.assertTrue(torch.equal(row_chunked(reference, layer, value, chunk_rows=7), reference(layer, value)))

    @unittest.skipUnless(
        os.environ.get("CEREFOLD_RUN_LARGE_GPU_TEST") == "1",
        "Opt-in CUDA regression requires at least 32 GiB free GPU memory",
    )
    def test_cuda_tensor_above_unsigned_32_bit_boundary(self):
        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 32 * 1024**3:
            self.skipTest("Requires at least 32 GiB free GPU memory")
        torch.use_deterministic_algorithms(True)
        width = 128
        row = torch.linspace(-2, 2, width, device="cuda", dtype=torch.bfloat16)
        value = row.reshape(1, 1, -1).expand(14876, 2451, width).contiguous()
        self.assertGreater(value.numel(), 2**32)
        layer = SimpleNamespace(
            c_in=(width,),
            eps=1e-5,
            weight=torch.ones(width, device="cuda", dtype=value.dtype),
            bias=torch.zeros(width, device="cuda", dtype=value.dtype),
        )
        actual = row_chunked(reference, layer, value)
        expected = reference(layer, row)
        self.assertEqual(int((~torch.isfinite(actual)).sum().item()), 0)
        self.assertEqual(int((actual != expected).sum().item()), 0)


if __name__ == "__main__":
    unittest.main()
