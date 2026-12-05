"""Small GPU ABI and compiler checks; run with a model environment's Python."""
import argparse
import importlib.metadata as metadata
import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from cuequivariance_torch.primitives.triangle import triangle_attention


@triton.jit
def add_kernel(x, y, out, n: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    value = tl.load(x + index, index < n, 0) + tl.load(y + index, index < n, 0)
    tl.store(out + index, value, index < n)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert torch.cuda.is_available()
    torch.manual_seed(42)
    with torch.inference_mode():
        x = torch.randn(1024, device="cuda", dtype=torch.float32)
        y = torch.randn_like(x)
        out = torch.empty_like(x)
        add_kernel[(4,)](x, y, out, 1024, 256)
        torch.testing.assert_close(out, x + y, rtol=0, atol=0)
        shape = (1, 32, 2, 32, 32)
        q, k, v = [torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
        bias = torch.randn((1, 1, 2, 32, 32), device="cuda", dtype=torch.float32) * 0.1
        got = triangle_attention(q, k, v, bias)
        if isinstance(got, tuple):
            got = got[0]
        expected = ((q.float() @ k.float().transpose(-1, -2)) / (32 ** 0.5) + bias).softmax(-1) @ v.float()
        torch.testing.assert_close(got.float(), expected, atol=0.02, rtol=0.03)
        error = (got.float() - expected).abs().max().item()
        torch.cuda.synchronize()
    report = {"ok": True, "torch": torch.__version__, "triton": triton.__version__,
              "cuequivariance_torch": metadata.version("cuequivariance-torch"),
              "gpu": torch.cuda.get_device_name(0), "triton_add": "passed",
              "triangle_attention": "passed", "triangle_max_abs_error": error}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
