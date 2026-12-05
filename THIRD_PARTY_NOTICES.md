# Third-party notices

| Directory | Origin | License and notes |
| --- | --- | --- |
| `third_party/mol-1-rsi` | Inference snapshot derived from Mol-1 | Apache-2.0 (`LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`); Copyright 2024 ByteDance and/or its affiliates; modifications Copyright 2026 Molence Bio. |
| `third_party/protenix-v2-rsi` | Inference snapshot derived from Protenix-v2 | Apache-2.0 (`LICENSE`, `NOTICE`); Copyright 2024 ByteDance and/or its affiliates. |
| `third_party/accel_upstream` | A100 acceleration kernels derived from [anthropics/uplifting-biomolecular-modeling](https://github.com/anthropics/uplifting-biomolecular-modeling) (rev `f4f62fa6592ae4938d49b1757bea0cfeff9f468e`) | Apache-2.0 (Copyright 2026 Anthropic, PBC); directory notices and referenced license texts are retained under `accel_vendor/third_party_licenses/` and `accel_upstream/`. |
| `third_party/foldbench` | [BEAM-Labs/FoldBench](https://github.com/BEAM-Labs/FoldBench) evaluation scripts | MIT (`LICENSE`, Copyright 2025 FoldBench Contributors); local OST 2.8 compatibility fixes. |
| `third_party/tinyprot` | [tinyprot](https://github.com/bjing2016/tinyprot) DockQ scoring package | MIT (`LICENSE`). |

`third_party/*.sha256.json` records the checksum inventory for each vendored directory.
The top-level Apache-2.0 license covers this repository's code; third-party files retain their original notices, and model weights retain their own license terms. CUDA and cuEquivariance runtime packages carry NVIDIA's own distribution terms.
