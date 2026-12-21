<p align="center">
  <picture>
    <source media="(max-width: 600px)" srcset="docs/cerefold-banner-compact.svg">
    <img src="docs/cerefold-banner.svg" width="100%" alt="CereFold — recursive research for antibody–antigen structure prediction, by CereBio">
  </picture>
</p>

<p align="center">
  <a href="https://cerebio-research.github.io/"><b>Research website</b></a> &nbsp; · &nbsp;
  <a href="docs/RSIP_Technical_Report_Updated_20261205.pdf"><b>Technical report</b></a> &nbsp; · &nbsp;
  <a href="https://huggingface.co/CereBioTeam/CereFold"><b>HuggingFace Hub</b></a><br>
  <a href="#models-and-code">Models &amp; code</a> &nbsp; · &nbsp;
  <a href="#benchmark-evaluation">Benchmark evaluation</a> &nbsp; · &nbsp;
  <a href="#data-availability">Data availability</a> &nbsp; · &nbsp;
  <a href="#citation">Citation</a>
</p>

<p align="center"><em>Technical report updated 5 December 2026</em></p>

**CereBio–RSI improves structure predictors through a recursive research loop.**

We applied the agent to **Protenix-v2** and **Mol-1**, connecting biological evidence, targeted model refinement, and inference acceleration. This repository releases the standalone multi-GPU inference runtime, A100 acceleration kernels, and offline benchmark evaluation framework (**CereFold**) for **Mol-1-RSI** and **Protenix-v2-RSI**, together with the research report and reproducible benchmark metadata (Mol-1-RSI weights are distributed separately on HuggingFace; Protenix-v2 weights are not distributed).

## Overview

<p align="center">
  <img src="docs/rsip-overview.png" width="100%" alt="RSIP architecture: a fixed language-model agent selects data, adapts a structure predictor, accelerates inference, and retains validated improvements for the next iteration.">
</p>

The report calls this framework **RSIP**. A fixed language-model agent diagnoses failures, selects experiments, and evaluates their outcomes. Validated changes to the predictor, supervision, and inference workflow become the starting point for the next iteration. The language-model weights stay fixed.

<details>
<summary><b>Framework and model names</b></summary>

- **CereBio–RSI** — The research agent coordinating diagnosis, experiments, and evaluation.
- **RSIP** — The recursive research framework described in the technical report.
- **Protenix-v2-RSI / Mol-1-RSI** — Existing predictors refined through the framework.
- **CereFold-v1** — Our separately developed internal predictor, distinct from the RSI-refined models.

</details>

## Results

Both starting models improve on the same FoldBench-AB panel. The comparison below uses confidence-ranked top-1 predictions, 25 candidates per complex, and DockQ ≥ 0.23.

<p align="center">
  <picture>
    <source media="(max-width: 600px)" srcset="docs/foldbench-results-compact.svg">
    <img src="docs/foldbench-results.svg" width="100%" alt="FoldBench-AB acceptable-or-better success on 154 matched interfaces: Protenix-v2 improves from 62.99% to 70.13%, a gain of 7.14 percentage points; Mol-1 improves from 75.32% to 79.22%, a gain of 3.90 percentage points.">
  </picture>
</p>

**Inference efficiency.** Protenix-v2-RSI achieves a **5.41× median paired model-stage speedup** on the separate profiling cohort. Optimized Mol-1 inference achieves **1.99–2.25×** baseline-to-optimized timing ratios at 255–1,024 tokens on NVIDIA A100 GPUs.

<details>
<summary><b>Exact results and evaluation conditions</b></summary>

<table>
  <thead><tr><th align="left">Starting model</th><th align="left">Baseline</th><th align="left">After RSI</th><th align="left">Gain</th></tr></thead>
  <tbody>
    <tr><td align="left" valign="middle">Protenix-v2</td><td align="left" valign="middle">62.99% · 97/154</td><td align="left" valign="middle">70.13% · 108/154</td><td align="left" valign="middle">+7.14 pp</td></tr>
    <tr><td align="left" valign="middle">Mol-1</td><td align="left" valign="middle">75.32% · 116/154</td><td align="left" valign="middle">79.22% · 122/154</td><td align="left" valign="middle">+3.90 pp</td></tr>
  </tbody>
</table>

- **Accuracy:** 101 complexes / 154 interfaces with predictions available across the compared models, after inference out-of-memory exclusions from the 171-interface FoldBench-AB technical-report subset (the full released `foldbench_abag` bundle below contains all 113 complexes / 172 interfaces). Each model uses 25 candidates per complex. Gains are calculated from unrounded counts; pp means percentage points.
- **Protenix-v2 timing:** the 5.41× result is the median of paired model-stage timing ratios on a separate 96-complex profiling cohort. It excludes upstream MSA/template search.
- **Mol-1 timing:** the 1.99–2.25× ratios include preprocessing and model inference, but exclude MSA search. They use different configurations and measurement boundaries from the Protenix-v2 result.
- **Interpretation:** model refinement and inference acceleration are evaluated separately. The report provides uncertainty estimates, exclusions, configurations, and limitations. For Protenix-v2 on FoldBench, the paired-bootstrap interval for the acceptable-success gain includes zero.

See the [technical report](docs/RSIP_Technical_Report_Updated_20261205.pdf) for the complete benchmark, sampling, and profiling results.

</details>

## Models and code

This repository provides the standalone multi-GPU inference runtime (`cerefold`), **Mol-1-RSI** and **Protenix-v2-RSI** inference code with A100 (`sm80`) acceleration kernels, standard Conda YAML environments, Docker setup, and offline evaluation pipeline. Mol-1-RSI weights are distributed on HuggingFace; Protenix-v2 weights are not distributed (supply a compatible Protenix-v2 checkpoint via `configs/local.yaml` or `--weights`).

<table>
  <thead><tr><th align="left">Artifact</th><th align="left">Details</th><th align="left">Location</th></tr></thead>
  <tbody>
    <tr>
      <td align="left" valign="middle"><b>Mol-1-RSI</b></td>
      <td align="left" valign="middle">FP32 diffusion (200 steps / 10 cycles), precomputed MSA + templates, A100 acceleration + optional <code>--fks</code> / <code>--sampler boltz_perturb</code> (weights distributed on HuggingFace)</td>
      <td align="left" valign="middle"><a href="third_party/mol-1-rsi/">Inference code</a> · <a href="docs/model_card.md">Model card</a> · <a href="docs/kernels.md">Kernels</a></td>
    </tr>
    <tr>
      <td align="left" valign="middle"><b>Protenix-v2-RSI</b></td>
      <td align="left" valign="middle">BF16 diffusion (200 steps / 10 cycles), precomputed MSA + templates, A100 acceleration + optional <code>--fks</code> / <code>--sampler boltz_perturb</code> (inference code only; user-supplied weights)</td>
      <td align="left" valign="middle"><a href="third_party/protenix-v2-rsi/">Inference code</a> · <a href="docs/model_card.md">Model card</a> · <a href="docs/kernels.md">Kernels</a></td>
    </tr>
    <tr>
      <td align="left" valign="middle"><b>Model weights &amp; offline caches</b></td>
      <td align="left" valign="middle"><code>mol-1-rsi-v1.pt</code>, <code>mol-1-rsi-v2.pt</code>, and static CCD / <code>tinyprot</code> caches on <a href="https://huggingface.co/CereBioTeam/CereFold">HuggingFace</a></td>
      <td align="left" valign="middle"><a href="https://huggingface.co/CereBioTeam/CereFold">CereBioTeam/CereFold</a> · <a href="docs/assets.md">Download guide</a></td>
    </tr>
    <tr>
      <td align="left" valign="middle"><b>Runtime environments</b></td>
      <td align="left" valign="middle">Three isolated standard Conda YAMLs (control Py3.11, GPU inference Py3.12+CUDA 12.6, eval Py3.9+OST 2.8) + Docker</td>
      <td align="left" valign="middle"><a href="envs/">Conda YAMLs</a> · <a href="docs/environment.md">Env guide</a> · <a href="docs/docker.md">Docker</a></td>
    </tr>
  </tbody>
</table>

### Runtime environments

| Environment | Conda YAML | Role | Python | Key Runtime |
| --- | --- | --- | --- | --- |
| `cerefold-control` | [`envs/cerefold-control.yaml`](envs/cerefold-control.yaml) | CLI & multi-GPU scheduler | 3.11.14 | `PyYAML`, `packaging` |
| `cerefold-mol1` | [`envs/cerefold-mol1.yaml`](envs/cerefold-mol1.yaml) | `mol-1-rsi` / `protenix-v2-rsi` GPU inference | 3.12.13 | PyTorch 2.7.1+cu126, Triton 3.3.1, cuEquivariance, RDKit, Biotite |
| `cerefold-eval` | [`envs/cerefold-eval.yaml`](envs/cerefold-eval.yaml) | FoldBench / `tinyprot` scoring | 3.9.23 | OpenStructure 2.8.0 (`libtiff5`), `tinyprot`, `lmdb`, `rustworkx` |

### Quick start (Conda)

Validated on Ubuntu 22.04 (`x86_64`) with NVIDIA A100-SXM4-80GB (`sm80`) GPUs and CUDA 12.6+:

```bash
git clone https://github.com/cerebio-research/CereFold.git
cd CereFold

# 1. Install system libraries, Miniforge, and the three isolated Conda environments
sudo bash scripts/setup_system.sh
bash scripts/bootstrap_conda.sh
bash scripts/setup_envs.sh

# 2. Download and unpack weights, offline caches, and benchmark bundles from HuggingFace
# (see docs/assets.md for inference-only download and full SHA256 verification)
hf download CereBioTeam/CereFold --local-dir ./downloads
mkdir -p data weights
tar -xzf downloads/cerefold-offline-resources-v1.tar.gz -C .
mv downloads/mol-1-rsi-v1.pt downloads/mol-1-rsi-v2.pt weights/
tar -xzf downloads/benchmarks/foldbench_abag-v1.tar.gz -C data
```

Activate only `cerefold-control`; `cerefold` dispatches GPU workers in `cerefold-mol1` and CPU scoring in `cerefold-eval`:

```bash
source .conda/bin/activate .conda/envs/cerefold-control
cp configs/local.example.yaml configs/local.yaml
# Edit configs/local.yaml to point to your local data/ and weights/ directories.

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
cerefold doctor --expected-gpus 8
cerefold dataset verify data/foldbench_abag

# Standard accelerated benchmark run (resumable by repeating the same command)
# Use --model protenix-v2-rsi with a user-supplied compatible Protenix-v2 checkpoint.
cerefold run \
  --config configs/local.yaml \
  --dataset foldbench_abag \
  --model mol-1-rsi \
  --output outputs/abag
```

<details>
<summary><b>Docker, direct inference, and experimental sampling controls (<code>--fks</code> / <code>--sampler boltz_perturb</code>)</b></summary>

```bash
# Docker build and run (see docs/docker.md)
docker buildx build --load -t cerefold:local .
export CEREFOLD_DATA_DIR=/absolute/path/to/data
export CEREFOLD_WEIGHTS_DIR=/absolute/path/to/weights
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
bash scripts/run_docker.sh doctor --expected-gpus 8
bash scripts/run_docker.sh run \
  --config /opt/cerefold/configs/docker.yaml \
  --dataset foldbench_abag \
  --model mol-1-rsi \
  --output /outputs/abag

# Direct single/custom JSON inference (bypassing benchmark queue)
cerefold infer --model mol-1-rsi -- \
  --input /path/to/input.json \
  --weights /path/to/weights/mol-1-rsi-v2.pt \
  --data-root /path/to/weights/mol1 \
  --output /path/to/out

# Optional experimental sampling controls (automatically disables acceleration & conditioning caches)
cerefold run \
  --config configs/local.yaml \
  --dataset foldbench_abag \
  --model mol-1-rsi \
  --fks \
  --sampler boltz_perturb \
  --perturb-scale 0.1 \
  --output outputs/abag-fks-perturb
```

Use `--stage predict`, `evaluate`, or `summarize` to run a single stage, `cerefold status --output <dir>` to inspect task progress, and `--mol-acceleration off` for the standard operator path. Optional FKS and conditional-perturbation controls are experimental (`--fks` requires `--samples >= 2` and multi-chain targets).

</details>

## Benchmark evaluation

[Evaluation source](src/cerefold/) · [Frozen dataset manifests](datasets/) · [Scoring definitions](docs/metrics.md) · [Verification protocol](docs/validation.md)

The offline evaluation framework schedules resident multi-GPU workers across `CUDA_VISIBLE_DEVICES` with whole-complex CUDA OOM isolation, runs OpenStructure 2.8 / FoldBench and `tinyprot` scoring in an isolated Python 3.9 environment, verifies candidate coverage against frozen panel manifests, and generates `REPORT.md` and `summary.json`.

On all three FoldBench panels, **Mol-1-RSI v1 and v2** default to `42, 2021, 333, 69, 1221` with 5 samples per seed. Protenix-v2-RSI on FoldBench and both models on AF3-AB and PXMeter-AB use `42, 66, 101, 2024, 8888`. CoFold-Arena uses `42`. With `--model all`, each model keeps its defaults unless you supply a shared list with `--seeds`.

```bash
# Source, manifest, and unit-test verification (CPU only)
PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 scripts/release_check.py
```

## Data availability

Model weights ([`mol-1-rsi-v1.pt`](https://huggingface.co/CereBioTeam/CereFold/blob/main/mol-1-rsi-v1.pt), [`mol-1-rsi-v2.pt`](https://huggingface.co/CereBioTeam/CereFold/blob/main/mol-1-rsi-v2.pt)), static offline caches ([`cerefold-offline-resources-v1.tar.gz`](https://huggingface.co/CereBioTeam/CereFold/blob/main/cerefold-offline-resources-v1.tar.gz)), and six precomputed offline benchmark bundles (`benchmarks/<dataset>-v1.tar.gz` with inputs, reference structures, paired/unpaired MSAs, and templates) are hosted in a single HuggingFace repository: **[`CereBioTeam/CereFold`](https://huggingface.co/CereBioTeam/CereFold)**. Exact archive sizes and SHA256 digests are recorded in [`resources/archives.json`](resources/archives.json) and [`resources/SHA256SUMS`](resources/SHA256SUMS); see [docs/assets.md](docs/assets.md) for download and verification commands.

<table>
  <thead><tr><th align="left">Benchmark</th><th align="left">Panel size</th><th align="left">Template cutoff</th><th align="left">Bundle</th></tr></thead>
  <tbody>
    <tr><td align="left" valign="middle"><b>FoldBench-AB</b> (<code>foldbench_abag</code>)</td><td align="left" valign="middle">113 complexes / 172 interfaces</td><td align="left" valign="middle"><code>2023-01-01</code></td><td align="left" valign="middle"><a href="https://huggingface.co/CereBioTeam/CereFold/blob/main/benchmarks/foldbench_abag-v1.tar.gz"><code>benchmarks/foldbench_abag-v1.tar.gz</code></a></td></tr>
    <tr><td align="left" valign="middle"><b>FoldBench-Protein</b> (<code>foldbench_protein</code>)</td><td align="left" valign="middle">239 complexes / 279 interfaces</td><td align="left" valign="middle"><code>2023-01-01</code></td><td align="left" valign="middle"><a href="https://huggingface.co/CereBioTeam/CereFold/blob/main/benchmarks/foldbench_protein-v1.tar.gz"><code>benchmarks/foldbench_protein-v1.tar.gz</code></a></td></tr>
    <tr><td align="left" valign="middle"><b>FoldBench-Ligand</b> (<code>foldbench_ligand</code>)</td><td align="left" valign="middle">554 complexes / 558 interfaces</td><td align="left" valign="middle"><code>2023-01-01</code></td><td align="left" valign="middle"><a href="https://huggingface.co/CereBioTeam/CereFold/blob/main/benchmarks/foldbench_ligand-v1.tar.gz"><code>benchmarks/foldbench_ligand-v1.tar.gz</code></a></td></tr>
    <tr><td align="left" valign="middle"><b>AF3-AB</b> (<code>af3_ab</code>)</td><td align="left" valign="middle">71 complexes / 166 interfaces</td><td align="left" valign="middle"><code>2021-09-30</code></td><td align="left" valign="middle"><a href="https://huggingface.co/CereBioTeam/CereFold/blob/main/benchmarks/af3_ab-v1.tar.gz"><code>benchmarks/af3_ab-v1.tar.gz</code></a></td></tr>
    <tr><td align="left" valign="middle"><b>PXMeter-AB</b> (<code>pxmeter_ab</code>)</td><td align="left" valign="middle">528 complexes / 1,209 interfaces</td><td align="left" valign="middle"><code>2021-09-30</code></td><td align="left" valign="middle"><a href="https://huggingface.co/CereBioTeam/CereFold/blob/main/benchmarks/pxmeter_ab-v1.tar.gz"><code>benchmarks/pxmeter_ab-v1.tar.gz</code></a></td></tr>
    <tr><td align="left" valign="middle"><b>CoFold Arena</b> (<code>cofold_arena</code>)</td><td align="left" valign="middle">378 targets</td><td align="left" valign="middle"><code>2023-01-01</code></td><td align="left" valign="middle"><a href="https://huggingface.co/CereBioTeam/CereFold/blob/main/benchmarks/cofold_arena-v1.tar.gz"><code>benchmarks/cofold_arena-v1.tar.gz</code></a></td></tr>
    <tr><td align="left" valign="middle"><b>OpenBench</b></td><td align="left" valign="middle">—</td><td align="left" valign="middle">—</td><td align="left" valign="middle">Coming soon (organizing)</td></tr>
    <tr><td align="left" valign="middle"><b>CASP17</b></td><td align="left" valign="middle">—</td><td align="left" valign="middle">—</td><td align="left" valign="middle">Coming soon (organizing)</td></tr>
  </tbody>
</table>

OpenBench and CASP17 MSAs and templates are still being organized. We will complete preparation and add those bundles once ready.

## Technical report

<p align="center">
  <b>RSIP: A Recursive Research Framework for<br>Antibody–Antigen Structure Prediction</b><br>
  CereBio Team · November 2026 · Updated 5 December 2026
</p>

<p align="center">
  <a href="docs/RSIP_Technical_Report_Updated_20261205.pdf">Report and supplementary information</a> &nbsp; · &nbsp;
  <a href="https://cerebio-research.github.io/RSIP_Technical_Report_Updated_20261205.pdf">Public PDF mirror</a>
</p>

The complete 31-page report covers the framework, model refinement, benchmark evaluation, inference acceleration, limitations, and three rounds of Protenix-v2 refinement.

## Citation

If you use this research, please cite the technical report. Machine-readable citation metadata is available in [CITATION.cff](CITATION.cff).

```bibtex
@techreport{cerebio2026rsip,
  title       = {RSIP: A Recursive Research Framework for
                 Antibody--Antigen Structure Prediction},
  author      = {{CereBio Team}},
  institution = {CereBio},
  year        = {2026},
  month       = nov,
  note        = {Publication file updated December 5, 2026},
  url         = {https://github.com/cerebio-research/CereFold}
}
```

## Acknowledgements

We thank the authors and maintainers of [Protenix](https://github.com/bytedance/Protenix), [Mol-1](https://github.com/molence/Mol-1), [OpenDDE](https://github.com/aurekaresearch/OpenDDE), and [AlphaFold 3](https://github.com/google-deepmind/alphafold3) for their contributions to biomolecular modeling; [FoldBench](https://github.com/BEAM-Labs/FoldBench), [CoFold Arena](https://cofoldarena.ai/), and [PXMeter](https://github.com/bytedance/PXMeter) for benchmark and evaluation resources; and [Anthropic's Uplifting Biomolecular Modeling](https://github.com/anthropics/uplifting-biomolecular-modeling) for open inference optimization work.

We also acknowledge [DockQ](https://doi.org/10.1371/journal.pone.0161879), [OpenStructure](https://doi.org/10.1107/S0907444913007051), and the experimental structural-biology community. See [references and attribution](docs/references.md) for primary sources. Please cite the relevant original work when using those resources.

## License

Code in this repository is licensed under the [Apache-2.0 license](LICENSE) (see [NOTICE](NOTICE)). Third-party components, model weights, and datasets remain subject to their respective licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

For research questions and feedback, please [open an issue](https://github.com/cerebio-research/CereFold/issues).
