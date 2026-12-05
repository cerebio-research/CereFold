# Offline Data and Weights (HuggingFace)

Keep model weights, CCD/`tinyprot` caches, and benchmark bundles outside Git (and mount them read-only in Docker). All inference and evaluation run fully offline.

```text
data/
  foldbench_abag/     # 113 complexes / 172 interfaces
  foldbench_protein/  # 239 complexes / 279 interfaces
  foldbench_ligand/   # 554 complexes / 558 interfaces
  cofold_arena/       # 378 targets
  af3_ab/             # 71 complexes / 166 interfaces
  pxmeter_ab/         # 528 complexes / 1,209 interfaces
weights/
  mol-1-rsi-v1.pt
  mol-1-rsi-v2.pt
  mol1/common/
    components.cif
    components.cif.rdkit_mol.pkl
    release_date_cache.json
    obsolete_to_successor.json
  tinyprot/
    ccd.lmdb/data.mdb
    taxonomy.lmdb/data.mdb
```

Local Conda runs can place these directories anywhere and configure paths in `configs/local.yaml`.

## HuggingFace repository layout

Model weights, common offline caches, and all six benchmark bundles are hosted in a single HuggingFace model repository ([`CereBioTeam/CereFold`](https://huggingface.co/CereBioTeam/CereFold)):

- `mol-1-rsi-v1.pt`, `mol-1-rsi-v2.pt` — Mol-1-RSI FP32 checkpoints (200 steps / 10 cycles)
- `cerefold-offline-resources-v1.tar.gz` — common offline caches (`weights/mol1/common/` and `weights/tinyprot/`; **no model checkpoints**)
- `benchmarks/<dataset>-v1.tar.gz` — six precomputed benchmark bundles
- `archives.json` and `SHA256SUMS` — exact sizes and SHA256 digests (also mirrored in [`resources/archives.json`](../resources/archives.json) and [`resources/SHA256SUMS`](../resources/SHA256SUMS))

| Filename | Model | Sampling | SHA256 |
| --- | --- | --- | --- |
| `mol-1-rsi-v1.pt` | Mol-1-RSI (v1) | Diffusion, 200 steps / 10 cycles, FP32 | `b1eebcbdc9d0ee8532c58f3659ea6ca38eb700c750a61e4cfa5d255e13816690` |
| `mol-1-rsi-v2.pt` | Mol-1-RSI (v2, default) | Diffusion, 200 steps / 10 cycles, FP32 | `729405891f55c668224b8f24474006260158b7aac154da1abf0a974ab8052e58` |

> **Protenix-v2 weights are not distributed.** To run `--model protenix-v2-rsi`, place your own compatible Protenix-v2 checkpoint at `weights/protenix-v2.pt` (or set `assets.protenix-v2-rsi.checkpoint` in `configs/local.yaml`); it automatically reuses the offline CCD caches in `weights/mol1/common/`.

### Download weights and offline caches only (inference)

```bash
hf download CereBioTeam/CereFold \
  mol-1-rsi-v1.pt mol-1-rsi-v2.pt cerefold-offline-resources-v1.tar.gz \
  --local-dir ./downloads

tar -xzf downloads/cerefold-offline-resources-v1.tar.gz -C .
mv downloads/mol-1-rsi-v1.pt downloads/mol-1-rsi-v2.pt weights/
python scripts/verify_resources.py --weights-root weights --checkpoints
```

### Download full release (weights + offline caches + benchmarks)

```bash
hf download CereBioTeam/CereFold --local-dir ./downloads
cd ./downloads
sha256sum --check ../resources/SHA256SUMS

mkdir -p ../data ../weights
tar -xzf cerefold-offline-resources-v1.tar.gz -C ..
mv mol-1-rsi-v1.pt mol-1-rsi-v2.pt ../weights/
for name in foldbench_abag foldbench_protein foldbench_ligand cofold_arena af3_ab pxmeter_ab; do
  tar -xzf "benchmarks/${name}-v1.tar.gz" -C ../data
done

cd ..
python scripts/verify_resources.py --weights-root weights --checkpoints
```

To verify an extracted dataset bundle:

```bash
cerefold dataset verify data/foldbench_abag
```

## Bundle layout and feature format

Each dataset bundle contains `input_json/`, `ground_truth/`, `targets.csv`, `features/protein/<sequence_sha256>/`, and a file-level SHA256 `manifest.json`.

Each protein feature entry contains:
- Precomputed `paired.a3m` and `unpaired.a3m` alignments
- Up to four precomputed structural templates stored as `template_00.cif` through `template_03.cif`, with explicit query/template residue index mappings, chain/model selectors, and SHA256 digests in `metadata.json`

Template release-date cutoffs are `2023-01-01` for FoldBench and CoFold-Arena, and `2021-09-30` for AF3-AB and PXMeter-AB. Zero-hit template entries are recorded explicitly (`template_state: "empty"`).

In `foldbench_ligand`, three complexes include documented input-only cleanup removing standalone unbonded `UNX` atoms (`7u9i`: 14 atoms, `9bbh`: 5 atoms, `8v1f`: 1 atom). Original inputs and change records are preserved under `provenance/`; ground truth and all 558 evaluation targets are unchanged.

To pack a verified dataset directory into a deterministic `.tar.gz`:

```bash
cerefold dataset pack data/foldbench_abag --output foldbench_abag-v1.tar.gz
```
