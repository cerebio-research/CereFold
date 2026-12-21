# Evaluation Protocols

| Dataset | Sampling | Unit | Rank / Best | Success Criterion |
| --- | --- | --- | --- | --- |
| FoldBench ABAG / Protein–Protein | 5 seeds × 5 samples | interface | highest `ranking_score` / largest DockQ | DockQ ≥ 0.23 |
| FoldBench Protein–Ligand | 5 seeds × 5 samples | interface | highest `ranking_score` / smallest LRMSD | LRMSD < 2 Å **and** lDDT-PLI > 0.8 |
| CoFold-Arena | seed `42` × 5 samples | target | TOP-1 by `0.8 × ipTM + 0.2 × pTM` | DockQ bins (`0.23 / 0.49 / 0.80`) |
| AF3-AB / PXMeter-AB | 5 seeds × 5 samples | interface | FoldBench-style Rank / Best | DockQ ≥ 0.23 |

All FoldBench panels use `42, 2021, 333, 69, 1221` for Mol-1-RSI (v1 and v2) and `42, 66, 101, 2024, 8888` for Protenix-v2-RSI by default. AF3-AB and PXMeter-AB use the latter list for both models. When the seed lists differ, the `seeds` field in `run.json` and `summary.json` maps model names to their respective lists. Otherwise it holds a single shared list.

## Protein–protein and antibody–antigen scoring (OST 2.8)

Protein interfaces are evaluated using OpenStructure (OST 2.8) with FoldBench's interface extraction logic. Narrow runtime compatibility patches enforce a minimum 4-residue alignment overlap for chemical chain grouping, use integer indices for empty residue mappings, and apply hash-verified reference chain aliases where needed. Known native interfaces missing from a successful mapping receive a score of `0.0`; scorer errors fail evaluation.

## Protein–ligand scoring (OST 2.8)

For `Best`, candidates are first ranked by minimum LRMSD before testing the joint success criterion (`LRMSD < 2 Å` and `lDDT-PLI > 0.8`). Unassigned ligands are treated as biological failures only when OST returns `SUCCESS` with an explicit `no_iso`, `binding_site`, or `identity` reason (serialized as `null` LRMSD in JSON with unassignment evidence preserved); any other missing metric fails evaluation.

## CoFold-Arena scoring (`tinyprot`)

CoFold-Arena targets are scored using `tinyprot.metrics.dockQ` after sequence alignment, merging all antibody chains into one partner and all antigen chains into the other. Summaries report mean DockQ, quality bins (`incorrect`, `acceptable`, `medium`, `high`), threshold rates, and target-level bootstrap 95% confidence intervals (1,000 resamples, seed `20260731`).

Note that this benchmark uses precomputed paired/unpaired MSA and model-specific trunk cycle counts, whereas the [official CoFold-Arena methodology](https://cofoldarena.ai/methodology) uses unpaired ColabFold MSA and 10 trunk cycles across models. Results should therefore be compared within this protocol rather than directly against the official Arena leaderboard.

## AF3-AB and PXMeter-AB aggregation

Original chain IDs and cluster metadata are preserved in `targets.csv`, while the built-in summary computes **unweighted FoldBench-style interface rates** rather than official cluster-weighted headline scores.

The `af3_ab` bundle preserves all 71 complexes / 166 interfaces, with a protocol-level exclusion for `7t6x-assembly1` (2,757 tokens, exceeding the 2,560-token limit), leaving 70 complexes / 165 interfaces before any runtime CUDA OOM exclusions.

## Completeness and OOM handling

A confirmed CUDA OOM excludes all seeds, samples, and interfaces of that complex for the affected model. Any other error exits nonzero and withholds formal success rates. Every expected `(complex, interface, seed, sample)` key must be present exactly once. Multi-model summaries also report metrics on the common eligible set. Ties are broken deterministically by `(seed, sample)`.
