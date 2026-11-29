# Retrospective attribution controls

Added on 29 November 2026 after E1–E11. No SSL encoder was retrained and no original result,
threshold or decision record was replaced. The design record is
[`../EXPLORATORY_ATTRIBUTION.md`](../EXPLORATORY_ATTRIBUTION.md); its hash is stored in the
new inference/probe records. Do not edit that record to describe later results.

## Results and boundaries

- Search-validation selection chooses one E11 objective per graph. It beats A²X on Cora,
  PubMed and Coauthor CS; after validation selection over a common fixed-feature family,
  only Cora and PubMed remain ahead. Final seeds 0–4 were not used to select the objective;
  the graph and labeled split were reused. All new selections are retrospective.
- `scale/`: 27 representation records (eight trained objectives plus one shared initial
  encoder, three seeds), each containing every prescribed scalar intervention and probe fit.
  The short-probe Coauthor CS gain changes from 9.60 to 1.24 points after label-free norm
  matching. `executed_source.txt` is the exact script that ran, before mechanical formatting
  and the addition of a fresh-output CLI option; its SHA-256 matches every raw record.
- `tuned_replay/`: 25 paired records on five graphs, plus `audit.json`. Full-constructor
  replay matches every tensor of saved shared-recipe initializations. Tuned initial states
  are reconstructed, not independently archived. PubMed is excluded for version mismatch.
- `fixed_family/`: eight new fixed-feature evaluations (six main graphs, WikiCS, arxiv-year).
  E10's three graphs reuse archived fits. X, AX, A²X and concatenation are selected on
  validation; two probes except arxiv-year, which retains its default probe.
- `../analysis/attribution/`: search choices, source hashes, per-seed summaries, split ranges
  and aggregate CSVs. Bootstrap intervals condition on the selected pipeline and split.

## Reproduce the analysis from committed records

From the repository root, with the project and analysis dependencies installed:

```sh
python benchmarks/analyze_attribution.py
python benchmarks/summarize_attribution.py
python benchmarks/verify_attribution.py
python benchmarks/paper_figures_v2.py
```

These commands need no encoder checkpoints. The independent verifier checks search-only
objective selection, final scores/intervals, scale controls, replay summaries and reference
selection without importing the analysis generators. The original checks remain separate:

```sh
python benchmarks/verify_claims.py
python benchmarks/audit_final_paper.py
```

## Rerun frozen inference and probes

The following require the original saved encoder checkpoints (not distributed inside the
paper source ZIP), datasets and recorded software versions. Their CPU execution uses three
Torch threads. No training job is launched.

```sh
python benchmarks/attribution_controls.py --out /tmp/graphssl-scale-reproduction
python benchmarks/replay_tuned_initialization.py
python benchmarks/fixed_family_sensitivity.py
```

Run the latter two in an isolated checkout to preserve the archived JSONs: they write their
output directories directly. Initialization replay additionally requires the original Git
revisions recorded in the training provenance; it refuses changed construction code or
skips incompatible libraries. A numerical seed alone is not a match certificate.

The BatchNorm implementation regression check is:

```sh
pytest tests/test_evaluation.py -k GraphNormStatistics
```
