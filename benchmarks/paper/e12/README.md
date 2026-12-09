# E12: published results under their own evaluation protocols

The rules were fixed in `benchmarks/paper/PLAN.md` ("E12") at commit `e6338f0`, before any run or
score of this experiment; `benchmarks/paper/PREREG.md` quotes them as committed. This file lists
what was run, from which code, and every place where the implementation had to choose or differs
from the official code.

## Layout

| Path | Content |
|---|---|
| `reference/<paper>__<dataset>.json` | E12a/E12b: Â²X and X of the paper's preprocessed features under its probe π_p (every fit) and under valsel (every split) |
| `calibration/BGRL_random_init__<dataset>.json` | BGRL's Random-Init row under π_BGRL |
| `embeddings/<method>/<dataset>/seed<k>.json` | E12c: one official run (hyperparameters, official probe on the trained and the untrained model, provenance); the `.pt` next to it (git-ignored) holds the embeddings |
| `official/<method>__<dataset>.json` | E12c: the official embeddings under π_p and valsel, per seed |
| `official/afgrl_released__<dataset>.json` | AFGRL's released embeddings under π_AFGRL and valsel |
| `env_requirements.txt` | the environment of the official code (`uv pip freeze`) |
| `../analysis/e12/` | the rules applied (`results.json`, `summary.md`) |
| `../figures/tab_e12_*.tex` | the table bodies of the paper |

## Official code (E12c)

`benchmarks/e12_official/fetch_official.sh` clones it into `official_src/` (git-ignored: AFGRL has
no license; DGI and GraphMAE are MIT, CCA-SSG Apache-2.0):

| Code | Repository | Commit |
|---|---|---|
| DGI | PetarV-/DGI | `61baf67d7052905c77bdeb28c22926f04e182362` |
| GraphMAE | THUDM/GraphMAE | `b14f080c919257b495e3cb6474286d5252d6a635` |
| CCA-SSG | hengruizhang98/CCA-SSG | `ce5b2c0ad4f05811008559f66e5e114dbd71a82b` |
| AFGRL (released embeddings, evaluation) | Namkyeong/AFGRL | `95095f4c18a54e2bda3f8a85d5e42fb9a4ce74e7` |

Read for the protocols of E12a only (evaluation code, no run): CRIPAC-DIG/GRACE `b3b5ac3f`,
CRIPAC-DIG/GCA `0f17497f`, nerdslab/bgrl `60f9f19a`, kavehhassani/mvgrl `628ed2bd`.

Environment: Python 3.11, torch 2.2.1 (CPU), DGL 2.1.0 (the last macOS wheel), numpy < 2,
setuptools < 70 and torchdata 0.7.1 (DGL 2.1 imports them); `env_requirements.txt` has the rest.

```
uv venv --python 3.11 benchmarks/paper/e12/env
uv pip install --python benchmarks/paper/e12/env -r benchmarks/paper/e12/env_requirements.txt
bash benchmarks/e12_official/fetch_official.sh
bash benchmarks/e12_official/run_all.sh          # seeds 0-9, three methods, three graphs
.venv/bin/python benchmarks/e12_published.py reference
.venv/bin/python benchmarks/e12_published.py bgrl-init
.venv/bin/python benchmarks/e12_published.py official
.venv/bin/python benchmarks/e12_published.py analyze
```

### What the runners change

The training is the official one, step by step, with the official modules and hyperparameters
(`run_dgi.py`: `execute.py`; `run_graphmae.py`: `main_transductive.py` with the flags of
`scripts/run_transductive.sh` and `configs.yml`, calling the official `pretrain` and
`node_classification_evaluation`; `run_ccassg.py`: `main.py` with the README's command per
dataset). Changes, all outside the optimization:

- **Data.** DGL's download server was unreachable on 9 Dec 2026. The Planetoid graphs are read
  with DGI's own loader (`utils.process.load_data` + `preprocess_features`) from the files PyG
  keeps under `data/<Name>/<Name>/raw`; GraphMAE and CCA-SSG receive a DGL graph built from it
  (`common.dgl_planetoid`) with the nodes, edges, row-normalized features, labels and masks of
  `dgl.data.<Name>GraphDataset()[0]` (DGL parses the same files the same way); the edges may be
  stored in another order. `scoring` checks that the labels and the public split equal PyG's.
- **SciPy.** DGI's `process.py` imports `eigsh` from `scipy.sparse.linalg.eigen.arpack`, a path
  SciPy removed, and never uses it: the old path is aliased to the current module.
- **Seeds.** Every run seeds `random`, `numpy` and `torch` with its seed (0-9). GraphMAE does so
  itself (`set_random_seed`); DGI and CCA-SSG set no seed.
- **Device.** CPU (the official scripts default to a GPU).
- **Saving.** The embeddings of the trained model and of the same model before its first update
  (evaluation mode; for GraphMAE this draws nothing from the random stream, so the training is
  the one the official script would run with that seed). DGI keeps its best state in memory
  instead of `best_dgi.pkl`.
- **The official probe** is applied to both embeddings and recorded (`official_probe_test_acc_*`):
  for the trained model it is the number the official script would print. DGI: the 50 fits of
  `execute.py`; GraphMAE: `final` (last step) and `estp` (best validation); CCA-SSG: test at
  the first best validation step.
- DGI on PubMed uses 256 units, as the DGI paper says (`execute.py` has 512 for every dataset).

## Protocols of E12a (`benchmarks/e12_published.py`)

Each π_p re-implements the paper's evaluation code literally, including its preprocessing.
Where that code draws an unseeded split or initialization, a seed is set, as listed:

| Paper | Splits | Fits per split | Seeds |
|---|---|---|---|
| DGI, MVGRL | public | 50 | `torch.manual_seed(s)`, s = 0-49 |
| GraphMAE, CCA-SSG (Planetoid) | public | 20 | s = 0-19 |
| GRACE | `train_test_split(test_size=0.9)` | 1 | `random_state=s`, s = 0-19 |
| GCA | `torch.randperm`, 10/10/80 | 1 | `torch.manual_seed(s)` before the permutation and before the classifier |
| BGRL | `train_test_split(test_size=0.8)` from one `RandomState(1)`, in sequence | 1 | `ShuffleSplit(random_state=s)` for the cross-validation |
| CCA-SSG (Amazon, Coauthor) | `np.random.shuffle`, 10/10/80 | 1 | `np.random.seed(s)`; classifier `torch.manual_seed(s)` |
| AFGRL | 20 permutations after `np.random.seed(0)` (its own code) | 1 | one `torch.manual_seed(0)` before the 20 fits (its own code) |

WikiCS uses its 20 public splits in every protocol. Check of the AFGRL re-implementation on the
released embeddings: Computers 89.8100 (std 0.3403), the number printed by AFGRL's notebook to
the fourth decimal; CS 93.2753, the 93.27 of the AFGRL paper (the notebook evaluates CS after
Computers in the same session, from a different random state).

**Row normalization** is PyG's `NormalizeFeatures` as it was in the official environments
(PyG 1.5-1.7, and at most 2.0.x for BGRL): `x / max(row sum, 1)`. It equals DGI's
`preprocess_features`, DGL's datasets and today's `NormalizeFeatures` on non-negative features;
today's version subtracts the global minimum first (since PyG 2.0.4), which matters only on
WikiCS, whose features are signed.

**valsel** is the study's rule, applied per split: `LogRegEvaluator` and liblinear
(`compare_probes.liblinear_probe`) on the same split, the one better on its validation set
(ties: ours). A protocol without a validation set (GRACE, BGRL outside WikiCS) has no valsel row.

**Propagation.** Â²X uses `compare_probes.propagate` (Â = D̃^-1/2 (A + I) D̃^-1/2, K = 2) on PyG's
graph (self-loops removed, then added once) and on the protocol's preprocessed features.

**BGRL's Random-Init.** Its `GCN(layer_sizes, batchnorm=True)` (GCNConv → BatchNorm → PReLU;
[256, 128] on Amazon, [512, 256] on CS and WikiCS), untrained, in evaluation mode; initialization
i paired with split i. At initialization a BatchNorm in evaluation mode is the identity, so its
momentum does not matter.

## Found before any score (deviations from the rule's text)

- **AFGRL on WikiCS does not row-normalize.** The rule's text (PLAN.md, π_AFGRL) says "WikiCS
  row-normalized". AFGRL's `data.py` passes `NormalizeFeatures` to the dataset object but saves
  and later loads `dataset.data`, which a PyG transform never touches: its WikiCS features are
  the raw ones. The cell is scored as the code does (raw), and also as the rule's text reads
  (`reference/AFGRL__WikiCS__rule_text.json`); the analysis reports both and says whether the
  cell's verdict differs.

## Results and provenance

Analysis: `python benchmarks/e12_published.py analyze` → `analysis/e12/results.json` and
`summary.md` (the verdicts of E12a, E12b and E12c). Figures and tables: `paper_figures_v2.py`
(`fig_e12`, `fig_published`, `tab_e12_*`). Every number of the text is checked by
`verify_claims.py` (section `e12`).

Every JSON records its commit; all trees were clean. Reference and calibration scores:
`41df0c7`. Official runs: 12 DGI runs at `4f7cd28` (the runners' commit), the rest at `41df0c7`;
the runners did not change in between (only `fetch_official.sh`, the download step). The
`official/*.json` aggregates were scored at `c337395`.

Exact validation ties between our probe (single precision) and liblinear (double) were broken
by rounding, not towards ours as the rule says. `benchmarks/valsel_ties.py` resolves them as
written: D_off moves by at most 0.15 (DGI on Cora), no cell's verdict changes.
