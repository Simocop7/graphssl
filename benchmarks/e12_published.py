"""E12: published results under their own evaluation protocols (benchmarks/paper/PLAN.md, "E12").

The rules were fixed at ``e6338f0`` before any of this ran (copied in ``PREREG.md``). Subcommands:

- ``reference``: E12a/E12b. For each of the 30 published cells, Â²X (and raw X) of the paper's own
  preprocessed features scored with the paper's own probe π_p, re-implemented from its official
  code, and with valsel (ours or liblinear, better on validation; ties: ours) on the same splits.
- ``bgrl-init``: BGRL's Random-Init (its GCN, untrained, evaluation mode) under π_BGRL, a
  calibration row.
- ``official``: E12c. The embeddings of the official DGI, GraphMAE and CCA-SSG runs
  (``benchmarks/e12_official``) under π_p and valsel; AFGRL's released embeddings likewise.
- ``analyze``: the two rules and the reported quantities, in ``analysis/e12`` (``results.json``,
  ``summary.md``); ``paper_figures_v2.py`` draws the figure and the tables from them.

    .venv/bin/python benchmarks/e12_published.py reference [--papers DGI GCA ...]
    .venv/bin/python benchmarks/e12_published.py bgrl-init
    .venv/bin/python benchmarks/e12_published.py official
    .venv/bin/python benchmarks/e12_published.py analyze

Protocol details and every deviation from the official code are in ``benchmarks/paper/e12/README.md``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_probes import liblinear_probe, propagate  # noqa: E402

from graphssl.evaluation import LogRegEvaluator  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
E12 = ROOT / "benchmarks" / "paper" / "e12"
ANALYSIS = ROOT / "benchmarks" / "paper" / "analysis" / "e12"
PROBE_THREADS = 4  # as run_benchmark.py: the probes are per-operation overhead on many threads

PLANETOID = ["Cora", "CiteSeer", "PubMed"]
COGRAPHS = {
    "AmazonComputers": ("Amazon", "Computers"),
    "AmazonPhoto": ("Amazon", "Photo"),
    "CoauthorCS": ("Coauthor", "CS"),
}
WIKICS = "WikiCS"
N_SPLITS = 20  # random-split protocols: 20 splits (PLAN.md, E12)
MAX_FITS = 50  # fits per representation on a fixed split (DGI / MVGRL 50, others 20)
E12_OUT = E12  # where results are written and read (``--out``)

# Each paper's own method as printed in its own table (PLAN.md, E12a; read from the PDFs on 9 Dec).
REPORTED: Dict[str, Dict[str, float]] = {
    "DGI": {"Cora": 82.3, "CiteSeer": 71.8, "PubMed": 76.8},
    "MVGRL": {"Cora": 86.8, "CiteSeer": 73.3, "PubMed": 80.1},
    "GRACE": {"Cora": 83.3, "CiteSeer": 72.1, "PubMed": 86.7},
    "GCA": {"WikiCS": 78.35, "AmazonComputers": 87.85, "AmazonPhoto": 92.53, "CoauthorCS": 93.10},
    "BGRL": {"WikiCS": 79.98, "AmazonComputers": 90.34, "AmazonPhoto": 93.17, "CoauthorCS": 93.31},
    "CCA-SSG": {
        "Cora": 84.2,
        "CiteSeer": 73.1,
        "PubMed": 81.6,
        "AmazonComputers": 88.74,
        "AmazonPhoto": 93.14,
        "CoauthorCS": 93.31,
    },
    "GraphMAE": {"Cora": 84.2, "CiteSeer": 73.4, "PubMed": 81.1},
    "AFGRL": {"WikiCS": 77.62, "AmazonComputers": 89.88, "AmazonPhoto": 93.22, "CoauthorCS": 93.27},
}
# Baselines the papers computed themselves (calibration, PLAN.md "Reported, no rule").
REPORTED_RAW = {
    "DGI": {"Cora": 47.9, "CiteSeer": 49.3, "PubMed": 69.1},
    "GRACE": {"Cora": 64.8, "CiteSeer": 64.6, "PubMed": 84.8},
    "GCA": {"WikiCS": 71.98, "AmazonComputers": 73.81, "AmazonPhoto": 78.53, "CoauthorCS": 90.37},
}
REPORTED_RANDOM_INIT = {
    "DGI": {"Cora": 69.3, "CiteSeer": 61.9, "PubMed": 69.6},
    "BGRL": {"WikiCS": 78.95, "AmazonComputers": 86.46, "AmazonPhoto": 92.08, "CoauthorCS": 91.64},
}
MARGIN = 1.0  # the study's margin, in points
CALIBRATION_TOLERANCE = 2.0
N_BOOT = 2000

# Linear probes trained with Adam, per paper (and per dataset where the README says so).
CCA_SSG_LR_WD = {
    "Cora": (1e-2, 1e-4),
    "CiteSeer": (1e-2, 1e-2),
    "PubMed": (1e-2, 1e-4),
    "AmazonComputers": (1e-2, 1e-4),
    "AmazonPhoto": (1e-2, 1e-4),
    "CoauthorCS": (5e-3, 1e-4),
}
GRAPHMAE_WD = {"Cora": 1e-4, "CiteSeer": 1e-2, "PubMed": 1e-4}
# The official runs of E12c: directory under e12/embeddings and the paper whose probe scores them.
OFFICIAL = {"dgi": "DGI", "graphmae": "GraphMAE", "ccassg": "CCA-SSG"}
OFFICIAL_NAMES = {"Cora": "cora", "CiteSeer": "citeseer", "PubMed": "pubmed"}


# ---------------------------------------------------------------------------
# Data and each paper's preprocessing
# ---------------------------------------------------------------------------


def load_graph(name: str):
    """The PyG graph of a dataset of the study (raw features), from ``data/``."""
    import torch_geometric.datasets as pyg

    if name in PLANETOID:
        return pyg.Planetoid(root=str(ROOT / "data" / name), name=name)[0]
    if name in COGRAPHS:
        cls, pyg_name = COGRAPHS[name]
        return getattr(pyg, cls)(root=str(ROOT / "data" / name), name=pyg_name)[0]
    if name == WIKICS:
        return pyg.WikiCS(root=str(ROOT / "data" / WIKICS), is_undirected=True)[0]
    raise ValueError(name)


def rownorm(x: torch.Tensor) -> torch.Tensor:
    """``NormalizeFeatures`` of PyG <= 2.0.0, the versions of the official environments.

    ``x / max(row sum, 1)``. For non-negative features it equals DGI's ``preprocess_features``,
    DGL's citation datasets and today's ``NormalizeFeatures`` (which subtracts the global minimum
    first, since PyG 2.0.4); it differs only on WikiCS, whose features are signed.
    """
    return x / x.sum(1, keepdim=True).clamp(min=1)


def standardize_population(x: torch.Tensor) -> torch.Tensor:
    std, mean = torch.std_mean(x, dim=0, unbiased=False)
    return (x - mean) / std


def preprocess(paper: str, dataset: str, x: torch.Tensor, variant: str = "") -> torch.Tensor:
    """The features as the paper's official code gives them to its encoder and probe."""
    if paper == "BGRL" and dataset == WIKICS:
        return standardize_population(rownorm(x))  # bgrl/data.py get_wiki_cs
    if paper == "AFGRL":
        # Its WikiCS transform is set on the dataset object but never applied: the saved data are
        # the untransformed ones (data.py, download_pyg_data). The rule's text says row-normalized;
        # that reading is scored as the variant "rule_text".
        return rownorm(x) if variant == "rule_text" else x
    if paper == "CCA-SSG" and dataset in COGRAPHS:
        return x  # DGL's Amazon / Coauthor datasets, no normalization
    return rownorm(x)


# ---------------------------------------------------------------------------
# Splits of each protocol
# ---------------------------------------------------------------------------

Split = Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]


def _idx(mask: torch.Tensor) -> np.ndarray:
    return mask.nonzero(as_tuple=True)[0].numpy()


def protocol_splits(paper: str, dataset: str, data) -> List[Split]:
    n = data.num_nodes
    if dataset in PLANETOID and paper != "GRACE":
        return [(_idx(data.train_mask), _idx(data.val_mask), _idx(data.test_mask))]
    if dataset == WIKICS:  # the 20 public splits, one test set
        return [
            (_idx(data.train_mask[:, i]), _idx(data.val_mask[:, i]), _idx(data.test_mask))
            for i in range(N_SPLITS)
        ]
    from sklearn.model_selection import train_test_split

    if paper == "GRACE":  # train_test_split(test_size=1 - 0.1), unseeded in the code: seed s
        out: List[Split] = []
        for s in range(N_SPLITS):
            tr, te = train_test_split(np.arange(n), test_size=1 - 0.1, random_state=s)
            out.append((tr, None, te))
        return out
    if paper == "BGRL":  # splits drawn in sequence from RandomState(1)
        rng = np.random.RandomState(1)
        out = []
        for _ in range(N_SPLITS):
            tr, te = train_test_split(np.arange(n), test_size=0.8, random_state=rng)
            out.append((tr, None, te))
        return out
    if paper == "GCA":  # torch.randperm: 10% train, 10% validation, the rest test
        out = []
        for s in range(N_SPLITS):
            torch.manual_seed(s)
            perm = torch.randperm(n).numpy()
            k = int(n * 0.1)
            out.append((perm[:k], perm[k : 2 * k], perm[2 * k :]))
        return out
    if paper == "CCA-SSG":  # np.random.shuffle, 10 / 10 / 80, unseeded in the code: seed s
        out = []
        for s in range(N_SPLITS):
            np.random.seed(s)
            idx = np.arange(n)
            np.random.shuffle(idx)
            a, b = int(n * 0.1), int(n * (0.1 + 0.1))
            out.append((idx[:a], idx[a:b], idx[b:]))
        return out
    if paper == "AFGRL":  # utils.create_masks after np.random.seed(0): 80% test, 10% validation
        np.random.seed(0)
        out = []
        for _ in range(N_SPLITS):
            perm = np.random.permutation(n)
            test_size, dev_size = int(n * 0.8), int(n * 0.1)
            test = np.isin(np.arange(n), perm[:test_size])
            dev = np.isin(np.arange(n), perm[test_size : test_size + dev_size])
            train = ~(dev | test)
            out.append((np.flatnonzero(train), np.flatnonzero(dev), np.flatnonzero(test)))
        return out
    raise ValueError((paper, dataset))


# ---------------------------------------------------------------------------
# The probes
# ---------------------------------------------------------------------------


def _acc(logits: torch.Tensor, y: torch.Tensor) -> float:
    return (logits.argmax(-1) == y).float().mean().item()


def adam_linear(
    z: torch.Tensor,
    y: torch.Tensor,
    split: Split,
    *,
    seed: Optional[int],
    steps: int,
    lr: float,
    wd: float,
    xavier_zero: bool,
    select: str,
    every: int = 1,
) -> dict:
    """A linear layer trained full-batch with Adam on the training rows (cross-entropy).

    ``select``: ``last`` = test accuracy after the last step (DGI, MVGRL, AFGRL); ``strict`` =
    test accuracy at the first step with the best validation accuracy, checked every ``every``
    steps (GCA every 20, CCA-SSG every step); ``ge`` = the last step with the best validation
    accuracy (GraphMAE's "early-stopping" accuracy). ``seed=None`` draws the initialization from
    the current random state (AFGRL: one ``torch.manual_seed(0)`` before its 20 fits).
    """
    tr, va, te = (torch.as_tensor(i) if i is not None else None for i in split)
    if seed is not None:
        torch.manual_seed(seed)
    clf = torch.nn.Linear(z.size(1), int(y.max()) + 1)
    if xavier_zero:
        torch.nn.init.xavier_uniform_(clf.weight)
        torch.nn.init.zeros_(clf.bias)
    opt = torch.optim.Adam(clf.parameters(), lr=lr, weight_decay=wd)
    z_tr, y_tr = z[tr], y[tr]
    best_val, test_at_best = 0.0, 0.0
    for step in range(steps):
        clf.train()
        opt.zero_grad()
        F.cross_entropy(clf(z_tr), y_tr).backward()
        opt.step()
        if select != "last" and (step + 1) % every == 0:
            with torch.no_grad():
                val, test = _acc(clf(z[va]), y[va]), _acc(clf(z[te]), y[te])
            if val > best_val or (select == "ge" and val == best_val):
                best_val, test_at_best = val, test
    with torch.no_grad():
        last = _acc(clf(z[te]), y[te])
    return {"test": last if select == "last" else test_at_best, "last_test": last}


def liblinear_cv(
    z: torch.Tensor, y: torch.Tensor, split: Split, *, paper: str, seed: int, jobs: int
) -> dict:
    """GRACE's ``label_classification`` and BGRL's ``fit_logistic_regression``, literally.

    L2-normalized rows, one-hot targets, ``GridSearchCV`` over a one-vs-rest liblinear
    classifier (GRACE: C in 2^-10 ... 2^9, 5-fold; BGRL: 2^-10 ... 2^10, 5 × ShuffleSplit(0.5),
    unseeded in its code: seed = split index), refit on the training rows, the arg-max of
    ``predict_proba`` on the test rows.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, ShuffleSplit
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.preprocessing import OneHotEncoder, normalize

    labels = y.numpy().reshape(-1, 1)
    onehot = OneHotEncoder(categories="auto").fit(labels).transform(labels).toarray().astype(bool)
    x = normalize(z.numpy(), norm="l2")
    tr, _, te = split
    if paper == "GRACE":
        grid, cv = 2.0 ** np.arange(-10, 10), 5
    else:
        grid = 2.0 ** np.arange(-10, 11)
        cv = ShuffleSplit(n_splits=5, test_size=0.5, random_state=seed)
    clf = GridSearchCV(
        estimator=OneVsRestClassifier(LogisticRegression(solver="liblinear")),
        param_grid={"estimator__C": grid},
        n_jobs=jobs,
        cv=cv,
        verbose=0,
    )
    clf.fit(x[tr], onehot[tr])
    pred = clf.predict_proba(x[te]).argmax(axis=1)
    best_c = float(clf.best_params_["estimator__C"])
    return {"test": float((pred == labels[te, 0]).mean()), "C": best_c}


def liblinear_preset(z: torch.Tensor, y: torch.Tensor, split: Split) -> dict:
    """BGRL's ``fit_logistic_regression_preset_splits`` (WikiCS): C chosen on validation, strict."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.preprocessing import OneHotEncoder, normalize

    labels = y.numpy().reshape(-1, 1)
    enc = OneHotEncoder(categories="auto").fit(labels)
    onehot = enc.transform(labels).toarray().astype(bool)
    x = normalize(z.numpy(), norm="l2")
    tr, va, te = split
    best_acc, best_test, best_c = 0.0, 0.0, float("nan")
    for c in 2.0 ** np.arange(-10, 11):
        clf = OneVsRestClassifier(LogisticRegression(solver="liblinear", C=c))
        clf.fit(x[tr], onehot[tr])
        val = float((clf.predict_proba(x[va]).argmax(1) == labels[va, 0]).mean())
        if val > best_acc:
            best_acc, best_c = val, float(c)
            best_test = float((clf.predict_proba(x[te]).argmax(1) == labels[te, 0]).mean())
    return {"test": best_test, "C": best_c}


def paper_probe(
    paper: str, dataset: str, z: torch.Tensor, y: torch.Tensor, splits: List[Split], jobs: int
) -> List[dict]:
    """Every fit of π_p on one representation: a list of {"split", "seed", "test", ...}."""
    fits: List[dict] = []

    def add(i: int, seed: Optional[int], result: dict) -> None:
        fits.append({"split": i, "seed": seed, **result})

    if paper in ("DGI", "MVGRL"):  # 50 fits on the public split
        steps = 100 if paper == "DGI" else 300
        wd = 0.01 if (paper == "MVGRL" and dataset == "CiteSeer") else 0.0
        for s in range(min(50, MAX_FITS)):
            add(
                0,
                s,
                adam_linear(
                    z,
                    y,
                    splits[0],
                    seed=s,
                    steps=steps,
                    lr=0.01,
                    wd=wd,
                    xavier_zero=True,
                    select="last",
                ),
            )
    elif paper == "GraphMAE":  # 20 fits; "early-stopping" = best validation, ties: later step
        for s in range(20):
            add(
                0,
                s,
                adam_linear(
                    z,
                    y,
                    splits[0],
                    seed=s,
                    steps=300,
                    lr=0.01,
                    wd=GRAPHMAE_WD[dataset],
                    xavier_zero=False,
                    select="ge",
                ),
            )
    elif paper == "CCA-SSG":  # Planetoid: 20 fits on the public split; else one per split
        lr, wd = CCA_SSG_LR_WD[dataset]
        jobs_ = (
            [(0, s) for s in range(min(20, MAX_FITS))]
            if dataset in PLANETOID
            else [(i, i) for i in range(len(splits))]
        )
        for i, s in jobs_:
            add(
                i,
                s,
                adam_linear(
                    z,
                    y,
                    splits[i],
                    seed=s,
                    steps=2000,
                    lr=lr,
                    wd=wd,
                    xavier_zero=False,
                    select="strict",
                ),
            )
    elif paper == "GCA":
        steps = 800 if dataset == WIKICS else 3000
        for i, split in enumerate(splits):
            add(
                i,
                i,
                adam_linear(
                    z,
                    y,
                    split,
                    seed=i,
                    steps=steps,
                    lr=0.01,
                    wd=0.0,
                    xavier_zero=True,
                    select="strict",
                    every=20,
                ),
            )
    elif paper == "AFGRL":
        torch.manual_seed(0)  # evaluate.py seeds once at import, then 20 fits in sequence
        for i, split in enumerate(splits):
            add(
                i,
                None,
                adam_linear(
                    z,
                    y,
                    split,
                    seed=None,
                    steps=100,
                    lr=0.01,
                    wd=1e-5,
                    xavier_zero=True,
                    select="last",
                ),
            )
    elif paper == "GRACE":
        for i, split in enumerate(splits):
            add(i, i, liblinear_cv(z, y, split, paper=paper, seed=i, jobs=jobs))
    elif paper == "BGRL":
        for i, split in enumerate(splits):
            if dataset == WIKICS:
                add(i, None, liblinear_preset(z, y, split))
            else:
                add(i, i, liblinear_cv(z, y, split, paper=paper, seed=i, jobs=jobs))
    else:
        raise ValueError(paper)
    return fits


def valsel(z: torch.Tensor, y: torch.Tensor, split: Split, jobs: int) -> dict:
    """The study's probe pair on one split: ours and liblinear, the better on validation (ties: ours)."""
    tr, va, te = (torch.as_tensor(i) for i in split)
    num_classes = int(y.max()) + 1
    ours = LogRegEvaluator().evaluate(z, y, tr, va, te, num_classes=num_classes)
    lib = liblinear_probe(z, y, tr, va, te, jobs=jobs)
    use_lib = lib["val_acc"] > ours["val_acc"]
    return {
        "test": lib["test_acc"] if use_lib else ours["test_acc"],
        "val": lib["val_acc"] if use_lib else ours["val_acc"],
        "probe": "liblinear" if use_lib else "graphssl",
        "graphssl": {
            "val": ours["val_acc"],
            "test": ours["test_acc"],
            "weight_decay": ours["weight_decay"],
            "converged": ours["converged"],
        },
        "liblinear": {"val": lib["val_acc"], "test": lib["test_acc"], "C": lib["C"]},
    }


def has_validation(paper: str) -> bool:
    return paper not in ("GRACE", "BGRL")


def mean_test(fits: List[dict]) -> float:
    return 100 * float(np.mean([f["test"] for f in fits]))


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


def git_info() -> dict:
    def run(*cmd: str) -> str:
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True).stdout.strip()

    return {
        "commit": run("git", "rev-parse", "HEAD"),
        "dirty": bool(run("git", "status", "--porcelain", "--untracked-files=no")),
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1) + "\n")


# ---------------------------------------------------------------------------
# reference: E12a / E12b
# ---------------------------------------------------------------------------


def score_cell(paper: str, dataset: str, data, jobs: int, variant: str = "") -> dict:
    """Â²X and X of one cell under π_p and, where the protocol has validation, valsel."""
    splits = protocol_splits(paper, dataset, data)
    x = preprocess(paper, dataset, data.x.float(), variant)
    reps = {"A2X": propagate(x, data.edge_index, data.num_nodes, 2), "X": x}
    out: dict = {
        "paper": paper,
        "dataset": dataset,
        "variant": variant or None,
        "reported": REPORTED[paper][dataset],
        "n_splits": len(splits),
        "representations": {},
    }
    for name, z in reps.items():
        t0 = time.time()
        row: dict = {"pi": paper_probe(paper, dataset, z, data.y, splits, jobs)}
        row["pi_mean"] = mean_test(row["pi"])
        if has_validation(paper):
            row["valsel"] = [
                {"split": i, **valsel(z, data.y, s, jobs)} for i, s in enumerate(splits)
            ]
            row["valsel_mean"] = mean_test(row["valsel"])
        row["time_s"] = time.time() - t0
        out["representations"][name] = row
        print(
            f"  {paper:8s} {dataset:16s} {name:3s} pi {row['pi_mean']:.2f}"
            + (f" valsel {row['valsel_mean']:.2f}" if "valsel_mean" in row else "")
            + f" ({row['time_s']:.0f} s)",
            flush=True,
        )
    return out


def cmd_reference(args: argparse.Namespace) -> None:
    graphs: dict = {}
    for paper in args.papers:
        for dataset in REPORTED[paper]:
            if args.datasets and dataset not in args.datasets:
                continue
            graphs.setdefault(dataset, load_graph(dataset))
            variants = [""] + (["rule_text"] if paper == "AFGRL" and dataset == WIKICS else [])
            for variant in variants:
                doc = score_cell(paper, dataset, graphs[dataset], args.jobs, variant)
                doc["provenance"] = git_info()
                suffix = f"__{variant}" if variant else ""
                write_json(E12_OUT / "reference" / f"{paper}__{dataset}{suffix}.json", doc)


# ---------------------------------------------------------------------------
# bgrl-init: BGRL's Random-Init (calibration)
# ---------------------------------------------------------------------------

BGRL_LAYERS = {
    "AmazonComputers": [256, 128],
    "AmazonPhoto": [256, 128],
    "CoauthorCS": [512, 256],
    "WikiCS": [512, 256],
}


def bgrl_gcn(sizes: List[int]):
    """bgrl/models.py ``GCN(layer_sizes, batchnorm=True)``: GCNConv → BatchNorm → PReLU."""
    from torch_geometric.nn import BatchNorm, GCNConv, Sequential

    layers = []
    for d_in, d_out in zip(sizes[:-1], sizes[1:], strict=True):
        layers.append((GCNConv(d_in, d_out), "x, edge_index -> x"))
        layers.append(BatchNorm(d_out, momentum=0.99))
        layers.append(torch.nn.PReLU())
    return Sequential("x, edge_index", layers)


def cmd_bgrl_init(args: argparse.Namespace) -> None:
    for dataset, sizes in BGRL_LAYERS.items():
        data = load_graph(dataset)
        x = preprocess("BGRL", dataset, data.x.float())
        splits = protocol_splits("BGRL", dataset, data)
        fits = []
        t0 = time.time()
        for i, split in enumerate(splits):  # initialization i with split i, 20 pairs
            torch.manual_seed(i)
            enc = bgrl_gcn([x.size(1), *sizes]).eval()
            with torch.no_grad():
                z = enc(x, data.edge_index)
            if dataset == WIKICS:
                fits.append({"split": i, "seed": i, **liblinear_preset(z, data.y, split)})
            else:
                fits.append(
                    {
                        "split": i,
                        "seed": i,
                        **liblinear_cv(z, data.y, split, paper="BGRL", seed=i, jobs=args.jobs),
                    }
                )
        doc = {
            "paper": "BGRL",
            "dataset": dataset,
            "row": "Random-Init",
            "layers": sizes,
            "reported": REPORTED_RANDOM_INIT["BGRL"][dataset],
            "pi": fits,
            "pi_mean": mean_test(fits),
            "time_s": time.time() - t0,
            "provenance": git_info(),
        }
        print(
            f"  BGRL Random-Init {dataset:16s} {doc['pi_mean']:.2f} (reported {doc['reported']})",
            flush=True,
        )
        write_json(E12_OUT / "calibration" / f"BGRL_random_init__{dataset}.json", doc)


# ---------------------------------------------------------------------------
# official: E12c
# ---------------------------------------------------------------------------


def cmd_official(args: argparse.Namespace) -> None:
    for method, paper in OFFICIAL.items():
        for dataset in PLANETOID:
            if args.datasets and dataset not in args.datasets:
                continue
            data = load_graph(dataset)
            split = protocol_splits(paper, dataset, data)
            files = sorted(
                (E12 / "embeddings" / method / OFFICIAL_NAMES[dataset]).glob("seed*.pt"),
                key=lambda p: int(p.stem[4:]),
            )
            if not files:
                print(f"  no embeddings for {method} {dataset}", flush=True)
                continue
            seeds = []
            for f in files:
                saved = torch.load(f, weights_only=True)
                record = json.loads(f.with_suffix(".json").read_text())
                # the official runs use DGI's loader: same labels and public split as PyG
                assert torch.equal(saved["labels"].long(), data.y), f
                for key, part in zip(("idx_train", "idx_val", "idx_test"), split[0], strict=True):
                    assert np.array_equal(np.sort(saved[key].numpy()), np.sort(part)), (f, key)
                entry = {
                    "seed": record["seed"],
                    "official_record": {
                        k: v for k, v in record.items() if k.startswith("official_probe")
                    },
                }
                for state in ("trained", "init"):
                    z = saved[state].float()
                    pi = paper_probe(paper, dataset, z, data.y, split, args.jobs)
                    vs = valsel(z, data.y, split[0], args.jobs)
                    entry[state] = {
                        "pi": pi,
                        "pi_mean": mean_test(pi),
                        "valsel": vs,
                        "valsel_test": 100 * vs["test"],
                    }
                    if paper == "GraphMAE":
                        entry[state]["pi_final_mean"] = 100 * float(
                            np.mean([p["last_test"] for p in pi])
                        )
                seeds.append(entry)
                print(
                    f"  {method:8s} {dataset:9s} seed {record['seed']}: pi "
                    f"{entry['trained']['pi_mean']:.2f} valsel {entry['trained']['valsel_test']:.2f}"
                    f" | init pi {entry['init']['pi_mean']:.2f} valsel "
                    f"{entry['init']['valsel_test']:.2f}",
                    flush=True,
                )
            doc = {
                "method": paper,
                "dataset": dataset,
                "seeds": seeds,
                "official_provenance": json.loads(files[0].with_suffix(".json").read_text())[
                    "provenance"
                ],
                "provenance": git_info(),
            }
            write_json(E12_OUT / "official" / f"{method}__{dataset}.json", doc)
    # AFGRL's released embeddings (Computers, CS) on its own 20 splits
    for dataset, name in (("AmazonComputers", "computers"), ("CoauthorCS", "cs")):
        if args.datasets and dataset not in args.datasets:
            continue
        path = E12 / "official_src" / "AFGRL" / "embeddings" / f"embeddings_{name}_node.pt"
        z = torch.load(path, map_location="cpu", weights_only=True).float()
        data = load_graph(dataset)
        assert z.size(0) == data.num_nodes
        splits = protocol_splits("AFGRL", dataset, data)
        pi = paper_probe("AFGRL", dataset, z, data.y, splits, args.jobs)
        vs = [{"split": i, **valsel(z, data.y, s, args.jobs)} for i, s in enumerate(splits)]
        doc = {
            "method": "AFGRL",
            "dataset": dataset,
            "source": "released embeddings",
            "pi": pi,
            "pi_mean": mean_test(pi),
            "valsel": vs,
            "valsel_mean": mean_test(vs),
            "provenance": git_info(),
        }
        print(
            f"  AFGRL released {dataset}: pi {doc['pi_mean']:.2f} valsel {doc['valsel_mean']:.2f}",
            flush=True,
        )
        write_json(E12_OUT / "official" / f"afgrl_released__{dataset}.json", doc)


# ---------------------------------------------------------------------------
# analyze
# ---------------------------------------------------------------------------


def _load(path: Path) -> Optional[dict]:
    return json.loads(path.read_text()) if path.exists() else None


def bootstrap_ci(values: np.ndarray, offset: float, seed: int = 0) -> Tuple[float, float]:
    """95% percentile interval of mean(values) − offset over ``N_BOOT`` resamples of the seeds."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(N_BOOT, len(values)))
    means = values[idx].mean(axis=1) - offset
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def analyze_published() -> dict:
    cells = []
    for paper, by_dataset in REPORTED.items():
        for dataset, reported in by_dataset.items():
            doc = _load(E12_OUT / "reference" / f"{paper}__{dataset}.json")
            if doc is None:
                raise FileNotFoundError(f"reference/{paper}__{dataset}.json: run `reference` first")
            a2x, x = doc["representations"]["A2X"], doc["representations"]["X"]
            cell = {
                "paper": paper,
                "dataset": dataset,
                "R": reported,
                "A": a2x["pi_mean"],
                "M": reported - a2x["pi_mean"],
                "X_pi": x["pi_mean"],
            }
            cell["favors"] = cell["M"] >= MARGIN
            if paper == "GraphMAE":  # the rule uses the best-validation step; the last is reported
                cell["A_final"] = 100 * float(np.mean([f["last_test"] for f in a2x["pi"]]))
            if "valsel_mean" in a2x:
                cell["A_valsel"] = a2x["valsel_mean"]
                cell["Delta"] = a2x["valsel_mean"] - a2x["pi_mean"]
                cell["M_valsel"] = reported - a2x["valsel_mean"]
                cell["X_valsel"] = x["valsel_mean"]
            variant = _load(E12_OUT / "reference" / f"{paper}__{dataset}__rule_text.json")
            if variant is not None:
                va = variant["representations"]["A2X"]
                cell["rule_text_variant"] = {
                    "A": va["pi_mean"],
                    "M": reported - va["pi_mean"],
                    "favors": reported - va["pi_mean"] >= MARGIN,
                    "A_valsel": va.get("valsel_mean"),
                }
            cells.append(cell)
    assert len(cells) == 30
    # calibration: baselines the papers computed themselves
    calibration = []
    for paper, by_dataset in REPORTED_RAW.items():
        for dataset, rep in by_dataset.items():
            ours = next(c["X_pi"] for c in cells if c["paper"] == paper and c["dataset"] == dataset)
            calibration.append(
                {
                    "paper": paper,
                    "dataset": dataset,
                    "row": "raw features",
                    "reported": rep,
                    "ours": ours,
                }
            )
    for dataset, rep in REPORTED_RANDOM_INIT["BGRL"].items():
        doc = _load(E12_OUT / "calibration" / f"BGRL_random_init__{dataset}.json")
        calibration.append(
            {
                "paper": "BGRL",
                "dataset": dataset,
                "row": "Random-Init",
                "reported": rep,
                "ours": doc["pi_mean"] if doc else None,
            }
        )
    for dataset, rep in REPORTED_RANDOM_INIT["DGI"].items():
        doc = _load(E12_OUT / "official" / f"dgi__{dataset}.json")
        ours = float(np.mean([s["init"]["pi_mean"] for s in doc["seeds"]])) if doc else None
        calibration.append(
            {
                "paper": "DGI",
                "dataset": dataset,
                "row": "Random-Init",
                "reported": rep,
                "ours": ours,
            }
        )
    for c in calibration:
        c["diff"] = None if c["ours"] is None else c["ours"] - c["reported"]
        c["matches"] = None if c["ours"] is None else abs(c["diff"]) <= CALIBRATION_TOLERANCE
    with_baselines = sorted({c["paper"] for c in calibration})
    matching = sorted({c["paper"] for c in calibration if c["matches"]})
    unmatched = [p for p in with_baselines if p not in matching]
    favor = [c for c in cells if c["favors"]]
    F_all = len(favor)
    kept = [c for c in cells if c["paper"] not in unmatched]
    if F_all <= 10:
        verdict = "F <= 10: C10 extends to most published results"
    elif F_all <= 19:
        verdict = "11 <= F <= 19: published results split"
    else:
        verdict = "F >= 20: most published results exceed A2X; C10 restricted"
    return {
        "cells": cells,
        "F": F_all,
        "n_cells": len(cells),
        "favoring_cells": [f"{c['paper']} / {c['dataset']}" for c in favor],
        "verdict_E12a": verdict,
        "calibration": calibration,
        "papers_with_own_baselines": with_baselines,
        "papers_matching_a_baseline": matching,
        "papers_matching_none": unmatched,
        "F_without_unmatched": sum(c["favors"] for c in kept),
        "n_cells_without_unmatched": len(kept),
        "F_valsel": sum(c.get("M_valsel", -99) >= MARGIN for c in cells),
        "n_cells_valsel": sum("M_valsel" in c for c in cells),
    }


def analyze_official() -> dict:
    rows = []
    for method, paper in OFFICIAL.items():
        for dataset in PLANETOID:
            doc = _load(E12_OUT / "official" / f"{method}__{dataset}.json")
            ref = _load(E12_OUT / "reference" / f"{paper}__{dataset}.json")
            if doc is None or ref is None:
                raise FileNotFoundError(f"{method}/{dataset}: run `official` and `reference`")
            a2x = ref["representations"]["A2X"]
            a_pi, a_vs = a2x["pi_mean"], a2x["valsel_mean"]
            seeds = doc["seeds"]
            tr_pi = np.array([s["trained"]["pi_mean"] for s in seeds])
            in_pi = np.array([s["init"]["pi_mean"] for s in seeds])
            tr_vs = np.array([s["trained"]["valsel_test"] for s in seeds])
            in_vs = np.array([s["init"]["valsel_test"] for s in seeds])
            lo, hi = bootstrap_ci(tr_vs, a_vs)
            d_off = float(tr_vs.mean() - a_vs)
            row = {
                "method": paper,
                "dataset": dataset,
                "n_seeds": len(seeds),
                "R": REPORTED[paper][dataset],
                "pi_trained": float(tr_pi.mean()),
                "pi_trained_std": float(tr_pi.std(ddof=1)) if len(seeds) > 1 else 0.0,
                "reproduction_gap": float(tr_pi.mean() - REPORTED[paper][dataset]),
                "pi_init": float(in_pi.mean()),
                "G_pi": float((tr_pi - in_pi).mean()),
                "A_pi": a_pi,
                "adv_pi": float(tr_pi.mean() - a_pi),
                "valsel_trained": float(tr_vs.mean()),
                "valsel_init": float(in_vs.mean()),
                "G_valsel": float((tr_vs - in_vs).mean()),
                "A_valsel": a_vs,
                "D_off": d_off,
                "D_off_ci": [lo, hi],
                "favors": d_off >= MARGIN and lo > 0,
                "official_probe_trained": float(
                    np.mean(
                        [
                            _official_mean(
                                s["official_record"]["official_probe_test_acc_trained"], paper
                            )
                            for s in seeds
                        ]
                    )
                ),
            }
            if paper == "GraphMAE":
                row["pi_trained_final"] = float(
                    np.mean([s["trained"]["pi_final_mean"] for s in seeds])
                )
            rows.append(row)
    favored = {
        m: [r["dataset"] for r in rows if r["method"] == m and r["favors"]]
        for m in ("GraphMAE", "CCA-SSG")
    }
    restricted = [m for m, ds in favored.items() if len(ds) >= 2]
    verdict = (
        f"restricted: {', '.join(restricted)} exceed A2X on 2+ of 3 graphs"
        if restricted
        else "not restricted: the strongest official Planetoid recipes do not exceed A2X by one "
        "point on most of the three graphs"
    )
    afgrl = []
    for dataset in ("AmazonComputers", "CoauthorCS"):
        doc = _load(E12_OUT / "official" / f"afgrl_released__{dataset}.json")
        ref = _load(E12_OUT / "reference" / f"AFGRL__{dataset}.json")
        if doc and ref:
            a2x = ref["representations"]["A2X"]
            afgrl.append(
                {
                    "dataset": dataset,
                    "R": REPORTED["AFGRL"][dataset],
                    "pi": doc["pi_mean"],
                    "valsel": doc["valsel_mean"],
                    "A_pi": a2x["pi_mean"],
                    "A_valsel": a2x["valsel_mean"],
                    "adv_pi": doc["pi_mean"] - a2x["pi_mean"],
                    "adv_valsel": doc["valsel_mean"] - a2x["valsel_mean"],
                }
            )
    return {"rows": rows, "favored_graphs": favored, "verdict_E12c": verdict, "afgrl": afgrl}


def _official_mean(value, paper: str) -> float:
    """The official probe's accuracy as the runner recorded it, in %."""
    if paper == "GraphMAE":
        return 100 * value["estp"]
    if paper == "CCA-SSG":
        return 100 * value
    return float(np.mean(value))  # DGI: 50 accuracies in %


def cmd_analyze(args: argparse.Namespace) -> None:
    pub = analyze_published()
    off = analyze_official()
    result = {"E12a": pub, "E12c": off, "provenance": git_info()}
    write_json(ANALYSIS / "results.json", result)
    md = [
        "# E12: published results under their own protocols",
        "",
        f"E12a: F = {pub['F']} of {pub['n_cells']} cells favor the published method "
        f"(M >= {MARGIN}). {pub['verdict_E12a']}.",
        f"Without the papers whose own baselines match none of ours "
        f"({', '.join(pub['papers_matching_none']) or 'none'}): F = "
        f"{pub['F_without_unmatched']} of {pub['n_cells_without_unmatched']}.",
        f"Under valsel: {pub['F_valsel']} of {pub['n_cells_valsel']} cells with M_valsel >= "
        f"{MARGIN}.",
        *[
            f"{c['paper']} / {c['dataset']}, the rule's text (row-normalized features): A = "
            f"{c['rule_text_variant']['A']:.2f}, M = {c['rule_text_variant']['M']:+.2f}, favors: "
            f"{c['rule_text_variant']['favors']} (as the code: {c['favors']})."
            for c in pub["cells"]
            if "rule_text_variant" in c
        ],
        *[
            f"GraphMAE / {c['dataset']}: A^2X at the last step {c['A_final']:.2f} "
            f"(best validation {c['A']:.2f})."
            for c in pub["cells"]
            if "A_final" in c
        ],
        "",
        "| Paper | Dataset | R | Â²X π_p | M | favors | Â²X valsel | Δ | X π_p |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in pub["cells"]:
        md.append(
            f"| {c['paper']} | {c['dataset']} | {c['R']:.2f} | {c['A']:.2f} | "
            f"{c['M']:+.2f} | {'yes' if c['favors'] else ''} | "
            f"{c.get('A_valsel', float('nan')):.2f} | {c.get('Delta', float('nan')):+.2f} | "
            f"{c['X_pi']:.2f} |"
        )
    md += [
        "",
        "Calibration (|ours − reported| <= 2.0 matches):",
        "",
        "| Paper | Dataset | Row | Reported | Ours | Diff |",
        "|---|---|---|---|---|---|",
    ]
    for c in pub["calibration"]:
        ours = "--" if c["ours"] is None else f"{c['ours']:.2f}"
        diff = "--" if c["diff"] is None else f"{c['diff']:+.2f}"
        md.append(
            f"| {c['paper']} | {c['dataset']} | {c['row']} | {c['reported']:.2f} | {ours} "
            f"| {diff} |"
        )
    md += [
        "",
        f"E12c: {off['verdict_E12c']}.",
        "",
        "| Method | Dataset | R | π_p trained | official probe | G π_p | Â²X π_p | adv π_p | "
        "valsel trained | G valsel | Â²X valsel | D_off [95%] | favors |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in off["rows"]:
        lo, hi = r["D_off_ci"]
        md.append(
            f"| {r['method']} | {r['dataset']} | {r['R']:.1f} | {r['pi_trained']:.2f} | "
            f"{r['official_probe_trained']:.2f} | {r['G_pi']:+.2f} | {r['A_pi']:.2f} | "
            f"{r['adv_pi']:+.2f} | {r['valsel_trained']:.2f} | {r['G_valsel']:+.2f} | "
            f"{r['A_valsel']:.2f} | {r['D_off']:+.2f} [{lo:+.2f}, {hi:+.2f}] | "
            f"{'yes' if r['favors'] else ''} |"
        )
    if off["afgrl"]:
        md += [
            "",
            "AFGRL released embeddings (its 20 splits):",
            "",
            "| Dataset | R | π_p | Â²X π_p | valsel | Â²X valsel |",
            "|---|---|---|---|---|---|",
        ]
        for a in off["afgrl"]:
            md.append(
                f"| {a['dataset']} | {a['R']:.2f} | {a['pi']:.2f} | {a['A_pi']:.2f} | "
                f"{a['valsel']:.2f} | {a['A_valsel']:.2f} |"
            )
    (ANALYSIS / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("reference", "bgrl-init", "official", "analyze"):
        s = sub.add_parser(name)
        s.add_argument("--jobs", type=int, default=4, help="liblinear / grid-search processes")
        s.add_argument("--datasets", nargs="*", default=None)
        if name == "reference":
            s.add_argument("--papers", nargs="+", default=list(REPORTED), choices=list(REPORTED))
        s.add_argument("--smoke", action="store_true", help="preflight: 2 splits, 2 fits, scratch")
        s.add_argument("--out", default=None, help="results directory instead of e12/")
    args = p.parse_args()
    torch.set_num_threads(PROBE_THREADS)
    global E12_OUT, N_SPLITS, MAX_FITS, ANALYSIS
    if args.out:
        E12_OUT = Path(args.out)
        ANALYSIS = E12_OUT / "analysis"
    if args.smoke:
        N_SPLITS, MAX_FITS = 2, 2
    commands: Dict[str, Callable[[argparse.Namespace], None]] = {
        "reference": cmd_reference,
        "bgrl-init": cmd_bgrl_init,
        "official": cmd_official,
        "analyze": cmd_analyze,
    }
    commands[args.cmd](args)


if __name__ == "__main__":
    main()
