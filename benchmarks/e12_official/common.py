"""Shared helpers of the E12 official-code runners (run in the E12 environment, not GraphSSL's).

The Planetoid graphs are read with DGI's own loader (``utils.process.load_data``, Kipf's parsing of
the Planetoid files) from the files PyG keeps under ``data/<Name>/<Name>/raw``. DGL's citation
datasets parse the same files the same way and row-normalize the features; DGL's download server
was unreachable on 2026-12-09, so GraphMAE and CCA-SSG receive a DGL graph built here instead.
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL = ROOT / "benchmarks" / "paper" / "e12" / "official_src"
EMBEDDINGS = ROOT / "benchmarks" / "paper" / "e12" / "embeddings"
NAMES = {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed"}


@contextlib.contextmanager
def _planetoid_cwd(dataset: str):
    """A temporary working directory whose ``data/`` holds the Planetoid files of ``dataset``."""
    raw = ROOT / "data" / NAMES[dataset] / NAMES[dataset] / "raw"
    if not raw.is_dir():
        raise FileNotFoundError(f"{raw} missing: load the dataset once with GraphSSL (PyG)")
    old = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "data").symlink_to(raw)
        os.chdir(tmp)
        try:
            yield
        finally:
            os.chdir(old)


def import_dgi_process():
    """DGI's ``utils.process``. It imports ``eigsh`` from ``scipy.sparse.linalg.eigen.arpack``, a
    path SciPy removed, and never uses it: the old path is aliased to the current module."""
    import types

    import scipy.sparse.linalg as spla

    for name in ("scipy.sparse.linalg.eigen", "scipy.sparse.linalg.eigen.arpack"):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.eigsh = spla.eigsh
            sys.modules[name] = mod
    sys.path.insert(0, str(OFFICIAL / "DGI"))
    try:
        from utils import process  # DGI's module
    finally:
        sys.path.pop(0)
    return process


def load_planetoid(dataset: str):
    """DGI's ``load_data`` + ``preprocess_features``: (adj, row-normalized features, labels, splits).

    Returns the scipy adjacency (no self-loops added), dense float32 features normalized per row,
    integer labels (argmax of the one-hot rows, as DGI and DGL) and the public split indices.
    """
    process = import_dgi_process()
    with _planetoid_cwd(dataset):
        adj, features, labels, idx_train, idx_val, idx_test = process.load_data(dataset)
    features, _ = process.preprocess_features(features)
    return (
        adj,
        np.asarray(features, dtype=np.float32),
        np.asarray(labels).argmax(1),
        np.asarray(list(idx_train)),
        np.asarray(list(idx_val)),
        np.asarray(idx_test),
    )


def git_head(path: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def provenance(official: str) -> dict:
    import torch

    info = {
        "official_repo_commit": git_head(OFFICIAL / official),
        "graphssl_commit": git_head(ROOT),
        "graphssl_dirty": bool(
            subprocess.run(
                ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        ),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "threads": torch.get_num_threads(),
    }
    with contextlib.suppress(ImportError):
        import dgl

        info["dgl"] = dgl.__version__
    return info


def save_seed(method: str, dataset: str, seed: int, payload: dict) -> Path:
    """Embeddings of one seed (``.pt``, git-ignored) and its record (``.json``, committed)."""
    import torch

    out = EMBEDDINGS / method / dataset
    out.mkdir(parents=True, exist_ok=True)
    tensors = {k: v for k, v in payload.items() if isinstance(v, (torch.Tensor, np.ndarray))}
    record = {k: v for k, v in payload.items() if k not in tensors}
    torch.save({k: torch.as_tensor(v) for k, v in tensors.items()}, out / f"seed{seed}.pt")
    (out / f"seed{seed}.json").write_text(json.dumps(record, indent=1, default=float) + "\n")
    return out / f"seed{seed}.pt"


def dgl_planetoid(dataset: str):
    """The graph ``dgl.data.<Name>GraphDataset()[0]`` would give, built from ``load_planetoid``.

    Same nodes, edges, row-normalized features, labels and masks as DGL's citation datasets (they
    parse the Planetoid files as DGI does); the edges may be stored in another order.
    """
    import dgl
    import torch

    adj, features, labels, idx_train, idx_val, idx_test = load_planetoid(dataset)
    import scipy.sparse as sp

    g = dgl.from_scipy(sp.csr_matrix(adj))  # networkx 3 gives a sparse array, DGL wants a matrix
    n = g.num_nodes()

    def mask(idx):
        m = torch.zeros(n, dtype=torch.bool)
        m[torch.as_tensor(idx)] = True
        return m

    g.ndata["feat"] = torch.as_tensor(features, dtype=torch.float32)
    g.ndata["label"] = torch.as_tensor(labels, dtype=torch.long)
    g.ndata["train_mask"] = mask(idx_train)
    g.ndata["val_mask"] = mask(idx_val)
    g.ndata["test_mask"] = mask(idx_test)
    return g, int(labels.max()) + 1, (idx_train, idx_val, idx_test)
