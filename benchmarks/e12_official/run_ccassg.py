"""E12c: CCA-SSG's official code (hengruizhang98/CCA-SSG) on the public Planetoid split, seeds 0-9.

``main.py`` with the command of its README for each dataset, reproduced step by step with its own
``CCA_SSG``, ``random_aug`` and ``LogReg``. The official script sets no seed; here ``random``,
``numpy`` and ``torch`` are seeded per run. Other changes, all outside the training: CPU, the DGL
graph built from the Planetoid files (``common.dgl_planetoid``: DGL's download server was
unreachable), the embeddings before the first update saved, and the official evaluation (Adam,
2,000 steps, test accuracy at the first step with the best validation accuracy) applied to them
too, after the trained one.

    benchmarks/paper/e12/env/bin/python benchmarks/e12_official/run_ccassg.py --dataset cora
"""

from __future__ import annotations

import argparse
import random
import sys
import time

import numpy as np
import torch as th
import torch.nn as nn
from common import OFFICIAL, dgl_planetoid, provenance, save_seed

sys.path.insert(0, str(OFFICIAL / "CCA-SSG"))
from aug import random_aug  # noqa: E402  (CCA-SSG's modules)
from model import CCA_SSG, LogReg  # noqa: E402

# main.py's defaults, then the README's command for each dataset
DEFAULTS = {
    "epochs": 100,
    "lr1": 1e-3,
    "lr2": 1e-2,
    "wd1": 0.0,
    "wd2": 1e-4,
    "lambd": 1e-3,
    "n_layers": 2,
    "use_mlp": False,
    "der": 0.2,
    "dfr": 0.2,
    "hid_dim": 512,
    "out_dim": 512,
}
README = {
    "cora": {"epochs": 50, "lambd": 1e-3, "dfr": 0.1, "der": 0.4, "lr2": 1e-2, "wd2": 1e-4},
    "citeseer": {
        "epochs": 20,
        "n_layers": 1,
        "lambd": 5e-4,
        "dfr": 0.0,
        "der": 0.4,
        "lr2": 1e-2,
        "wd2": 1e-2,
    },
    "pubmed": {"epochs": 100, "lambd": 1e-3, "dfr": 0.3, "der": 0.5, "lr2": 1e-2, "wd2": 1e-4},
}


def official_eval(embeds, labels, train_idx, val_idx, test_idx, num_class, lr2, wd2) -> float:
    """main.py's linear evaluation: Adam, 2,000 steps, test at the first best validation step."""
    train_embs, val_embs, test_embs = embeds[train_idx], embeds[val_idx], embeds[test_idx]
    train_labels, val_labels, test_labels = labels[train_idx], labels[val_idx], labels[test_idx]
    logreg = LogReg(train_embs.shape[1], num_class)
    opt = th.optim.Adam(logreg.parameters(), lr=lr2, weight_decay=wd2)
    loss_fn = nn.CrossEntropyLoss()
    best_val_acc, eval_acc = 0, 0
    for _ in range(2000):
        logreg.train()
        opt.zero_grad()
        loss = loss_fn(logreg(train_embs), train_labels)
        loss.backward()
        opt.step()
        logreg.eval()
        with th.no_grad():
            val_preds = th.argmax(logreg(val_embs), dim=1)
            test_preds = th.argmax(logreg(test_embs), dim=1)
            val_acc = th.sum(val_preds == val_labels).float() / val_labels.shape[0]
            test_acc = th.sum(test_preds == test_labels).float() / test_labels.shape[0]
            if val_acc > best_val_acc:
                best_val_acc, eval_acc = val_acc, test_acc
    return float(eval_acc)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=sorted(README), required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    a = p.parse_args()
    hp = {**DEFAULTS, **README[a.dataset]}

    graph, num_class, (idx_train, idx_val, idx_test) = dgl_planetoid(a.dataset)
    feat = graph.ndata.pop("feat")
    labels = graph.ndata.pop("label")
    for k in ("train_mask", "val_mask", "test_mask"):
        graph.ndata.pop(k)
    train_idx, val_idx, test_idx = (th.as_tensor(i) for i in (idx_train, idx_val, idx_test))
    eval_graph = graph.remove_self_loop().add_self_loop()
    N = graph.number_of_nodes()

    for seed in a.seeds:
        t0 = time.time()
        random.seed(seed)
        np.random.seed(seed)
        th.manual_seed(seed)
        model = CCA_SSG(feat.shape[1], hp["hid_dim"], hp["out_dim"], hp["n_layers"], hp["use_mlp"])
        optimizer = th.optim.Adam(model.parameters(), lr=hp["lr1"], weight_decay=hp["wd1"])
        model.eval()
        init_embeds = model.get_embedding(eval_graph, feat).clone()

        losses = []
        for _ in range(hp["epochs"]):
            model.train()
            optimizer.zero_grad()
            graph1, feat1 = random_aug(graph, feat, hp["dfr"], hp["der"])
            graph2, feat2 = random_aug(graph, feat, hp["dfr"], hp["der"])
            graph1 = graph1.add_self_loop()
            graph2 = graph2.add_self_loop()
            z1, z2 = model(graph1, feat1, graph2, feat2)
            c = th.mm(z1.T, z2) / N
            c1 = th.mm(z1.T, z1) / N
            c2 = th.mm(z2.T, z2) / N
            loss_inv = -th.diagonal(c).sum()
            iden = th.tensor(np.eye(c.shape[0]))
            loss_dec1 = (iden - c1).pow(2).sum()
            loss_dec2 = (iden - c2).pow(2).sum()
            loss = loss_inv + hp["lambd"] * (loss_dec1 + loss_dec2)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        embeds = model.get_embedding(eval_graph, feat).clone()
        acc_trained = official_eval(
            embeds, labels, train_idx, val_idx, test_idx, num_class, hp["lr2"], hp["wd2"]
        )
        acc_init = official_eval(
            init_embeds, labels, train_idx, val_idx, test_idx, num_class, hp["lr2"], hp["wd2"]
        )
        path = save_seed(
            "ccassg",
            a.dataset,
            seed,
            {
                "trained": embeds,
                "init": init_embeds,
                "labels": labels,
                "idx_train": np.asarray(idx_train),
                "idx_val": np.asarray(idx_val),
                "idx_test": np.asarray(idx_test),
                "method": "CCA-SSG",
                "dataset": a.dataset,
                "seed": seed,
                "hyperparameters": hp,
                "final_loss": losses[-1],
                "official_probe_test_acc_trained": acc_trained,
                "official_probe_test_acc_init": acc_init,
                "time_s": time.time() - t0,
                "provenance": provenance("CCA-SSG"),
            },
        )
        print(
            f"{a.dataset} seed {seed}: official probe trained {100 * acc_trained:.2f} "
            f"init {100 * acc_init:.2f} -> {path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
