"""E12c: DGI's official code (PetarV-/DGI) on the public Planetoid split, seeds 0-9.

``execute.py`` reproduced step by step with its own modules and hyperparameters (Adam lr 0.001, no
weight decay, early stopping on the training loss with patience 20, one-layer GCN with PReLU,
512 units; 256 on PubMed as the paper says, "due to memory limitations"). Changes, all outside the
training: a seed per run (``random``, ``numpy``, ``torch``), CPU, the best state kept in memory
instead of ``best_dgi.pkl``, the embeddings of the encoder before its first update saved (DGI's
Random-Init), and the official 50-fit logistic regression applied to both, recorded per seed.

    benchmarks/paper/e12/env/bin/python benchmarks/e12_official/run_dgi.py --dataset cora
"""

from __future__ import annotations

import argparse
import copy
import random
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
from common import OFFICIAL, import_dgi_process, load_planetoid, provenance, save_seed

process = import_dgi_process()
sys.path.insert(0, str(OFFICIAL / "DGI"))
from models import DGI, LogReg  # noqa: E402  (DGI's modules)

HIDDEN = {"cora": 512, "citeseer": 512, "pubmed": 256}


def official_logreg(embeds, labels, idx_train, idx_test, hid_units, nb_classes) -> list:
    """The 50 fits of ``execute.py``: Adam lr 0.01, no weight decay, 100 steps, last-step test."""
    xent = nn.CrossEntropyLoss()
    train_embs, test_embs = embeds[idx_train], embeds[idx_test]
    train_lbls, test_lbls = labels[idx_train], labels[idx_test]
    accs = []
    for _ in range(50):
        log = LogReg(hid_units, nb_classes)
        opt = torch.optim.Adam(log.parameters(), lr=0.01, weight_decay=0.0)
        for _ in range(100):
            log.train()
            opt.zero_grad()
            loss = xent(log(train_embs), train_lbls)
            loss.backward()
            opt.step()
        preds = torch.argmax(log(test_embs), dim=1)
        accs.append(100 * (preds == test_lbls).float().mean().item())
    return accs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=sorted(HIDDEN), required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    args = p.parse_args()

    adj, features, labels_np, idx_train, idx_val, idx_test = load_planetoid(args.dataset)
    nb_nodes, ft_size = features.shape
    nb_classes = int(labels_np.max()) + 1
    hid_units = HIDDEN[args.dataset]
    sp_adj = process.sparse_mx_to_torch_sparse_tensor(
        process.normalize_adj(adj + sp.eye(adj.shape[0]))
    )
    features_t = torch.FloatTensor(features[np.newaxis])
    labels = torch.LongTensor(labels_np)
    b_xent = nn.BCEWithLogitsLoss()

    for seed in args.seeds:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        t0 = time.time()
        model = DGI(ft_size, hid_units, "prelu")
        optimiser = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0)
        model.eval()
        init_embeds = model.embed(features_t, sp_adj, True, None)[0][0].clone()

        cnt_wait, best, best_t, best_state = 0, 1e9, 0, None
        for epoch in range(10000):
            model.train()
            optimiser.zero_grad()
            idx = np.random.permutation(nb_nodes)
            shuf_fts = features_t[:, idx, :]
            lbl = torch.cat((torch.ones(1, nb_nodes), torch.zeros(1, nb_nodes)), 1)
            logits = model(features_t, shuf_fts, sp_adj, True, None, None, None)
            loss = b_xent(logits, lbl)
            if loss < best:
                best, best_t, cnt_wait = loss, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                cnt_wait += 1
            if cnt_wait == 20:
                break
            loss.backward()
            optimiser.step()
        model.load_state_dict(best_state)
        model.eval()
        embeds = model.embed(features_t, sp_adj, True, None)[0][0].clone()

        acc_trained = official_logreg(embeds, labels, idx_train, idx_test, hid_units, nb_classes)
        acc_init = official_logreg(init_embeds, labels, idx_train, idx_test, hid_units, nb_classes)
        path = save_seed(
            "dgi",
            args.dataset,
            seed,
            {
                "trained": embeds,
                "init": init_embeds,
                "labels": labels_np,
                "idx_train": idx_train,
                "idx_val": idx_val,
                "idx_test": idx_test,
                "method": "DGI",
                "dataset": args.dataset,
                "seed": seed,
                "hidden": hid_units,
                "best_epoch": best_t,
                "epochs_run": epoch + 1,
                "best_loss": float(best),
                "official_probe_test_acc_trained": acc_trained,
                "official_probe_test_acc_init": acc_init,
                "time_s": time.time() - t0,
                "provenance": provenance("DGI"),
            },
        )
        print(
            f"{args.dataset} seed {seed}: best epoch {best_t}, official probe "
            f"trained {np.mean(acc_trained):.2f} init {np.mean(acc_init):.2f} -> {path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
