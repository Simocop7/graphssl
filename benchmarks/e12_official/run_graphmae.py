"""E12c: GraphMAE's official code (THUDM/GraphMAE) on the public Planetoid split, seeds 0-9.

``main_transductive.py`` with the flags of ``scripts/run_transductive.sh`` and ``--use_cfg`` (the
per-dataset values of ``configs.yml``), driven step by step: the official ``set_random_seed``,
``build_model``, ``create_optimizer``, cosine scheduler, ``pretrain`` (with its evaluations every
200 epochs, which draw from the same random stream) and ``node_classification_evaluation``
(``final`` = last of 300 steps, ``estp`` = best validation step). Changes, all outside the
training: CPU, the DGL graph built from the Planetoid files (``common.dgl_planetoid``: DGL's
download server was unreachable), the embeddings before the first update saved (eval mode, no
random draw), and the official evaluation applied to them too, after the trained one.

    benchmarks/paper/e12/env/bin/python benchmarks/e12_official/run_graphmae.py --dataset cora
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
from common import OFFICIAL, dgl_planetoid, provenance, save_seed

SRC = OFFICIAL / "GraphMAE"
sys.path.insert(0, str(SRC))
os.chdir(SRC)  # configs.yml is read relative to the working directory, as in the official script
from graphmae.evaluation import node_classification_evaluation  # noqa: E402
from graphmae.models import build_model  # noqa: E402
from graphmae.utils import (  # noqa: E402
    build_args,
    create_optimizer,
    load_best_configs,
    set_random_seed,
)
from main_transductive import pretrain  # noqa: E402

# scripts/run_transductive.sh, before --use_cfg overrides what configs.yml sets per dataset
RUN_SCRIPT_FLAGS = (
    "--device -1 --mask_rate 0.5 --encoder gat --decoder gat --in_drop 0.2 --attn_drop 0.1 "
    "--num_layers 2 --num_hidden 512 --num_heads 4 --max_epoch 1500 --max_epoch_f 300 --lr 0.001 "
    "--weight_decay 0 --lr_f 0.01 --weight_decay_f 1e-4 --activation prelu --optimizer adam "
    "--drop_edge_rate 0.0 --loss_fn sce --replace_rate 0.05 --alpha_l 3 --linear_prob "
    "--scheduler --use_cfg"
).split()


class _Fixed:
    """Stands in for the model in ``node_classification_evaluation``: fixed embeddings."""

    def __init__(self, z):
        self.z = z

    def eval(self):
        return self

    def embed(self, graph, x):
        return self.z


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["cora", "citeseer", "pubmed"], required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    a = p.parse_args()

    sys.argv = ["main_transductive.py", "--dataset", a.dataset, *RUN_SCRIPT_FLAGS]
    args = load_best_configs(build_args(), "configs.yml")
    graph, num_classes, (idx_train, idx_val, idx_test) = dgl_planetoid(a.dataset)
    graph = graph.remove_self_loop().add_self_loop()  # load_dataset() for the citation graphs
    args.num_features = graph.ndata["feat"].shape[1]
    x = graph.ndata["feat"]
    labels = graph.ndata["label"]
    device = "cpu"
    max_epoch = args.max_epoch

    for seed in a.seeds:
        t0 = time.time()
        set_random_seed(seed)
        model = build_model(args)
        model.to(device)
        optimizer = create_optimizer(args.optimizer, model, args.lr, args.weight_decay)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda epoch: (1 + np.cos(epoch * np.pi / max_epoch)) * 0.5
        )
        model.eval()
        with torch.no_grad():
            init_embeds = model.embed(graph, x).clone()

        model = pretrain(
            model, graph, x, optimizer, max_epoch, device, scheduler, num_classes,
            args.lr_f, args.weight_decay_f, args.max_epoch_f, args.linear_prob, None,
        )  # fmt: skip
        model = model.cpu()
        model.eval()
        final_acc, estp_acc = node_classification_evaluation(
            model, graph, x, num_classes, args.lr_f, args.weight_decay_f, args.max_epoch_f,
            device, args.linear_prob,
        )  # fmt: skip
        with torch.no_grad():
            embeds = model.embed(graph, x).clone()
        init_final, init_estp = node_classification_evaluation(
            _Fixed(init_embeds), graph, x, num_classes, args.lr_f, args.weight_decay_f,
            args.max_epoch_f, device, args.linear_prob,
        )  # fmt: skip

        hp = {k: getattr(args, k) for k in sorted(vars(args))}
        path = save_seed(
            "graphmae",
            a.dataset,
            seed,
            {
                "trained": embeds,
                "init": init_embeds,
                "labels": labels,
                "idx_train": np.asarray(idx_train),
                "idx_val": np.asarray(idx_val),
                "idx_test": np.asarray(idx_test),
                "method": "GraphMAE",
                "dataset": a.dataset,
                "seed": seed,
                "hyperparameters": hp,
                "official_probe_test_acc_trained": {"final": final_acc, "estp": estp_acc},
                "official_probe_test_acc_init": {"final": init_final, "estp": init_estp},
                "time_s": time.time() - t0,
                "provenance": provenance("GraphMAE"),
            },
        )
        print(
            f"{a.dataset} seed {seed}: official probe trained final {final_acc:.4f} estp "
            f"{estp_acc:.4f}, init final {init_final:.4f} estp {init_estp:.4f} -> {path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
