"""E14: what moves the baselines. Frozen models only; never performs SSL training.

Rules and what was seen before them: benchmarks/paper/PLAN.md, "E14" (fixed before any run).
Run from the repository root.

    python benchmarks/e14_measurement.py factorial --dataset Cora   # E14a, one graph
    python benchmarks/e14_measurement.py scale --dataset CoauthorCS --backbone gcn   # E14b
    python benchmarks/e14_measurement.py analyze                    # both rules + tables

E14a scores the four representations of the comparison (raw X, A^2X, the untrained GCN and
the eight pretrained GCNs, stored BatchNorm statistics) on the public split with a factorial of
linear probes that share one solver (scikit-learn L-BFGS, run to convergence) and one penalty
grid (C = 2^-10 ... 2^10 on validation): feature map {none, coordinates standardized with the
training nodes' statistics, with every node's statistics, rows scaled to unit L2 norm} x
formulation {multinomial, one-vs-rest}. Our probe and liblinear are refitted on the same
embeddings as anchors.

E14b repeats the positive-scaling control of Appendix N.3 (Coauthor CS GCN, three seeds) on
every dataset and backbone with ten seeds: the 100-step probe (20 initializations) on the
embeddings with stored statistics, on the same embeddings norm-matched (each representation of
a seed multiplied by one positive number that brings its mean node norm to the mean over that
seed's eight pretrained representations) and on embeddings with statistics recomputed in one
unlabeled pass over the graph (E7). Our probe's gains come from E7's files: a standardizing
probe is unchanged by one positive factor per representation.
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch_geometric

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_probes import propagate, run_protocol  # noqa: E402
from node_datasets import load_node_dataset  # noqa: E402

from graphssl.config.load import load_model  # noqa: E402
from graphssl.data import DataModule  # noqa: E402
from graphssl.evaluation import extract_embeddings  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "benchmarks/paper"
OUT = PAPER / "e14"
ANALYSIS = PAPER / "analysis/e14"
METHODS = ["dgi", "graphcl", "bgrl", "afgrl", "vicreg", "barlow_twins", "graphdino", "graphmae"]
FEATURE_MAPS = ["none", "std_train", "std_all", "row_l2"]
FORMULATIONS = ["multinomial", "ovr"]
C_GRID = [float(c) for c in 2.0 ** np.arange(-10, 11)]
MAX_ITER, TOL = 10_000, 1e-6
MANY_LABEL = ["AmazonComputers", "AmazonPhoto", "CoauthorCS"]
FEW_LABEL = ["Cora", "CiteSeer", "PubMed"]
BACKBONES = ["gcn", "gin", "transformer"]
SEEDS = range(10)
ADAM_REPEATS = 20  # as E7


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance() -> dict:
    run = lambda c: subprocess.check_output(c, text=True, cwd=ROOT).strip()  # noqa: E731
    return {
        "commit": run(["git", "rev-parse", "HEAD"]),
        "dirty": bool(run(["git", "status", "--porcelain", "--untracked-files=no"])),
        "script_sha256": sha(Path(__file__)),
        "torch": str(torch.__version__),
        "torch_geometric": torch_geometric.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": "cpu",
        "torch_threads": torch.get_num_threads(),
    }


def checkpoints(dataset: str, backbone: str, seed: int) -> dict:
    paths = {m: PAPER / "models" / dataset / backbone / f"{m}_seed{seed}.pt" for m in METHODS}
    paths["untrained"] = PAPER / "models_untrained" / dataset / backbone / f"bgrl_seed{seed}.pt"
    return paths


# ---------------------------------------------------------------------------
# E14a: probe factorial
# ---------------------------------------------------------------------------


def feature_map(z: np.ndarray, name: str, train: np.ndarray) -> np.ndarray:
    if name == "none":
        return z
    if name in ("std_train", "std_all"):
        ref = z[train] if name == "std_train" else z
        mean, std = ref.mean(0), ref.std(0, ddof=1)
        return (z - mean) / np.where(std > 0, std, 1.0)  # constant coordinate: centre only
    if name == "row_l2":
        norm = np.linalg.norm(z, axis=1, keepdims=True)
        return z / np.where(norm > 0, norm, 1.0)
    raise ValueError(name)


def fit_cell(x, y, tr, va, te, formulation: str) -> dict:
    """C on validation (strongest on ties), one solver for both formulations."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier

    best = None
    for c in C_GRID:
        base = LogisticRegression(C=c, solver="lbfgs", max_iter=MAX_ITER, tol=TOL)
        clf = OneVsRestClassifier(base) if formulation == "ovr" else base
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf.fit(x[tr], y[tr])
        fitted = clf.estimators_ if formulation == "ovr" else [clf]
        n_iter = int(max(int(np.max(e.n_iter_)) for e in fitted))
        val = float((clf.predict(x[va]) == y[va]).mean())
        if best is None or val > best["val_acc"]:
            best = {
                "val_acc": val,
                "test_acc": float((clf.predict(x[te]) == y[te]).mean()),
                "train_acc": float((clf.predict(x[tr]) == y[tr]).mean()),
                "C": c,
                "n_iter": n_iter,
                "converged": n_iter < MAX_ITER,
            }
    return best


def factorial(args) -> None:
    from joblib import Parallel, delayed

    data, classes, train, val, test = load_node_dataset(args.dataset, "data")
    dm = DataModule(data=data, train_idx=train, val_idx=val, test_idx=test)
    reps = {
        "raw X": data.x.float(),
        "A^2X": propagate(data.x.float(), data.edge_index, data.num_nodes, 2),
    }
    sources = {"raw X": None, "A^2X": None}
    for seed in SEEDS:
        for name, path in checkpoints(args.dataset, "gcn", seed).items():
            z, _ = extract_embeddings(load_model(path), dm, device="cpu")
            reps[f"{name}_seed{seed}"] = z
            sources[f"{name}_seed{seed}"] = {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha(path),
            }
    y = data.y.numpy()
    tr, va, te = (i.numpy() for i in (train, val, test))
    pargs = argparse.Namespace(repeats=1, repeats_long=1, liblinear_jobs=1)

    def score(name: str, z: torch.Tensor) -> dict:
        torch.set_num_threads(1)
        zd = z.double().numpy()
        cells = {
            f"{fm}|{fo}": fit_cell(feature_map(zd, fm, tr), y, tr, va, te, fo)
            for fm in FEATURE_MAPS
            for fo in FORMULATIONS
        }
        anchors = {
            p: run_protocol(p, z.float(), data.y, train, val, test, classes, pargs)["fits"][0]
            for p in ("graphssl", "liblinear")
        }
        return {"name": name, "source": sources[name], "cells": cells, "anchors": anchors}

    t0 = time.time()
    names = list(reps)[: args.limit] if args.limit else list(reps)
    rows = Parallel(n_jobs=args.jobs)(delayed(score)(n, reps[n]) for n in names)
    out = OUT / "factorial"
    out.mkdir(parents=True, exist_ok=True)
    dest = out / (f"{args.dataset}.json" if not args.limit else f"preflight_{args.dataset}.json")
    dest.write_text(
        json.dumps(
            {
                "dataset": args.dataset,
                "feature_maps": FEATURE_MAPS,
                "formulations": FORMULATIONS,
                "C_grid": C_GRID,
                "max_iter": MAX_ITER,
                "tol": TOL,
                "rows": rows,
                "time_s": time.time() - t0,
                "provenance": provenance(),
            },
            indent=1,
        )
    )
    print(f"{dest}: {len(rows)} rows in {time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------
# E14b: positive scaling on every dataset and backbone
# ---------------------------------------------------------------------------


def scale(args) -> None:
    pargs = argparse.Namespace(repeats=ADAM_REPEATS, repeats_long=1, liblinear_jobs=1)
    data, classes, train, val, test = load_node_dataset(args.dataset, "data")
    dm = DataModule(data=data, train_idx=train, val_idx=val, test_idx=test)
    out = OUT / "scale" / args.dataset / args.backbone
    out.mkdir(parents=True, exist_ok=True)
    seeds = SEEDS if not args.limit else range(1)
    for seed in seeds:
        dest = out / (f"seed{seed}.json" if not args.limit else f"preflight_seed{seed}.json")
        if dest.exists() and not args.limit:
            continue
        t0 = time.time()
        paths = checkpoints(args.dataset, args.backbone, seed)
        names = list(paths) if not args.limit else ["dgi", "untrained"]
        stored, graph = {}, {}
        for name in names:
            stored[name], labels = extract_embeddings(load_model(paths[name]), dm, device="cpu")
            graph[name], _ = extract_embeddings(
                load_model(paths[name]), dm, device="cpu", norm_stats="graph"
            )
        pretrained = [m for m in names if m != "untrained"]
        target = statistics.mean(stored[m].norm(dim=1).mean().item() for m in pretrained)
        rows = {}
        for name in names:
            norm = stored[name].norm(dim=1).mean().item()
            alpha = target / norm
            fits = {
                "stored": run_protocol(
                    "adam100", stored[name], labels, train, val, test, classes, pargs
                ),
                "norm_matched": run_protocol(
                    "adam100", stored[name] * alpha, labels, train, val, test, classes, pargs
                ),
                "graph": run_protocol(
                    "adam100", graph[name], labels, train, val, test, classes, pargs
                ),
            }
            rows[name] = {
                "checkpoint": str(paths[name].relative_to(ROOT)),
                "checkpoint_sha256": sha(paths[name]),
                "mean_node_norm": norm,
                "graph_mean_node_norm": graph[name].norm(dim=1).mean().item(),
                "alpha": alpha,
                "adam100": {k: v["test_acc"]["mean"] for k, v in fits.items()},
                "adam100_train_loss": {
                    k: statistics.mean(f["train_loss"] for f in v["fits"]) for k, v in fits.items()
                },
            }
        dest.write_text(
            json.dumps(
                {
                    "dataset": args.dataset,
                    "backbone": args.backbone,
                    "seed": seed,
                    "target_norm": target,
                    "repeats": ADAM_REPEATS,
                    "rows": rows,
                    "time_s": time.time() - t0,
                    "provenance": provenance(),
                },
                indent=1,
            )
        )
        print(f"{dest} ({time.time() - t0:.0f} s)", flush=True)


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def mean_t(rows: dict, key) -> float:
    """Mean over objectives of the mean over seeds."""
    return statistics.mean(
        statistics.mean(key(rows[f"{m}_seed{s}"]) for s in SEEDS) for m in METHODS
    )


def analyze_factorial() -> list:
    lines, table = [], []
    shares = {}
    for dataset in FEW_LABEL:
        path = OUT / "factorial" / f"{dataset}.json"
        if not path.exists():
            lines.append(f"{dataset}: missing")
            continue
        rows = {r["name"]: r for r in json.loads(path.read_text())["rows"]}
        acc = lambda r, cell: 100 * r["cells"][cell]["test_acc"]  # noqa: E731
        for fm in FEATURE_MAPS:
            for fo in FORMULATIONS:
                cell = f"{fm}|{fo}"
                p = acc(rows["A^2X"], cell)
                t = mean_t(rows, lambda r, cell=cell, acc=acc: acc(r, cell))
                u = statistics.mean(acc(rows[f"untrained_seed{s}"], cell) for s in SEEDS)
                conv = all(r["cells"][cell]["converged"] for r in rows.values())
                table.append(
                    {
                        "dataset": dataset,
                        "feature_map": fm,
                        "formulation": fo,
                        "X": round(acc(rows["raw X"], cell), 2),
                        "P": round(p, 2),
                        "U": round(u, 2),
                        "T": round(t, 2),
                        "D": round(t - p, 2),
                        "G": round(t - u, 2),
                        "C_P": rows["A^2X"]["cells"][cell]["C"],
                        "train_acc_P": round(100 * rows["A^2X"]["cells"][cell]["train_acc"], 1),
                        "all_converged": conv,
                    }
                )
        for anchor in ("graphssl", "liblinear"):
            p = 100 * rows["A^2X"]["anchors"][anchor]["test_acc"]
            t = mean_t(rows, lambda r, a=anchor: 100 * r["anchors"][a]["test_acc"])
            u = statistics.mean(
                100 * rows[f"untrained_seed{s}"]["anchors"][anchor]["test_acc"] for s in SEEDS
            )
            x = 100 * rows["raw X"]["anchors"][anchor]["test_acc"]
            table.append(
                {
                    "dataset": dataset,
                    "feature_map": "anchor",
                    "formulation": anchor,
                    "X": round(x, 2),
                    "P": round(p, 2),
                    "U": round(u, 2),
                    "T": round(t, 2),
                    "D": round(t - p, 2),
                    "G": round(t - u, 2),
                    "C_P": "",
                    "train_acc_P": "",
                    "all_converged": "",
                }
            )
        cellp = {
            f"{r['feature_map']}|{r['formulation']}": r["P"]
            for r in table
            if r["dataset"] == dataset
        }
        corner, other = cellp["std_train|multinomial"], cellp["row_l2|ovr"]
        gap = other - corner
        changes = {
            "std_all": cellp["std_all|multinomial"],
            "row_l2": cellp["row_l2|multinomial"],
            "none": cellp["none|multinomial"],
            "ovr": cellp["std_train|ovr"],
        }
        shares[dataset] = {k: (v - corner) / gap for k, v in changes.items()}
        anchors = {
            r["formulation"]: r["P"]
            for r in table
            if r["dataset"] == dataset and r["feature_map"] == "anchor"
        }
        lines.append(
            f"{dataset}: P corners {corner:.2f} (std_train|multinomial) -> {other:.2f} (row_l2|ovr), "
            f"gap {gap:+.2f}; anchors ours {anchors['graphssl']:.2f}, liblinear {anchors['liblinear']:.2f}; "
            "recovered share by single change: "
            + ", ".join(f"{k} {v:.2f}" for k, v in shares[dataset].items())
        )
        lines.append(
            f"  corner vs anchor: ours {corner - anchors['graphssl']:+.2f}, liblinear {other - anchors['liblinear']:+.2f}"
        )
    if all(d in shares for d in ("Cora", "CiteSeer")):
        passing = [
            k
            for k in ("std_all", "row_l2", "none", "ovr")
            if all(shares[d][k] >= 0.5 for d in ("Cora", "CiteSeer"))
        ]
        if not passing:
            verdict = "no single choice accounts for most of the gap: they act together"
        else:
            verdict = "named in Section 4: " + ", ".join(passing)
        lines.append(f"RULE E14a: {verdict}")
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    with open(ANALYSIS / "factorial.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    return lines


def load_e7(condition: str) -> dict:
    """(dataset, backbone) -> {protocol: (T mean over objectives, U mean)} from E7."""
    res = {}
    for path in glob.glob(str(PAPER / f"e7/probes_{condition}/*/probes__*.json")):
        d = json.loads(Path(path).read_text())
        ds = d["dataset"]
        if ds not in MANY_LABEL + FEW_LABEL:  # ogbn-arxiv and arxiv-year: three seeds, not in E14b
            continue
        trained, untrained = {}, {}
        for r in d["rows"]:
            ck = r.get("checkpoint") or ""
            kind = "untrained" if "/models_untrained/" in ck else "trained"
            (untrained if kind == "untrained" else trained)[r["name"]] = r
        for b in BACKBONES:
            if f"{b}/dgi_seed0" not in trained:
                continue
            for p in ("graphssl", "adam100"):
                t = statistics.mean(
                    statistics.mean(
                        100 * trained[f"{b}/{m}_seed{s}"]["protocols"][p]["test_acc"]["mean"]
                        for s in SEEDS
                    )
                    for m in METHODS
                )
                u = statistics.mean(
                    100 * untrained[f"{b}/bgrl_seed{s}"]["protocols"][p]["test_acc"]["mean"]
                    for s in SEEDS
                )
                res.setdefault((ds, b), {})[p] = (t, u)
    return res


def analyze_scale() -> list:
    lines, table = [], []
    e7 = {c: load_e7(c) for c in ("running", "graph")}
    for dataset in MANY_LABEL + FEW_LABEL:
        for b in BACKBONES:
            files = [OUT / "scale" / dataset / b / f"seed{s}.json" for s in SEEDS]
            if not all(f.exists() for f in files):
                continue
            runs = [json.loads(f.read_text()) for f in files]
            row = {"dataset": dataset, "backbone": b}
            for cond in ("stored", "norm_matched", "graph"):
                t = statistics.mean(
                    statistics.mean(100 * r["rows"][m]["adam100"][cond] for r in runs)
                    for m in METHODS
                )
                u = statistics.mean(100 * r["rows"]["untrained"]["adam100"][cond] for r in runs)
                ours_t, ours_u = e7["graph" if cond == "graph" else "running"][(dataset, b)][
                    "graphssl"
                ]
                row[f"U_{cond}"], row[f"T_{cond}"] = round(u, 4), round(t, 4)
                row[f"G100_{cond}"] = round(t - u, 4)
                row[f"Gours_{cond}"] = round(ours_t - ours_u, 4)
                row[f"E_{cond}"] = round((t - u) - (ours_t - ours_u), 4)
            e7t, e7u = e7["running"][(dataset, b)]["adam100"]
            row["E7_G100_running"] = round(e7t - e7u, 4)
            row["repro_diff_G100"] = round(row["G100_stored"] - (e7t - e7u), 4)
            table.append(row)
    nine = [r for r in table if r["dataset"] in MANY_LABEL]
    if len(nine) == 9:
        e = {
            c: statistics.mean(r[f"E_{c}"] for r in nine)
            for c in ("stored", "norm_matched", "graph")
        }
        ratio = (e["stored"] - e["norm_matched"]) / (e["stored"] - e["graph"])
        lines.append(
            f"Nine many-label settings, mean extra gain of the 100-step probe: stored {e['stored']:.2f}, "
            f"norm-matched {e['norm_matched']:.2f}, graph statistics {e['graph']:.2f}; R = {ratio:.2f}"
        )
        verdict = (
            "rescaling alone removes most of what recomputing the statistics removes"
            if ratio >= 0.5
            else "rescaling removes less than half: keep the Coauthor CS GCN statement only"
        )
        lines.append(f"RULE E14b: {verdict}")
        below = [
            f"{r['dataset']}/{r['backbone']}"
            for r in nine
            if (r["E_stored"] - r["E_graph"]) > 0
            and (r["E_stored"] - r["E_norm_matched"]) / (r["E_stored"] - r["E_graph"]) < 0.5
        ]
        lines.append(
            "Settings where rescaling removes less than half: " + (", ".join(below) or "none")
        )
        lines.append(
            "Reproduction of E7's stored-statistics 100-step gain, per setting: "
            + ", ".join(f"{r['dataset']}/{r['backbone']} {r['repro_diff_G100']:+.2f}" for r in nine)
        )
    if table:
        ANALYSIS.mkdir(parents=True, exist_ok=True)
        with open(ANALYSIS / "scale.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    return lines


FIGURES = PAPER / "figures"
MAP_NAMES = {
    "none": "none",
    "std_train": "standardized, training nodes",
    "std_all": "standardized, every node",
    "row_l2": "unit-norm rows",
}
SHORT = {"AmazonComputers": "Computers", "AmazonPhoto": "Photo", "CoauthorCS": "Coauthor CS"}
BACKBONE_NAMES = {"gcn": "GCN", "gin": "GIN", "transformer": "Transformer"}


def _signed(v: float) -> str:
    """One decimal with its sign; a value that rounds to zero is written 0.0."""
    return "$0.0$" if round(v, 1) == 0 else f"${v:+.1f}$"


def _write(name: str, lines: list) -> None:
    header = "% Generated by benchmarks/e14_measurement.py analyze from result files. Do not edit."
    (FIGURES / name).write_text("\n".join([header, *lines]) + "\n")


def tables() -> None:
    """The two appendix tables of E14, from the CSVs written by the analysis."""
    f = list(csv.DictReader(open(ANALYSIS / "factorial.csv")))
    cols = ["X", "P", "U", "T"]
    lines = [
        r"\begin{tabular}{@{}ll" + "rrrr" * 3 + "@{}}",
        r"\toprule",
        r" & & \multicolumn{4}{c}{Cora} & \multicolumn{4}{c}{CiteSeer} & \multicolumn{4}{c}{PubMed} \\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(lr){11-14}",
        r"Feature map & Classifier & " + " & ".join(["$X$", "$P$", "$U$", "$T$"] * 3) + r" \\",
        r"\midrule",
    ]
    for fm in [*FEATURE_MAPS, "anchor"]:
        for fo in [*FORMULATIONS, "graphssl", "liblinear"]:
            rows = {r["dataset"]: r for r in f if r["feature_map"] == fm and r["formulation"] == fo}
            if not rows:
                continue
            if fm == "anchor":
                label = ["our probe", ""] if fo == "graphssl" else ["liblinear", ""]
            else:
                label = [MAP_NAMES[fm], "multinomial" if fo == "multinomial" else "one-vs-rest"]
            if fm == "anchor" and fo == "graphssl":
                lines.append(r"\midrule")
            vals = [f"{float(rows[d][c]):.1f}" for d in FEW_LABEL for c in cols]
            lines.append(" & ".join(label + vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write("tab_e14_factorial.tex", lines)

    # Main-text excerpt: the four feature maps with the multinomial classifier, P and T only.
    lines = [
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Cora} & \multicolumn{2}{c}{CiteSeer} \\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
        r"Feature map & $P$ & $T$ & $P$ & $T$ \\",
        r"\midrule",
    ]
    for fm in FEATURE_MAPS:
        rows = {
            r["dataset"]: r
            for r in f
            if r["feature_map"] == fm and r["formulation"] == "multinomial"
        }
        vals = [f"{float(rows[d][c]):.1f}" for d in ["Cora", "CiteSeer"] for c in ["P", "T"]]
        name = MAP_NAMES[fm][0].upper() + MAP_NAMES[fm][1:]
        lines.append(" & ".join([name, *vals]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write("tab_e14_main.tex", lines)

    sc = list(csv.DictReader(open(ANALYSIS / "scale.csv")))
    lines = [
        r"\begin{tabular}{@{}llrrrrrrr@{}}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{Untrained $U$, 100-step probe} & & "
        r"\multicolumn{3}{c}{Extra gain of the 100-step probe} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){7-9}",
        r"Dataset & Backbone & stored & rescaled & graph & $G$, our probe & stored & rescaled & graph \\",
        r"\midrule",
    ]
    for group in (MANY_LABEL, FEW_LABEL):
        for d in group:
            for b in BACKBONES:
                r = next((r for r in sc if r["dataset"] == d and r["backbone"] == b), None)
                if r is None:
                    continue
                vals = [f"{float(r[k]):.1f}" for k in ("U_stored", "U_norm_matched", "U_graph")]
                vals.append(_signed(float(r["Gours_stored"])))
                vals += [_signed(float(r[k])) for k in ("E_stored", "E_norm_matched", "E_graph")]
                lines.append(" & ".join([SHORT.get(d, d), BACKBONE_NAMES[b], *vals]) + r" \\")
        if group is MANY_LABEL:
            nine = [r for r in sc if r["dataset"] in MANY_LABEL]
            mean = lambda k, nine=nine: statistics.mean(float(r[k]) for r in nine)  # noqa: E731
            lines.append(
                r"\multicolumn{6}{@{}l}{Mean over the nine many-label settings} & "
                + " & ".join(_signed(mean(k)) for k in ("E_stored", "E_norm_matched", "E_graph"))
                + r" \\"
            )
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write("tab_e14_scale.tex", lines)


def analyze(_args) -> None:
    lines = analyze_factorial() + [""] + analyze_scale()
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    (ANALYSIS / "verdicts.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if (ANALYSIS / "scale.csv").exists():
        tables()


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("factorial")
    f.add_argument("--dataset", choices=FEW_LABEL, required=True)
    f.add_argument("--jobs", type=int, default=6)
    f.add_argument("--limit", type=int, default=0, help="preflight: score only the first N rows")
    s = sub.add_parser("scale")
    s.add_argument("--dataset", choices=MANY_LABEL + FEW_LABEL, required=True)
    s.add_argument("--backbone", choices=BACKBONES, required=True)
    s.add_argument("--limit", action="store_true", help="preflight: one seed, two models")
    sub.add_parser("analyze")
    args = p.parse_args()
    {"factorial": factorial, "scale": scale, "analyze": analyze}[args.command](args)


if __name__ == "__main__":
    main()
