"""E9, E10, E11 of the factor study: the rules fixed in benchmarks/paper/PLAN.md, applied.

    python benchmarks/analyze_c10_edges.py e9   [--root benchmarks/paper]   # label budgets
    python benchmarks/analyze_c10_edges.py e10  [--root ...]                # heterophilous graphs
    python benchmarks/analyze_c10_edges.py e11  [--root ...]                # joint tuning

Each writes ``<root>/analysis/<exp>/cells.csv`` (every D with its interval) and
``verdict.txt``. Shared definitions (PLAN.md, "E9, E10, E11"):

- valsel: for each representation and fit, the probe with the best validation score among the
  listed ones (ties: the first listed);
- bootstrap: 2,000 replicates, NumPy seed 0, percentile 95% interval; the seed index (E9: the
  seed-draw index) is resampled jointly for every objective and the reference;
- a cell *favors pretraining* when D >= 1.0 point and its lower bound > 0.

Scores are fractions in the result files and points (x 100) here.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

OBJECTIVES = ["dgi", "graphcl", "vicreg", "barlow_twins", "bgrl", "afgrl", "graphdino", "graphmae"]
BACKBONES = ["gcn", "gin", "transformer"]
E9_DATASETS = [
    "Cora", "CiteSeer", "PubMed", "AmazonComputers", "AmazonPhoto", "CoauthorCS", "WikiCS",
]  # fmt: skip
E9_BUDGETS = [1, 2, 5, 10, 20]
E10_DATASETS = ["RomanEmpire", "AmazonRatings", "Minesweeper"]
E11_DATASETS = ["Cora", "CiteSeer", "PubMed", "AmazonComputers", "AmazonPhoto", "CoauthorCS"]
A2X, PCA, RAW, CONCAT = "propagated A^2X", "PCA-256 of A^2X", "raw features", "concat X..A^2X"
N_BOOT, THRESHOLD = 2000, 1.0
CHECKPOINT = re.compile(r"(?P<backbone>[a-z]+)/(?P<objective>[a-z_]+)_seed(?P<seed>\d+)\.pt$")


def latest(directory: Path) -> dict:
    files = sorted(directory.glob("probes__*.json"))
    if not files:
        raise FileNotFoundError(f"no probe file in {directory}")
    return json.loads(files[-1].read_text())


def parse(row: dict) -> tuple[str, str, int] | None:
    """(backbone, objective, seed) of a checkpoint row; None for an input-feature row."""
    if not row.get("checkpoint"):
        return None
    m = CHECKPOINT.search(row["checkpoint"])
    if m is None:
        raise ValueError(f"unexpected checkpoint name {row['checkpoint']}")
    objective = m["objective"]
    if "untrained" in row["checkpoint"].split("/")[-4]:
        objective = "untrained"
    return m["backbone"], objective, int(m["seed"])


def valsel(fits: dict, probes: list[str]) -> float:
    """Test score of the probe with the best validation score (ties: the first listed)."""
    best = max(range(len(probes)), key=lambda i: (fits[probes[i]]["val_acc"], -i))
    return 100 * fits[probes[best]]["test_acc"]


def bootstrap_d(models: np.ndarray, reference: np.ndarray) -> tuple[float, float, float]:
    """D = mean over objectives and indices of (model - reference), with a joint index bootstrap.

    ``models``: [objectives, indices]; ``reference``: [indices] (constant for a fixed row).
    """
    diff = models - reference[None, :]
    rng = np.random.default_rng(0)
    n = diff.shape[1]
    reps = np.array([diff[:, rng.integers(0, n, n)].mean() for _ in range(N_BOOT)])
    return float(diff.mean()), float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))


def favors(d: float, lo: float) -> bool:
    return d >= THRESHOLD and lo > 0


def write(root: Path, exp: str, rows: list[dict], verdict: list[str]) -> None:
    out = root / "analysis" / exp
    out.mkdir(parents=True, exist_ok=True)
    with (out / "cells.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (out / "verdict.txt").write_text("\n".join(verdict) + "\n")
    print("\n".join(verdict))


# ---------------------------------------------------------------------------- E9


def e9(root: Path, datasets: list[str] | None = None) -> None:
    probes = ["graphssl", "graphssl_alln", "liblinear"]
    rows, verdict = [], []
    favorable: dict[tuple[str, int, str], list[str]] = defaultdict(list)
    for dataset in datasets or E9_DATASETS:
        result = latest(root / "e9" / dataset)
        # scores[(val_mode, k)][(backbone, objective)][index] and refs[(val_mode, k)][name][index]
        scores: dict = defaultdict(lambda: defaultdict(dict))
        refs: dict = defaultdict(lambda: defaultdict(dict))
        for row in result["rows"]:
            key = parse(row)
            for fit in row["label_budgets"]:
                cell = (fit["val"], fit["k"])
                value = valsel(fit, probes)
                if key is None:
                    refs[cell][row["name"]][fit["draw"]] = value
                else:
                    backbone, objective, seed = key
                    assert fit["draw"] == seed, (row["name"], fit["draw"])
                    scores[cell][(backbone, objective)][seed] = value
        graph_reference = latest(root / "e9" / f"{dataset}_graph")
        for row in graph_reference["rows"]:
            backbone, objective, seed = parse(row)
            if objective != "untrained":
                raise ValueError(f"Expected a graph-calibrated untrained checkpoint: {row['name']}")
            for fit in row["label_budgets"]:
                assert fit["draw"] == seed
                scores[(fit["val"], fit["k"])][(backbone, "untrained_graph")][seed] = valsel(
                    fit, probes
                )
        for (mode, k), per_model in sorted(scores.items()):
            for backbone in BACKBONES:
                idx = common_seeds(per_model, backbone, 10)
                models = matrix(per_model, backbone, idx)
                for ref_name in (A2X, PCA, RAW, "untrained", "untrained_graph"):
                    if ref_name in ("untrained", "untrained_graph"):
                        ref = np.array([per_model[(backbone, ref_name)][i] for i in idx])
                    elif ref_name in refs[(mode, k)]:
                        ref = np.array([refs[(mode, k)][ref_name][i] for i in idx])
                    else:
                        continue
                    d, lo, hi = bootstrap_d(models, ref)
                    fav = favors(d, lo)
                    rows.append(
                        {
                            "dataset": dataset, "k": k, "val": mode, "backbone": backbone,
                            "n_index": len(idx),
                            "reference": ref_name, "D": round(d, 3), "lo": round(lo, 3),
                            "hi": round(hi, 3), "favors": fav,
                            "models_above_ref": int((models.mean(1) > ref.mean()).sum()),
                            "reference_mean": round(float(ref.mean()), 3),
                            "objectives_mean": round(float(models.mean()), 3),
                        }
                    )  # fmt: skip
                    if fav and mode == "standard" and backbone == "gcn":
                        favorable[(ref_name, k, mode)].append(dataset)
    budgets = [k for k in E9_BUDGETS if len(favorable[(A2X, k, "standard")]) >= 4]
    verdict.append(
        "E9 rule (GCN, valsel over ours / ours with every node's statistics / liblinear,"
    )
    verdict.append(
        "standard validation; a cell favors pretraining when D >= 1.0 with lower bound > 0):"
    )
    for k in E9_BUDGETS:
        verdict.append(
            f"  K = {k:2d}: graphs favoring pretraining over A^2X: "
            f"{len(favorable[(A2X, k, 'standard')])} of 7 {favorable[(A2X, k, 'standard')]}"
        )
    if not budgets:
        verdict.append(
            "VERDICT: no budget meets the prespecified 4-of-7 criterion; "
            "dataset-specific advantages remain (this is not an equivalence test)"
        )
    else:
        verdict.append(
            f"VERDICT: with K in {budgets} labels per class the average pretrained GCN exceeds "
            "A^2X on most graphs; C10 is stated for the standard budgets"
        )
        for k in budgets:
            n = len(favorable[(PCA, k, "standard")])
            what = "pretraining" if n >= 4 else "the dimension (PCA-256 of A^2X recovers it)"
            verdict.append(
                f"  attribution at K = {k}: {n} of 7 graphs still favor pretraining over PCA-256 "
                f"of A^2X -> the advantage is attributed to {what}"
            )
    write(root, "e9", rows, verdict)


# ---------------------------------------------------------------------------- E10


def split0_table(result: dict, probes: list[str]) -> tuple[dict, dict, dict]:
    """(models[(backbone, objective)][seed], inputs[name], input validation[name]) on split 0."""
    models: dict = defaultdict(dict)
    inputs, inputs_val = {}, {}
    for row in result["rows"]:
        fits = {p: row["protocols"][p]["fits"][0] for p in probes}
        key = parse(row)
        if key is None:
            inputs[row["name"]] = valsel(fits, probes)
            inputs_val[row["name"]] = max(100 * fits[p]["val_acc"] for p in probes)
        else:
            models[(key[0], key[1])][key[2]] = valsel(fits, probes)
    return models, inputs, inputs_val


def common_seeds(models: dict, backbone: str, expected: int) -> list[int]:
    """The seeds every objective of ``backbone`` has; a warning when they are not ``expected``."""
    sets = [set(models[(backbone, o)]) for o in OBJECTIVES]
    seeds = sorted(set.intersection(*sets))
    if len(seeds) != expected or any(len(x) != len(seeds) for x in sets):
        print(
            f"WARNING {backbone}: seeds {seeds} (expected {expected}), per objective "
            f"{[len(x) for x in sets]}"
        )
    return seeds


def matrix(models: dict, backbone: str, seeds: list[int]) -> np.ndarray:
    return np.array([[models[(backbone, o)][s] for s in seeds] for o in OBJECTIVES])


def e10(root: Path, datasets: list[str] | None = None) -> None:
    probes = ["graphssl", "liblinear"]
    rows, verdict = [], []
    q1, q2 = [], defaultdict(list)
    for dataset in datasets or E10_DATASETS:
        result = latest(root / "e10" / "probes" / dataset)
        models, inputs, inputs_val = split0_table(result, probes)
        r_star = max((RAW, A2X, CONCAT), key=lambda n: inputs_val[n])
        for backbone in BACKBONES:
            seeds = common_seeds(models, backbone, 10)
            m = matrix(models, backbone, seeds)
            for ref_name in dict.fromkeys((A2X, r_star, "untrained")):
                if ref_name == "untrained":
                    ref = np.array([models[(backbone, "untrained")][s] for s in seeds])
                else:
                    ref = np.full(len(seeds), inputs[ref_name])
                d, lo, hi = bootstrap_d(m, ref)
                fav = favors(d, lo)
                rows.append(
                    {
                        "dataset": dataset, "metric": result["metric"], "backbone": backbone,
                        "n_seeds": len(seeds),
                        "reference": ref_name, "is_r_star": ref_name == r_star, "D": round(d, 3),
                        "lo": round(lo, 3), "hi": round(hi, 3), "favors": fav,
                        "models_above_ref": int((m.mean(1) > ref.mean()).sum()),
                        "reference_mean": round(float(ref.mean()), 3),
                        "objectives_mean": round(float(m.mean()), 3),
                        "best_objective": OBJECTIVES[int(m.mean(1).argmax())],
                    }
                )  # fmt: skip
                if ref_name == A2X and backbone == "gcn" and fav:
                    q1.append(dataset)
                if ref_name == r_star and fav:
                    q2[backbone].append(dataset)
        verdict.append(
            f"{dataset} ({result['metric']}): R* = {r_star} "
            f"(validation {inputs_val[r_star]:.2f}, test {inputs[r_star]:.2f}); "
            + ", ".join(f"{n} {inputs[n]:.2f}" for n in (RAW, "propagated A^1X", A2X, CONCAT))
        )
    verdict.append(f"Q1 (GCN objectives vs A^2X): {len(q1)} of 3 graphs favor pretraining {q1}")
    verdict.append(
        "VERDICT Q1: C10 does not extend to heterophilous graphs"
        if len(q1) >= 2
        else "VERDICT Q1: the prespecified 2-of-3 reversal criterion is not met"
    )
    winners = [b for b in BACKBONES if len(q2[b]) >= 2]
    for b in BACKBONES:
        verdict.append(
            f"Q2 ({b} objectives vs R*): {len(q2[b])} of 3 graphs favor pretraining {q2[b]}"
        )
    verdict.append(
        f"VERDICT Q2: pretraining adds beyond the best parameter-free filter with {winners}"
        if winners
        else "VERDICT Q2: no backbone meets the prespecified 2-of-3 criterion against R*; "
        "positive differences below one point do not meet the rule"
    )
    write(root, "e10", rows, verdict)
    e10_report(root, datasets)


# ---------------------------------------------------------------------------- E11


def e11(root: Path, datasets: list[str] | None = None) -> None:
    probes = ["graphssl", "liblinear"]
    rows, verdict, favorable = [], [], []
    for dataset in datasets or E11_DATASETS:
        result = latest(root / "e11" / "probes" / dataset)
        models, inputs, inputs_val = split0_table(result, probes)
        # The rule's final seeds are 0-4; finals run before 26 Nov 20:00 HKT also have 5-9.
        models = defaultdict(
            dict, {k: {s: v for s, v in per.items() if s < 5} for k, per in models.items()}
        )
        seeds = common_seeds(models, "gcn", 5)
        m = matrix(models, "gcn", seeds)
        k_best = max(("propagated A^1X", A2X, "propagated A^3X"), key=lambda n: inputs_val[n])
        first_row = len(rows)
        for ref_name in dict.fromkeys((A2X, k_best)):
            ref = np.full(len(seeds), inputs[ref_name])
            d, lo, hi = bootstrap_d(m, ref)
            fav = favors(d, lo)
            rows.append(
                {
                    "dataset": dataset, "reference": ref_name, "rule": ref_name == A2X,
                    "D": round(d, 3), "lo": round(lo, 3), "hi": round(hi, 3), "favors": fav,
                    "objectives_above_ref": int((m.mean(1) > ref.mean()).sum()),
                    "reference_mean": round(float(ref.mean()), 3),
                    "objectives_mean": round(float(m.mean()), 3),
                }
            )  # fmt: skip
            if ref_name == A2X and fav:
                favorable.append(dataset)
        verdict.append(
            f"{dataset}: D_tuned = {rows[first_row]['D']:+.2f} [{rows[first_row]['lo']:+.2f}, {rows[first_row]['hi']:+.2f}] "
            f"vs A^2X {inputs[A2X]:.2f}; A^K X chosen on validation: {k_best}"
        )
    n = len(favorable)
    verdict.append(f"datasets favoring the tuned objectives over A^2X: {n} of 6 {favorable}")
    if n == 0:
        verdict.append("VERDICT: C10 holds under per-objective joint tuning")
    elif n <= 3:
        verdict.append(
            f"VERDICT: C10 stated for the shared protocol; tuned exceptions: {favorable}"
        )
    else:
        verdict.append(
            "VERDICT: C10 withdrawn as a general statement; kept for the shared protocol"
        )
    write(root, "e11", rows, verdict)
    e11_report(root, datasets)


# ------------------------------------------------------------- reported, no rule (E10, E11)


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def fixed_split_table(result: dict, probe: str = "graphssl") -> tuple[dict, dict]:
    """(models[(backbone, objective)][seed], inputs[name]): one probe, mean over the fixed splits."""
    models: dict = defaultdict(dict)
    inputs = {}
    for row in result["rows"]:
        splits = row.get("fixed_splits") or []
        if not splits:
            continue
        score = 100 * float(np.mean([s["protocols"][probe]["fits"][0]["test_acc"] for s in splits]))
        key = parse(row)
        if key is None:
            inputs[row["name"]] = score
        else:
            models[(key[0], key[1])][key[2]] = score
    return models, inputs


def e10_report(root: Path, datasets: list[str] | None = None) -> None:
    """What PLAN.md lists as reported without a rule: the gain over the untrained encoder per
    backbone with stored and graph statistics, the best objective per backbone, the ten fixed
    splits and the input rows. Writes ``analysis/e10/report.csv`` and ``inputs.csv``."""
    rows, input_rows = [], []
    for dataset in datasets or E10_DATASETS:
        running = latest(root / "e10" / "probes" / dataset)
        graph = latest(root / "e10" / "probes_graph" / dataset)
        tables = {
            ("stored", "valsel"): split0_table(running, ["graphssl", "liblinear"])[:2],
            ("stored", "graphssl"): split0_table(running, ["graphssl"])[:2],
            ("graph", "graphssl"): split0_table(graph, ["graphssl"])[:2],
            ("stored", "graphssl, 10 fixed splits"): fixed_split_table(running),
        }
        _, inputs, inputs_val = split0_table(running, ["graphssl", "liblinear"])
        r_star = max((RAW, A2X, CONCAT), key=lambda n: inputs_val[n])
        for name, value in inputs.items():
            input_rows.append(
                {
                    "dataset": dataset, "metric": running["metric"], "row": name,
                    "valsel": round(value, 3), "valsel_val": round(inputs_val[name], 3),
                    "graphssl": round(tables[("stored", "graphssl")][1][name], 3),
                    "graphssl_fixed_splits": round(
                        tables[("stored", "graphssl, 10 fixed splits")][1][name], 3
                    ),
                    "is_r_star": name == r_star,
                }
            )  # fmt: skip
        for (stats, probe), (models, refs) in tables.items():
            # Input rows have no normalization statistics: the graph-statistics file omits them.
            refs = refs or tables[("stored", "graphssl")][1]
            for backbone in BACKBONES:
                seeds = sorted(
                    set.intersection(*[set(models[(backbone, o)]) for o in OBJECTIVES])
                    & set(models[(backbone, "untrained")])
                )
                means = {
                    o: float(np.mean([models[(backbone, o)][s] for s in seeds])) for o in OBJECTIVES
                }
                untrained = float(np.mean([models[(backbone, "untrained")][s] for s in seeds]))
                trained = float(np.mean(list(means.values())))
                best = max(OBJECTIVES, key=lambda o: means[o])
                rows.append(
                    {
                        "dataset": dataset, "metric": running["metric"], "backbone": backbone,
                        "statistics": stats, "probe": probe, "n_seeds": len(seeds),
                        "untrained": round(untrained, 3), "trained_mean": round(trained, 3),
                        "trained_min": round(min(means.values()), 3),
                        "trained_max": round(max(means.values()), 3),
                        "gain": round(trained - untrained, 3), "best_objective": best,
                        "r_star": r_star, "D_r_star": round(trained - refs[r_star], 3),
                        "D_A2X": round(trained - refs[A2X], 3),
                        "objectives_above_r_star": sum(v > refs[r_star] for v in means.values()),
                    }
                )  # fmt: skip
    write_rows(root / "analysis" / "e10" / "report.csv", rows)
    write_rows(root / "analysis" / "e10" / "inputs.csv", input_rows)


def e11_report(root: Path, datasets: list[str] | None = None) -> None:
    """What PLAN.md lists as reported without a rule: each tuned objective against A^2X, the
    selected configurations, and the lift over the shared protocol (c00 at seed 100, the same
    device, our probe; and E1's ten-seed mean, another device for some datasets). Writes
    ``analysis/e11/report.csv``."""
    shared = {}
    with (root / "analysis" / "e6" / "cells.csv").open() as f:
        for r in csv.DictReader(f):
            if r["backbone"] == "gcn" and r["probe"] == "valsel":
                shared[(r["dataset"], r["method"])] = float(r["mean"])
    rows = []
    for dataset in datasets or E11_DATASETS:
        result = latest(root / "e11" / "probes" / dataset)
        models, inputs, _ = split0_table(result, ["graphssl", "liblinear"])
        default, _, _ = split0_table(result, ["graphssl"])
        for objective in OBJECTIVES:
            selection = json.loads(
                (root / "e11" / "selection" / dataset / f"{objective}.json").read_text()
            )
            config = selection["config"]
            per_seed: dict = {}
            for path in sorted((root / "e11" / "final" / dataset / objective).glob("*/*.json")):
                final = json.loads(path.read_text())
                device = final["provenance"].get("device", "")
                per_seed.update({s["seed"]: s for s in final["per_seed"] if s["seed"] < 5})
            c00 = [
                s["test_acc_linear"]
                for path in (root / "e11" / "search" / dataset / objective / "c00").glob("*/*.json")
                for s in json.loads(path.read_text())["per_seed"]
                if s["seed"] == 100
            ]
            seeds = [s for s in sorted(models[("gcn", objective)]) if s < 5]
            tuned = float(np.mean([models[("gcn", objective)][s] for s in seeds]))
            tuned_default = float(np.mean([default[("gcn", objective)][s] for s in seeds]))
            rows.append(
                {
                    "dataset": dataset, "objective": objective, "selected": selection["selected"],
                    "hidden": config["hidden"], "layers": config["layers"],
                    "norm": config["set"].get("encoder.norm_type", ""),
                    "dropout": config["set"].get("encoder.drop", ""),
                    "lr": config["lr"], "weight_decay": config["weight_decay"],
                    "steps": config["epochs"], "device": device, "n_seeds": len(seeds),
                    "run_seeds": len(per_seed), "tuned": round(tuned, 3),
                    "tuned_default_probe": round(tuned_default, 3), "A2X": round(inputs[A2X], 3),
                    "D": round(tuned - inputs[A2X], 3),
                    "shared_e1": shared.get((dataset, objective), ""),
                    "c00_seed100_default_probe": round(100 * c00[0], 3) if c00 else "",
                    "lift_over_c00_default_probe": round(tuned_default - 100 * c00[0], 3) if c00 else "",
                }
            )  # fmt: skip
    write_rows(root / "analysis" / "e11" / "report.csv", rows)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("experiment", choices=["e9", "e10", "e11"])
    p.add_argument("--root", default="benchmarks/paper", type=Path)
    p.add_argument("--datasets", nargs="+", default=None, help="a subset (checks only)")
    a = p.parse_args()
    {"e9": e9, "e10": e10, "e11": e11}[a.experiment](a.root, a.datasets)


if __name__ == "__main__":
    main()
