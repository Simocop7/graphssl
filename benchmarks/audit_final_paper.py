"""Independently audit E9--E11 data coverage, selection and bootstrap contrasts.

This script reads raw JSONs and the saved CSVs without importing their analysis code.
It checks the final five-seed restriction, all 48 validation-only search selections,
the full E10 grid and all E9 seed--draw contrasts, including reported sensitivity rows.
Run from the repository root: python benchmarks/audit_final_paper.py
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("benchmarks/paper")
OBJECTIVES = ["dgi", "graphcl", "bgrl", "afgrl", "vicreg", "barlow_twins", "graphdino", "graphmae"]
BACKBONES = ["gcn", "gin", "transformer"]
SIX = ["Cora", "CiteSeer", "PubMed", "AmazonComputers", "AmazonPhoto", "CoauthorCS"]
PROBES = ["graphssl", "liblinear"]
A2X = "propagated A^2X"
CONCAT = "concat X..A^2X"
CHECKS = []


def check(name, condition):
    CHECKS.append({"check": name, "ok": bool(condition)})
    if not condition:
        raise AssertionError(name)


def read(path):
    return json.loads(path.read_text())


def latest(directory):
    return read(sorted(directory.glob("probes__*.json"))[-1])


def key(row):
    if not row.get("checkpoint"):
        return row["name"]
    path = Path(row["checkpoint"])
    method, seed = path.stem.rsplit("_seed", 1)
    if "untrained" in path.parts[-4]:
        method = "untrained"
    return path.parts[-2], method, int(seed)


def selected(fits, protocols):
    vals = [fits[p]["val_acc"] for p in protocols]
    tests = [fits[p]["test_acc"] for p in protocols]
    check("finite scores", np.isfinite(vals + tests).all())
    i = max(range(len(protocols)), key=lambda i: (vals[i], -i))
    return 100 * tests[i], 100 * vals[i]


def table(data):
    result = {}
    for row in data["rows"]:
        k = key(row)
        check(f"unique row {data['dataset']} {k}", k not in result)
        result[k] = selected({p: row["protocols"][p]["fits"][0] for p in PROBES}, PROBES)
    return result


def bootstrap(values):
    # Averaging objectives first is algebraically equivalent to resampling whole seed columns.
    per_index = np.asarray(values).mean(axis=0)
    indices = np.random.default_rng(0).integers(len(per_index), size=(2000, len(per_index)))
    samples = per_index[indices].mean(axis=1)
    return np.r_[per_index.mean(), np.quantile(samples, [0.025, 0.975])]


def csv_rows(exp):
    return list(csv.DictReader((ROOT / "analysis" / exp / "cells.csv").open()))


def compare(name, observed, saved):
    target = [float(saved[c]) for c in ["D", "lo", "hi"]]
    check(name, np.allclose(observed, target, atol=0.000501, rtol=0))
    check(name + " decision", (observed[0] >= 1 and observed[1] > 0) == (saved["favors"] == "True"))


def grid(t, backbones, seeds, untrained):
    for b in backbones:
        for m in OBJECTIVES + (["untrained"] if untrained else []):
            actual = {k[2] for k in t if isinstance(k, tuple) and k[:2] == (b, m)}
            check(f"complete {b}/{m}", actual == set(seeds))


def runs(directory):
    result = {}
    for path in sorted(directory.glob("*/*.json")):
        for r in read(path)["per_seed"]:
            check(f"unique run {path.parent.parent} seed {r['seed']}", r["seed"] not in result)
            result[r["seed"]] = r
    return result


def audit_e11():
    configs = read(ROOT / "e11/configs.json")
    saved = csv_rows("e11")
    for ds in SIX:
        data = latest(ROOT / "e11/probes" / ds)
        check(f"{ds} accuracy metric", data["metric"] == "acc")
        t = table(data)
        # Cora was scored before the documented 0--9 -> 0--4 correction.
        # Audit the rule's final sample, retaining the raw records unchanged.
        t = {k: v for k, v in t.items() if not isinstance(k, tuple) or k[2] < 5}
        grid(t, ["gcn"], range(5), False)
        for m in OBJECTIVES:
            cfg = configs[m]
            check(f"{ds}/{m} 17 configurations", len(cfg) == 17 and "c00" in cfg)
            candidates = {c: runs(ROOT / "e11/search" / ds / m / c) for c in cfg}
            stage1 = {c: r[100]["val_acc_linear"] for c, r in candidates.items()}
            top = sorted(stage1, key=lambda c: (-stage1[c], c))[:3]
            stage2 = {
                c: np.mean([candidates[c][s]["val_acc_linear"] for s in (100, 101, 102)])
                for c in top
            }
            winner = min(top, key=lambda c: (-stage2[c], c))
            selection = read(ROOT / "e11/selection" / ds / f"{m}.json")
            check(f"{ds}/{m} validation-only selection", winner == selection["selected"])
            check(f"{ds}/{m} selected configuration", cfg[winner] == selection["config"])
            final = runs(ROOT / "e11/final" / ds / m)
            check(f"{ds}/{m} five final seeds present", set(range(5)) <= final.keys())
        scores = np.array([[t[("gcn", m, s)][0] for s in range(5)] for m in OBJECTIVES])
        for row in [r for r in saved if r["dataset"] == ds]:
            compare(f"E11 {ds}/{row['reference']}", bootstrap(scores - t[row["reference"]][0]), row)


def audit_e10():
    saved = csv_rows("e10")
    for ds in ["RomanEmpire", "AmazonRatings", "Minesweeper"]:
        data = latest(ROOT / "e10/probes" / ds)
        expected_metric = "roc_auc" if ds == "Minesweeper" else "acc"
        check(f"E10 {ds} metric", data["metric"] == expected_metric)
        t = table(data)
        grid(t, BACKBONES, range(10), True)
        reference = max(["raw features", A2X, CONCAT], key=lambda name: t[name][1])
        for row in [r for r in saved if r["dataset"] == ds]:
            b, ref = row["backbone"], row["reference"]
            scores = np.array([[t[(b, m, s)][0] for s in range(10)] for m in OBJECTIVES])
            baseline = (
                [t[(b, "untrained", s)][0] for s in range(10)] if ref == "untrained" else t[ref][0]
            )
            compare(f"E10 {ds}/{b}/{ref}", bootstrap(scores - baseline), row)
            check(f"E10 {ds} R* selection", (row["is_r_star"] == "True") == (ref == reference))
        for row in data["rows"]:
            check(
                f"E10 {ds} ten fixed splits {key(row)}",
                {r["split"] for r in row["fixed_splits"]} == set(range(10)),
            )


def audit_e9():
    saved = csv_rows("e9")
    protocols = ["graphssl", "graphssl_alln", "liblinear"]
    for ds in [*SIX, "WikiCS"]:
        t = {}
        for graph_stats in (False, True):
            data = latest(ROOT / "e9" / (ds + "_graph" if graph_stats else ds))
            for row in data["rows"]:
                k = key(row)
                if graph_stats and isinstance(k, tuple):
                    k = k[0], "untrained_graph", k[2]
                for fit in row["label_budgets"]:
                    draw = fit["draw"]
                    if isinstance(k, tuple):
                        check(f"E9 {ds} paired seed/draw", k[2] == draw)
                    index = fit["val"], fit["k"], k, draw
                    check(f"E9 {ds} unique fit {index}", index not in t)
                    t[index] = selected(fit, protocols)[0]
        for row in [r for r in saved if r["dataset"] == ds]:
            mode, k, b = row["val"], int(row["k"]), row["backbone"]
            scores = np.array([[t[(mode, k, (b, m, s), s)] for s in range(10)] for m in OBJECTIVES])
            ref = row["reference"]
            baseline = np.array(
                [
                    t[(mode, k, (b, ref, s) if ref.startswith("untrained") else ref, s)]
                    for s in range(10)
                ]
            )
            compare(f"E9 {ds}/{k}/{mode}/{b}/{ref}", bootstrap(scores - baseline), row)


def main():
    audit_e11()
    audit_e10()
    audit_e9()
    counts = defaultdict(int)
    for c in CHECKS:
        counts["passed" if c["ok"] else "failed"] += 1
    out = ROOT / "analysis/final_audit.json"
    out.write_text(
        json.dumps(
            {
                "summary": dict(counts),
                "scope": "Raw E9--E11 coverage, validation selection and all saved contrasts",
                "selection_groups": 48,
                "contrasts": sum(len(csv_rows(e)) for e in ("e9", "e10", "e11")),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"{counts['passed']} checks passed; {counts['failed']} failed. Wrote {out}")


if __name__ == "__main__":
    main()
