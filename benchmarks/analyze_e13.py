"""E13: the comparison with Â²X on ten random 10/10/80 splits, under the better-on-validation probe.

The rule is in benchmarks/paper/PLAN.md ("E13"), committed before any E13 score. The scores come from

    compare_probes.py --dataset <D> --protocols graphssl liblinear --random-splits 10 \
        --split-protocols graphssl liblinear --raw-features --propagated 2 \
        --checkpoints <the GCN models of E1 and their untrained encoders>

written to benchmarks/paper/e13/probes/<dataset>/. Per split and representation the probe with the
higher validation accuracy is used (ties: ours, the first in protocol order), as everywhere else.

    D_s = mean over the eight objectives of (mean over seeds of their test accuracy on split s)
          - test accuracy of Â²X on split s
    D   = mean over the ten splits of D_s

95% interval: 2,000 draws (numpy default_rng(0)); each draw resamples the ten split indices and,
independently, the ten seed indices (all objectives of a seed stay together). A graph favors
pretraining when D >= 1.0 and the lower bound > 0. Verdict over the seven graphs (the six main
ones and WikiCS): none / 1-3 / 4 or more.

--check-existing applies the same code, with our probe only, to the archived random splits
(probes/ and e6/probes/) and asserts that it reproduces analysis/attribution/split_sensitivity.csv.

Writes analysis/e13/{splits.csv, cells.csv, results.json, summary.md}.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent / "paper"
OUT = ROOT / "analysis" / "e13"
GRAPHS = ["Cora", "CiteSeer", "PubMed", "AmazonComputers", "AmazonPhoto", "CoauthorCS", "WikiCS"]
METHODS = ["dgi", "graphcl", "bgrl", "afgrl", "vicreg", "barlow_twins", "graphdino", "graphmae"]
SEEDS = list(range(10))
SPLITS = list(range(10))
MARGIN = 1.0
N_BOOT = 2000
VALSEL = ("graphssl", "liblinear")
ROOTS = ["e13/probes"]
SOURCES: dict[str, str] = {}


def read(path: Path) -> dict:
    content = path.read_bytes()
    SOURCES[str(path.relative_to(ROOT))] = hashlib.sha256(content).hexdigest()
    return json.loads(content)


def score(entry: dict, protocols: tuple[str, ...]) -> tuple[float, str]:
    """Test accuracy (%) of the protocol with the best mean validation accuracy (ties: first)."""
    candidates = [entry["protocols"][p] for p in protocols]
    vals = [np.mean([f["val_acc"] for f in c["fits"]]) for c in candidates]
    chosen = int(np.argmax(vals))
    return 100 * float(np.mean([f["test_acc"] for f in candidates[chosen]["fits"]])), protocols[
        chosen
    ]


def key(row: dict):
    if row["checkpoint"] is None:
        return row["name"]
    p = Path(row["checkpoint"])
    method, seed = p.stem.rsplit("_seed", 1)
    if "untrained" in p.parts[-4]:
        method = "untrained"
    return p.parent.name, method, int(seed)


def load_rows(dataset: str, roots: list[str]) -> dict:
    paths = sorted(
        [p for root in roots for p in (ROOT / root / dataset).glob("probes__*.json")],
        key=lambda p: p.name,
    )
    if not paths:
        raise FileNotFoundError(f"no probe file for {dataset} under {roots}")
    rows = {}
    for path in paths:
        doc = read(path)
        if path.relative_to(ROOT).parts[0] == "e13":  # new scores only: from a clean tree
            assert not doc["provenance"]["git"]["dirty"], path
        for row in doc["rows"]:
            rows[key(row)] = row
    return rows


def by_split(row: dict, protocols: tuple[str, ...]) -> dict[int, float]:
    return {s["split_seed"]: score(s, protocols)[0] for s in row.get("random_splits", [])}


def arrays(dataset: str, roots: list[str], protocols: tuple[str, ...]):
    """A[s], X[s], T[m, k, s], U[k, s] (test accuracy, %) and, if scored, the standard split."""
    rows = load_rows(dataset, roots)
    a = by_split(rows["propagated A^2X"], protocols)
    x = by_split(rows["raw features"], protocols) if "raw features" in rows else {}
    t = np.full((len(METHODS), len(SEEDS), len(SPLITS)), np.nan)
    u = np.full((len(SEEDS), len(SPLITS)), np.nan)
    for i, m in enumerate(METHODS):
        for k in SEEDS:
            got = by_split(rows[("gcn", m, k)], protocols)
            t[i, k] = [got[s] for s in SPLITS]
    for k in SEEDS:
        row = rows.get(("gcn", "untrained", k))
        if row is not None:
            got = by_split(row, protocols)
            u[k] = [got[s] for s in SPLITS]
    assert sorted(a) == SPLITS and not np.isnan(t).any(), dataset
    standard = None
    if all(p in rows["propagated A^2X"].get("protocols", {}) for p in protocols):
        standard = {
            "A2X": score(rows["propagated A^2X"], protocols)[0],
            "gcn_mean": float(
                np.mean(
                    [
                        np.mean([score(rows[("gcn", m, k)], protocols)[0] for k in SEEDS])
                        for m in METHODS
                    ]
                )
            ),
        }
    choice = {
        "A2X": [s["split_seed"] for s in rows["propagated A^2X"]["random_splits"]
                if score(s, protocols)[1] == "liblinear"],
    }  # fmt: skip
    return np.array([a[s] for s in SPLITS]), x, t, u, standard, choice


def d_value(t: np.ndarray, a: np.ndarray, splits=None, seeds=None) -> float:
    splits = np.arange(len(SPLITS)) if splits is None else splits
    seeds = np.arange(len(SEEDS)) if seeds is None else seeds
    objective_means = t[:, seeds][:, :, splits].mean(axis=1)  # [method, split]
    return float((objective_means.mean(axis=0) - a[splits]).mean())


def bootstrap(t: np.ndarray, a: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(N_BOOT):
        splits = rng.integers(0, len(SPLITS), len(SPLITS))
        seeds = rng.integers(0, len(SEEDS), len(SEEDS))
        draws.append(d_value(t, a, splits, seeds))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(lo), float(hi)


def check_existing() -> None:
    """Same code, our probe only, archived splits: must equal split_sensitivity.csv."""
    old = pd.read_csv(ROOT / "analysis/attribution/split_sensitivity.csv")
    for dataset in GRAPHS:
        a, _, t, _, _, _ = arrays(dataset, ["probes", "e6/probes"], ("graphssl",))
        per_split = t.mean(axis=1).mean(axis=0) - a
        ref = old[old.dataset == dataset].set_index("split").loc[SPLITS, "D"].to_numpy()
        assert np.allclose(per_split, ref, atol=1e-9), (dataset, per_split, ref)
        print(f"{dataset:16s} reproduces split_sensitivity.csv (mean D {per_split.mean():+.2f})")


def analyze() -> dict:
    split_rows, cells = [], []
    for dataset in GRAPHS:
        a, x, t, u, standard, choice = arrays(dataset, ROOTS, VALSEL)
        objective = t.mean(axis=1)  # [method, split]
        for s in SPLITS:
            split_rows.append(
                {
                    "dataset": dataset,
                    "split": s,
                    "A2X": a[s],
                    "X": x.get(s, np.nan),
                    "gcn_mean": objective[:, s].mean(),
                    "untrained": np.nanmean(u[:, s]) if not np.isnan(u[:, s]).all() else np.nan,
                    "D": objective[:, s].mean() - a[s],
                }
            )
        d = d_value(t, a)
        lo, hi = bootstrap(t, a)
        alone = {}
        for p in VALSEL:
            ap, _, tp, _, _, _ = arrays(dataset, ROOTS, (p,))
            alone[p] = d_value(tp, ap)
        cells.append(
            {
                "dataset": dataset,
                "D": d,
                "lo": lo,
                "hi": hi,
                "favors": bool(d >= MARGIN and lo > 0),
                "splits_D_positive": int(sum(r["D"] > 0 for r in split_rows[-len(SPLITS) :])),
                "A2X": float(a.mean()),
                "gcn_mean": float(t.mean()),
                "gain": float((t.mean(axis=0) - u).mean()) if not np.isnan(u).any() else None,
                "D_ours_alone": alone.get("graphssl"),
                "D_liblinear_alone": alone.get("liblinear"),
                "A2X_liblinear_splits": len(choice["A2X"]),
                "standard_split": standard,
            }
        )
    n = sum(c["favors"] for c in cells)
    if n == 0:
        verdict = "none: the comparison holds on random splits under the same probe rule"
    elif n <= 3:
        verdict = (
            "1-3: stated for the standard splits; graphs where random splits favor pretraining "
            "named in the abstract and Section 3"
        )
    else:
        verdict = "4 or more: the comparison holds for the standard splits only"
    return {"cells": cells, "splits": split_rows, "n_favor": n, "verdict": verdict}


def write(result: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result["splits"]).to_csv(OUT / "splits.csv", index=False)
    cells = pd.DataFrame([{k: v for k, v in c.items() if k != "standard_split"}
                          for c in result["cells"]])  # fmt: skip
    cells.to_csv(OUT / "cells.csv", index=False)
    (OUT / "results.json").write_text(
        json.dumps({**result, "sources": SOURCES}, indent=1, default=float) + "\n"
    )
    lines = [
        "# E13: random 10/10/80 splits, better-on-validation probe",
        "",
        "| Graph | D | 95% interval | favors | splits with D > 0 | D, ours alone | D, liblinear alone | gain |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in result["cells"]:
        gain = "" if c["gain"] is None else f"{c['gain']:+.2f}"
        ours = "" if c["D_ours_alone"] is None else f"{c['D_ours_alone']:+.2f}"
        lib = "" if c["D_liblinear_alone"] is None else f"{c['D_liblinear_alone']:+.2f}"
        lines.append(
            f"| {c['dataset']} | {c['D']:+.2f} | [{c['lo']:+.2f}, {c['hi']:+.2f}] | "
            f"{'yes' if c['favors'] else 'no'} | {c['splits_D_positive']}/10 | "
            f"{ours} | {lib} | {gain} |"
        )
    lines += [
        "",
        f"Graphs favoring pretraining: {result['n_favor']} of 7. Verdict: {result['verdict']}.",
    ]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check-existing", action="store_true")
    args = parser.parse_args()
    if args.check_existing:
        check_existing()
        return
    write(analyze())


if __name__ == "__main__":
    main()
