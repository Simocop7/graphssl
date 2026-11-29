"""Retrospective validation-selected E11 pipeline and existing split sensitivity.

Original analyses and decision rules are not modified. See
benchmarks/paper/EXPLORATORY_ATTRIBUTION.md for the selection rule and scope.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent / "paper"
OUT = ROOT / "analysis/attribution"
METHODS = ["dgi", "graphcl", "bgrl", "afgrl", "vicreg", "barlow_twins", "graphdino", "graphmae"]
DATASETS = ["Cora", "CiteSeer", "PubMed", "AmazonComputers", "AmazonPhoto", "CoauthorCS"]
SOURCES = {}


def read(path):
    content = path.read_bytes()
    SOURCES[str(path.relative_to(ROOT))] = hashlib.sha256(content).hexdigest()
    return json.loads(content)


def score(row, protocols=("graphssl", "liblinear")):
    candidates = [row["protocols"][p] for p in protocols]
    vals = [np.mean([f["val_acc"] for f in p["fits"]]) for p in candidates]
    chosen = int(np.argmax(vals))  # documented protocol order breaks ties
    fits = candidates[chosen]["fits"]
    return 100 * np.mean([f["test_acc"] for f in fits]), 100 * vals[chosen], protocols[chosen]


def key(row):
    if row["checkpoint"] is None:
        return row["name"]
    p = Path(row["checkpoint"])
    method, seed = p.stem.rsplit("_seed", 1)
    if "untrained" in p.parts[-4]:
        method = "untrained"
    return p.parent.name, method, int(seed)


def load_rows(dataset, roots):
    paths = sorted(
        [p for root in roots for p in (ROOT / root / dataset).glob("probes__*.json")],
        key=lambda p: p.name,
    )
    rows = {}
    for path in paths:
        for row in read(path)["rows"]:
            rows[key(row)] = row
    return rows


def interval(values):
    values = np.asarray(values)
    idx = np.random.default_rng(20261129).integers(len(values), size=(10000, len(values)))
    return np.quantile(values[idx].mean(axis=1), [0.025, 0.975])


def select_objectives():
    """Read only search-stage data; final seed files are inaccessible to this function."""
    selections, candidates = {}, []
    for ds in DATASETS:
        for method in METHODS:
            runs = {}
            for path in sorted((ROOT / "e11/search" / ds / method).glob("*/*/*.json")):
                cid = path.parents[1].name
                runs.setdefault(cid, {}).update({r["seed"]: r for r in read(path)["per_seed"]})
            assert len(runs) == 17
            top = sorted(runs, key=lambda c: (-runs[c][100]["val_acc_linear"], c))[:3]
            means = {
                c: np.mean([runs[c][s]["val_acc_linear"] for s in [100, 101, 102]]) for c in top
            }
            chosen = min(means, key=lambda c: (-means[c], c))
            archived = read(ROOT / "e11/selection" / ds / f"{method}.json")
            assert chosen == archived["selected"]
            candidates.append(
                {
                    "dataset": ds,
                    "method": method,
                    "config": chosen,
                    "search_val": 100 * means[chosen],
                }
            )
        eligible = [r for r in candidates if r["dataset"] == ds]
        selections[ds] = min(eligible, key=lambda r: (-r["search_val"], r["method"]))
    # Freeze the choices before accessing final-seed probe records.
    (OUT / "objective_selection.json").write_text(json.dumps(selections, indent=2) + "\n")
    pd.DataFrame(candidates).to_csv(OUT / "search_candidates.csv", index=False)
    return selections


def selected_pipeline(selections):
    summaries, seeds = [], []
    for ds, chosen in selections.items():
        rows = load_rows(ds, ["e11/probes"])
        reference, _, ref_probe = score(rows["propagated A^2X"])
        scores = {m: np.array([score(rows[("gcn", m, s)])[0] for s in range(5)]) for m in METHODS}
        values = scores[chosen["method"]]
        oracle = min(METHODS, key=lambda m: (-scores[m].mean(), m))
        lo, hi = interval(values - reference)
        summaries.append(
            {
                **chosen,
                "reference": reference,
                "reference_probe": ref_probe,
                "selected_test": values.mean(),
                "D": values.mean() - reference,
                "lo": lo,
                "hi": hi,
                "objective_mean": np.mean(list(scores.values())),
                "oracle_method": oracle,
                "oracle_test": scores[oracle].mean(),
            }
        )
        for seed, value in enumerate(values):
            test, val, probe = score(rows[("gcn", chosen["method"], seed)])
            seeds.append(
                {
                    "dataset": ds,
                    "method": chosen["method"],
                    "config": chosen["config"],
                    "seed": seed,
                    "test": test,
                    "val": val,
                    "probe": probe,
                    "reference": reference,
                    "D": value - reference,
                }
            )
    pd.DataFrame(summaries).to_csv(OUT / "selected_pipeline.csv", index=False)
    pd.DataFrame(seeds).to_csv(OUT / "selected_pipeline_seeds.csv", index=False)
    print(
        pd.DataFrame(summaries)[
            ["dataset", "method", "config", "selected_test", "D", "lo", "hi"]
        ].to_string(index=False)
    )


def split_sensitivity():
    output = []
    for ds in DATASETS + ["WikiCS", "arxiv-year"]:
        rows = load_rows(ds, ["probes", "e6/probes"])
        reference = rows["propagated A^2X"]
        for split in reference.get("random_splits", []):
            sid = split["split_seed"]
            ref = score(split, ("graphssl",))[0]
            objectives = []
            for method in METHODS:
                per_seed = []
                for k, r in rows.items():
                    if not isinstance(k, tuple) or k[:2] != ("gcn", method):
                        continue
                    matched = [s for s in r.get("random_splits", []) if s["split_seed"] == sid]
                    if matched:
                        per_seed.append(score(matched[0], ("graphssl",))[0])
                assert per_seed, (ds, method, sid)
                objectives.append(np.mean(per_seed))
            output.append(
                {
                    "dataset": ds,
                    "split": sid,
                    "reference": ref,
                    "objective_mean": np.mean(objectives),
                    "D": np.mean(objectives) - ref,
                }
            )
    pd.DataFrame(output).to_csv(OUT / "split_sensitivity.csv", index=False)

    heterophily = []
    for ds in ["RomanEmpire", "AmazonRatings", "Minesweeper"]:
        rows = load_rows(ds, ["e10/probes"])
        choices = ["raw features", "propagated A^2X", "concat X..A^2X"]
        reference = max(choices, key=lambda k: score(rows[k])[1])
        for sid in range(10):
            fixed = next(s for s in rows[reference]["fixed_splits"] if s["split"] == sid)
            ref = score(fixed, ("graphssl",))[0]
            for backbone in ["gcn", "gin", "transformer"]:
                values = []
                for m in METHODS:
                    for seed in range(10):
                        splits = rows[(backbone, m, seed)]["fixed_splits"]
                        row = next(s for s in splits if s["split"] == sid)
                        values.append(score(row, ("graphssl",))[0])
                heterophily.append(
                    {
                        "dataset": ds,
                        "split": sid,
                        "backbone": backbone,
                        "reference_family_from_split0": reference,
                        "reference": ref,
                        "objective_mean": np.mean(values),
                        "D": np.mean(values) - ref,
                    }
                )
    pd.DataFrame(heterophily).to_csv(OUT / "heterophily_split_sensitivity.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    selected_pipeline(select_objectives())
    split_sensitivity()
    (OUT / "sources.json").write_text(json.dumps(SOURCES, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
