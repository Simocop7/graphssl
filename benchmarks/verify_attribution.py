"""Independent numerical checks for the retrospective manuscript additions."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

P = Path("benchmarks/paper")
A = P / "analysis/attribution"
checks = 0


def check(ok):
    global checks
    assert ok
    checks += 1


def read(p):
    return json.loads(p.read_text())


def score(protocols):
    choices = [protocols[k]["fits"] for k in ["graphssl", "liblinear"] if k in protocols]
    chosen = max(choices, key=lambda f: np.mean([v["val_acc"] for v in f]))
    return 100 * np.mean([v["test_acc"] for v in chosen])


selected = list(csv.DictReader((A / "selected_pipeline.csv").open()))
for row in selected:
    ds = row["dataset"]
    candidates = {}
    for p in (P / "e11/selection" / ds).glob("*.json"):
        d = read(p)
        candidates[p.stem] = d["stage2_mean_val"][d["selected"]]
    winner = min(candidates, key=lambda m: (-candidates[m], m))
    check(winner == row["method"])
    data = read(sorted((P / "e11/probes" / ds).glob("probes__*.json"))[-1])
    fixed = score(next(r for r in data["rows"] if r["name"] == "propagated A^2X")["protocols"])
    values = []
    for seed in range(5):
        r = next(r for r in data["rows"] if r["name"] == f"gcn/{winner}_seed{seed}")
        values.append(score(r["protocols"]) - fixed)
    draws = np.random.default_rng(20261129).choice(values, size=(10000, 5)).mean(axis=1)
    actual = [np.mean(values), *np.quantile(draws, [0.025, 0.975])]
    check(np.allclose(actual, [float(row[k]) for k in ["D", "lo", "hi"]], atol=1e-8))

summary = list(csv.DictReader((A / "scale_summary.csv").open()))
source_hash = hashlib.sha256((P / "attribution/scale/executed_source.txt").read_bytes()).hexdigest()
for row in summary:
    by_method = {}
    for path in (P / "attribution/scale").glob("*.json"):
        d = read(path)
        check(d["provenance"]["script_sha256"] == source_hash)
        condition = next(r for r in d["rows"] if r["condition"] == row["condition"])
        fits = condition["protocols"][row["protocol"]]["fits"]
        by_method.setdefault(d["method"], []).append(100 * np.mean([f["test_acc"] for f in fits]))
    u = np.mean(by_method.pop("untrained"))
    t = np.mean([np.mean(v) for v in by_method.values()])
    check(np.allclose([u, t, t - u], [float(row[k]) for k in ["U", "T", "G"]], atol=1e-8))

families = list(csv.DictReader((A / "fixed_family.csv").open()))
for row in families:
    ds = row["dataset"]
    if ds in ["RomanEmpire", "AmazonRatings", "Minesweeper"]:
        data = read(sorted((P / "e10/probes" / ds).glob("probes__*.json"))[-1])
    else:
        data = read(P / "attribution/fixed_family" / f"{ds}.json")
    order = ["raw features", "propagated A^1X", "propagated A^2X", "concat X..A^2X"]
    candidates = []
    for name in order:
        r = next(r for r in data["rows"] if r["name"] == name)
        for protocol in ["graphssl", "liblinear"]:
            if protocol in r["protocols"]:
                f = r["protocols"][protocol]["fits"][0]
                candidates.append((name, protocol, f["val_acc"], 100 * f["test_acc"]))
    best = max(candidates, key=lambda c: c[2])
    check(best[0] == row["family"] and best[1] == row["probe"])
    check(abs(best[3] - float(row["test"])) < 1e-8)

for row in csv.DictReader((A / "tuned_replay.csv").open()):
    records = [
        read(p) for p in (P / "attribution/tuned_replay").glob(row["dataset"] + "_seed*.json")
    ]
    check(len(records) == 5 and all(r["replay_control_exact"] for r in records))
    gains = [score(r["rows"]["trained"]) - score(r["rows"]["untrained_replayed"]) for r in records]
    check(abs(np.mean(gains) - float(row["G"])) < 1e-8)

check(
    sum(
        float(r["selected_test"])
        > float(next(f for f in families if f["dataset"] == r["dataset"])["test"])
        for r in selected
    )
    == 2
)
print(f"{checks} retrospective numerical/provenance checks passed")
