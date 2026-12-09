"""How exact validation ties of the best-on-validation probe were broken, and what it changes.

The rules of E6 and E9 to E13 choose, per representation, the probe with the higher validation
accuracy, ties going to our probe (to the first listed in E9). Our probe records its validation
accuracy in single precision and liblinear in double, so when both classify the same validation
nodes correctly the stored values differ by rounding (gaps below 1e-5 points; a real difference is
at least one validation node, 3e-3 points on the largest validation set) and the analyses, which
compare the stored values, gave some ties to liblinear. This script reruns the analyses with the
ties resolved as the rules say (a gap below 1e-4 points is a tie) and records the largest change of
D and whether a verdict changes (E13 once all of its graphs are scored). E6 is checked
independently in verify_claims.py.

    python benchmarks/valsel_ties.py

Output: benchmarks/paper/analysis/ties/summary.json and summary.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import analyze_c10_edges as c10  # noqa: E402
import analyze_e13 as e13  # noqa: E402
import e12_published as e12  # noqa: E402

ROOT = HERE / "paper"
OUT = ROOT / "analysis" / "ties"
TIE = 1e-4  # points


def valsel_as_written(fits: dict, probes: list[str]) -> float:
    """analyze_c10_edges.valsel with ties (gap below TIE points) going to the first listed."""
    vals = [100 * fits[p]["val_acc"] for p in probes]
    best = 0
    for i in range(1, len(probes)):
        if vals[i] > vals[best] + TIE:
            best = i
    return 100 * fits[probes[best]]["test_acc"]


def run_c10(selection) -> dict:
    store: dict = {}
    c10.valsel = selection
    c10.write = lambda root, exp, rows, verdict: store.__setitem__(exp, (rows, verdict))
    c10.write_rows = lambda path, rows: None  # never touch the committed reports
    for exp in ("e9", "e10", "e11"):
        getattr(c10, exp)(ROOT)
    return store


def c10_changes() -> dict:
    stored = run_c10(c10.valsel)
    written = run_c10(valsel_as_written)
    out = {}
    for exp in ("e9", "e10", "e11"):
        (rows_s, verdict_s), (rows_w, verdict_w) = stored[exp], written[exp]
        assert len(rows_s) == len(rows_w)
        rule_rows = [
            (a, b)
            for a, b in zip(rows_s, rows_w, strict=True)
            if exp != "e9"
            or (
                a["val"] == "standard"
                and a["backbone"] == "gcn"
                and a["reference"] == "propagated A^2X"
            )
        ]
        favors_changed = [
            {k: a[k] for k in ("dataset", "k", "val", "backbone", "reference") if k in a}
            for a, b in zip(rows_s, rows_w, strict=True)
            if a.get("favors") != b.get("favors")
        ]
        key = "D" if "D" in rows_s[0] else next(k for k in rows_s[0] if k.startswith("D"))
        out[exp] = {
            "rows": len(rows_s),
            "max_abs_change_D_rule_rows": max(abs(a[key] - b[key]) for a, b in rule_rows),
            "verdict_lines_changed": [
                {"stored": a, "as_written": b}
                for a, b in zip(verdict_s, verdict_w, strict=True)
                if a != b
            ],
            "favors_changed": favors_changed,
        }
        # the verdicts must only differ in the printed numbers, not in the counts or the reading
        out[exp]["same_verdict"] = [line.split(":")[0] for line in verdict_s] == [
            line.split(":")[0] for line in verdict_w
        ] and verdict_s[-1] == verdict_w[-1]
    return out


def e12c_changes() -> dict:
    rows = []
    for method, paper in e12.OFFICIAL.items():
        for dataset in e12.PLANETOID:
            doc = json.loads((e12.E12_OUT / "official" / f"{method}__{dataset}.json").read_text())
            ref = json.loads((e12.E12_OUT / "reference" / f"{paper}__{dataset}.json").read_text())

            def written(v: dict) -> float:
                lib = 100 * v["liblinear"]["val"] > 100 * v["graphssl"]["val"] + TIE
                return 100 * (v["liblinear"] if lib else v["graphssl"])["test"]

            a_stored = ref["representations"]["A2X"]["valsel_mean"]
            a_written = float(
                np.mean([written(v) for v in ref["representations"]["A2X"]["valsel"]])
            )
            t_stored = np.array([s["trained"]["valsel_test"] for s in doc["seeds"]])
            t_written = np.array([written(s["trained"]["valsel"]) for s in doc["seeds"]])
            d_s, d_w = t_stored.mean() - a_stored, t_written.mean() - a_written
            lo_s = e12.bootstrap_ci(t_stored, a_stored)[0]
            lo_w = e12.bootstrap_ci(t_written, a_written)[0]
            rows.append(
                {
                    "method": paper,
                    "dataset": dataset,
                    "D_stored": round(float(d_s), 3),
                    "D_as_written": round(float(d_w), 3),
                    "favors_stored": bool(d_s >= e12.MARGIN and lo_s > 0),
                    "favors_as_written": bool(d_w >= e12.MARGIN and lo_w > 0),
                }
            )
    return {
        "rows": rows,
        "max_abs_change_D": max(abs(r["D_stored"] - r["D_as_written"]) for r in rows),
        "favors_changed": [r for r in rows if r["favors_stored"] != r["favors_as_written"]],
    }


def e13_score_as_written(entry: dict, protocols: tuple[str, ...]) -> tuple[float, str]:
    """analyze_e13.score with ties (gap below TIE points) going to the first protocol."""
    candidates = [entry["protocols"][p] for p in protocols]
    vals = [100 * np.mean([f["val_acc"] for f in c["fits"]]) for c in candidates]
    best = 0
    for i in range(1, len(protocols)):
        if vals[i] > vals[best] + TIE:
            best = i
    test = 100 * float(np.mean([f["test_acc"] for f in candidates[best]["fits"]]))
    return test, protocols[best]


def e13_changes() -> dict | None:
    """None until every E13 graph has been scored."""
    if not all(any((e13.ROOT / "e13/probes" / g).glob("probes__*.json")) for g in e13.GRAPHS):
        return None
    stored = e13.analyze()
    e13.score = e13_score_as_written
    written = e13.analyze()
    pairs = list(zip(stored["cells"], written["cells"], strict=True))
    return {
        "rows": [
            {
                "dataset": a["dataset"],
                "D_stored": round(a["D"], 3),
                "D_as_written": round(b["D"], 3),
                "favors_stored": a["favors"],
                "favors_as_written": b["favors"],
            }
            for a, b in pairs
        ],
        "max_abs_change_D": max(abs(a["D"] - b["D"]) for a, b in pairs),
        "favors_changed": [a["dataset"] for a, b in pairs if a["favors"] != b["favors"]],
        "same_verdict": stored["verdict"] == written["verdict"],
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"tie_points": TIE, **c10_changes(), "e12c": e12c_changes(), "e13": e13_changes()}
    (OUT / "summary.json").write_text(json.dumps(result, indent=1) + "\n")
    lines = ["# Exact validation ties of the best-on-validation probe, resolved as written", ""]
    for exp in ("e9", "e10", "e11"):
        r = result[exp]
        lines.append(
            f"- {exp.upper()}: largest change of D in the rule rows {r['max_abs_change_D_rule_rows']:.2f}; "
            f"same verdict: {r['same_verdict']}; rows whose 'favors' changes: {r['favors_changed']}"
        )
    r = result["e12c"]
    lines.append(
        f"- E12c: largest change of D_off {r['max_abs_change_D']:.2f}; "
        f"cells whose 'favors' changes: {r['favors_changed']}"
    )
    r = result["e13"]
    if r is not None:
        lines.append(
            f"- E13: largest change of D {r['max_abs_change_D']:.2f}; same verdict: "
            f"{r['same_verdict']}; graphs whose 'favors' changes: {r['favors_changed']}"
        )
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
