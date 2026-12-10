"""Generate the exploratory attribution tables from saved selection and probe records."""

from __future__ import annotations

import json

import pandas as pd
from analyze_attribution import DATASETS, OUT, ROOT, interval, load_rows, score

FIGURES = ROOT / "figures"
NAMES = {
    "AmazonComputers": "Computers",
    "AmazonPhoto": "Photo",
    "CoauthorCS": "Coauthor CS",
    "RomanEmpire": "Roman-empire",
    "AmazonRatings": "Amazon-ratings",
    "arxiv-year": "arxiv-year",
}
METHOD_NAMES = {"graphcl": "GraphCL", "graphmae": "GraphMAE", "vicreg": "VICReg"}


def table(name, columns, header, rows):
    content = [r"\begin{tabular}{@{}" + columns + "@{}}", r"\toprule", header + r" \\", r"\midrule"]
    content += [" & ".join(row) + r" \\" for row in rows]
    content += [r"\bottomrule", r"\end{tabular}"]
    (FIGURES / name).write_text("\n".join(content) + "\n")


def reference_tables():
    shared = pd.read_csv(ROOT / "analysis/e6/reference.csv")
    shared = shared[shared.probe == "valsel"].set_index("dataset")

    def interval(ds, value, lo, hi):
        r = shared.loc[ds]
        return f"${r[value]:+.2f}$ [${r[lo]:+.2f}, {r[hi]:+.2f}$]"

    def four(ds):
        values = [
            f"{shared.loc[ds, k]:.1f}" for k in ["raw", "A2X", "PCA", "untrained_gcn", "gcn_mean"]
        ]
        gaps = [
            interval(ds, "gain", "gain_lo", "gain_hi"),
            interval(ds, "D", "D_block_lo", "D_block_hi"),
        ]
        # Objective means strictly above P before rounding (not the one-point criterion).
        above = f"{shared.loc[ds, 'gcn_above_A2X']}/{shared.loc[ds, 'gcn_objectives']}"
        return [NAMES.get(ds, ds), *values, *gaps, above]

    rows = [four(ds) for ds in DATASETS]
    rows.append([r"\midrule WikiCS (test)", *four("WikiCS")[1:]])
    table(
        "tab_four_references.tex",
        "lrrrrrrrr",
        r" & \multicolumn{5}{c}{Test accuracy (\%)}"
        r" & \multicolumn{2}{c}{Pretrained minus baseline (points)} & Objectives \\"
        r" \cmidrule(lr){2-6}\cmidrule(lr){7-8}"
        r" Dataset & $X$ & $P$ & $P_{256}$ & $U$ & $T$ & $G=T-U$ & $D=T-P$ & above $P$",
        rows,
    )
    selected = pd.read_csv(OUT / "selected_pipeline.csv")
    table(
        "tab_selected_pipeline.tex",
        "lllrrrr",
        r"Dataset & Selected objective & Config & Search val. & Final test & $D$ [95\% interval] & Oracle $D$",
        [
            [
                NAMES.get(r.dataset, r.dataset),
                METHOD_NAMES[r.method],
                r.config,
                f"{r.search_val:.2f}",
                f"{r.selected_test:.2f}",
                f"${r.D:+.2f}$ [${r.lo:+.2f}, {r.hi:+.2f}$]",
                f"${r.oracle_test - r.reference:+.2f}$",
            ]
            for r in selected.itertuples()
        ],
    )


def scale_results():
    rows = []
    for path in sorted((ROOT / "attribution/scale").glob("*.json")):
        data = json.loads(path.read_text())
        for row in data["rows"]:
            for protocol, result in row["protocols"].items():
                for index, fit in enumerate(result["fits"]):
                    rows.append(
                        {
                            "method": data["method"],
                            "seed": data["encoder_seed"],
                            "protocol": protocol,
                            "condition": row["condition"],
                            "probe_seed": index,
                            "alpha": row["alpha"],
                            "mean_node_norm": row["mean_node_norm"],
                            "coordinate_std": row["mean_coordinate_std"],
                            "val": 100 * fit["val_acc"],
                            "test": 100 * fit["test_acc"],
                            "train_loss": fit.get("train_loss"),
                        }
                    )
    fits = pd.DataFrame(rows)
    fits.to_csv(OUT / "scale_fits.csv", index=False)
    means = (
        fits.groupby(["condition", "protocol", "method", "seed"])[["test", "val", "train_loss"]]
        .mean()
        .reset_index()
    )
    summaries = []
    for (condition, protocol), group in means.groupby(["condition", "protocol"]):
        u = group[group.method == "untrained"].test.mean()
        t = group[group.method != "untrained"].groupby("method").test.mean().mean()
        summaries.append({"condition": condition, "protocol": protocol, "U": u, "T": t, "G": t - u})
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT / "scale_summary.csv", index=False)
    indexed = summary.set_index(["condition", "protocol"])
    labels = {
        "x1": "Original",
        "norm_matched": "Norm matched",
        "x0.1": r"$\alpha=0.1$",
        "x10": r"$\alpha=10$",
    }
    output = []
    for condition in labels:
        short = indexed.loc[(condition, "adam100")]
        std = indexed.loc[(condition, "adam100_std")]
        reg = (
            f"{indexed.loc[(condition, 'graphssl'), 'G']:.2f}"
            if condition in ["x1", "norm_matched"]
            else "--"
        )
        output.append(
            [
                labels[condition],
                f"{short.U:.2f}",
                f"{short['T']:.2f}",
                f"{short.G:+.2f}",
                f"{std.G:+.2f}",
                reg,
            ]
        )
    table(
        "tab_scale_control.tex",
        "lrrrrr",
        r"Scaling & Short $U$ & Short $T$ & Short $G$ & Standardized $G$ & Regularized $G$",
        output,
    )
    # Compact main-text version: the two label-free conditions, every probe, both endpoints.
    probes = {
        "adam100": "100-step Adam",
        "adam100_std": "Standardized, 100-step Adam",
        "graphssl": "Regularized (default)",
    }
    content = [
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Original scale} & \multicolumn{3}{c}{Norm matched} \\",
        r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
        r"Probe & $U$ & $T$ & $G$ & $U$ & $T$ & $G$ \\",
        r"\midrule",
    ]
    for protocol, label in probes.items():
        cells = [label]
        for condition in ["x1", "norm_matched"]:
            r = indexed.loc[(condition, protocol)]
            cells += [f"{r.U:.2f}", f"{r['T']:.2f}", f"${r.G:+.2f}$"]
        content.append(" & ".join(cells) + r" \\")
    content += [r"\bottomrule", r"\end{tabular}"]
    (FIGURES / "tab_scale_main.tex").write_text("\n".join(content) + "\n")


def replay_results():
    rows = []
    for path in sorted((ROOT / "attribution/tuned_replay").glob("*_seed*.json")):
        d = json.loads(path.read_text())
        u = score({"protocols": d["rows"]["untrained_replayed"]})[0]
        t = score({"protocols": d["rows"]["trained"]})[0]
        p = score({"protocols": d["fixed_A2X"]})[0]
        rows.append(
            {
                "dataset": d["dataset"],
                "method": d["method"],
                "seed": d["seed"],
                "U": u,
                "T": t,
                "P": p,
                "G": t - u,
                "D": t - p,
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "tuned_replay_seeds.csv", index=False)
    summary = []
    for ds, g in frame.groupby("dataset", sort=False):
        assert set(g.seed) == set(range(5))
        lo, hi = interval(g.G.to_numpy())
        summary.append(
            {"dataset": ds, **g[["U", "T", "P", "G", "D"]].mean().to_dict(), "G_lo": lo, "G_hi": hi}
        )
    pd.DataFrame(summary).to_csv(OUT / "tuned_replay.csv", index=False)
    table(
        "tab_tuned_replay.tex",
        "lrrrrr",
        r"Dataset & Replayed $U$ & Pretrained $T$ & Fixed $P$ & $G$ [95\% interval] & $D$",
        [
            [
                NAMES.get(r["dataset"], r["dataset"]),
                *[f"{r[k]:.2f}" for k in ["U", "T", "P"]],
                f"${r['G']:+.2f}$ [${r['G_lo']:+.2f}, {r['G_hi']:+.2f}$]",
                f"${r['D']:+.2f}$",
            ]
            for r in summary
        ],
    )


def fixed_family():
    families = ["raw features", "propagated A^1X", "propagated A^2X", "concat X..A^2X"]
    labels = dict(
        zip(
            families,
            [r"$X$", r"$\hat AX$", r"$\hat A^2X$", r"$[X,\hat AX,\hat A^2X]$"],
            strict=True,
        )
    )
    rows = []
    for ds in DATASETS + ["WikiCS", "arxiv-year", "RomanEmpire", "AmazonRatings", "Minesweeper"]:
        if ds in ["RomanEmpire", "AmazonRatings", "Minesweeper"]:
            data = load_rows(ds, ["e10/probes"])
        else:
            data = {
                r["name"]: r
                for r in json.loads((ROOT / "attribution/fixed_family" / f"{ds}.json").read_text())[
                    "rows"
                ]
            }
        scores = {
            f: score(data[f], ("graphssl",) if ds == "arxiv-year" else ("graphssl", "liblinear"))
            for f in families
        }
        chosen = max(families, key=lambda f: scores[f][1])
        rows.append(
            {
                "dataset": ds,
                "family": chosen,
                "probe": scores[chosen][2],
                "validation": scores[chosen][1],
                "test": scores[chosen][0],
                "A2X": scores["propagated A^2X"][0],
                **{f: scores[f][0] for f in families},
            }
        )
    pd.DataFrame(rows).to_csv(OUT / "fixed_family.csv", index=False)
    table(
        "tab_fixed_family.tex",
        "llrrrrr",
        r"Dataset & Selected family & $X$ & $\hat AX$ & $\hat A^2X$ & Concatenation & Selected test",
        [
            [
                NAMES.get(r["dataset"], r["dataset"]),
                labels[r["family"]],
                *[f"{r[f]:.2f}" for f in families],
                f"{r['test']:.2f}",
            ]
            for r in rows
        ],
    )


def splits_table():
    f = pd.read_csv(OUT / "split_sensitivity.csv")
    table(
        "tab_split_sensitivity.tex",
        "lrrrr",
        r"Dataset & Splits & Mean $D$ & Range of $D$ & Positive splits",
        [
            [
                NAMES.get(ds, ds),
                str(len(g)),
                f"{g.D.mean():+.2f}",
                f"[{g.D.min():+.2f}, {g.D.max():+.2f}]",
                str(int((g.D > 0).sum())),
            ]
            for ds, g in f.groupby("dataset", sort=False)
        ],
    )


def main():
    reference_tables()
    scale_results()
    replay_results()
    splits_table()
    fixed_family()


if __name__ == "__main__":
    main()
