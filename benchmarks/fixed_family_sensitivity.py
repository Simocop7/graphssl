"""Retrospective common fixed-feature family, without encoder training or test selection.

The six main graphs and WikiCS use both primary probes; arxiv-year retains its documented
default probe. All four representations are rescored together on CPU with three threads.
E10 already has the four representations under both probes and needs no new fitting.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from attribution_controls import PAPER, provenance, sha
from compare_probes import input_features, run_protocol
from node_datasets import load_node_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=[
            "Cora",
            "CiteSeer",
            "PubMed",
            "AmazonComputers",
            "AmazonPhoto",
            "CoauthorCS",
            "WikiCS",
            "arxiv-year",
        ],
    )
    args = parser.parse_args()
    torch.set_num_threads(3)
    out = PAPER / "attribution/fixed_family"
    out.mkdir(parents=True, exist_ok=True)
    controls = argparse.Namespace(repeats=5, repeats_long=3, liblinear_jobs=1, propagated=[1, 2])
    for ds in args.datasets:
        data, classes, train, val, test = load_node_dataset(ds, "data")
        rows = []
        for name in ["raw features", "propagated A^1X", "propagated A^2X", "concat X..A^2X"]:
            z = input_features(name, data, controls)
            protocols = ["graphssl"] if ds == "arxiv-year" else ["graphssl", "liblinear"]
            fits = {
                p: run_protocol(p, z, data.y.view(-1).long(), train, val, test, classes, controls)
                for p in protocols
            }
            rows.append({"name": name, "dimension": z.shape[1], "protocols": fits})
            print(f"{ds}/{name}: complete", flush=True)
            del z
        result = {
            "dataset": ds,
            "rows": rows,
            "provenance": {**provenance(), "script_sha256": sha(Path(__file__))},
        }
        (out / f"{ds}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
