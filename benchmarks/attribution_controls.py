"""Small frozen-encoder controls; never performs SSL training.

Run from the repository root. The scale protocol is documented before the run in
benchmarks/paper/EXPLORATORY_ATTRIBUTION.md. Raw outputs have source/checkpoint hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import torch
import torch_geometric
from compare_probes import run_protocol
from node_datasets import load_node_dataset

from graphssl.config.load import load_model
from graphssl.data import DataModule
from graphssl.evaluation import extract_embeddings

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "benchmarks/paper"
METHODS = ["dgi", "graphcl", "bgrl", "afgrl", "vicreg", "barlow_twins", "graphdino", "graphmae"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance():
    return {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "script_sha256": sha(Path(__file__)),
        "torch": str(torch.__version__),
        "torch_geometric": torch_geometric.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": "cpu",
        "torch_threads": torch.get_num_threads(),
        "protocol_record_sha256": sha(PAPER / "EXPLORATORY_ATTRIBUTION.md"),
    }


def scale_control(out):
    args = argparse.Namespace(repeats=5, repeats_long=3, liblinear_jobs=1)
    dataset = "CoauthorCS"
    data, classes, train, val, test = load_node_dataset(dataset, "data")
    dm = DataModule(data=data, train_idx=train, val_idx=val, test_idx=test)
    out.mkdir(parents=True, exist_ok=True)
    for seed in range(3):
        paths = {m: PAPER / "models" / dataset / "gcn" / f"{m}_seed{seed}.pt" for m in METHODS}
        paths["untrained"] = PAPER / "models_untrained" / dataset / "gcn" / f"bgrl_seed{seed}.pt"
        embeddings = {}
        for name, path in paths.items():
            embeddings[name], labels = extract_embeddings(load_model(path), dm, device="cpu")
        target = sum(embeddings[m].norm(dim=1).mean().item() for m in METHODS) / len(METHODS)
        for name, z in embeddings.items():
            destination = out / f"{name}_seed{seed}.json"
            if destination.exists():
                previous = json.loads(destination.read_text())
                assert previous["checkpoint_sha256"] == sha(paths[name])
                assert previous["provenance"]["protocol_record_sha256"] == sha(
                    PAPER / "EXPLORATORY_ATTRIBUTION.md"
                )
                continue
            norm = z.norm(dim=1).mean().item()
            multipliers = {"x0.1": 0.1, "x1": 1.0, "x10": 10.0, "norm_matched": target / norm}
            rows = []
            for condition, alpha in multipliers.items():
                scaled = z * alpha
                protocols = ["adam100", "adam100_std"]
                if condition in ["x1", "norm_matched"]:
                    protocols.append("graphssl")
                fits = {
                    p: run_protocol(p, scaled, labels, train, val, test, classes, args)
                    for p in protocols
                }
                rows.append(
                    {
                        "condition": condition,
                        "alpha": alpha,
                        "mean_node_norm": scaled.norm(dim=1).mean().item(),
                        "mean_coordinate_std": scaled.std(0).mean().item(),
                        "protocols": fits,
                    }
                )
            result = {
                "dataset": dataset,
                "method": name,
                "encoder_seed": seed,
                "probe_seeds": list(range(5)),
                "checkpoint": str(paths[name].relative_to(ROOT)),
                "checkpoint_sha256": sha(paths[name]),
                "target_mean_node_norm": target,
                "rows": rows,
                "provenance": provenance(),
                "splits_sha256": {
                    k: hashlib.sha256(v.numpy().tobytes()).hexdigest()
                    for k, v in {"train": train, "val": val, "test": test}.items()
                },
            }
            destination.write_text(json.dumps(result, indent=2) + "\n")
            print(f"{name} seed {seed}: complete; norm multiplier {target / norm:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", choices=["scale"])
    parser.add_argument("--out", type=Path, default=PAPER / "attribution/scale")
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.control == "scale":
        scale_control(args.out)


if __name__ == "__main__":
    main()
