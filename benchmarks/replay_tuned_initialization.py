"""Replay E11 initialization only when original construction code and libraries match.

No SSL training. Select objectives from the frozen search-only selection file. Replay the
entire model constructor on CPU after manual_seed, not an isolated encoder constructor.
The resulting initialization is reconstructed, not an archived original state. Validate
the replay against saved shared-recipe initial encoders and rescore both endpoints together.
Skip incompatible original environments (in particular PubMed), rather than assume that a
numerical seed identifies the same tensors across versions.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import torch
import torch_geometric
from attribution_controls import PAPER, provenance, sha
from compare_probes import input_features, run_protocol
from node_datasets import load_node_dataset

from graphssl.config.load import build_model, load_model
from graphssl.core import pretrained_encoder
from graphssl.data import DataModule
from graphssl.evaluation import extract_embeddings


def same_state(a, b):
    a, b = pretrained_encoder(a).state_dict(), pretrained_encoder(b).state_dict()
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def replay(checkpoint, seed):
    torch.manual_seed(seed)
    return build_model(checkpoint["config"], checkpoint["in_channels"], checkpoint["num_classes"])


def main():
    torch.set_num_threads(3)
    output = PAPER / "attribution/tuned_replay"
    output.mkdir(parents=True, exist_ok=True)
    selection = json.loads((PAPER / "analysis/attribution/objective_selection.json").read_text())
    args = argparse.Namespace(repeats=5, repeats_long=3, liblinear_jobs=1, propagated=[1, 2])
    audit = []
    for ds, choice in selection.items():
        method = choice["method"]
        record = json.loads(
            sorted((PAPER / "e11/final" / ds / method).glob("*/*.json"))[-1].read_text()
        )
        original = record["provenance"]
        versions = original["versions"]
        compatible = (
            versions["torch"] == str(torch.__version__)
            and versions["torch_geometric"] == torch_geometric.__version__
        )
        revision = original["git"]["commit"]
        changed = subprocess.check_output(
            [
                "git",
                "diff",
                revision,
                "--",
                "src/graphssl/models",
                "src/graphssl/encoders",
                "src/graphssl/nn",
                "src/graphssl/config",
                "src/graphssl/core",
                "src/graphssl/data",
            ],
            text=True,
        )
        assert not changed, "Construction code changed; inspect before replay"
        audit.append(
            {
                "dataset": ds,
                "compatible_versions": compatible,
                "original": original,
                "constructor_code_unchanged": True,
                "archived_tuned_initial_state": False,
            }
        )
        if not compatible:
            print(f"{ds}: skipped, original initialization environment differs", flush=True)
            continue
        data, classes, train, val, test = load_node_dataset(ds, "data")
        dm = DataModule(data=data, train_idx=train, val_idx=val, test_idx=test)
        p = input_features("propagated A^2X", data, args)
        fixed = {
            name: run_protocol(name, p, data.y, train, val, test, classes, args)
            for name in ["graphssl", "liblinear"]
        }
        for seed in range(5):
            path = PAPER / "models_e11" / ds / "gcn" / f"{method}_seed{seed}.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            assert checkpoint["config"] == record["model_config"]
            # Full-constructor replay checked against an independently archived initialization.
            shared = torch.load(
                PAPER / "models" / ds / "gcn" / f"{method}_seed{seed}.pt",
                map_location="cpu",
                weights_only=False,
            )
            baseline = load_model(PAPER / "models_untrained" / ds / "gcn" / f"bgrl_seed{seed}.pt")
            assert same_state(replay(shared, seed), baseline)
            initial = replay(checkpoint, seed)
            trained = load_model(path)
            rows = {}
            for name, model in [("untrained_replayed", initial), ("trained", trained)]:
                z, y = extract_embeddings(model, dm, device="cpu")
                rows[name] = {
                    p: run_protocol(p, z, y, train, val, test, classes, args)
                    for p in ["graphssl", "liblinear"]
                }
            result = {
                "dataset": ds,
                "method": method,
                "config": choice["config"],
                "seed": seed,
                "rows": rows,
                "fixed_A2X": fixed,
                "original_run": original,
                "replay_control_exact": True,
                "checkpoint_sha256": sha(path),
                "provenance": {**provenance(), "script_sha256": sha(Path(__file__))},
            }
            (output / f"{ds}_seed{seed}.json").write_text(json.dumps(result, indent=2) + "\n")
            print(
                f"{ds}/{method} seed {seed}: full-constructor replay and paired scoring complete",
                flush=True,
            )
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
