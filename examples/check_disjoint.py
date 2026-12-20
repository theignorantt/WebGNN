"""Compare a new training run against the archived task-disjoint protocol."""
import argparse
import hashlib
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from webgnn.data import load_splits, node_labels, reference as edits
from webgnn.engine import optimizer_settings
from webgnn.features import parse_tree, get_before_and_action
from webgnn.protocols import PROTOCOLS
from webgnn.tracking import file_digest, row_digest


def load(path):
    return json.loads(path.read_text())


def verify_settings(settings, reference):
    problems = []
    for key, expected in reference["settings"].items():
        if settings.get(key) != expected:
            problems.append(key)
    if problems:
        raise ValueError("Unmatched training settings: " + ", ".join(problems))


def preflight(data, reference):
    """Rebuild the data selection and optimizer schedule without encoding or fitting."""
    train, test = load_splits(data)["disjoint"]
    p = PROTOCOLS["disjoint"]
    settings = dict(
        asdict(p),
        protocol="disjoint",
        train_size=len(train),
        test_size=len(test),
        changed_test_size=sum(r["changed"] for r in test),
        optimizer=optimizer_settings(),
        raw_data_sha256={k: file_digest(data / f"{k}.parquet") for k in ("train", "test")},
        row_order_sha256={"train": row_digest(train), "test": row_digest(test)},
    )
    settings["seeds"] = list(range(p.seeds))
    verify_settings(settings, reference)
    counts = np.zeros(3, dtype=np.int64)
    for r in train:
        tree = parse_tree(get_before_and_action(r["question"])[0])
        labels = node_labels([n["id"] for n in tree], edits(r))
        counts += np.bincount(labels, minlength=3)
    for seed in settings["seeds"]:
        torch.manual_seed(seed)
        init = hashlib.sha256()
        for name, t in p.model().state_dict().items():
            init.update(name.encode())
            init.update(t.cpu().numpy().tobytes())
        rng = np.random.RandomState(seed)
        order = np.arange(len(train))
        digest = hashlib.sha256()
        for _ in range(p.epochs):
            rng.shuffle(order)
            digest.update(order.astype("<i8", copy=False).tobytes())
        observed = dict(
            initial_sha256=init.hexdigest(),
            epoch_order_sha256=digest.hexdigest(),
            label_counts=counts.tolist(),
        )
        for key, val in reference["seeds"][str(seed)].items():
            if val != observed[key]:
                raise ValueError(f"Seed {seed} differs in {key}")
    return {
        "preflight_matches": True,
        "training_rows": len(train),
        "test_rows": len(test),
        "initializations": p.seeds,
        "epochs_per_seed": p.epochs,
    }


def verify(run, reference):
    settings = load(run / "settings.json")
    verify_settings(settings, reference)
    rows = []
    for seed in settings["seeds"]:
        audit = load(run / f"seed{seed}-audit.json")
        expected = reference["seeds"][str(seed)]
        for key, value in expected.items():
            if audit.get(key) != value:
                raise ValueError(f"Seed {seed} differs in {key}")
        if file_digest(run / f"seed{seed}.pt") != audit["checkpoint_sha256"]:
            raise ValueError(f"Seed {seed} checkpoint has changed")
        trials = audit["test"]
        if row_digest(trials) != settings["row_order_sha256"]["test"]:
            raise ValueError("Unexpected test order.")
        changed = [r["structural_f1"] for r in trials if r["existing_edits"]]
        unchanged = [r["structural_f1"] for r in trials if not r["existing_edits"]]
        if len(changed) != settings["changed_test_size"] or len(trials) != settings["test_size"]:
            raise ValueError("Unexpected test group sizes.")
        if not all(f in (0.0, 1.0) for f in unchanged):
            raise ValueError("An empty reference must yield structural F1 of zero or one.")
        rows.append(
            {
                "seed": seed,
                "all": sum(changed + unchanged) / len(trials),
                "with_edits": sum(changed) / len(changed),
                "unchanged_correct": int(sum(unchanged)),
            }
        )
    return {
        "configuration_matches": True,
        "per_seed": rows,
        "mean_structural_f1": sum(r["all"] for r in rows) / len(rows),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, nargs="?", help="Completed three-seed run directory")
    p.add_argument("--data", type=Path, help="Preflight the original data and training schedule")
    a = p.parse_args()
    if bool(a.run) == bool(a.data):
        p.error("Pass either --data DIR or one completed run directory.")
    ref = load(Path(__file__).with_name("disjoint_reference.json"))
    result = preflight(a.data, ref) if a.data else verify(a.run, ref)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
