"""Command-line entry points for the RLVR-World experiments."""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .agent import predict_actions
from .data import example, load_splits
from .engine import evaluate, fit, load_checkpoint, optimizer_settings, save_checkpoint
from .features import ENCODER_ID, MiniLM, build_edges, get_before_and_action, parse_tree
from .protocols import PROTOCOLS, apply_edges
from .tracking import configure, environment, file_digest, fingerprint, row_digest


def parser():
    root = argparse.ArgumentParser(prog="webgnn", description=__doc__)
    sub = root.add_subparsers(required=True, dest="command")
    for name, desc in (
        ("splits", "Inspect dataset counts without loading the text encoder."),
        ("train", "Train and evaluate a final checkpoint."),
        ("evaluate", "Evaluate a saved checkpoint."),
        ("predict", "Forecast actions for the page in a JSON file."),
    ):
        p = sub.add_parser(name, help=desc)
        if name != "predict":
            p.add_argument(
                "--data",
                type=Path,
                required=True,
                help="Directory with train.parquet and test.parquet",
            )
        if name == "splits":
            continue
        p.add_argument(
            "--encoder",
            default=ENCODER_ID,
            help="Sentence Transformers identifier or local directory",
        )
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        p.add_argument(
            "--protocol",
            choices=PROTOCOLS,
            required=name == "train",
            help="Required for a legacy checkpoint without protocol metadata.",
        )
        p.add_argument(
            "--deterministic",
            action="store_true",
            help="Require deterministic PyTorch operations for a new run",
        )
        if name == "train":
            p.add_argument("--out", type=Path, required=True, help="New run directory")
            group = p.add_mutually_exclusive_group()
            group.add_argument("--seed", type=int, default=0)
            group.add_argument(
                "--all-seeds", action="store_true", help="Run all seeds for this protocol"
            )
            p.add_argument(
                "--epochs", type=int, help="Override the paper schedule for a development run"
            )
        else:
            p.add_argument("--checkpoint", type=Path, required=True)
        if name == "predict":
            p.add_argument(
                "--input", type=Path, required=True, help="JSON file with tree and actions"
            )
    return root


def show(value):
    print(json.dumps(value, indent=2, ensure_ascii=False))


def train(args, encoder):
    p = PROTOCOLS[args.protocol]
    epochs = p.epochs if args.epochs is None else args.epochs
    if epochs < 1:
        raise ValueError("Epoch count must be positive.")
    args.out.mkdir(parents=True, exist_ok=False)
    raw_train, raw_test = load_splits(args.data)[p.split]
    train = [example(row, encoder) for row in raw_train]
    test = [example(row, encoder) for row in raw_test]
    settings = dict(
        asdict(p), epochs=epochs, protocol=args.protocol, train_size=len(train), test_size=len(test)
    )
    seeds = list(range(p.seeds)) if args.all_seeds else [args.seed]
    settings["seeds"] = seeds
    settings["optimizer"] = optimizer_settings()
    settings["environment"] = environment(args.device)
    settings["raw_data_sha256"] = {
        key: file_digest(args.data / (key + ".parquet")) for key in ("train", "test")
    }
    settings["graphs_sha256"] = {"train": fingerprint(train), "test": fingerprint(test)}
    settings["row_order_sha256"] = {"train": row_digest(raw_train), "test": row_digest(raw_test)}
    settings["changed_test_size"] = sum(int(s["labels"].any()) for s in test)
    (args.out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    scores = {}
    for seed in seeds:
        tr, te = apply_edges(train, test, p, seed)

        def progress(epoch, loss, seed=seed):
            print(
                f"seed {seed}  epoch {epoch}/{epochs}  loss {loss:.6f}", file=sys.stderr, flush=True
            )

        training_log = {}
        model = fit(tr, p, seed, args.device, epochs=epochs, report=progress, record=training_log)
        save_checkpoint(model, args.out / f"seed{seed}.pt", args.protocol, seed, epochs)
        records = []
        scores[seed] = evaluate(model, te, p, records=records)
        training_log["test"] = records
        training_log["checkpoint_sha256"] = file_digest(args.out / f"seed{seed}.pt")
        (args.out / f"seed{seed}-audit.json").write_text(json.dumps(training_log, indent=2) + "\n")
        (args.out / f"seed{seed}.json").write_text(json.dumps(scores[seed], indent=2) + "\n")
    summary = {
        "per_seed": scores,
        "std": {k: float(np.std([v[k] for v in scores.values()])) for k in scores[seeds[0]]},
        "mean": {k: float(np.mean([v[k] for v in scores.values()])) for k in scores[seeds[0]]},
    }
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    show(summary)


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "splits":
        splits = load_splits(args.data)
        show(
            {
                k: {
                    "train": len(tr),
                    "test": len(te),
                    "test_with_edits": sum(r["changed"] for r in te),
                    "test_tasks": len({r["task_id"] for r in te}),
                    "train_row_sha256": row_digest(tr),
                    "test_row_sha256": row_digest(te),
                }
                for k, (tr, te) in splits.items()
            }
        )
        return
    configure(args.deterministic)
    encoder = MiniLM(args.encoder, args.device)
    if args.command == "train":
        train(args, encoder)
        return
    model, name, seed = load_checkpoint(args.checkpoint, args.device, name=args.protocol)
    p = PROTOCOLS[name]
    if args.command == "predict":
        data = json.loads(args.input.read_text(encoding="utf-8"))
        show(predict_actions(model, p, encoder, data["tree"], data["actions"]))
        return
    raw_train, raw_test = load_splits(args.data)[p.split]
    test = [example(row, encoder) for row in raw_test]
    train_edges = []
    if p.edges == "rewired":
        if seed is None:
            raise ValueError("Rewired edge evaluation requires a checkpoint with seed metadata.")
        # Advance the same random stream as at training time, without encoding train text.
        for row in raw_train:
            tree = get_before_and_action(row["question"])[0]
            train_edges.append(
                {"edges": np.asarray(build_edges(parse_tree(tree)), np.int64).reshape(-1, 3)}
            )
    _, te = apply_edges(train_edges, test, p, 0 if seed is None else seed)
    show({"protocol": name, "seed": seed, "test_size": len(te), "metrics": evaluate(model, te, p)})
