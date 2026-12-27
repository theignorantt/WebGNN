"""Reproduce direct element selection and candidate filtering on Mind2Web (Table 2)."""
import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import torch

from .features import ENCODER_ID, MiniLM
from .mind_data import SPLITS, encode_step, load_steps, raw_rows, steps, write_steps
from .mind_model import accuracy, load_selector, rank, train_selector
from .mind_prompts import comparisons, summarize_answers
from .tracking import configure, environment, file_digest


def prepare(args):
    if args.split == "train" and args.filter:
        raise ValueError("Use the same training set in both experiments.")
    if np.__version__ != "2.2.6":
        msg = (
            "Use NumPy 2.2.6 (via constraints-mind2web.txt) to match the paper's "
            "spatial tie ordering."
        )
        if args.strict_reproduction:
            raise RuntimeError(msg)
        warnings.warn(msg, stacklevel=2)
    limit = 1009 if args.split == "train" or args.filter else None
    stream = steps(raw_rows(args.files), args.split, limit=limit)
    encoder = MiniLM(args.encoder, args.device)

    def encoded():
        for meta, g in stream:
            yield encode_step(meta, g, encoder)
            # Keep memory bounded across long trajectories.
            if len(encoder.cache) > 50000:
                encoder.cache.clear()

    n = write_steps(args.out, encoded())
    print(
        json.dumps(
            dict(
                split=args.split,
                step_count=n,
                raw_limit=limit,
                environment=environment(args.device),
            ),
            indent=2,
        )
    )


def train(args):
    args.out.mkdir(parents=True, exist_ok=False)
    train = list(load_steps(args.data / "train.parquet"))
    seeds = list(range(5)) if args.all_seeds else [args.seed]
    settings = {
        "train_steps": len(train),
        "seeds": seeds,
        "epochs": args.epochs,
        "environment": environment(args.device),
        "models": args.models,
    }
    (args.out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    for kind in args.models:
        models = {}
        for seed in seeds:
            model = train_selector(train, kind, seed, args.device, args.epochs)
            models[seed] = model
            torch.save(
                dict(kind=kind, seed=seed, epochs=args.epochs, state_dict=model.state_dict()),
                args.out / f"{kind}-{seed}.pt",
            )
        if args.train_only:
            continue
        for split in SPLITS:
            # Read each test split once for all seeds.
            test = list(load_steps(args.data / (split + ".parquet")))
            results = {seed: accuracy(model, test) for seed, model in models.items()}
            del test
            report = dict(
                split=split,
                model=kind,
                per_seed=results,
                mean=float(np.mean([s["accuracy"] for s in results.values()])),
            )
            (args.out / f"{kind}-{split}.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(report), flush=True)


def prompts(args):
    model = load_selector(args.checkpoint, args.device)
    test = list(load_steps(args.data))
    if not test:
        raise ValueError("No test examples.")
    args.out.mkdir(parents=True, exist_ok=False)
    k = 0
    with (args.out / "requests.jsonl").open("x") as requests, (args.out / "labels.jsonl").open(
        "x"
    ) as labels:
        for pair in comparisons(test, (rank(model, s) for s in test)):
            if pair["arm"] == "top10":
                k += int(pair["target"] in pair["indices"])
            text = pair.pop("prompt")
            # Bind the response ID to the exact prompt and keep answers out of requests.
            pair["id"] += "-" + hashlib.sha256(text.encode()).hexdigest()[:16]
            if len(pair["indices"]) > 1:
                requests.write(
                    json.dumps({"id": pair["id"], "prompt": text}, ensure_ascii=False) + "\n"
                )
            labels.write(json.dumps(pair) + "\n")
    report = dict(
        steps=len(test),
        retained=k,
        checkpoint_sha256=file_digest(args.checkpoint),
        recall_at_10=k / len(test),
        environment=environment(args.device),
    )
    (args.out / "recall.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


def score(args):
    replies = {}
    models = set()
    with args.responses.open() as f:
        for line in f:
            if not line.strip():
                continue
            result = json.loads(line)
            models.add(result.get("model"))
            if len(models) > 1:
                raise ValueError("The response file mixes models.")
            if result["id"] in replies:
                raise ValueError(f"Duplicate response {result['id']}")
            replies[result["id"]] = result["reply"]
    with args.labels.open() as f:
        summary = summarize_answers((json.loads(s) for s in f), replies)
    print(json.dumps(summary, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    for func in [prepare, train, prompts, score]:
        q = sub.add_parser(func.__name__)
        q.set_defaults(func=func)
        if func is not score:
            q.add_argument("--out", required=True, type=Path)
            q.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
            q.add_argument("--deterministic", action="store_true")
            q.add_argument(
                "--strict-reproduction",
                action="store_true",
                help="Require NumPy 2.2.6 to match the paper's tie ordering exactly.",
            )
        if func is prepare:
            q.add_argument("--split", choices=("train", *SPLITS), required=True)
            q.add_argument("--files", type=Path, nargs="+", required=True)
            q.add_argument(
                "--filter",
                action="store_true",
                help="Use the first 1,009 raw test steps before parsing.",
            )
            q.add_argument("--encoder", default=ENCODER_ID)
        elif func is train:
            q.add_argument("--data", type=Path, required=True)
            q.add_argument("--models", nargs="+", choices=("gnn", "mlp"), default=["gnn", "mlp"])
            seeds = q.add_mutually_exclusive_group()
            seeds.add_argument("--seed", type=int, default=0)
            seeds.add_argument("--all-seeds", action="store_true")
            q.add_argument("--train-only", action="store_true")
            q.add_argument("--epochs", type=int, default=4)
        elif func is prompts:
            q.add_argument(
                "--data", type=Path, required=True, help="One prepared filtering test file"
            )
            q.add_argument("--checkpoint", type=Path, required=True)
        else:
            q.add_argument("--labels", type=Path, required=True)
            q.add_argument("--responses", type=Path, required=True)
    args = p.parse_args(argv)
    if args.func is not score:
        if args.func is not prepare and np.__version__ != "2.2.6":
            msg = "Use NumPy 2.2.6 for the paper's ranking of tied candidates."
            if args.strict_reproduction:
                raise RuntimeError(msg)
            warnings.warn(msg, stacklevel=2)
        configure(args.deterministic)
    args.func(args)


if __name__ == "__main__":
    main()
