"""Construct the splits in Appendix A.1 before computing any embeddings."""
import re
from pathlib import Path

import numpy as np
import torch

from .features import OP_IDX, get_before_and_action, graph, gt_lines, ids_in, parse_tree, seg_of
from .model import ETYPES

SECTIONS = {"new": "New items", "del": "Deleted items", "upd": "Updated items"}


def read_rows(data, split):
    import pyarrow.parquet as pq

    return pq.read_table(
        Path(data) / (split + ".parquet"), columns=["task_id", "question", "reward_model"]
    ).to_pylist()


def reference(row):
    groups = seg_of(row["reward_model"]["ground_truth"])
    if not set(SECTIONS.values()).issubset(groups):
        raise ValueError("Expected New items, Deleted items and Updated items sections.")
    return {key: gt_lines(groups[name]) for key, name in SECTIONS.items()}


def node_labels(ids, gold):
    deleted = set(ids_in("\n".join(gold["del"])))
    updated = set(ids_in("\n".join(gold["upd"])))
    return np.asarray([2 if i in deleted else 1 if i in updated else 0 for i in ids], np.int64)


def valid(rows):
    for i, row in enumerate(rows):
        nodes = parse_tree(get_before_and_action(row["question"])[0])
        if len(nodes) >= 3:
            yield {
                **row,
                "row": i,
                "changed": bool(node_labels([n["id"] for n in nodes], reference(row)).any()),
            }


def split_rows(train_rows, test_rows):
    # A task from a filtered-out test row must still be excluded from training.
    official_tasks = {r["task_id"] for r in test_rows}
    train = list(valid(train_rows))
    test = list(valid(test_rows))
    disjoint = [r for r in train if r["task_id"] not in official_tasks]
    tasks = sorted({r["task_id"] for r in train})
    np.random.default_rng(0).shuffle(tasks)
    held = set(tasks[: int(0.3 * len(tasks))])
    train_other = [r for r in train if r["task_id"] not in held]
    unseen = [r for r in train if r["task_id"] in held and r["changed"]]
    return {
        "official": (train, test),
        "disjoint": (disjoint, test),
        "heldout": (train_other, unseen),
    }


def load_splits(data):
    return split_rows(read_rows(data, "train"), read_rows(data, "test"))


def example(row, encoder):
    tree, target, op, text = get_before_and_action(row["question"])
    sample = graph(tree, target, op, encoder, text)
    gold = reference(row)
    after = {}
    for line in gold["upd"]:
        match = re.match(r"\[(\d+)\]", line)
        if match:
            after[int(match[1])] = line
    return dict(
        sample, labels=node_labels(sample["node_ids"], gold), gold=gold, after=after, row=row["row"]
    )


def batch_graphs(samples, device):
    """Concatenate disjoint graphs. Only indices inside each graph receive offsets."""
    if not samples:
        raise ValueError("Cannot batch an empty list.")
    offsets = np.cumsum([0] + [len(s["X"]) for s in samples[:-1]])
    targets = [s["tgt"] + o if s["tgt"] >= 0 else -1 for s, o in zip(samples, offsets)]
    ops = [OP_IDX[s["op"]] for s in samples]
    edges = np.concatenate([s["edges"] + [o, o, 0] for s, o in zip(samples, offsets)])
    by = {}
    for i, name in enumerate(ETYPES):
        selected = edges[edges[:, 2] == i, :2]
        by[name] = torch.as_tensor(selected.T, device=device) if len(selected) else None
    features = np.concatenate([s["X"] for s in samples])
    return (
        torch.as_tensor(features, device=device),
        by,
        torch.as_tensor(targets, device=device),
        torch.as_tensor(ops, device=device),
    )


def edge_control(sample, kind, rng):
    """Table 6b. Rewire sources within each relation while preserving both degrees."""
    if kind == "original":
        return sample
    if kind == "none":
        return dict(sample, edges=np.empty((0, 3), np.int64))
    if kind != "rewired":
        raise ValueError(kind)
    edges = sample["edges"]
    groups = []
    for rel in np.unique(edges[:, 2]):
        group = edges[edges[:, 2] == rel].copy()
        rng.shuffle(group[:, 0])
        groups.append(group)
    return dict(sample, edges=np.concatenate(groups) if groups else edges.copy())
