"""Training schedules and controlled comparisons in Tables 1, 5 and 6b."""
from dataclasses import dataclass

import numpy as np

from .attributes import ATTR_SLOTS, attribute_codes, canonical_before, line_from_codes
from .data import edge_control
from .model import NARDiffGenerator, NodeGNN


@dataclass(frozen=True)
class Protocol:
    split: str
    epochs: int
    batch_size: int
    seeds: int = 3
    objective: str = "structural"
    edges: str = "original"

    @property
    def matched(self):
        return self.objective in {"direct", "factorized_all", "factorized_modified"}

    def model(self):
        if self.objective == "structural":
            return NodeGNN()
        return NARDiffGenerator(matched=self.matched)


PROTOCOLS = {
    "official": Protocol("official", 100, 16, 5),
    "disjoint": Protocol("disjoint", 100, 16),
    "heldout": Protocol("heldout", 60, 32),
    "full": Protocol("disjoint", 30, 16, objective="full"),
    "direct": Protocol("disjoint", 30, 16, objective="direct"),
    "factorized_all": Protocol("disjoint", 30, 16, objective="factorized_all"),
    "factorized_modified": Protocol("disjoint", 30, 16, objective="factorized_modified"),
    "edges": Protocol("heldout", 60, 16),
    "rewired": Protocol("heldout", 60, 16, edges="rewired"),
    "no_edges": Protocol("heldout", 60, 16, edges="none"),
}


def apply_edges(train, test, protocol, seed):
    """Use one RNG stream in dataset order, training graphs first, test graphs second."""
    rng = np.random.default_rng(1000 + seed)
    return (
        [edge_control(s, protocol.edges, rng) for s in train],
        [edge_control(s, protocol.edges, rng) for s in test],
    )


def training_targets(sample, protocol):
    """Project training labels for Table 5a only. The reference lists remain intact."""
    labels = sample["labels"].copy()
    if protocol.objective == "structural":
        return {"labels": labels}
    slots = np.zeros((len(labels), len(ATTR_SLOTS)), dtype=np.int64)
    mask = np.zeros(len(labels), dtype=bool)
    for i, (line, nid) in enumerate(zip(sample["node_lines"], sample["node_ids"])):
        if labels[i] == 2:
            continue
        if not protocol.matched and labels[i] != 1:
            continue
        after = sample["after"].get(nid) if labels[i] == 1 else line
        if after is None:
            if protocol.matched:
                raise ValueError(f"Missing update for node {nid}")
            continue
        slots[i] = attribute_codes(line, after)
        if protocol.matched:
            # A name-only edit lies outside the shared attribute vocabulary.
            labels[i] = int(line_from_codes(line, slots[i]) != canonical_before(line))
        mask[i] = protocol.objective != "factorized_modified" or labels[i] == 1
    return {"labels": labels, "slots": slots, "mask": mask}
