"""Training, forecast decoding and per-transition evaluation."""
import numpy as np
import torch
from torch.nn import functional as F

from .attributes import canonical_before, decode_content, line_from_codes
from .data import batch_graphs
from .metrics import full_f1, structural_f1
from .protocols import PROTOCOLS, training_targets


def factorized_logits(logits):
    """Keep is the reference class for the two learned scores in Table 5a."""
    return torch.cat([torch.zeros_like(logits[:, :1]), logits], dim=1)


def objective(outputs, targets, weights, protocol):
    scores, content = outputs
    labels = targets["labels"]
    if not protocol.matched:
        node_loss = F.cross_entropy(scores, labels, weight=weights)
    else:
        # Use identical per-node importance across the three matched variants.
        direct = protocol.objective == "direct"
        logits = scores if direct else factorized_logits(scores)
        classes = (labels == 2).long() if direct else labels
        per_node = F.cross_entropy(logits, classes, reduction="none")
        importance = weights[labels]
        node_loss = (per_node * importance).sum() / importance.sum()
    if content is None or not targets["mask"].any():
        return node_loss
    keep = targets["mask"]
    attributes = targets["slots"][keep]
    content_loss = sum(
        F.cross_entropy(head[keep], attributes[:, i]) for i, head in enumerate(content)
    )
    return node_loss + content_loss / len(content)


def fit(samples, protocol, seed, device, *, epochs=None, report=None):
    """Train the final checkpoint. Evaluation inputs are never used here."""
    if not samples:
        raise ValueError("No training samples.")
    epochs = protocol.epochs if epochs is None else epochs
    if epochs < 1:
        raise ValueError("Expected at least one epoch.")
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    model = protocol.model().to(device)
    targets = [training_targets(s, protocol) for s in samples]
    counts = np.bincount(np.concatenate([t["labels"] for t in targets]), minlength=3)
    w = counts.sum() / (counts + 1.0)
    if protocol.matched:
        w /= w.mean()
    weights = torch.as_tensor(w, dtype=torch.float32, device=device)
    if not protocol.matched:
        weights = weights / weights.mean()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    order = np.arange(len(samples))
    for epoch in range(epochs):
        rng.shuffle(order)
        model.train()
        losses = []
        for start in range(0, len(samples), protocol.batch_size):
            ix = order[start : start + protocol.batch_size]
            batch = batch_graphs([samples[i] for i in ix], device)
            truth = {
                k: torch.as_tensor(np.concatenate([targets[i][k] for i in ix]), device=device)
                for k in targets[0]
            }
            optimizer.zero_grad()
            loss = objective(model(*batch), truth, weights, protocol)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            losses.append(loss.detach())
        if report:
            report(epoch + 1, float(torch.stack(losses).mean()))
    return model.eval()


def decode_matched(scores, heads, samples, *, direct):
    """Derive edits by comparing the reconstructed and original attribute states."""
    values = torch.stack([h.argmax(1) for h in heads], dim=1).cpu().numpy()
    choice = (scores if direct else factorized_logits(scores)).argmax(1).tolist()
    offset = 0
    results = []
    for sample in samples:
        groups = {"new": [], "del": [], "upd": []}
        labels = []
        for line in sample["node_lines"]:
            state = choice[offset]
            if state == (1 if direct else 2):
                groups["del"].append(line)
                label = 2
            else:
                before = canonical_before(line)
                after = (
                    before if not direct and state == 0 else line_from_codes(line, values[offset])
                )
                label = int(after != before)
                if label:
                    groups["upd"].append(after)
            labels.append(label)
            offset += 1
        results.append({"labels": labels, "edits": groups})
    return results


@torch.inference_mode()
def forecast(model, samples, protocol):
    """Accept graphs without annotations and predict one outcome per action."""
    model.eval()
    scores, content = model(*batch_graphs(samples, next(model.parameters()).device))
    if protocol.matched:
        return decode_matched(scores, content, samples, direct=protocol.objective == "direct")
    labels = scores.argmax(1).tolist()
    edits = decode_content(labels, content, samples) if content is not None else None
    out = []
    offset = 0
    for i, s in enumerate(samples):
        end = offset + len(s["node_lines"])
        item = {"labels": labels[offset:end]}
        if edits is not None:
            item["edits"] = edits[i]
        out.append(item)
        offset = end
    return out


def copy_edits(sample, labels):
    """Table 5b. Hold the main model's node labels fixed and copy the input entries."""
    lines = sample["node_lines"]
    return {
        "new": [],
        "del": [line for line, t in zip(lines, labels) if t == 2],
        "upd": [line for line, t in zip(lines, labels) if t == 1],
    }


def score(sample, prediction, protocol):
    labels = prediction["labels"]
    metrics = {}
    if not protocol.matched:
        metrics["structural_f1"] = structural_f1(labels, sample["labels"])
    if "edits" in prediction:
        metrics["full_f1"] = full_f1(prediction["edits"], sample["gold"])
    if protocol.objective == "full":
        metrics["copy_full_f1"] = full_f1(copy_edits(sample, labels), sample["gold"])
    return metrics


def evaluate(model, test, protocol):
    """Average over transitions, including the changed-node subset of the official test."""
    if not test:
        raise ValueError("No test samples.")
    rows = [score(s, forecast(model, [s], protocol)[0], protocol) for s in test]
    result = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    changed = [r for r, s in zip(rows, test) if s["labels"].any()]
    if "structural_f1" in result and changed and protocol.split != "heldout":
        result["changed_structural_f1"] = float(np.mean([r["structural_f1"] for r in changed]))
    return result


def save_checkpoint(model, filename, name, seed, epochs):
    """Write a portable CPU state dict with the experiment settings."""
    with open(filename, "xb") as f:
        torch.save(
            {
                "protocol": name,
                "seed": seed,
                "epochs": epochs,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            },
            f,
        )


def load_checkpoint(filename, device="cpu", *, name=None):
    """Older state dictionaries require an explicit protocol name."""
    blob = torch.load(filename, map_location="cpu", weights_only=True)
    name = name or blob.get("protocol")
    if name not in PROTOCOLS:
        raise ValueError("Select the protocol that produced this checkpoint.")
    if name != blob.get("protocol", name) or name != blob.get("arm", name):
        raise ValueError("Checkpoint and requested protocol disagree.")
    model = PROTOCOLS[name].model()
    model.load_state_dict(blob["state_dict"], strict=True)
    return model.to(device).eval(), name, int(blob["seed"])
