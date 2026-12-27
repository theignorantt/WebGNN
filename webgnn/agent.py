"""Turn candidate actions into one-step forecasts for a planner (Appendix C.3 and Appendix D)."""
import json

from .engine import forecast
from .features import graph

LABELS = ("keep", "modify", "delete")


def predict_actions(model, protocol, encoder, tree, actions):
    """Batch one page with multiple candidate actions in the supplied order."""
    if protocol.edges != "original":
        raise ValueError("Use an original-edge checkpoint for page forecasts.")
    if not actions:
        raise ValueError("Provide at least one action.")
    graphs = [graph(tree, int(a["id"]), a["op"], encoder, a.get("text", "")) for a in actions]
    if any(g["tgt"] < 0 for g in graphs):
        raise ValueError("An action refers to an ID missing from this page.")
    predictions = forecast(model, graphs, protocol)
    results = []
    for action, sample, pred in zip(actions, graphs, predictions):
        changes = [
            {"id": nid, "label": LABELS[label], "before": line}
            for nid, line, label in zip(sample["node_ids"], sample["node_lines"], pred["labels"])
            if label
        ]
        item = {"action": action, "changes": changes}
        if "edits" in pred:
            item["edits"] = pred["edits"]
        results.append(item)
    return results


def click_prompt(goal, tree, history, clicks, predictions=None, *, scope="existing page nodes"):
    """Render the browser agent prompt with or without structural predictions."""
    if predictions is not None and len(predictions) != len(clicks):
        raise ValueError("Each click must have one forecast.")
    prompt = (
        f"You control a web browser. Goal: {goal}\n"
        "Choose one available click action that advances this goal. Account for actions already done.\n"
        f"Actions already done: {json.dumps(history,ensure_ascii=False)}\n"
        f"Current page:\n{tree}\nAvailable click actions:\n"
        + "\n".join(f'{i}: {a["line"]}' for i, a in enumerate(clicks))
    )
    if predictions is not None:
        forecasts = []
        for i, (click, prediction) in enumerate(zip(clicks, predictions)):
            if (
                int(click["id"]) != int(prediction["action"]["id"])
                or prediction["action"]["op"].upper() != "CLICK"
            ):
                raise ValueError("Actions and forecasts must describe the same clicks in order.")
            changes = prediction["changes"]
            text = "; ".join(f'{c["label"]}: {c["before"]}' for c in changes[:15])
            more = f"; {len(changes)-15} more changes" if len(changes) > 15 else ""
            forecasts.append(f"Action {i}: " + (text or "existing nodes stay unchanged") + more)
        prompt += (
            f"\nPredicted effects of each candidate on {scope} (model estimates):\n"
            + "\n".join(forecasts)
        )
    return prompt + '\nReply ONLY with JSON {"index": n}, where n is an available action index.'
