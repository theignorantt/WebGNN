"""Print a click-selection prompt. This example does not contact a planner or browser."""
import argparse
import json
from pathlib import Path

from webgnn.agent import click_prompt, predict_actions
from webgnn.engine import load_checkpoint
from webgnn.features import ENCODER_ID, MiniLM, parse_tree
from webgnn.protocols import PROTOCOLS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, help="Omit to see the prompt without forecasts.")
    p.add_argument("--encoder", default=ENCODER_ID)
    args = p.parse_args()
    page = json.loads(Path(__file__).with_name("page.json").read_text())
    tree = page["tree"]
    lines = {n["id"]: n["line"] for n in parse_tree(tree)}
    clicks = [dict(a, line=lines[a["id"]]) for a in page["actions"] if a["op"] == "click"]
    forecasts = None
    if args.checkpoint:
        model, name, _ = load_checkpoint(args.checkpoint)
        forecasts = predict_actions(model, PROTOCOLS[name], MiniLM(args.encoder), tree, clicks)
    print(click_prompt("Preview the draft", tree, [], clicks, forecasts))


if __name__ == "__main__":
    main()
