import pytest
import torch

from webgnn.agent import click_prompt, predict_actions
from webgnn.attributes import attribute_codes, line_from_codes
from webgnn.data import example
from webgnn.engine import copy_edits, fit, forecast, load_checkpoint, save_checkpoint, score
from webgnn.features import get_before_and_action
from webgnn.protocols import PROTOCOLS, apply_edges, training_targets

torch.set_num_threads(1)


def test_attribute_copy_and_omit():
    before = "[1] textbox 'Title' focused: True controls: 32"
    after = "[1] textbox 'Title' controls: 32"
    assert line_from_codes(before, attribute_codes(before, after)) == after
    assert line_from_codes(after, attribute_codes(after, before)) == before


def test_targets_and_fixed_label_control(row, encoder):
    s = example(row, encoder)
    assert training_targets(s, PROTOCOLS["direct"])["mask"].tolist() == [True] * 4
    assert training_targets(s, PROTOCOLS["factorized_modified"])["mask"].tolist() == [
        False,
        True,
        True,
        False,
    ]
    assert copy_edits(s, [0, 1, 0, 2]) == {
        "new": [],
        "upd": [s["node_lines"][1]],
        "del": [s["node_lines"][3]],
    }
    s["after"][2] = "[2] textbox 'Title B' focused: True"
    assert training_targets(s, PROTOCOLS["full"])["labels"][1] == 1
    assert training_targets(s, PROTOCOLS["factorized_modified"])["labels"][1] == 0
    assert s["labels"][1] == 1


def test_matched_initialization():
    states = []
    for name in ["direct", "factorized_all", "factorized_modified"]:
        torch.manual_seed(0)
        model = PROTOCOLS[name].model()
        assert sum(p.numel() for p in model.parameters()) == 2688903
        states.append(model.state_dict())
    for key, tensor in states[0].items():
        assert all(torch.equal(tensor, s[key]) for s in states[1:])


@pytest.mark.parametrize("name", list(PROTOCOLS))
def test_single_update_and_label_free_inference(name, row, encoder):
    p = PROTOCOLS[name]
    train, test = apply_edges([example(row, encoder)], [example(row, encoder)], p, 0)
    model = fit(train, p, 0, "cpu", epochs=1)
    fields = {"gold", "after", "labels"}
    clean = {k: v for k, v in test[0].items() if k not in fields}
    pred = forecast(model, [clean], p)[0]
    assert len(pred["labels"]) == 4
    assert ("edits" in pred) == (p.objective != "structural")
    assert forecast(model, [clean, clean], p) == [pred, pred]
    assert all(0 <= v <= 1 for v in score(test[0], pred, p).values())


def test_checkpoint_and_planner(tmp_path, row, encoder):
    p = PROTOCOLS["disjoint"]
    tree, *_ = get_before_and_action(row["question"])
    checkpoint = tmp_path / "seed0.pt"
    model = fit([example(row, encoder)], p, 0, "cpu", epochs=1)
    save_checkpoint(model, checkpoint, "disjoint", 0, 1)
    loaded, name, seed = load_checkpoint(checkpoint)
    assert name == "disjoint" and seed == 0
    with pytest.raises(ValueError):
        load_checkpoint(checkpoint, name="full")
    clicks = [
        {"id": 3, "line": "[3] textbox 'Body'", "op": "click"},
        {"id": 4, "line": "[4] button 'Preview'", "op": "click"},
    ]
    predictions = predict_actions(loaded, p, encoder, tree, clicks)
    assert predictions == predict_actions(model, p, encoder, tree, clicks)
    assert "Predicted effects" not in click_prompt("Preview", tree, [], clicks)
    assert "Action 1:" in click_prompt("Preview", tree, [], clicks, predictions)
    with pytest.raises(ValueError):
        click_prompt("Preview", tree, [], clicks, predictions[::-1])
    with pytest.raises(ValueError):
        predict_actions(loaded, p, encoder, tree, [{"id": 99, "op": "click"}])


def test_load_raw_and_seedless_checkpoints(tmp_path):
    model = PROTOCOLS["disjoint"].model()
    raw_path = tmp_path / "raw.pt"
    torch.save(model.state_dict(), raw_path)
    with pytest.raises(ValueError):
        load_checkpoint(raw_path)
    loaded, name, seed = load_checkpoint(raw_path, name="disjoint")
    assert name == "disjoint" and seed is None
    for k, v in model.state_dict().items():
        assert torch.equal(v, loaded.state_dict()[k])

    seedless = tmp_path / "seedless.pt"
    torch.save({"arm": "disjoint", "state_dict": model.state_dict()}, seedless)
    _, name2, seed2 = load_checkpoint(seedless)
    assert name2 == "disjoint" and seed2 is None
