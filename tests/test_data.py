import numpy as np
import pytest

from webgnn.data import batch_graphs, edge_control, example, split_rows
from webgnn.features import get_before_and_action, graph, state_feats
from webgnn.metrics import full_f1, structural_f1


def test_empty_and_typed_matches():
    assert structural_f1([0, 0], [0, 0]) == 1
    assert structural_f1([2, 0], [1, 0]) == 0
    assert structural_f1([0, 2], [2, 0]) == 0
    assert structural_f1([0, 1, 2], [0, 1, 0]) == pytest.approx(2 / 3)
    empty = {"new": [], "del": [], "upd": []}
    assert full_f1(empty, empty) == 1
    assert full_f1(dict(empty, new=["x"]), dict(empty, upd=["x"])) == pytest.approx(1 / 3)


def test_empty_sentinel_and_additions(row, encoder):
    s = example(row, encoder)
    assert s["labels"].tolist() == [0, 1, 1, 0]
    assert structural_f1([0, 1, 1, 0], s["labels"]) == 1
    assert full_f1(dict(s["gold"], new=[]), s["gold"]) == pytest.approx(2 / 3)
    assert full_f1(dict(s["gold"], new=[], upd=["different"]), s["gold"]) == pytest.approx(2 / 8)


def test_parse_and_offsets(row, encoder):
    question = row["question"].replace("click [3]", "type [2] [test]")
    tree, tgt, op, text = get_before_and_action(question)
    assert (tgt, op, text) == (2, "TYPE", "test")
    g = graph(tree, tgt, op, encoder, text)
    assert g["X"].shape == (4, 812)
    assert (g["X"][:, 428:] == g["X"][0, 428:]).all()
    assert state_feats("focused: True")[0] == 1
    assert state_feats("focused: False")[0] == -1
    assert state_feats("focused: true")[0] == 0
    other = graph(tree, 3, "SELECT", encoder)
    x, by, targets, ops = batch_graphs([g, other], "cpu")
    assert x.shape == (8, 812)
    assert targets.tolist() == [1, 6] and ops.tolist() == [1, 2]
    for rel in ["parent", "child", "sibling"]:
        src, dst = by[rel]
        assert ((src // 4) == (dst // 4)).all()


def test_rewire_preserves_degrees_by_relation(row, encoder):
    s = example(row, encoder)
    e = s["edges"].copy()
    rewired = edge_control(s, "rewired", np.random.default_rng(1000))["edges"]
    assert np.array_equal(s["edges"], e)
    for rel in range(3):
        for col in [0, 1]:
            assert sorted(e[e[:, 2] == rel, col]) == sorted(rewired[rewired[:, 2] == rel, col])
    assert edge_control(s, "none", None)["edges"].shape == (0, 3)


def test_task_exclusion_precedes_filtering(row):
    train = [dict(row, task_id=i) for i in range(10)]
    raw_test = [
        row,
        dict(
            row,
            task_id=7,
            question="CURRENT OBSERVATION:\n[1] group 'Short'\nCURRENT ACTION: click [1]",
        ),
    ]
    splits = split_rows(train, raw_test)
    tr, te = splits["disjoint"]
    assert len(tr) == 8 and len(te) == 1
    assert not {0, 7} & {s["task_id"] for s in tr}
    tr, te = splits["heldout"]
    assert len(tr) == 7 and len(te) == 3
    assert not {s["task_id"] for s in tr} & {s["task_id"] for s in te}


def test_ids_in_ignores_brackets_inside_names():
    from webgnn.features import ids_in

    assert ids_in("[2] button 'Item [3]'\n[4] textbox 'Note [99]'") == [2, 4]


def test_minilm_deduplicates_and_handles_empty():
    from types import SimpleNamespace

    from webgnn.features import MiniLM

    calls = []

    def fake_encode(texts, **kwargs):
        calls.append(list(texts))
        return np.ones((len(texts), 384), dtype=np.float32)

    enc = MiniLM.__new__(MiniLM)
    enc.model = SimpleNamespace(encode=fake_encode)
    enc.cache = {}

    assert enc([]).shape == (0, 384)
    out = enc(t for t in ["a", "b", "a", "b"])
    assert out.shape == (4, 384)
    assert calls == [["a", "b"]]
