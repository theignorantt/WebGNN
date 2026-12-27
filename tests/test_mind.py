"""Offline regression tests for the Mind2Web selection and filtering protocols."""
import json

import numpy as np
import pytest
import torch

from webgnn.mind2web import main
from webgnn.mind_data import encode_step, load_steps, raw_rows, steps, write_steps
from webgnn.mind_model import accuracy, load_selector, rank, train_selector
from webgnn.mind_prompts import build_histories, comparisons, summarize_answers


def raw_example():
    return {
        "annotation_id": "trajectory",
        "confirmed_task": "Open a draft",
        "cleaned_html": '<html backend_node_id="1"><button backend_node_id="2"><text>Draft</text></button><a backend_node_id="3">Home</a></html>',
        "pos_candidates": [
            {"backend_node_id": "2", "is_original_target": True, "attributes": "{}"}
        ],
        "neg_candidates": [{"backend_node_id": "3", "attributes": "{}"}],
        "operation": {"op": "CLICK", "value": ""},
    }


def prepared(encoder):
    row = raw_example()
    flat = dict(
        row,
        operation=json.dumps(row["operation"]),
        pos_candidates=[json.dumps(r) for r in row["pos_candidates"]],
    )
    meta, g = next(steps([flat], "test_task"))
    return encode_step(meta, g, encoder)


def test_format_and_cache(tmp_path, encoder):
    row = raw_example()
    source = tmp_path / "demonstrations.jsonl"
    source.write_text(json.dumps(dict(row, actions=[row])) + "\n")
    train = encode_step(*next(steps(raw_rows([source]), "train")), encoder)
    test = prepared(encoder)
    assert test["X"].shape == (3, 408)
    assert test["target_local"] == train["target_local"]
    assert "Draft" in test["texts_rich"][test["cand"][test["target_local"]]]
    file = tmp_path / "data.parquet"
    assert write_steps(file, [train]) == 1
    cached = next(load_steps(file))
    for k in ("X", "q", "edges", "cand"):
        np.testing.assert_array_equal(test[k], cached[k])


def test_filter_limit_is_before_parsing(encoder):
    row = raw_example()
    invalid = dict(row, pos_candidates=[])
    assert not list(steps([invalid, row], "test_task", limit=1))
    assert len(list(steps([invalid, row], "test_task", limit=2))) == 1


@pytest.mark.parametrize("kind", ["gnn", "mlp"])
def test_selector_is_label_free(encoder, kind, tmp_path):
    s = prepared(encoder)
    m = train_selector([s], kind, 0, "cpu", epochs=1)
    order = rank(m, {k: v for k, v in s.items() if k != "target_local"})
    assert sorted(order) == [0, 1]
    assert accuracy(m, [s])["steps"] == 1
    if kind == "gnn":
        torch.save(m.state_dict(), tmp_path / "m.pt")
        assert rank(load_selector(tmp_path / "m.pt", "cpu"), s) == order


def test_paired_prompts_do_not_leak_current_target(encoder):
    item = prepared(encoder)
    other = dict(item, target_local=1 - item["target_local"])
    left = list(comparisons([item], [[1, 0]]))
    right = list(comparisons([other], [[1, 0]]))
    assert [p["prompt"] for p in left] == [p["prompt"] for p in right]
    a, b, c = build_histories([item, other, dict(item, annotation_id="next")])
    assert not a and "Draft" in b and not c


def test_filter_misses_vs_picker_errors():
    item = dict(
        cand=list(range(12)),
        texts_rich=[str(i) for i in range(12)],
        target_local=11,
        annotation_id="a",
        op="CLICK",
        task="Select",
    )
    cases = list(comparisons([item, dict(item, target_local=0)], [list(range(12))] * 2))
    assert len(cases[1]["indices"]) == 10
    result = summarize_answers(
        cases,
        {"0-all": '{"idx": 11}', "0-top10": '{"idx":0}', "1-all": "bad", "1-top10": '{"idx":1}'},
    )
    assert result["top10"]["omitted"] == 1 and result["top10"]["wrong_choice"] == 1
    assert result["all"]["correct"] == 2 and result["all"]["invalid"] == 1
    with pytest.raises(ValueError, match="Missing response"):
        summarize_answers(cases, {})
    mismatched = [
        dict(id="0-all", step=0, arm="all", indices=[0, 1], target=0),
        dict(id="1-top10", step=1, arm="top10", indices=[0, 1], target=0),
    ]
    with pytest.raises(ValueError, match="same steps"):
        summarize_answers(mismatched, {"0-all": '{"idx":0}', "1-top10": '{"idx":0}'})


def test_filter_cli(tmp_path, encoder, capsys):
    step = prepared(encoder)
    for split in ["train", "test_task", "test_website", "test_domain"]:
        write_steps(tmp_path / f"{split}.parquet", [step])
    out = tmp_path / "fit"
    main(["train", "--data", str(tmp_path), "--out", str(out), "--device", "cpu", "--epochs", "1"])
    req = tmp_path / "prompts"
    main(
        [
            "prompts",
            "--data",
            str(tmp_path / "test_task.parquet"),
            "--checkpoint",
            str(out / "gnn-0.pt"),
            "--out",
            str(req),
            "--device",
            "cpu",
        ]
    )
    requests = [json.loads(s) for s in (req / "requests.jsonl").read_text().splitlines()]
    assert all(set(item) == {"id", "prompt"} for item in requests)
    responses = tmp_path / "replies.jsonl"
    responses.write_text(
        "".join(json.dumps(dict(id=r["id"], reply='{"idx":0}')) + "\n" for r in requests)
    )
    capsys.readouterr()
    main(["score", "--responses", str(responses), "--labels", str(req / "labels.jsonl")])
    assert json.loads(capsys.readouterr().out)["top10"]["recall"] == 1.0


def test_native_training_files(tmp_path):
    files = []
    for name in ["train_2", "train_10", "train_1"]:
        path = tmp_path / (name + ".json")
        path.write_text(
            json.dumps([dict(annotation_id=name, confirmed_task="Open", actions=[raw_example()])])
        )
        files.append(path)
    nested = list(steps(raw_rows(files), "train"))
    assert [m["annotation_id"] for m, g in nested] == ["train_1", "train_10", "train_2"]
    files[0].write_text("{}")
    with pytest.raises(ValueError, match="JSON array"):
        list(raw_rows(files[:1]))


def test_prepare_numpy_strict_flag(tmp_path, monkeypatch):
    import numpy as np

    monkeypatch.setattr(np, "__version__", "1.26.4")
    src = tmp_path / "train.jsonl"
    src.write_text(json.dumps(dict(raw_example(), actions=[raw_example()])) + "\n")
    with pytest.raises(RuntimeError, match="NumPy 2.2.6"):
        main(
            [
                "prepare",
                "--split",
                "train",
                "--files",
                str(src),
                "--out",
                str(tmp_path / "out.parquet"),
                "--strict-reproduction",
            ]
        )
