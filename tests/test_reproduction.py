"""Tests for the offline checks and the optional request client."""
import json
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from examples.answer_mind2web import run
from examples.check_disjoint import preflight, verify
from examples.rescore_miniwob import read_trials
from webgnn import cli


def test_audited_run(tmp_path, row, encoder, monkeypatch):
    monkeypatch.setattr(cli, "MiniLM", lambda *a: encoder)
    no_edits = dict(
        row,
        reward_model={
            "ground_truth": "New items:\n[5] text 'Hi'\nDeleted items:\nNone\nUpdated items:\nNone"
        },
    )
    train = [dict(row, task_id=idx) for idx in range(1, 5)]
    for name, rows in [("train", train), ("test", [row, no_edits])]:
        pq.write_table(pa.Table.from_pylist(rows), tmp_path / f"{name}.parquet")
    out = tmp_path / "fit"
    cli.main(
        [
            "train",
            "--protocol",
            "disjoint",
            "--epochs",
            "1",
            "--all-seeds",
            "--device",
            "cpu",
            "--data",
            str(tmp_path),
            "--out",
            str(out),
        ]
    )
    settings = json.loads((out / "settings.json").read_text())
    fields = ("label_counts", "initial_sha256", "epoch_order_sha256")
    expected = {"settings": settings, "seeds": {}}
    for seed in settings["seeds"]:
        audit = json.loads((out / f"seed{seed}-audit.json").read_text())
        expected["seeds"][str(seed)] = {k: audit[k] for k in fields}
    observed = verify(out, expected)
    mean = json.loads((out / "metrics.json").read_text())["mean"]["structural_f1"]
    assert observed["mean_structural_f1"] == pytest.approx(mean)
    with pytest.raises(ValueError, match="epochs"):
        preflight(tmp_path, expected)
    (out / "seed1.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint"):
        verify(out, expected)


def test_resume_requests(tmp_path):
    requests = tmp_path / "requests.jsonl"
    requests.write_text(json.dumps(dict(id="question-1", prompt="Pick an entry")) + "\n")
    calls = []

    def fake(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"idx":2}'))]
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake)))
    out = tmp_path / "replies.jsonl"
    run(client, requests, "model", out)
    run(client, requests, "model", out)
    assert len(calls) == 1 and calls[0]["messages"] == [
        {"role": "user", "content": "Pick an entry"}
    ]
    assert json.loads(out.read_text())["reply"] == '{"idx":2}'
    with pytest.raises(ValueError, match="fresh file"):
        run(client, requests, "other", out)
    requests.write_text(json.dumps(dict(id="test", prompt="abc", target=1)))
    with pytest.raises(ValueError, match="requests.jsonl"):
        run(client, requests, "model", out)
    assert len(calls) == 1

    # Resuming against a different request split fails before sending API calls.
    other_req = tmp_path / "other_requests.jsonl"
    other_req.write_text(json.dumps(dict(id="question-2", prompt="Other")) + "\n")
    with pytest.raises(ValueError, match="not in requests.jsonl"):
        run(client, other_req, "model", out)
    assert len(calls) == 1

    # Missing content from API raises instead of silently scoring as index 0.
    empty_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **_: SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=None))]
                )
            )
        )
    )
    with pytest.raises(RuntimeError, match="Missing message content"):
        run(empty_client, other_req, "model", tmp_path / "empty_out.jsonl")


def test_trial_logs(tmp_path):
    trial = tmp_path / "trial.json"
    summary = tmp_path / "summary.json"
    trial.write_text('{"steps":[]}')
    summary.write_text('{"by_task":{}}')
    assert list(read_trials([trial, summary])) == [{"steps": []}]
