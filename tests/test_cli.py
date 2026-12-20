import json

import pyarrow as pa
import pyarrow.parquet as pq

from webgnn import cli


def test_end_to_end(tmp_path, row, encoder, monkeypatch, capsys):
    monkeypatch.setattr(cli, "MiniLM", lambda *a: encoder)
    for name, t in [("train", 1), ("test", 0)]:
        pq.write_table(pa.Table.from_pylist([dict(row, task_id=t)]), tmp_path / f"{name}.parquet")
    out = tmp_path / "run"
    cli.main(
        [
            "train",
            "--protocol",
            "full",
            "--data",
            str(tmp_path),
            "--epochs",
            "1",
            "--out",
            str(out),
            "--device",
            "cpu",
        ]
    )
    result = json.loads(capsys.readouterr().out)
    cli.main(
        [
            "evaluate",
            "--data",
            str(tmp_path),
            "--checkpoint",
            str(out / "seed0.pt"),
            "--device",
            "cpu",
        ]
    )
    replay = json.loads(capsys.readouterr().out)
    assert result["mean"] == replay["metrics"]


def test_audit_and_order(tmp_path, row, encoder, monkeypatch):
    import hashlib

    import numpy as np

    from webgnn.tracking import file_digest

    monkeypatch.setattr(cli, "MiniLM", lambda *a: encoder)
    train = [dict(row, task_id=i) for i in range(1, 7)]
    unchanged = dict(
        row,
        reward_model={
            "ground_truth": "New items:\nNone\nDeleted items:\nNone\nUpdated items:\nNone"
        },
    )
    for name, rows in [("train", train), ("test", [row, unchanged])]:
        pq.write_table(pa.Table.from_pylist(rows), tmp_path / f"{name}.parquet")
    out = tmp_path / "retrain"
    cli.main(
        [
            "train",
            "--protocol",
            "disjoint",
            "--data",
            str(tmp_path),
            "--epochs",
            "2",
            "--out",
            str(out),
            "--device",
            "cpu",
        ]
    )
    settings = json.loads((out / "settings.json").read_text())
    log = json.loads((out / "seed0-audit.json").read_text())
    metrics = json.loads((out / "seed0.json").read_text())
    assert settings["changed_test_size"] == 1
    assert log["checkpoint_sha256"] == file_digest(out / "seed0.pt")
    assert len(log["test"]) == 2 and len(log["loss"]) == 2
    assert (
        metrics["structural_f1"]
        == (metrics["changed_structural_f1"] + metrics["unchanged_structural_f1"]) / 2
    )
    rng = np.random.RandomState(0)
    digest = hashlib.sha256()
    order = list(range(len(train)))
    for _ in range(2):
        rng.shuffle(order)
        digest.update(np.array(order, dtype="<i8").tobytes())
    assert digest.hexdigest() == log["epoch_order_sha256"]
