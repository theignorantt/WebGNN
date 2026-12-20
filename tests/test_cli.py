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
