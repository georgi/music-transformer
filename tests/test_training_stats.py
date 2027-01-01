import csv
import hashlib
import json

import pytest

from training_stats import export, history


def test_standalone_classical_report(tmp_path):
    (tmp_path / "run.json").write_text(json.dumps({"classical": {}}))
    (tmp_path / "compound.jsonl").write_text('{"step": 25, "train_loss": 7.5}\n')
    export(tmp_path)
    html = (tmp_path / "loss.html").read_text()
    assert "OpenScore classical" in html and "LAKH MIDI" not in html
    with (tmp_path / "loss.csv").open() as f:
        assert next(csv.DictReader(f))["run"] == "classical"


def test_classical_held_out_result_is_bound_to_best_checkpoint(tmp_path):
    (tmp_path / "run.json").write_text(json.dumps({"classical": {}, "corpus": "a"}))
    (tmp_path / "compound.jsonl").write_text(
        '{"step": 25, "validation_loss": 3.2, "full": true}\n'
        '{"step": 50, "validation_loss": 3.4, "full": true}\n'
    )
    (tmp_path / "best.pt").write_bytes(b"selected")
    (tmp_path / "evaluation").mkdir()
    (tmp_path / "evaluation/test.json").write_text(
        json.dumps(
            {
                "corpus": "a",
                "step": 25,
                "weights": hashlib.sha256(b"selected").hexdigest(),
                "results": {"all": {"notes": 915, "windows": 5, "bits_per_note": 3.6}},
            }
        )
    )
    export(tmp_path)
    with (tmp_path / "loss.csv").open() as f:
        best, last = csv.DictReader(f)
    assert best["test_loss"] == "3.6" and not last["test_loss"]
    assert best["test_notes"] == "915" and best["test_chunks"] == "5"
    (tmp_path / "best.pt").write_bytes(b"other")
    with pytest.raises(ValueError, match="checkpoint"):
        export(tmp_path)


def test_resume_discards_abandoned_records():
    rows = list(
        history(
            [
                {"step": 1, "train_loss": 5},
                {"step": 2, "train_loss": 4},
                {"step": 2, "validation_loss": 4, "full": False},
                {"step": 3, "train_loss": 3},
                {"step": 2, "train_loss": 3.9},
                {"step": 2, "validation_loss": 3.8, "full": True},
            ]
        )
    )
    assert rows == [
        {"step": 1, "train_loss": 5},
        {"step": 2, "train_loss": 3.9, "full_validation_loss": 3.8},
    ]


def test_export_stream_and_history(tmp_path):
    records = [json.dumps({"step": i, "train_loss": 10 - i}) for i in range(1, 11)]
    (tmp_path / "lakh-8192-v1.jsonl").write_text("\n".join(records[:9]))
    stream = tmp_path / "resume.log"
    stream.write_text(
        "status\n"
        + "\n".join(records[7:])
        + '\n{"step":10,"validation_loss":0.5,"full":false}\n{"step":'
    )
    export(tmp_path, stream)
    with (tmp_path / "loss.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10
    assert rows[-1]["train_mean_10"] == "4.5"
    assert rows[-1]["quick_validation_loss"] == "0.5"
    assert "__ROWS__" not in (tmp_path / "loss.html").read_text()
    assert "forecast_loss" not in rows[-1]


def test_weighted_forecast_is_separate_from_score(tmp_path):
    log = [
        {
            "step": 1,
            "train_loss": 2.0,
            "forecast_loss": 0.1,
            "objective": 2.1,
            "notes": 902,
        },
        {"step": 1, "validation_loss": 1.8, "full": True, "validation_notes": 1010},
    ]
    (tmp_path / "compound.jsonl").write_text("\n".join(map(json.dumps, log)))
    export(tmp_path)
    with (tmp_path / "loss.csv").open() as f:
        (row,) = csv.DictReader(f)
    assert row["train_loss"] == "2.0"
    assert row["forecast_loss"] == "0.1"
    assert row["objective"] == "2.1"
    assert row["full_validation_loss"] == "1.8"
    assert row["notes"] == "902" and row["validation_notes"] == "1010"


def test_motif_metrics_keep_sounding_note_loss_separate(tmp_path):
    (tmp_path / "run.json").write_text(json.dumps({"classical": {}}))
    (tmp_path / "compound.jsonl").write_text(
        '{"step":25,"train_loss":4.0,"motif_bars":240,"motif_loss":0.5,"objective":4.125}\n'
        '{"step":25,"validation_loss":4.2,"full":true,"validation_motif_loss":0.45,"validation_motif_bars":200,"validation_motif_returns":20,"validation_motif_rate":0.11}\n'
    )
    export(tmp_path)
    with (tmp_path / "loss.csv").open() as f:
        row = next(csv.DictReader(f))
    assert row["train_loss"] == "4.0" and row["objective"] == "4.125"
    assert row["motif_loss"] == "0.5" and row["validation_motif_loss"] == "0.45"
    assert (
        row["full_validation_loss"] == "4.2" and row["validation_motif_returns"] == "20"
    )
    assert "forecast_loss" not in row
