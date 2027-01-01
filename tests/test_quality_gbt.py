"""Portable inference and song-level review safeguards, including a toy GBT."""

import hashlib
import json

import numpy as np
import pytest

from experiments import quality_infer as infer


def test_portable_splits_are_float32_but_thresholds_float64():
    # A threshold just below the float32 representation of 0.1. Downcasting
    # the threshold would send these two rows into the same leaf.
    tree = [0, 0.1, [-2.0], [3.0]]
    m = {
        "format": 1,
        "features": ["voice"],
        "bias": 0.5,
        "learning_rate": 0.1,
        "trees": [tree],
    }
    rows = [{"features": {"voice": 0.1}}, {"features": {"voice": 0.09}}]
    np.testing.assert_allclose(
        infer.score(m, rows), 1 / (1 + np.exp(-np.array([0.8, 0.3])))
    )
    with pytest.raises(ValueError):
        infer.matrix([{"features": {"voice": 1, "rating": 4}}], m["features"])
    with pytest.raises(ValueError):
        infer.matrix([{"features": {"voice": float("nan")}}], m["features"])


def test_rank_refuses_unrelated_features(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text("{}\n")
    p.with_suffix(".json").write_text(
        json.dumps({"file_sha256": infer.sha(p), "features_sha256": "a"})
    )
    model = {"review_cutoff": None, "features_sha256": "b"}
    with pytest.raises(ValueError, match="feature version"):
        infer.rank(model, [p], tmp_path / "ranked")


def test_gbt_export_and_true_holdout(tmp_path):
    pytest.importorskip("sklearn")
    from experiments import quality_gbt as gbt

    root = tmp_path / "sample"
    root.mkdir()
    out = tmp_path / "models"
    (root / "protocol.md").write_text("Toy listening plan")
    rng = np.random.default_rng(16)

    def write(split, n):
        path = root / (split + ".jsonl")
        with path.open("w") as f:
            for i in range(n):
                label = i % 4 == 0
                k = hashlib.sha256(f"{split}-{i}".encode()).hexdigest()
                row = {
                    "uid": split + str(i),
                    "source": "test",
                    "lane": "random" if i % 3 == 0 else "challenge",
                    "split": split,
                    "features": {"a": float(label), "b": float(rng.normal())},
                    "bad": int(label),
                    "verdict": "bad" if label else "keep",
                }
                row.update(
                    dict.fromkeys(("group", "id", "audio_sha256", "midi_sha256"), k)
                )
                f.write(json.dumps(row) + "\n")
        return path

    write("fit", 110)
    # No assessment file exists yet.
    gbt.fit(root, out)
    model = json.loads((out / "gbt.json").read_text())
    assert len(model["trees"]) == 60 and len(model["training_ids"]) == 110
    assert model["review_cutoff"] is not None
    path = write("assessment", 40)
    data = path.read_text()
    first = json.loads(data.splitlines()[0])
    path.write_text(data.replace(first["group"], model["training_groups"][0]))
    with pytest.raises(ValueError, match="overlap"):
        gbt.assess(root, out)
    path.write_text(data)
    gbt.assess(root, out)
    report = json.loads((out / "evaluation.json").read_text())
    assert report["summary"]["auc"] == 1
    assert report["summary"]["top_ten"]["tp"] == 10
    assert report["summary"]["half"]["missed"] == []
    with pytest.raises(FileExistsError):
        gbt.save(out / "gbt.json", {})
    assert gbt.choose(np.array([1, 0, 1]), np.array([0.95, 0.25, 0.75])) is None


def test_zero_positive_and_low_support_are_explicit():
    pytest.importorskip("sklearn")
    from experiments import quality_gbt as gbt

    ids = np.array(["u", "v", "w"])
    result = gbt.evaluate(np.zeros(3, dtype=int), np.zeros(3), ids)
    assert result["auc"] is None and result["average_precision"] is None
    assert result["half"]["recall"] is None and result["half"]["precision"] is None
    assert gbt.interval(0, 0) is None
    with pytest.raises(ValueError, match="Too few"):
        gbt.oof(np.zeros((3, 1)), np.array([0, 1, 0]))
