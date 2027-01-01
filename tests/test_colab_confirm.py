"""Use toy bytes at every named seed to exercise CPU and remote checks."""

import hashlib
import io
import json
import zipfile

import numpy as np
import pytest

from experiments import checked_panels, study
from experiments import colab_confirm as confirm
from experiments.colab import sha


@pytest.fixture
def trial(tmp_path, monkeypatch):
    np.savez(tmp_path / "compound.npz", source_sha256="training")
    (tmp_path / "train-fingerprints.npz").write_bytes(b"index")
    (tmp_path / "player").mkdir()
    (tmp_path / "player/best.pt").write_bytes(b"selected")
    monkeypatch.setattr(
        study,
        "read_checkpoint",
        lambda path: {
            "run": {"architecture": "score", "digest": "training", "references": True},
            "step": 11,
            "spec": {"context": 8192},
        },
    )
    arm = {"step": 11, "weights": "player/best.pt"}
    plan = {
        "out": "comparison.json",
        "panel": "confirmation",
        "arms": [
            {**arm, "folder": "player/base", "policy": {}},
            {
                **arm,
                "folder": "player/new",
                "policy": {"revisit_cost": 1.5, "distant_bias": 1.5},
            },
        ],
    }
    return tmp_path, tmp_path / "held", plan


def test_shortlist_freezes_data_and_policies_before_gpu(trial):
    root, out, plan = trial
    with pytest.raises(ValueError, match="confirmation"):
        confirm.freeze(root, out, {**plan, "panel": "development"}, 8)
    dup = [{**a, "policy": {}} for a in plan["arms"]]
    with pytest.raises(ValueError, match="Duplicate"):
        confirm.freeze(root, out, {**plan, "arms": dup}, 8)
    registered = confirm.freeze(root, out, plan, 8)
    assert registered == json.loads((out / "selection.json").read_text())
    assert len(registered["config"]["frozen"]["seeds"]) == 64
    assert registered["config"]["frozen"]["backbone_device"] == "cuda"
    with pytest.raises(ValueError, match="new folder"):
        confirm.freeze(root, out, plan, 8)
    inputs = confirm.verify_inputs(root, out, registered)
    assert len(inputs) == 5
    (root / "player/best.pt").write_bytes(b"replaced")
    with pytest.raises(ValueError, match="inputs"):
        confirm.verify_inputs(root, out, registered)


def test_confirming_archive_requires_exact_settings_and_valid_score_rows(trial):
    root, out, plan = trial
    lock = confirm.freeze(root, out, plan, 8)
    config = lock["config"]
    spec = dict(config["frozen"], torch="2", cuda="12", gpu="test")
    reg = {"registered": "when", "spec": spec}
    archive = out / "panels.zip"
    rows = np.zeros((1, 6), dtype=np.int16)
    memory = io.BytesIO()
    np.savez(memory, rows=rows)
    with zipfile.ZipFile(archive, "w") as z:
        z.write(out / "sources.zip", "study.sources.zip")
        z.writestr("study.json", json.dumps(plan))
        z.writestr("study.lock", json.dumps(reg))
        z.writestr("comparison.json", json.dumps({"registration": reg}))
        for arm in spec["arms"]:
            cfg = {
                **arm,
                **{k: v for k, v in spec.items() if k != "arms"},
                "architecture": "score",
                "capture": 0,
                "trace": True,
                "sampler": {p: spec["sources"][p] for p in study.SAMPLER},
            }
            name = arm["folder"]
            z.writestr(name + "/panel.json", json.dumps(cfg))
            for seed in spec["seeds"]:
                f = name + "/sample-" + str(seed)
                z.writestr(f + ".npz", memory.getvalue())
                z.writestr(f + ".score.npz", memory.getvalue())
                z.writestr(
                    f + ".json",
                    json.dumps(
                        {
                            "seed": seed,
                            "score_sha256": hashlib.sha256(
                                memory.getvalue()
                            ).hexdigest(),
                            "rows_sha256": hashlib.sha256(rows.tobytes()).hexdigest(),
                        }
                    ),
                )
    changed = dict(config, frozen=dict(config["frozen"], corpus="changed"))
    with pytest.raises(ValueError, match="frozen"):
        checked_panels.publish(out, changed, sha(archive))
    assert not (out / "panels").exists()
    checked_panels.publish(out, config, sha(archive))
    assert confirm.verify_received(out, lock) == {"registration": reg}
    np.savez(out / "panels/player/new/sample-92001.npz", rows=rows + 1)
    with pytest.raises(ValueError, match="digest"):
        confirm.verify_received(out, lock)
