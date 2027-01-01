import json

import numpy as np
import pytest

from experiments import study
from experiments.colab import sha
from experiments.score_panel import verify_sample


def test_reproduction_and_control_registration(tmp_path, monkeypatch):
    weights = tmp_path / "best.pt"
    np.savez(tmp_path / "compound.npz", source_sha256="training")
    weights.write_bytes(b"score")
    cfg = {
        "architecture": "score",
        "references": True,
        "digest": "training",
        "outline": 1,
    }
    monkeypatch.setattr(
        study,
        "read_checkpoint",
        lambda path: {"run": cfg, "step": 4000, "spec": {"context": 8192}},
    )
    run = {"step": 4000, "weights": "best.pt"}
    plan = {
        "panel": "development",
        "out": "feedback.json",
        "arms": [
            {**run, "folder": "base"},
            {**run, "folder": "candidate", "policy": {"alignment_bias": 1.5}},
        ],
    }
    spec = study.specification(plan, tmp_path, 2)
    assert len(spec["seeds"]) == 32
    assert spec["arms"][0]["policy"]["alignment_bias"] == 0
    candidate = spec["arms"][1]
    command = study.command(tmp_path, spec, candidate)
    assert command[command.index("--alignment-bias") + 1] == "1.5"
    file = tmp_path / "plan.json"
    initial = study.lock(file, spec, tmp_path)
    assert study.lock(file, spec, tmp_path) == initial
    with pytest.raises(ValueError, match="batch size"):
        study.specification(plan, tmp_path, 2, batch=0)
    batched = study.specification(plan, tmp_path, 2, batch=4)
    with pytest.raises(ValueError, match="changed"):
        study.lock(file, batched, tmp_path)
    cmd = study.command(tmp_path, batched, candidate)
    assert cmd[cmd.index("--batch") + 1] == "4"
    assert cmd[cmd.index("--backbone-device") + 1] == "cpu"
    work = tmp_path / "source"
    study.snapshot(file, spec, work)
    assert study.specification(plan, tmp_path, 2, code=work) == spec
    with monkeypatch.context() as m:
        from argparse import Namespace

        calls = []

        def verify_replay(cmd, *, cwd, check):
            assert study.specification(plan, tmp_path, 2, code=cwd) == spec
            assert check and "--from-snapshot" not in cmd and "--report" in cmd
            assert cmd[cmd.index("--threads") + 1] == "2"
            assert cmd[cmd.index("--batch") + 1] == "1"
            calls.append(cmd)

        m.setattr(study.subprocess, "run", verify_replay)
        study.replay(
            Namespace(root=tmp_path, plan=file, report=True, prepare=False, workers=1)
        )
        assert len(calls) == 1
    (work / "experiments/score_panel.py").write_text("changed")
    assert study.specification(plan, tmp_path, 2, code=work) != spec
    altered = {**spec, "sources": {**spec["sources"], "src/score_model.py": "changed"}}
    with pytest.raises(ValueError, match="source changed"):
        study.snapshot(file, altered, work)
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        study.lock(file, study.specification(plan, tmp_path, 2), tmp_path)
    cfg["digest"] = "other"
    with pytest.raises(ValueError, match="corpus"):
        study.specification(plan, tmp_path, 2)
    with pytest.raises(ValueError):
        study.local(tmp_path, "../wrong")
    (tmp_path / "base").mkdir()
    (tmp_path / "base" / "sample-71001.json").write_text("{}")
    with pytest.raises(ValueError, match="fresh"):
        study.lock(tmp_path / "second.json", spec, tmp_path)


def test_study_checks_backbone_batch_and_generation_limit(tmp_path, monkeypatch):
    arm = {
        "folder": "demo",
        "weights_sha256": "hash",
        "step": 11000,
        "policy": {},
        "max_steps": 8192,
    }
    valid = {"torch": "2", "seeds": [7, 42], "threads": 1}
    spec = {
        **valid,
        "batch": 1,
        "backbone_device": "cpu",
        "sources": {p: p for p in study.SAMPLER},
    }
    panel = {
        **valid,
        **arm,
        "sampler": spec["sources"],
        "trace": True,
        "capture": 0,
        "architecture": "score",
    }
    monkeypatch.setattr(study, "verify_sample", lambda p, i: None)
    monkeypatch.setattr(study, "read", lambda p: dict(panel))
    study.verify_arm(tmp_path, spec, arm)
    spec.update(batch=2, backbone_device="cuda", gpu="example", cuda="12")
    with pytest.raises(ValueError, match="locked"):
        study.verify_arm(tmp_path, spec, arm)
    panel.update(batch=2, backbone_device="cuda", gpu="example", cuda="12")
    study.verify_arm(tmp_path, spec, arm)
    for k, v in (
        ("cuda", "13"),
        ("gpu", "other"),
        ("batch", 1),
        ("max_steps", 256),
        ("trace", False),
    ):
        with monkeypatch.context() as m:
            m.setitem(panel, k, v)
            with pytest.raises(ValueError, match="locked"):
                study.verify_arm(tmp_path, spec, arm)


def test_resume_checks_raw_rows_and_midi(tmp_path):
    import hashlib

    path = tmp_path / "sample-3"
    rows = np.zeros((2, 6), np.int16)
    np.savez(path.with_suffix(".npz"), rows=rows)
    raw = path.with_suffix(".score.npz")
    midi = path.with_suffix(".mid")
    raw.write_bytes(b"score")
    midi.write_bytes(b"notes")
    info = {
        "seed": 3,
        "midi_notes": 1,
        "midi_sha256": sha(midi),
        "score_sha256": sha(raw),
        "rows_sha256": hashlib.sha256(rows.tobytes()).hexdigest(),
    }
    path.with_suffix(".json").write_text(json.dumps(info))
    assert verify_sample(path, 3) == info
    for p in (midi, raw):
        original = p.read_bytes()
        p.write_bytes(b"edited")
        with pytest.raises(ValueError, match="digest"):
            verify_sample(path, 3)
        p.write_bytes(original)
    np.savez(path.with_suffix(".npz"), rows=rows + 1)
    with pytest.raises(ValueError, match="digest"):
        verify_sample(path, 3)
