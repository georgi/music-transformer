import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from experiments import panel_transfer as pt
from experiments.colab_replay import assembly


def study(tmp_path):
    group = tmp_path / "panels" / "score" / "development"
    group.mkdir(parents=True)
    root = tmp_path / "panels"
    plan = {"arms": [{"weights": "score/best.pt", "folder": "score/development"}]}
    panel = {"seeds": [11, 12, 13], "weights_sha256": "abc"}
    spec = {
        "arms": [dict(**plan["arms"][0], weights_sha256="abc")],
        "batch": 2,
        "seeds": panel["seeds"],
    }
    (root / "study.json").write_text(json.dumps(plan))
    (root / "study.lock").write_text(json.dumps({"spec": spec}))
    (root / "study.sources.zip").write_bytes(b"snapshot")
    (group / "panel.json").write_text(json.dumps(panel))
    (root / "comparison.json").write_text("{}")
    return root, plan, group


def produce(group, seed):
    sample = group / f"sample-{seed}"
    sample.with_suffix(".npz").write_bytes(b"rows")
    sample.with_suffix(".score.npz").write_bytes(b"score")
    meta = {"seed": seed, "score_sha256": hashlib.sha256(b"score").hexdigest()}
    if seed != 13:
        sample.with_suffix(".mid").write_bytes(b"midi")
        meta.update(midi_notes=71, midi_sha256=hashlib.sha256(b"midi").hexdigest())
    sample.with_suffix(".json").write_text(json.dumps(meta))


def test_backup_whole_batches_and_only_discard_matching_results(tmp_path, capsys):
    root, plan, group = study(tmp_path)
    ready = set()
    produce(group, 11)
    pt.snapshot(root, ready)
    assert not ready
    produce(group, 12)
    pt.snapshot(root, ready)
    assert len(ready) == 1
    produce(group, 13)
    pt.snapshot(root, ready)
    pt.snapshot(root, ready)
    log = capsys.readouterr().out
    assert len(pt.MESSAGE.findall(log)) == 2
    local = tmp_path / "local"
    local.mkdir()
    requests = []

    def download(call, remote, dest):
        requests.append(remote)
        shutil.copyfile(tmp_path / Path(remote).name, dest)

    saved = {}
    for remote in ("", "checks-abc"):
        pt.receive(None, download, local, remote, log, plan, {"score": "abc"}, saved)
    assert requests == ["songs-000-0000.zip", "songs-000-0002.zip"]
    candidate = local / "batches" / requests[0]
    with (
        zipfile.ZipFile(candidate) as z,
        pytest.raises(ValueError, match="Wrong song batch"),
    ):
        pt.validate(z, candidate.name, {"arms": []})
    (group / "sample-11.npz").write_bytes(b"corruption")
    pt.finish(root, plan)
    shutil.copyfile(root.parent / "panels.zip", local / "panels.zip")
    with pytest.raises(ValueError, match="differ"):
        pt.discard_verified_copies(local, log)
    assert candidate.is_file()
    produce(group, 11)
    pt.finish(root, plan)
    shutil.copyfile(root.parent / "panels.zip", local / "panels.zip")
    pt.discard_verified_copies(local, log)
    assert not list((local / "batches").iterdir())


def test_backup_rejects_bad_scores_and_wrong_members(tmp_path, capsys):
    root, plan, group = study(tmp_path)
    produce(group, 11)
    produce(group, 12)
    (group / "sample-11.score.npz").write_bytes(b"different")
    pt.snapshot(root, set())
    name, digest = pt.MESSAGE.findall(capsys.readouterr().out)[0]
    bad = tmp_path / name
    assert pt.digest(bad) == digest
    with zipfile.ZipFile(bad) as z, pytest.raises(ValueError, match="score mismatch"):
        pt.validate(z, name, plan)
    produce(group, 11)
    pt.snapshot(root, set())
    with zipfile.ZipFile(bad, "a") as z:
        z.writestr("other.pt", b"checkpoint")
    with zipfile.ZipFile(bad) as z, pytest.raises(ValueError, match="members"):
        pt.validate(z, name, plan)


def test_frozen_generation_reassembly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "replay-000.000"
    with zipfile.ZipFile(source, "w") as z:
        z.writestr("experiments/study.py", b"# old source")
    marker = tmp_path / "replay-001.000"
    marker.write_bytes(b"data")
    files = {
        "sources.zip": ("replay-000", 1, pt.digest(source)),
        "panels/compound.npz": ("replay-001", 1, pt.digest(marker)),
    }
    plan = {"panel": "development", "arms": []}
    script = assembly(files, plan, 8).replace("/content", str(tmp_path))
    subprocess.run([sys.executable, "-c", script], check=True)
    assert (tmp_path / "experiments/study.py").read_text() == "# old source"
    assert (tmp_path / "panels/compound.npz").read_bytes() == b"data"
    assert json.loads((tmp_path / "panels/study.json").read_text()) == plan
    code = (tmp_path / "recover.py").read_text()
    compile(code, "recover", "exec")
    assert "experiments.study" in code and "score_train" not in code
    marker.write_bytes(b"wrong")
    with pytest.raises(subprocess.CalledProcessError):
        subprocess.run([sys.executable, "-c", script], check=True)
