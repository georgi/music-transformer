import ast
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from experiments.colab import monitor, remote_script
from experiments.pretrain import run
from src.compound_codec import VERSION
from src.music_corpus import LAKH_SHA, tokenizer
from src.pretraining import read_checkpoint


def test_pretrain_pair(tmp_path):
    vocab = tokenizer().vocab
    note = [
        vocab["MASK_None"],
        vocab["Position_0"],
        vocab["Program_0"],
        vocab["Pitch_64"],
        vocab["Velocity_95"],
        vocab["Duration_0.1.4"],
    ]
    other = [*note[:3], vocab["Pitch_60"], *note[4:]]
    bar = [
        [vocab["Bar_None"], 0, 0, 0, 0, 0],
        [vocab["TimeSig_4/4"], 0, 0, 0, 0, 0],
        note,
        note,
        other,
    ]
    song = np.asarray(bar * 3, dtype=np.int16)
    cache = tmp_path / "data.npz"
    fields = {}
    for part in ("train", "validation"):
        fields[part] = song
        fields[part + "_lengths"] = [len(song)]
    np.savez(
        cache,
        source=LAKH_SHA,
        version=VERSION,
        vocab=json.dumps(vocab),
        source_sha256="test",
        **fields,
    )
    for view in ("unique", "ordered"):
        root = tmp_path / view
        args = {
            "view": view,
            "context": 12,
            "first": 2,
            "steps": 4,
            "width": 32,
            "layers": 1,
            "effective": 2,
            "micro": 1,
            "device": "cpu",
            "full_every": 2,
        }
        run(root, cache, **args)
        saved = read_checkpoint(root / "last.pt")
        assert saved["step"] == 4 and saved["run"]["restart"] == 2
        assert saved["run"]["view"] == view
        assert "test_loss" not in (root / "metrics.jsonl").read_text()
        assert torch.isfinite(next(iter(saved["model"].values()))).all()


@pytest.mark.parametrize("changed", [False, True])
def test_temporary_resume_backup_survives_until_verified_completion(tmp_path, changed):
    from experiments.colab import finish_optimizer_backup

    raw = json.dumps({"step": 1000, "train_loss": 1.23}) + "\n"
    saved = raw + "Saved step 1000\n"
    finished = (
        saved + "Experiment complete 2000 | best 1000 | full validation 1.2\nExit=0\n"
    )
    events = iter([saved, finished])
    downloads = []

    def call(command, remote, target, **kwargs):
        downloads.append(remote)
        if remote.endswith("progress.log"):
            Path(target).write_text(next(events))
        elif remote.endswith(".pt"):
            with ZipFile(target, "w") as archive:
                archive.writestr("metadata", remote)
        else:
            Path(target).write_text(raw)

    monitor(call, tmp_path, steps=2000, interval=0, temporary_optimizer=True)
    assert sum(x.endswith("/last.pt") for x in downloads) == 1
    assert sum(x.endswith("/best.pt") for x in downloads) == 2
    last = tmp_path / "last.pt"
    assert last.exists()
    if changed:
        last.write_bytes(b"replacement")
    finish_optimizer_backup(tmp_path)
    assert last.exists() == changed
    assert (tmp_path / "best.pt").is_file()
    assert (tmp_path / "loss.csv").is_file()


@pytest.mark.parametrize("weights_only", [False, True])
def test_monitor_download(tmp_path, weights_only):
    raw = json.dumps({"step": 4, "train_loss": 1.23}) + "\n"

    def call(command, remote, target, **kwargs):
        assert command == "download"
        if remote.endswith("progress.log"):
            Path(target).write_text(
                raw
                + "Saved step 4\nExperiment complete 4 | best 4 | full validation 1.2\nExit=0\n"
            )
        elif remote.endswith(".pt"):
            with ZipFile(target, "w") as archive:
                archive.writestr("metadata", "ok")
        else:
            Path(target).write_text(raw)

    monitor(call, tmp_path, steps=4, interval=0, weights_only=weights_only)
    assert (tmp_path / "weights-only-step").exists() == weights_only
    assert (tmp_path / "last.pt").exists() != weights_only
    assert (tmp_path / "metrics.jsonl").read_text() == raw
    assert (tmp_path / "loss.html").is_file()
    assert (tmp_path / "best.pt").is_file()
    code = remote_script(["python", "-m", "experiments.pretrain", "--view", "unique"])
    compile(code, "job", "exec")
    subprocess.run(
        ["bash", "-n"],
        input=ast.literal_eval(code.split("script=", 1)[1].splitlines()[0]),
        text=True,
        check=True,
    )


@pytest.mark.parametrize(
    "script,log,contact,attempts",
    [
        ("payload", False, False, 1),
        ("payload", True, False, 0),
        (None, False, False, 0),
        ("payload", False, True, 0),
    ],
)
def test_stalled_kernel_recovery(tmp_path, monkeypatch, script, log, contact, attempts):
    from experiments import colab

    calls = []
    listings = []
    successful_contact = False

    def call(command, remote, *args, **kwargs):
        nonlocal successful_contact
        if command == "ls":
            listings.append(remote)
            items = "code.zip\nlakh.npz\ncompound/\n" + (
                "progress.log\n" if log else ""
            )
            return subprocess.CompletedProcess([], 0, stdout=items)
        assert command == "download"
        if contact and not successful_contact:
            successful_contact = True
            Path(args[0]).write_text("")
            return
        raise subprocess.CalledProcessError(1, ["colab"])

    monkeypatch.setattr(colab, "start_attached", lambda _, js: calls.append(js))
    with pytest.raises(subprocess.CalledProcessError):
        colab.monitor(call, tmp_path, steps=4, interval=0, staged_script=script)
    assert calls == ["payload"] * attempts
    if contact or not script:
        assert not listings
