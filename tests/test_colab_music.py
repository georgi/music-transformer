import subprocess
import sys
from pathlib import Path

import pytest
import torch
from symusic import Score

import colab_train
from src.colab_music import batch, chunks, generate, prepare, tokenizer, train


def test_training_resume_and_decode(tmp_path):
    tok = tokenizer()
    for part in ("train", "validation"):
        folder = tmp_path / "midi" / part
        folder.mkdir(parents=True)
        source = next(Path("midi/snes", part).glob("*.mid"))
        (folder / "song.mid").write_bytes(source.read_bytes())
    root = tmp_path / "run"
    songs = prepare(root, tok, tmp_path / "midi")
    with pytest.raises(ValueError, match="Dataset changed"):
        prepare(root, tok, tmp_path / "other")
    for part in songs:
        songs[part] = [songs[part][0][:200]]
    seq = chunks(songs["train"], tok, 64)
    assert max(map(len, seq)) <= 64
    assert sum(int(x[-1] == tok["EOS_None"]) for x in seq) == 1
    assert torch.equal(torch.cat([x[1:] for x in seq])[:-1], songs["train"][0])
    assert batch([seq[0], seq[0][:2]], tok["PAD_None"], "cpu")["labels"][1, -1] == -100
    opts = {
        "steps": 2,
        "width": 64,
        "layers": 1,
        "context": 64,
        "micro": 1,
        "effective": 2,
        "device": "cpu",
    }
    train(root, tok, songs, stop_at=1, **opts)
    history = train(root, tok, songs, **opts)
    assert [row[0] for row in history] == [1, 2]
    assert Score(generate(root, new_tokens=60, device="cpu")).note_num() > 0


@pytest.mark.parametrize("fail", [True, False])
def test_session_cleanup(monkeypatch, fail):
    calls = []

    def mock_run(args, **kwargs):
        calls.append(args)
        if args[1] == "exec":
            compile(kwargs["input"], "remote", "exec")
            assert "--stop-at" in kwargs["input"]
            if fail:
                raise RuntimeError("interrupted")

    monkeypatch.setattr(subprocess, "run", mock_run)
    monkeypatch.setattr(sys, "argv", ["colab_train.py", "--stop-at", "2"])
    if fail:
        with pytest.raises(RuntimeError, match="interrupted"):
            colab_train.launch()
    else:
        colab_train.launch()
    assert [cmd[1] for cmd in calls] == [
        "new",
        "drivemount",
        "install",
        "upload",
        "upload",
        "upload",
        "exec",
        "stop",
    ]
    assert len({cmd[3] for cmd in calls}) == 1


def test_group_arrangements():
    from src.music_corpus import assign

    rows = [
        {"file": "Artist/Song.mid", "digest": "a"},
        {"file": "Artist/Song.2.mid", "digest": "b", "melody": "c"},
        {"file": "Band/Other.mid", "digest": "d", "melody": "c"},
        {"file": "Band/Renamed.mid", "digest": "d"},
    ]
    assign(rows)
    assert len({r["group"] for r in rows}) == 1
    assert len({r["split"] for r in rows}) == 1


def test_preparation_uses_cpu(monkeypatch):
    calls = []

    def mock_run(args, **kwargs):
        calls.append(args)
        if args[1] == "exec":
            assert "--prepare-only" in kwargs["input"]
            assert "lakh-v1" in kwargs["input"]

    monkeypatch.setattr(subprocess, "run", mock_run)
    monkeypatch.setattr(sys, "argv", ["colab_train.py", "--prepare-only"])
    colab_train.launch()
    assert "--gpu" not in calls[0]


def test_lakh_cache(tmp_path):
    import json

    import numpy as np

    from src.colab_music import load_lakh
    from src.music_corpus import LAKH_SHA

    path = tmp_path / "lakh.npz"
    np.savez(
        path,
        vocab=json.dumps(tokenizer().vocab),
        source=LAKH_SHA,
        train=[4, 5, 6],
        train_lengths=[1, 2],
        validation=[7, 8],
        validation_lengths=[2],
        test=[9],
    )
    songs = load_lakh(path, tokenizer())
    assert set(songs) == {"train", "validation"}
    assert [s.tolist() for s in songs["train"]] == [[4], [5, 6]]
