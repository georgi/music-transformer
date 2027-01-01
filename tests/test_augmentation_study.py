import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments import answer_probe
from experiments import augmentation_study as study
from experiments import colab_augment as cli
from experiments.answer_demo import performance
from experiments.colab import sha
from src.compound_codec import VERSION
from src.music_corpus import LAKH_SHA, tokenizer
from src.score_augment import Augment
from src.score_codec import ScoreCodec


def test_screen_pretrains_every_mode_and_verifies_download(tmp_path, capsys):
    vocab = tokenizer().vocab
    song = performance(ScoreCodec(vocab))
    cache = tmp_path / "source.npz"
    np.savez(
        cache,
        source=LAKH_SHA,
        version=VERSION,
        source_sha256="full",
        vocab=json.dumps(vocab),
        train=np.tile(song, (4, 1)),
        train_lengths=[len(song)] * 4,
        validation=np.tile(song, (3, 1)),
        validation_lengths=[len(song)] * 3,
    )
    overlap = tmp_path / "overlap.json"
    records = {str(i): {"matches": [12] if i == 1 else []} for i in range(3)}
    overlap.write_text(json.dumps({"8": {"records": records}}))
    design = {
        "train": 4,
        "validation": 2,
        "draw_seed": 1337,
        "seeds": [37],
        "train_args": {
            "width": 32,
            "layers": 1,
            "context": 1024,
            "steps": 2,
            "micro": 1,
            "effective": 2,
            "lr": 3e-4,
            "full_every": 1,
            "save_every": 1,
        },
    }
    target = tmp_path / "subset.npz"
    config = study.select(cache, overlap, target, design)
    assert sorted(config["song_ids"]["validation"]) == [0, 2]
    with np.load(target, allow_pickle=False) as data:
        assert data["source_sha256"] != "full"
        assert not any(key.startswith("test") for key in data.files)
    work = tmp_path / "pilots"
    original = torch.get_num_threads()
    try:
        study.execute(target, work, device="cpu")
    finally:
        torch.set_num_threads(original)
    log = capsys.readouterr().out
    verified = cli.reports(log)
    assert list(verified) == list(config["jobs"])
    for name in verified:
        assert sha(work / (name + ".zip")) == verified[name]
    seen = []

    def call(command, src, dest, **kwargs):
        assert command == "download"
        seen.append(src)
        shutil.copy(work / Path(src).name, dest)

    results = tmp_path / "local"
    results.mkdir()
    for _ in range(2):
        cli.recover(call, results, config, verified)
    assert len(seen) == len(verified)
    cli.verify(results, config, verified)
    selection = results / "selection.json"
    cli.put(selection, {"plan": config})
    cli.put(
        results / "completed.json", {"results": verified, "selection": sha(selection)}
    )
    codec = ScoreCodec(vocab)
    ((base, material),) = codec.sections(song)
    other, _ = Augment(codec, ["answers"]).variant(base, material, 1024, 37)
    common = int(codec.meter[vocab["TimeSig_4/4"]])
    item = next(
        t for t in answer_probe.candidates(other, common) if t["role"] == "other"
    )
    trial = other[: item["query"] + 1]
    item.update(id="3-other", digest=hashlib.sha256(trial.tobytes()).hexdigest())
    panel = tmp_path / "panel.npz"
    manifest = {"examples": [item], "screen": sha(selection)}
    np.savez(panel, manifest=json.dumps(manifest), **{item["id"]: trial})
    try:
        answer_probe.study(selection, panel)
        summary = cli.read(results / "answer-study.json")
        assert len(summary["comparisons"]) == len(config["jobs"])
        assert summary["comparisons"]["original"]["other"]["change_bits"]["change"] == 0
        probe = results / "original-37" / "answer-probe.json"
        cli.put(probe, dict(cli.read(probe), weights="another checkpoint"))
        with pytest.raises(ValueError, match="Wrong trial records"):
            answer_probe.study(selection, panel)
    finally:
        torch.set_num_threads(original)
    with pytest.raises(ValueError, match="Duplicate"):
        cli.reports(log + log)
    failed = results / "answers-37" / "result.zip"
    failed.write_bytes(b"broken")
    with pytest.raises(ValueError, match="mismatch"):
        cli.verify(results, config, verified)
