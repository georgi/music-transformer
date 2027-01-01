import json

import numpy as np
import torch

from src.compound_codec import VERSION
from src.compound_train import Windows, generate, train
from src.music_corpus import LAKH_SHA, tokenizer


def test_compound_resume(tmp_path):
    vocab = tokenizer().vocab
    note = [
        vocab["MASK_None"],
        vocab["Position_0"],
        vocab["Program_0"],
        vocab["Pitch_64"],
        vocab["Velocity_95"],
        vocab["Duration_0.1.4"],
    ]
    bar = [
        [vocab["Bar_None"], 0, 0, 0, 0, 0],
        [vocab["TimeSig_4/4"], 0, 0, 0, 0, 0],
        note,
        note,
        note,
    ]
    song = np.asarray(bar * 3, dtype=np.int16)
    windows = Windows([torch.from_numpy(song)], vocab, 12)
    assert (
        windows[0][0, 0] == vocab["BOS_None"] and windows[0][-1, 0] != vocab["EOS_None"]
    )
    assert windows[1][0, 0] == len(vocab) and windows[1][-1, 0] == vocab["EOS_None"]
    cache = tmp_path / "data.npz"
    fields = {}
    for part in ("train", "validation", "test"):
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
    opts = {
        "context": 12,
        "steps": 2,
        "width": 32,
        "layers": 1,
        "effective": 2,
        "micro": 1,
        "device": "cpu",
    }
    train(tmp_path, cache, stop_at=1, **opts)
    train(tmp_path, cache, **opts)
    metrics = [
        json.loads(line)
        for line in (tmp_path / "metrics.jsonl").read_text().splitlines()
    ]
    assert metrics[-1]["step"] == 2 and metrics[-1]["test_loss"] > 0
    generate(tmp_path, [7], "cpu", 12)
    assert (tmp_path / "sample-7.mid").read_bytes()[:4] == b"MThd"

    opts["steps"] = 5
    train(tmp_path, cache, stop_at=4, extend=True, **opts)
    train(tmp_path, cache, **opts)
    metrics = [
        json.loads(line)
        for line in (tmp_path / "metrics.jsonl").read_text().splitlines()
    ]
    assert metrics[-1]["step"] == 5
    assert metrics[-1]["best_step"] <= 5
