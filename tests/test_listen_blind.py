import random

import numpy as np
import pytest

from experiments.beat_branch import boundaries, excerpt
from experiments.colab import sha
from experiments.compare import write
from experiments.listen_blind import VERSIONS, register, seconds
from experiments.rollout_audit import continuations
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_sampling import ScoreState


def test_balanced_assignments_locked_and_no_future_plans(tmp_path):
    a, b = tmp_path / "left", tmp_path / "right"
    key = tmp_path / "key.json"
    study = {
        "manifest": {"start": 17, "horizon": 32},
        "songs": {i: {} for i in range(10)},
    }
    for folder in (a, b):
        write(folder / "result.json", study)
    original = register(a, b, key, 100, 6, random.Random(12))
    for i in range(3):
        assert sorted(row[i] for row in original["orders"]) == sorted(VERSIONS * 2)
    assert len(set(map(tuple, original["orders"]))) == 6
    replay = register(a, b, key, 100, 6, random.Random(43))
    assert list(map(tuple, replay["orders"])) == original["orders"]
    with pytest.raises(ValueError, match="original conditions"):
        register(a, b, key, 100, 3, random.Random(3))
    study["manifest"]["recorded_profile"] = True
    write(b / "result.json", study)
    with pytest.raises(ValueError, match="future plan"):
        register(a, b, key, 100, 6, random.Random(3))


def test_shared_opening_clock_with_meter_changes():
    vocab = {"Bar_None": 1, "TimeSig_3/4": 2, "TimeSig_6/8": 3, "TimeSig_4/4": 4}
    bars = np.array([1, 2, 1, 3, 1, 4, 1, 4] * 4)[:, None]
    assert seconds(bars, vocab) == 28
    with pytest.raises(ValueError, match="one meter"):
        seconds(bars[:-1], vocab)


def test_conditional_screen_removes_the_prompt_but_keeps_borrowed_notes(tmp_path):
    codec = sc.ScoreCodec(tokenizer().vocab)
    state = ScoreState(codec)
    state.push(sc.PLAN, 50)
    state.push(sc.DECLARE, 59)
    state.push(sc.DECLARE, 60)
    for k in range(1, 50):
        state.push(sc.BAR, 1)
        if k == 49:
            break
        if k in (1, 23):
            state.push(sc.TRACK, 59, sc.NEW)
            for pos in range(1, 5):
                for pitch in range(1, 5):
                    state.push(sc.NOTE, pos, pitch, 1, 2)
        else:
            state.push(sc.TRACK, 59, sc.NEW + 1)
        state.push(sc.TRACK, 60, sc.NEW)
        state.push(sc.NOTE, 1, k, 1, 2)
    raw = np.array(state.rows, dtype=np.int16)
    start, cut, end = boundaries(raw, 23, 57)
    assert cut - start == 12 and end - start == 16
    pair = excerpt(raw, raw[:cut], codec, 57, 23, end)
    assert (pair[:, 0] == codec.bar).sum() == 2
    assert (pair[:, 0] == codec.note).sum() == 17 + 13
    path = tmp_path / "1.npz"
    np.savez_compressed(path, recorded=raw, free=raw)
    write(
        tmp_path / "result.json",
        {
            "manifest": {"start": 17, "horizon": 32},
            "songs": {"1": {"seed": 193041, "sha": sha(path)}},
        },
    )
    [(key, suffix)] = continuations(tmp_path, codec)
    assert key == "1"
    assert (suffix[:, 0] == codec.bar).sum() == 32
    assert (suffix[:, 0] == codec.note).sum() == 32 * 17
    path.write_bytes(b"edited")
    with pytest.raises(ValueError, match="Changed opening"):
        list(continuations(tmp_path, codec))
