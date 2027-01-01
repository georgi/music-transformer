import numpy as np
import pytest
import torch

from experiments import anticipation as a
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_model import ScoreModel
from src.score_sampling import ScoreState


def example(lag):
    codec = sc.ScoreCodec(tokenizer().vocab)
    state = ScoreState(codec)
    state.push(sc.PLAN, 17)
    state.push(sc.DECLARE, sc.DRUM)
    state.push(sc.DECLARE, 2)
    for bar in range(1, 18):
        state.push(sc.BAR, 1)
        if bar in (1, 9, 17):
            state.push(sc.TRACK, sc.DRUM, sc.NEW + (lag if bar == 17 else 0))
            if bar != 17:
                state.push(sc.NOTE, 1, 13 + bar, 2, 2)
        state.push(sc.TRACK, 2, sc.NEW)
        state.push(sc.NOTE, 2, 27 + bar, 2, 2)
    state.push(sc.EOS)
    return codec, np.array(state.rows, dtype=np.int16)


def test_pairs_agree_on_bar_meter_and_options_but_reverse_the_choice():
    _, raw = example(8)
    _, other = example(16)
    inputs = {"10": raw, "20": other, "30": raw.copy(), "40": other.copy()}
    d = a.match(inputs.items())
    assert len(d["pairs"]) == 2 and d["eligible"] == 4
    assert d == a.match(reversed(list(inputs.items())))
    assert d["pairs"][0]["legal"] == [[0, 8, 16], [0, 8, 16]]
    altered = raw.copy()
    idx = (altered[:, sc.KIND] == sc.TRACK) & (altered[:, sc.MEASURE] == 13)
    altered[idx, sc.B] = 9
    assert not list(a.returns(altered))
    changed_meter = raw.copy()
    changed_meter[
        (changed_meter[:, sc.KIND] == sc.BAR) & (changed_meter[:, sc.MEASURE] == 1),
        sc.A,
    ] = 2
    assert not list(a.returns(changed_meter))


@pytest.mark.parametrize("arranger", [False, True])
@torch.inference_mode()
def test_cue_is_unseen_and_any_position_bias_cancels(arranger):
    codec, raw = example(8)
    _, other = example(16)
    model = ScoreModel(len(codec.meters) - 1, 128, 64, 3, parts=not arranger).eval()
    (pair,) = a.match([("1", raw), ("2", other)])["pairs"]
    before = a.trial(model, raw, pair, 0, arranger)
    after = a.trial(model, other, pair, 1, arranger)
    assert before == a.trial(model, other, pair, 0, arranger)
    assert before["max_error"] < 1e-4 and before["prefix"] == after["prefix"]
    result = a.summarize([pair], {"1": before, "2": after})
    for mode in ("full", "no_recent", "no_distant", "no_music"):
        assert result[mode]["bits"]["mean"] == pytest.approx(0, abs=1e-6)
        assert result[mode]["correct"]["mean"] == 0.5
    assert before["values"]["no_source"]["bits"] == pytest.approx(
        -after["values"]["no_other"]["bits"]
    )
    with pytest.raises(ValueError, match="independent"):
        a.summarize([pair, pair], {"1": before, "2": after})
