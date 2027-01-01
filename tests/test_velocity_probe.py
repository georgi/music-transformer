import numpy as np
import pytest
import torch

from experiments.answer_demo import performance
from experiments.score_panel import verify
from experiments.velocity_probe import shift, summary, trial
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_model import ScoreModel


@pytest.fixture
def opening():
    codec = sc.ScoreCodec(tokenizer().vocab)
    (raw,) = codec.windows(performance(codec), 8192)
    return codec, raw


def test_gain_change_preserves_time_notes_and_uses_only_declared_players(opening):
    codec, raw = opening
    before = raw.copy()
    alt, selected = shift(raw, 803)
    verify(alt, codec)
    np.testing.assert_array_equal(raw, before)
    np.testing.assert_array_equal(raw[~selected], alt[~selected])
    assert np.all(raw[selected, sc.PROGRAM] > sc.DRUM)
    assert np.all(raw[selected, sc.KIND] == sc.NOTE)
    assert (alt[:, sc.VELOCITY] != raw[:, sc.VELOCITY]).any()
    assert np.all(np.abs(alt[:, sc.VELOCITY] - raw[:, sc.VELOCITY]) <= 1)
    for stop in (50, len(raw) // 2, len(raw) - 1):
        x, mask = shift(raw[:stop], 803)
        np.testing.assert_array_equal(x, alt[:stop])
        np.testing.assert_array_equal(mask, selected[:stop])


def test_pitch_before_velocity_and_paired_digest(opening):
    codec, raw = opening
    torch.manual_seed(8)
    model = ScoreModel(len(codec.meters) - 1, len(raw), 64, 1).eval()
    alt, chosen = shift(raw, 47)
    stop = np.flatnonzero(raw[:, sc.VELOCITY] != alt[:, sc.VELOCITY])[0] + 1
    first = trial(model, raw[:stop], alt[:stop], chosen[:stop])
    assert first["changed"] == 1
    assert first["tv"] == pytest.approx(0, abs=1e-7)
    assert first["bits"] == pytest.approx(first["shifted_bits"])
    result = trial(model, raw, alt, chosen)
    assert result["tv"] > 0
    assert result["changed"] <= result["selected"] < result["notes"]
    a = {"7": result}
    assert summary(a, a)["change_tv"]["mean_change"] == 0
    with pytest.raises(ValueError, match="same scores"):
        summary(a, {"7": first})
    broken = alt.copy()
    broken[stop - 1, sc.B] += 1
    with pytest.raises(ValueError, match="Only velocities"):
        trial(model, raw, broken, chosen)
