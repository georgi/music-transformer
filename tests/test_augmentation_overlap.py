import pytest

from experiments.answer_demo import performance
from experiments.augmentation_overlap import audit, windows
from src.music_corpus import tokenizer
from src.score_augment import Augment
from src.score_codec import ScoreCodec


def test_revoicing_and_key_shifts_cannot_hide_a_match():
    codec = ScoreCodec(tokenizer().vocab)
    x = performance(codec)
    y, _ = Augment(codec, ["answers", "articulation", "dynamics"]).edit(x, 37)
    pitched = (y[:, 0] == codec.note) & (y[:, 2] != codec.programs[1])
    y[pitched, 3] = codec.pitches[codec.pitch[y[pitched, 3]] + 3]
    a, b = list(windows(x, codec)), list(windows(y, codec))
    assert len(a) == len(b) == 5
    for (i, key, p), (j, alt, q) in zip(a, b, strict=True):
        assert (i, key, p + 3) == (j, alt, q)
    # A different transposition in just the last bar must break that match.
    last = pitched & ((y[:, 0] == codec.bar).cumsum() == 12)
    y[last, 3] = codec.pitches[codec.pitch[y[last, 3]] - 2]
    c = list(windows(y, codec))
    assert c[:-1] == b[:-1] and c[-1][1] != b[-1][1]


def test_backing_rest_changes_its_windows():
    codec = ScoreCodec(tokenizer().vocab)
    x = performance(codec)
    y, _ = Augment(codec, ["thin"]).edit(x, 37)
    assert not {key for _, key, _ in windows(x, codec)} & {
        key for _, key, _ in windows(y, codec)
    }
    percussion = x[(x[:, 0] != codec.note) | (x[:, 2] == codec.programs[1])]
    assert not list(windows(percussion, codec))


def test_test_split_requires_final_selection(tmp_path):
    with pytest.raises(ValueError, match="final selection"):
        audit(tmp_path / "unused.npz", split="test")
