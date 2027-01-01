import numpy as np
import pytest

from src.event_data import normalize, note_keys
from src.music_corpus import tokenizer


def test_onset_normalization_keeps_first_and_preserves_boundaries():
    v = tokenizer().vocab
    bar = [v["Bar_None"], 0, 0, 0, 0, 0]

    def note(pos, prog, pitch, vel=95):
        return [
            v["MASK_None"],
            v[f"Position_{pos}"],
            v[f"Program_{prog}"],
            v[f"Pitch_{pitch}"],
            v[f"Velocity_{vel}"],
            v["Duration_0.1.4"],
        ]

    a, b, c, d = note(2, 1, 65), note(2, 0, 69), note(2, 1, 60), note(4, 1, 65)
    rows = np.array([bar, a, b, c, note(2, 1, 65, 63), d, bar, bar, d])
    assert normalize(rows, v, "original") is rows
    np.testing.assert_array_equal(
        normalize(rows, v, "unique"), [bar, a, b, c, d, bar, bar, d]
    )
    ordered = normalize(rows, v, "ordered")
    np.testing.assert_array_equal(ordered, [bar, b, c, a, d, bar, bar, d])
    np.testing.assert_array_equal(normalize(ordered, v, "ordered"), ordered)
    np.testing.assert_array_equal(normalize(rows[:1], v, "ordered"), [bar])
    assert len(set(note_keys(rows, v)[1])) == 5
    with pytest.raises(ValueError):
        normalize(rows, v, "unknown")
